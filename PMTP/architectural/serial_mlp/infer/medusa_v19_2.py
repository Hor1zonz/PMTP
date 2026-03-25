from collections.abc import Iterable
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    DEFAULT_VOCAB_PADDING_SIZE, ParallelLMHead, VocabParallelEmbedding)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

# Initialize logger
logger = init_logger(__name__)

class Qwen3VLMTPMLP(nn.Module):
    """
    Copy of Qwen3VLMTPMLP from modeling_qwen3_vl_v19_2.py
    Structure: down(act(gate(x)) * up(x))
    """
    def __init__(self, hidden_size, intermediate_size, act_fn_name="silu"):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        # Assuming SiLU based on Qwen3 config
        if act_fn_name == "silu":
            self.act_fn = nn.SiLU()
        elif act_fn_name == "gelu":
            self.act_fn = nn.GELU()
        else:
            self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Medusa(nn.Module):
    """
    Custom Serial MTP implementation for Qwen3-VL.
    
    Architecture:
    - Serial recurrence: Hidden(t) + Embed(t+1) -> MTP Block -> Hidden(t+1)
    - Shared weights: Only ONE set of MTP weights used repeatedly.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        # Load config
        self.config = vllm_config.speculative_config.draft_model_config.hf_config
        self.hidden_size = self.config.hidden_size
        self.vocab_size = self.config.vocab_size
        
        # Determine number of MTP steps (prediction depth)
        # Default to 1 if not specified, though typically it's ~3-5
        self.num_mtp_tokens = getattr(self.config, "mtp_config", {}).get("num_speculative_tokens", 6)
        # Note: num_tokens usually implies predicting t+1...t+N. 
        # If model predicts 1 extra token, loop runs 1 time.
        
        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            self.hidden_size,
            org_num_embeddings=self.vocab_size,
        )
        # --- 1. Define MTP Components (Single Set / Shared Weights) ---
        
        # RMSNorms (Matches Qwen3VLTextRMSNorm)
        self.mtp_norm_hidden = RMSNorm(self.hidden_size, eps=self.config.rms_norm_eps)
        self.mtp_norm_embed = RMSNorm(self.hidden_size, eps=self.config.rms_norm_eps)
        self.mtp_post_norm = RMSNorm(self.hidden_size, eps=self.config.rms_norm_eps)
        
        # Projector: Concat(Norm(H), Norm(E)) -> H
        # Input dim is 2 * hidden_size because we concat hidden and embed
        self.mtp_projector = nn.Linear(2 * self.hidden_size, self.hidden_size, bias=False)
        
        # MLP: The shared MTP MLP Block
        # Matches config.text_config.intermediate_size
        self.mtp_mlp = Qwen3VLMTPMLP(
            self.hidden_size, 
            self.config.intermediate_size,
        )

        # --- 2. Shared LM Head ---
        self.lm_head = ParallelLMHead(
            self.vocab_size,
            self.hidden_size,
            org_num_embeddings=self.vocab_size,
            padding_size=DEFAULT_VOCAB_PADDING_SIZE,
        )

        # Logit Scale
        logit_scale = getattr(self.config, "logit_scale", 1.0)
        self.logits_processor = LogitsProcessor(
            self.vocab_size, self.vocab_size, logit_scale)

        logger.info(f"Initialized Serial MTP Medusa with {self.num_mtp_tokens} steps. Shared weights.")

    def forward(
        self,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor = None, # 推理时通常不用传这个，因为是自回归生成的
    ) -> list[torch.Tensor]:
        
        # current_hidden_states: H_t (Base Model 输出)
        current_hidden_states = hidden_states
        
        # 结果列表
        logits_lst = []
        
        # ==============================================================
        # Step 0: 准备启动 (Base Model Step)
        # 我们需要先拿到 t+1 的 Token，才能去预测 t+2
        # ==============================================================
        
        # 1. 利用 Base Model 的 Hidden State 预测 t+1 token
        # 注意：这个 logits 属于 Base Model 的预测范围，通常不算在 speculative logits 里
        # 但我们需要它来拿到 token id 以查找 embedding
        with torch.no_grad(): # 采样过程不需要梯度
            logits_t_plus_1 = self.logits_processor(self.lm_head, current_hidden_states)
            current_token_ids = torch.argmax(logits_t_plus_1, dim=-1)

        # 循环生成 num_mtp_tokens 步 (预测 t+2 ... t+N)
        for i in range(self.num_mtp_tokens):
            
            # 1. 获取输入 Embedding (E_{current})
            # 这里的 current_token_ids 是上一轮预测出来的 token
            current_inputs_embeds = self.embed_tokens(current_token_ids)
            
            h = current_hidden_states
            e = current_inputs_embeds

            # 2. MTP Block 计算: f(H_t, E_{t+1}) -> H_{t+1}
            norm_h = self.mtp_norm_hidden(h)
            norm_e = self.mtp_norm_embed(e)
            
            concat_features = torch.cat([norm_h, norm_e], dim=-1) 
            mtp_input_state = self.mtp_projector(concat_features)
            mlp_output = self.mtp_mlp(mtp_input_state)
            
            # 得到下一个时间步的 Hidden State (例如 H_{t+1})
            next_hidden = mtp_input_state + mlp_output
            next_hidden = self.mtp_post_norm(next_hidden)
            
            # 3. 计算 Speculative Logits (预测 t+2)
            # 这才是 MTP 真正“推测”出的第一个 Logits
            next_logits = self.logits_processor(self.lm_head, next_hidden)
            logits_lst.append(next_logits) # 保存
            
            # 4. 采样下一个 Token (为了进行下一次递归 t+2 -> t+3)
            current_token_ids = torch.argmax(next_logits, dim=-1)
            
            # 5. 更新 Hidden State 进入下一次迭代
            current_hidden_states = next_hidden

        return logits_lst

    def compute_logits(
        self,
        hidden_states: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """
        Compute logits using the SHARED lm_head.
        """
        logits_lst: list[torch.Tensor] = []
        for hs in hidden_states:
            _logits = self.logits_processor(self.lm_head, hs)
            logits_lst.append(_logits)
        return logits_lst

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        for name, loaded_weight in weights:
            # Mappings based on your log:
            # Checkpoint name -> Internal Model name
            
            internal_name = None
            
            # 1. Norms
            if "mtp_norm_hidden" in name:
                internal_name = "mtp_norm_hidden.weight"
            elif "mtp_norm_embed" in name:
                internal_name = "mtp_norm_embed.weight"
            elif "mtp_post_norm" in name:
                internal_name = "mtp_post_norm.weight"
                
            # 2. Projector
            elif "mtp_projector" in name:
                internal_name = "mtp_projector.weight"
                
            # 3. MLP (The checkpoint has mtp_layers.0.gate_proj...)
            # We mapped this to self.mtp_mlp.gate_proj...
            elif "mtp_layers.0" in name:
                # Replace 'mtp_layers.0' with 'mtp_mlp'
                suffix = name.split("mtp_layers.0.")[1]
                internal_name = f"mtp_mlp.{suffix}"
                
            # 4. LM Head (Shared)
            elif name == "lm_head.weight":
                internal_name = "lm_head.weight"

            # =======================================================
            # [新增] 5. Embed Tokens (必须显式加载)
            # =======================================================
            elif "embed_tokens.weight" in name:
                # 无论原始名称是 model.embed_tokens.weight 还是 embed_tokens.weight
                # 都映射到当前类的 self.embed_tokens
                internal_name = "embed_tokens.weight"

            # Perform loading
            if internal_name and internal_name in params_dict:
                param = params_dict[internal_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(internal_name)
                
        return loaded_params