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

        self.num_mtp_tokens = getattr(self.config, "mtp_config", {}).get("num_speculative_tokens", 9)

        # If model predicts 1 extra token, loop runs 1 time.
        
        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            self.hidden_size,
            org_num_embeddings=self.vocab_size,
        )
        # Define MTP Components
        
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
        inputs_embeds: torch.Tensor = None,
        prob_threshold: float = 0.4, 
    ) -> list[torch.Tensor]:
        
        # current_hidden_states: H_t 
        current_hidden_states = hidden_states
        
        logits_lst = []
        
        # hidden_states: [batch_size, hidden_size]
        batch_size = current_hidden_states.shape[0]
        cumulative_probs = torch.ones(batch_size, device=current_hidden_states.device)


        
        with torch.no_grad():
            logits_t_plus_1 = self.logits_processor(self.lm_head, current_hidden_states)
            

            # 1. Softmax 获取概率分布
            probs_t_plus_1 = F.softmax(logits_t_plus_1, dim=-1)
            # 2. 获取最可能的 Token ID 及其概率
            # top_probs: [batch_size], current_token_ids: [batch_size]
            top_probs, current_token_ids = torch.max(probs_t_plus_1, dim=-1)
            

            cumulative_probs *= top_probs


        # 循环生成 num_mtp_tokens 步
        for i in range(self.num_mtp_tokens):
            
            # 1. 检查累积概率是否已低于阈值 
            # 逻辑：如果当前 batch 中所有样本的累积概率都低于阈值，则完全停止循环
            # 如果是 batch_size=1，这会直接生效。
            if torch.all(cumulative_probs < prob_threshold):
                break

            # 2. 常规 MTP 计算流程
            current_inputs_embeds = self.embed_tokens(current_token_ids)
            
            h = current_hidden_states
            e = current_inputs_embeds

            norm_h = self.mtp_norm_hidden(h)
            norm_e = self.mtp_norm_embed(e)
            
            concat_features = torch.cat([norm_h, norm_e], dim=-1) 
            mtp_input_state = self.mtp_projector(concat_features)
            mlp_output = self.mtp_mlp(mtp_input_state)
            
            # 得到下一个时间步的 Hidden State 
            next_hidden = mtp_input_state + mlp_output

            next_hidden = self.mtp_post_norm(next_hidden)
            
            # 3. 计算 Speculative Logits 
            next_logits = self.logits_processor(self.lm_head, next_hidden)
            

            probs_next = F.softmax(next_logits, dim=-1)
            top_probs_next, next_token_ids = torch.max(probs_next, dim=-1)
            
            # 更新累积概率
            cumulative_probs *= top_probs_next
            
            
            # 如果此时已经全部低于阈值，不仅不进入下一次循环，连当前的 logits 也不放入结果列表
            if torch.all(cumulative_probs < prob_threshold):
                break
                
            logits_lst.append(next_logits) 
            
            # 4. 准备下一次迭代
            current_token_ids = next_token_ids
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
                
            # 3. MLP

            elif "mtp_layers.0" in name:
                # Replace 'mtp_layers.0' with 'mtp_mlp'
                suffix = name.split("mtp_layers.0.")[1]
                internal_name = f"mtp_mlp.{suffix}"
                
            # 4. LM Head 
            elif name == "lm_head.weight":
                internal_name = "lm_head.weight"

            elif "embed_tokens.weight" in name:
                internal_name = "embed_tokens.weight"

            # Perform loading
            if internal_name and internal_name in params_dict:
                param = params_dict[internal_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(internal_name)
                
        return loaded_params