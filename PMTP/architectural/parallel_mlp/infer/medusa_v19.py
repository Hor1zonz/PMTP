from collections.abc import Iterable
import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    DEFAULT_VOCAB_PADDING_SIZE, ParallelLMHead)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.activation import get_act_fn


class Qwen3VLMTPMLP(nn.Module):
    """
    基于Qwen3TextMLP的 MTP 模块。
    结构: gate_proj * up proj -> act -> down_proj -> Output
    """

    def __init__(self, hidden_size, intermediate_size, hidden_act):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = get_act_fn(self.hidden_act)

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj
class Medusa(nn.Module):
    """
    Recursive Structure + Shared Head (Single Head named 'lm_heads')
    """
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        
        # 1. Configs
        draft_config = vllm_config.speculative_config.draft_model_config.hf_config
        self.num_heads = draft_config.num_heads
        base_config = vllm_config.model_config.hf_config
        
        # 2. Base Model Params
        if hasattr(base_config, "text_config"):
            text_config = base_config.text_config
            self.hidden_size = text_config.hidden_size
            self.intermediate_size = text_config.intermediate_size
            self.hidden_act = text_config.hidden_act
            self.rms_norm_eps = getattr(text_config, "rms_norm_eps", 1e-6)
            self.vocab_size = text_config.vocab_size
        else:
            self.hidden_size = base_config.hidden_size
            self.intermediate_size = base_config.intermediate_size
            self.hidden_act = base_config.hidden_act
            self.rms_norm_eps = getattr(base_config, "rms_norm_eps", 1e-6)
            self.vocab_size = base_config.vocab_size

        # 3. MTP Layers (Recursive)
        self.mtp_layers = nn.ModuleList([
           Qwen3VLMTPMLP(
               hidden_size=self.hidden_size, 
               intermediate_size=self.intermediate_size,
               hidden_act=self.hidden_act,
           ) 
           for _ in range(self.num_heads)
        ])

        # 4. Shared LM Head (单体，但命名为 lm_heads 以匹配权重键名)
        # 这样 Checkpoint 中的 "lm_heads.weight" 会自动加载到这里
        self.lm_heads = ParallelLMHead(
            self.vocab_size,
            self.hidden_size,
            org_num_embeddings=self.vocab_size,
            padding_size=DEFAULT_VOCAB_PADDING_SIZE,
        )

        logit_scale = getattr(draft_config, "logit_scale", 1.0)
        self.logits_processor = LogitsProcessor(self.vocab_size, self.vocab_size, logit_scale)

    def forward(self, hidden_states: torch.Tensor) -> list[torch.Tensor]:
        """
        并行处理逻辑：
        遍历所有 Layer，每个 Layer 都接受原始的 hidden_states
        """
        head_inputs = []
        for layer in self.mtp_layers:
            feat = layer(hidden_states)
            head_inputs.append(feat)
            
        return head_inputs

    def compute_logits(self, hidden_states: list[torch.Tensor]) -> list[torch.Tensor]:
        logits_lst: list[torch.Tensor] = []
        # 对每个时间步的特征，重复使用同一个 self.lm_heads 进行预测
        for hs in hidden_states:
            _logits = self.logits_processor(self.lm_heads, hs)
            logits_lst.append(_logits)
        return logits_lst

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        for name, loaded_weight in weights:

            name = name.replace("mtp_heads", "lm_heads")
            name = name.replace("medusa_heads", "lm_heads")
            
            for param_name, param in params_dict.items():
                if name.endswith(param_name):
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, loaded_weight)
                    loaded_params.add(param_name)
                    break
        
        return loaded_params