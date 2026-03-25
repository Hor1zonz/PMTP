from collections.abc import Iterable
import torch
import torch.nn as nn
 
from vllm.config import VllmConfig
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    DEFAULT_VOCAB_PADDING_SIZE, ParallelLMHead)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from .utils import maybe_prefix
 
class Medusa(nn.Module):
    """
    Simplified Medusa/MTP implementation for Qwen3-VL.
    Architecture: Main Model Hidden State -> [Directly] -> ParallelLMHeads
    """
 
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # 获取draft model的配置
        config = vllm_config.speculative_config.draft_model_config.hf_config
        super().__init__()
        self.config = config
        
        # MTP/Medusa Head的数量 (例如预测未来3个token，则为3)
        self.num_heads = config.num_heads
        self.hidden_size = config.hidden_size
        self.vocab_size = config.vocab_size
 
        # 初始化LM Heads
        self.lm_heads = nn.ModuleList([
            ParallelLMHead(
                self.vocab_size,
                self.hidden_size,
                org_num_embeddings=self.vocab_size,
                padding_size=DEFAULT_VOCAB_PADDING_SIZE,
                # 如果你的checkpoint里这层叫 lm_head，这里可以加prefix
            ) for _ in range(self.num_heads)
        ])
 
        # Logit Scale (通常为1.0，除非你有特殊训练设置)
        logit_scale = getattr(config, "logit_scale", 1.0)
        # 这里不需要 truncated_vocab，传入完整 vocab_size
        self.logits_processor = LogitsProcessor(self.vocab_size, self.vocab_size, logit_scale)
 
    def forward(self, hidden_states: torch.Tensor) -> list[torch.Tensor]:
        # 因为没有Residual Block，每个Head看到的输入都是原始的hidden_states
        # 我们返回一个列表，包含 N 个相同的 hidden_states，供 compute_logits 使用
        return [hidden_states] * self.num_heads
 
    def compute_logits(
        self,
        hidden_states: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        logits_lst: list[torch.Tensor] = []
 
        # 遍历每个Head及其对应的输入(这里输入都是一样的)
        for hs, lm_head in zip(hidden_states, self.lm_heads):
            _logits = self.logits_processor(lm_head, hs)
            logits_lst.append(_logits)
 
        return logits_lst
 
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
 
        for name, loaded_weight in weights:
            # 权重名称映射逻辑
            # 假设你的权重文件里叫 medusa_head.0.weight, medusa_head.1.weight ...
            # 或者叫 head_0.weight ... 这里需要根据你实际保存的名称做字符串替换
            
            # 示例标准化：移除前缀，匹配 self.lm_heads
            # 假设你的权重里叫 "mtp_heads.0.weight" -> 映射到 "lm_heads.0.weight"
            name = name.replace("mtp_heads", "lm_heads") 
            name = name.replace("medusa_heads", "lm_heads")
 
            if name in params_dict:
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(name)
        
        return loaded_params