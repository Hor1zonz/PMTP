# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen3Next MTP model for Qwen3-VL with parallel MTP."""
from collections.abc import Iterable
from typing import Optional

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_pp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import FusedMoE
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    DEFAULT_VOCAB_PADDING_SIZE, ParallelLMHead, VocabParallelEmbedding)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.qwen3_next import (Qwen3NextDecoderLayer,
                                                   Qwen3NextRMSNorm)
from vllm.model_executor.layers.layernorm import RMSNorm


from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs import Qwen3NextConfig

from .interfaces import SupportsPP
from .utils import (AutoWeightsLoader, is_pp_missing_parameter,
                    make_empty_intermediate_tensors_factory, maybe_prefix)

from vllm.model_executor.models.qwen3 import *

logger = init_logger(__name__)

KVCache = tuple[torch.Tensor, torch.Tensor]

class Qwen3DecoderLayer(nn.Module):

    def __init__(
        self,
        config: Qwen3Config,
        cache_config: Optional[CacheConfig] = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        # Requires transformers > 4.32.0
        rope_theta = getattr(config, "rope_theta", 1000000)
        rope_scaling = getattr(config, "rope_scaling", None)
        dual_chunk_attention_config = getattr(config,
                                              "dual_chunk_attention_config",
                                              None)

        # By default, Qwen3 uses causal attention as it is a decoder-only model.
        # You can override the HF config with `is_causal=False` to enable
        # bidirectional attention, which is used in some embedding models
        # (e.g. Alibaba-NLP/gte-Qwen3-7B-instruct)
        if getattr(config, "is_causal", True):
            attn_type = AttentionType.DECODER
        else:
            attn_type = AttentionType.ENCODER_ONLY

        self.self_attn = Qwen3Attention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            max_position=config.max_position_embeddings,
            num_kv_heads=config.num_key_value_heads,
            rope_theta=rope_theta,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, 'attention_bias', False),
            head_dim=getattr(config, 'head_dim', None),
            cache_config=cache_config,
            quant_config=quant_config,
            rope_scaling=rope_scaling,
            prefix=f"{prefix}.self_attn",
            attn_type=attn_type,
            dual_chunk_attention_config=dual_chunk_attention_config,
        )
        self.mlp = Qwen3MLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size,
                                       eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size,
                                                eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Self Attention
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(
                hidden_states, residual)
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
        )

        hidden_states = residual + hidden_states
        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states # different with train
        return hidden_states, None

        # # Fully Connected
        # hidden_states, residual = self.post_attention_layernorm(
        #     hidden_states, residual)
        # hidden_states = self.mlp(hidden_states)
        # return hidden_states, residual
    

@support_torch_compile
class Qwen3NextMultiTokenPredictor(nn.Module):

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        model_config = vllm_config.model_config
        quant_config = vllm_config.quant_config
        lora_config = vllm_config.lora_config
        config = model_config.hf_config

        self.config = config
        lora_vocab = ((lora_config.lora_extra_vocab_size *
                       (lora_config.max_loras or 1)) if lora_config else 0)
        self.vocab_size = config.text_config.vocab_size + lora_vocab
        self.hidden_size = config.hidden_size

        self.mtp_start_layer_idx = config.text_config.num_hidden_layers
        self.num_mtp_layers = getattr(config, "num_nextn_predict_layers", 6)

        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            self.hidden_size,
            org_num_embeddings=self.vocab_size,
        )

        # MTP decoder layers - one for each prediction step
        self.layers = torch.nn.ModuleList(
            Qwen3DecoderLayer(
                config.text_config,
                prefix=f'{prefix}.layers.{idx}',
            ) for idx in range(self.num_mtp_layers))

        self.make_empty_intermediate_tensors = (
            make_empty_intermediate_tensors_factory(
                ["hidden_states", "residual"], self.hidden_size))


    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        """
        Forward pass for parallel MTP.

        In parallel MTP mode:
        - spec_step_idx indicates which MTP layer and head to use (0, 1, 2, ...)
        - Each MTP layer predicts the (spec_step_idx + 1)-th future token
        - mtp_layers[i] with mtp_heads[i] predicts token at position + i + 1

        Args:
            input_ids: Input token IDs [num_tokens]
            positions: Position IDs [num_tokens]
            hidden_states: Hidden states from base model [num_tokens, hidden_size]
            spec_step_idx: The speculative step index (0-indexed)

        Returns:
            output_hidden_states: Hidden states after MTP layer [num_tokens, hidden_size]
        """
        residual = None

        # Select the appropriate MTP layer based on spec_step_idx
        layer_idx = spec_step_idx % self.num_mtp_layers
        output_hidden_states, _ = self.layers[layer_idx](
            positions=positions,
            hidden_states=hidden_states,
            residual=residual,
        )

        return output_hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]


        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        for name, loaded_weight in weights:
            # name 已经是经过外层 remap 后的名字了，例如 "layers.0.self_attn.q_proj.weight"
            
            if "rotary_emb.inv_freq" in name:
                continue

            # --- 1. 处理融合参数 (QKV, GateUp) ---
            found_stacked = False
            for param_name, weight_name, shard_id in stacked_params_mapping:
                # 检查是否匹配融合规则 (例如 name 中包含 "q_proj")
                if weight_name not in name:
                    continue
                
                # 排除 MoE 专家权重
                if "mlp.experts" in name:
                    continue

                # 替换名称: layers.0.self_attn.q_proj -> layers.0.self_attn.qkv_proj
                target_name = name.replace(weight_name, param_name)
                
                if is_pp_missing_parameter(target_name, self):
                    continue
                
                if target_name in params_dict:
                    param = params_dict[target_name]
                    weight_loader = param.weight_loader
                    weight_loader(param, loaded_weight, shard_id)
                    loaded_params.add(target_name)
                    found_stacked = True
                    break
            
            if found_stacked:
                continue


            # --- 3. 处理标准参数 (Norm, O_proj, Down_proj, Embeddings) ---
            # 这里的关键是 Qwen3VL 有 q_norm, k_norm。
            # vLLM 的 Qwen3DecoderLayer 通常有 self_attn.q_norm 和 self_attn.k_norm
            # 如果名字直接匹配，下面的逻辑就可以处理。
            
            if is_pp_missing_parameter(name, self):
                continue
            
            if name in params_dict:
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(name)
            else:
                # Debug info: 如果发现有权重的名字在 params_dict 里找不到，打印出来方便调试
                pass 

        return loaded_params


@support_torch_compile
class Qwen3NextMTP(nn.Module, SupportsPP):
    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "gate_up_proj": ["up_proj", "down_proj"]
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_config
        self.vllm_config = vllm_config
        # cache_config = vllm_config.cache_config
        # assert not cache_config.enable_prefix_caching, \
        #     "Qwen3NextMTP currently does not support prefix caching"

        self.quant_config = vllm_config.quant_config

        super().__init__()
        self.config = config
        self.num_mtp_layers = getattr(config, "num_nextn_predict_layers", 6)
        self.model = Qwen3NextMultiTokenPredictor(vllm_config=vllm_config,
                                                  prefix=maybe_prefix(
                                                      prefix, "mtp"))

        self.unpadded_vocab_size = config.text_config.vocab_size
        self.norm =  RMSNorm(config.text_config.hidden_size, eps=config.text_config.rms_norm_eps)

        # Create separate prediction heads for each MTP layer
        self.lm_head = ParallelLMHead(
                self.unpadded_vocab_size,
                config.hidden_size,
                org_num_embeddings=config.text_config.vocab_size,
                padding_size=DEFAULT_VOCAB_PADDING_SIZE,
                prefix=maybe_prefix(prefix, f"lm_head")
            )
        self.logits_processor = LogitsProcessor(self.unpadded_vocab_size,
                                                config.text_config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        spec_step_idx: int = 0,
        **kwargs: object,
    ):
        hidden_states = self.model(input_ids, positions, hidden_states,
                                   intermediate_tensors, inputs_embeds, spec_step_idx)
        return hidden_states

    def forward_all_mtp_layers(self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        **kwargs: object,
    ):
        """并行执行所有 MTP layers - 直接访问 layers 避免 CUDA Graph 捕获问题"""
        outputs = []
        residual = None

        # 关键修复：直接遍历 layers，不通过 self.model() 的 spec_step_idx 选择逻辑
        # 这样可以避免 CUDA Graph 捕获时固化 spec_step_idx
        for layer_idx in range(self.num_mtp_layers):
            # 直接调用 MTP layer，每次使用相同的 input hidden_states
            output_hidden_states, _ = self.model.layers[layer_idx](
                positions=positions,
                hidden_states=hidden_states,  # 注意：每个 layer 都用原始的 hidden_states
                residual=residual,
            )
            # 关键修复：应用 norm，与训练代码保持一致
            # 训练代码: cur_mtp_hidden_states = self.norm(cur_mtp_hidden_states)
            output_hidden_states = self.norm(output_hidden_states)
            outputs.append(output_hidden_states)

        # [num_mtp_layers, num_tokens, hidden_size]
        return torch.stack(outputs, dim=0)


    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> Optional[torch.Tensor]:
        """
        Compute logits using the appropriate MTP head.

        Args:
            hidden_states: Hidden states from MTP layer [num_tokens, hidden_size]
            spec_step_idx: The speculative step index (0-indexed)

        Returns:
            logits: Output logits [num_tokens, vocab_size]
        """
        # Select the appropriate head based on spec_step_idx
        head_idx = spec_step_idx % self.num_mtp_layers
        # print(f"[DEBUG] spec_step_idx={spec_step_idx}")
        return self.logits_processor(self.lm_head, hidden_states)


    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """
        加载MTP模型的权重

        实现从检查点到vLLM的权重映射转换：
        - mtp_layers.{i}.* -> model.layers.{i}.*
        - lm_head.weight -> mtp_heads.weight  
        - model.language_model.embed_tokens.weight -> model.embed_tokens.weight

        Args:
            weights: 权重迭代器，包含权重名称和张量对的元组

        Returns:
            set[str]: 成功加载的权重名称集合
        """
        shared_weight_names = ["embed_tokens", "lm_head"]

        def remap_weight_names(weights):

            
            for name, weight in weights:
                # 1. Map MTP layers:
                # Checkpoint: mtp_layers.0.self_attn.q_proj...
                # vLLM Target: model.layers.0.self_attn.q_proj...
                if name.startswith("mtp_layers."):
                    new_name = name.replace("mtp_layers.", "model.layers.")
                    yield new_name, weight
                if name.startswith("norm."):
                    yield name, weight
                if any(key in name for key in shared_weight_names):
                    if name.startswith("model.language_model."):
                        new_name = name.replace("model.language_model.", "model.")
                        

                        if new_name.startswith("model.lm_head"):
                            new_name = new_name.replace("model.lm_head", "lm_head")
                            
                        yield new_name, weight

                    else:
                        yield name, weight
                # Skip other weights (visual, base language model layers, lm_head)
                else:
                    continue

        loader = AutoWeightsLoader(self)
        return loader.load_weights(remap_weight_names(weights))
