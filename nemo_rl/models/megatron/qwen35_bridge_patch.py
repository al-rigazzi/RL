# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Register Qwen 3.5 MoE with the existing Qwen 3 MoE Megatron bridge."""

from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.qwen.qwen3_moe_bridge import Qwen3MoEBridge
from megatron.core.models.gpt.gpt_model import GPTModel
from transformers import Qwen3_5MoeForConditionalGeneration


@MegatronModelBridge.register_bridge(
    source=Qwen3_5MoeForConditionalGeneration,
    target=GPTModel,
    model_type="qwen3_5_moe",
)
class Qwen35MoEBridge(Qwen3MoEBridge):
    """Bridge alias for text-only Qwen 3.5 MoE models."""
