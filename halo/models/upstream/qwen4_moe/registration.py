"""Register the Qwen 4 MoE text backport on images without a native loader."""

from transformers import AutoConfig, AutoModelForCausalLM
from transformers.conversion_mapping import get_checkpoint_conversion_mapping, register_checkpoint_conversion_mapping
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from halo.models.upstream.qwen4_moe.configuration import Qwen4MoeTextConfig
from halo.models.upstream.qwen4_moe.modeling import Qwen4MoeForCausalLM

QWEN4_MOE_TEXT = Qwen4MoeTextConfig.model_type


def register_qwen4_moe_text() -> None:
    if QWEN4_MOE_TEXT in CONFIG_MAPPING:
        return
    mapping = get_checkpoint_conversion_mapping("qwen4_exp_text")
    if not mapping:
        raise RuntimeError("Qwen 4 MoE requires the Qwen4Exp text checkpoint mapping")
    register_checkpoint_conversion_mapping(QWEN4_MOE_TEXT, mapping)
    AutoConfig.register(QWEN4_MOE_TEXT, Qwen4MoeTextConfig)
    AutoModelForCausalLM.register(Qwen4MoeTextConfig, Qwen4MoeForCausalLM)
