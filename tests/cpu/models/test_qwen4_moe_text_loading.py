"""The Qwen 4 text adapter loader reads composite checkpoint keys and sharded PLE."""

import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM

from halo.models.upstream.qwen4_moe.registration import register_qwen4_moe_text


def test_qwen4_moe_text_loads_composite_checkpoint(tmp_path):
    register_qwen4_moe_text()
    config = AutoConfig.for_model(
        "qwen4_moe_text",
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        hc_count=2,
        hc_lowrank=8,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        ple_layer_ids=[1],
        heads_per_ngram=2,
        ngram_vocab_size_base=43,
        make_ngram_vocab_size_divisible_by=2,
        split_ngram_parts=2,
        indexer_n_heads=2,
        indexer_head_dim=8,
        indexer_budget=8,
        eos_token_id=3,
        use_cache=False,
    )
    original = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa", experts_implementation="eager")
    tables = {}
    checkpoint = {}
    for name, tensor in original.state_dict().items():
        disk_name = "model.language_model." + name.removeprefix("model.") if name.startswith("model.") else name
        if disk_name.endswith("ngram_embedding.weight"):
            tables[name] = tensor.clone()
            for index, shard in enumerate(tensor.chunk(config.split_ngram_parts)):
                shard_name = disk_name.replace("ngram_embedding.weight", f"ngram_embedding.shard_{index}.weight")
                checkpoint[shard_name] = shard.contiguous().clone()
        else:
            checkpoint[disk_name] = tensor.contiguous().clone()
    checkpoint["model.visual.patch_embed.proj.weight"] = torch.ones(2, 2)
    checkpoint["mtp.fc_hidden.weight"] = torch.ones(2, 2)
    config.save_pretrained(tmp_path)
    save_file(checkpoint, tmp_path / "model.safetensors")

    loaded, info = AutoModelForCausalLM.from_pretrained(
        tmp_path, attn_implementation="sdpa", experts_implementation="eager", output_loading_info=True
    )

    assert config.layer_types == ["linear_attention", "indexed_attention"]
    assert not info["missing_keys"]
    assert not info["mismatched_keys"]
    assert not info["unexpected_keys"]
    assert tables
    for name, expected in original.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], expected, atol=0, rtol=0)

    inputs = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11]])
    result = loaded(input_ids=inputs, labels=inputs, use_cache=False)
    assert result.logits.shape == (1, 8, 64)
    assert torch.isfinite(result.loss)
    result.loss.backward()
    q_grad = loaded.model.layers[1].self_attn.q_proj.weight.grad
    assert q_grad is not None and torch.isfinite(q_grad).all() and q_grad.count_nonzero()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
