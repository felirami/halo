"""Qwen 4 PLE can match the Q1_0 GGUF representation on fetched rows."""

import pytest
import torch

from halo.models.upstream.qwen4_moe.configuration import Qwen4MoeTextConfig
from halo.models.upstream.qwen4_moe.modeling import Qwen4MoeTextNGramEmbedding


@pytest.mark.parametrize("enabled", [False, True])
def test_ple_q1_0_rounds_each_block_in_gguf_order(enabled):
    """The first block is a scale tie and the second includes negative and signed-zero inputs."""
    config = Qwen4MoeTextConfig(
        vocab_size=32,
        eos_token_id=3,
        ngram_size=2,
        heads_per_ngram=2,
        ngram_vocab_size_base=7,
        make_ngram_vocab_size_divisible_by=2,
        ple_q1_0=enabled,
    )
    blocks = torch.tensor([1.0] * 124 + [4.5625] + [2**-17] * 3 + [0.0, -0.0, -3.0, 5.0] * 32, dtype=torch.bfloat16)
    expected = torch.tensor([1.0] * 128 + [2.0, 2.0, -2.0, 2.0] * 32, dtype=torch.bfloat16)
    tokens = torch.tensor([[4, 5, 3, 6]])
    embedding = Qwen4MoeTextNGramEmbedding(config, embedding_dim=512, layer_idx=0).bfloat16()
    weight = embedding.ngram_embedding.weight

    with torch.no_grad():
        weight.copy_(blocks.expand_as(weight))
        fetched = embedding(tokens, cache=None)
    target = (expected if enabled else blocks).repeat(2).expand_as(fetched)
    torch.testing.assert_close(fetched, target, atol=0, rtol=0)
    torch.testing.assert_close(weight, blocks.expand_as(weight), atol=0, rtol=0)
    assert fetched.device == tokens.device


def test_ple_q1_0_refuses_partial_blocks():
    config = Qwen4MoeTextConfig(ple_q1_0=True, ngram_size=2, heads_per_ngram=2, eos_token_id=3)
    with pytest.raises(ValueError, match="PLE Q1_0 requires an n-gram row width.*multiple of 128, got 96"):
        Qwen4MoeTextNGramEmbedding(config, embedding_dim=192, layer_idx=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
