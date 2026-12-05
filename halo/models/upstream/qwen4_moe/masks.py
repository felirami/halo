# Copyright 2026 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qwen 4 MoE attention masks for unpacked training rows."""

import torch
import torch.nn.functional as F
from transformers.utils.generic import is_flash_attention_requested


def build_selection_mask(
    topk_indices: torch.Tensor,
    kv_length: int,
) -> torch.Tensor:
    """Convert selected indices into a boolean mask, ignoring unavailable entries."""
    # -1 is invalid as per convention
    topk_valid = topk_indices.ge(0) & topk_indices.lt(kv_length)

    # Clamp only so scatter has a legal index
    safe_indices = topk_indices.clamp(0, kv_length - 1)
    selected_counts = torch.zeros(
        *topk_indices.shape[:-1],
        kv_length,
        dtype=torch.int32,
        device=topk_indices.device,
    )
    # On empty compression edge cases
    if kv_length > 0:
        selected_counts.scatter_add_(-1, safe_indices.long(), topk_valid.int())

    # Final mask 0 == False (not visible), 1 == True (visible)
    return selected_counts.ne(0)


def build_attention_mask_from_topk(
    config,
    topk_indices: torch.Tensor,
    query_states: torch.Tensor,
    kv_length: int,
) -> torch.Tensor | None:
    """
    Convert topk_indices into the mask expected by the active backend.
    SDPA and Eager return a full 4D mask while FA(4) can consume the indices directly (no mask).

    NOTE: Causality and padding are accounted for by previous modules, e.g. an indexer.
    """
    if is_flash_attention_requested(config):
        return None

    mask = build_selection_mask(topk_indices, kv_length)
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)

    # SDPA
    if config._attn_implementation == "sdpa":
        return mask

    # Eager
    min_dtype = torch.finfo(query_states.dtype).min
    # we need 0s where the tokens should be taken into account, and -inf otherwise (mask is already of boolean type)
    mask = torch.where(mask, torch.full((), 0.0, device=query_states.device, dtype=query_states.dtype), min_dtype)
    return mask


def create_compression_mask(config, inputs_embeds, attention_mask, cache=None, cu_seq_lens_q=None, **kwargs):
    """Build the indexed-attention mask for an unpacked forward without a cache."""
    if cache is not None or cu_seq_lens_q is not None:
        raise ValueError("Qwen 4 text training uses unpacked rows and use_cache=False")
    batch_size, query_length = inputs_embeds.shape[:2]
    if attention_mask is None:
        return torch.arange(query_length + 1, device=inputs_embeds.device).expand(batch_size, -1).contiguous()
    return F.pad(attention_mask.to(device=inputs_embeds.device).cumsum(-1, dtype=torch.long), (1, 0))
