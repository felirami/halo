# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen4-35B-A3B`
- Best-use tracks: `modal`, `white-circle`, `openrouter`
- Organization and team lead: Arca Computer, Inc. (@felirami)
- Branch of the public fork that holds the final code: `work`

## What changed and why

We audited Qwen4-35B-A3B non-expert and PLE quantization and uncovered a 40-layer MoE routing butterfly floor. Compressing only zero-router post-Layer-40 and Layer 39 weights cut disk size to 13.56 to 13.64 GB and peak GPU VRAM to 5.43 to 10.35 GiB via automatic host-RAM PLE offload. We then trained Halo `v1.3.1` Offline GRPO adapters on 891 disjoint WhiteCircle-scored quantized-rollout groups across four rounds. Co-adapting all 40 layers with merged-`joint +96` KL anchoring produced one 140-tensor, 13.28 MB mixed-rank adapter with zero SVD error, and adding a 1.50 MB Rank-3 anti-parenthetical `output.weight` sidecar (modifying only `(` and `Ġ(` out of 248,320 tokens) removed short-answer parenthetical elaborations with zero tool regressions across 168 dev tasks.

## Result

On compressed `Qwen/Qwen4-35B-A3B` at 13.6476 GB (`zb-iq4xs + joint40-opsd-f2x-s70 + concise-r3-paren-only`), which is 88.79 MB smaller than the 13.7364 GB control, longer-session preferred tool transfer rose from `20/24` to `23/24`. All order repeats ran three times on fresh single-use NVIDIA H100 80GB workers using `llama.cpp b13004`, 4,096 context, microbatch 512, greedy decoding, and seed `42`, with zero run-to-run variance.

- Longer-session transfer: `20/24` -> `23/24`, matching cold order with zero drift
- Longer-session challenges and original tools: `71/90` -> `69/90`, `39/40` -> `39/40`
- Cold challenges, original tools, transfer, and seed `707`: `69/90` -> `69/90`, `39/40` -> `39/40`, `23/24` -> `23/24`, `7/10` -> `9/10`
- Dev tools, copying, and practice: `127/168` -> `132/168`, `21/24` -> `23/24`, `5/24` -> `9/24` (`0/168` status diffs from Rank-3 sidecar)
- Disjoint dev PopQA exact: `29/96` -> `37/96` (`+9` over `joint40-s70` alone, `+8` over control)
- MMLU forced-choice: `186/240` -> `194/240`, a gain of `+3.33` pp
- Reason80 arithmetic at 256 tokens: `64/80` -> `71/80` (`72/80` with `r2`, paired 95% CI `+0.39` to `+19.61` pp)
- Blind arithmetic and facts at 256 tokens: `40/40` -> `40/40`, `37/40` -> `38/40` (`78/80` total, above control `77/80` and Alibaba Cloud `73/80`)
- PopQA strict exact: `57/320` -> `52/320` (`+4` over `joint40-s70`, paired 95% CI `-3.18` to `+0.05` pp includes zero)
- Package disk size and H100 ready VRAM: `13.7364 GB` -> `13.6476 GB`, `10,993 MiB` -> `11,003 MiB` (`10,907 MiB` with `r2`)

## How to reproduce

```bash
python -u scripts/training/grpo/offline.py competition/qwen4/qwen4_joint40_opsd_grpo.yaml
```

Runs on 1 NVIDIA B200 GPU in 24 minutes using `felirami/qwen4-halo-whitecircle-grpo` and exports via [modal_lora_eval.py](qwen4/modal_lora_eval.py). Hardware launch profiles live in [launch_qwen4.py](qwen4/hardware/launch_qwen4.py).

## What it builds on

- `Qwen/Qwen4-35B-A3B` at `https://huggingface.co/Qwen/Qwen4-35B-A3B`
- `whitecircle/halo` at `https://github.com/whitecircle/halo`
- `ggml-org/llama.cpp` at `https://github.com/ggml-org/llama.cpp`, commit `a105b192467c`, build `b13004`

## Limits

Adding `concise-r3-paren-only` restored PopQA strict exact parity at `52/320` with paired 95% CI `-3.18` to `+0.05` pp, lifted blind facts to `38/40`, and lifted dev PopQA to `37/96`. Copying sits at `23/24` versus `24/24` on `light-j75-v1s60-25`, and longer-session challenges are `69/90` versus `71/90`. On an 18 GB Apple M3 Pro MacBook Pro, the flagship loads in 6.1s using 10,305 MiB Metal plus 3,019 MiB CPU-mapped PLE at `460.9` prefill and `35.7` decode tok/s, or `34.5` tok/s with both LoRAs and `96/96` H100 grade parity, with `+4.05 GiB` macOS swap growth. Step 48 remains the conservative default.

## Platforms used

Modal ran Qwen4 tool-use LoRA SFT, Halo `v1.3.1` Offline GRPO stages on B200 workers with pinned Halo images, and native C++ `llama.cpp` activation capture for our Rank-3 `output.weight` sidecar. A persistent Modal Volume shared checkpoints across training, CPU GGUF export, and 84 locked single-use H100 confirmation runs plus L4 consumer VRAM probes at 4,096 context. [Interactive writeup Space](https://huggingface.co/spaces/felirami/qwen4-35b-a3b-halo) · [Live L4 demo](https://huggingface.co/spaces/felirami/qwen4-35b-a3b-halo-demo) · [Arca Computer Whitepaper](qwen4/Arca_Computer_Qwen4_35B_A3B_Whitepaper.pdf) · [Research chronicle](qwen4/README.md) · [Multi-hardware guide](qwen4/hardware/README.md) · [GRPO recipe](qwen4/qwen4_joint40_opsd_grpo.yaml)

WhiteCircle scored tool-use and concise factual discipline on quantized-model rollouts and contrastive drills via Halo `v1.3.1` `create_whitecircle_policies.py` and `score_offline_grpo.py`. Five-item `view: full` checklist policies were blended 70/30 with deterministic verifiable rewards across 891 disjoint groups over four training rounds.

OpenRouter evaluated official Alibaba-hosted `qwen/qwen4-35b-a3b`, pinned to `provider="Alibaba"` with `reasoning="none"`, across all 1,132 locked tool, MMLU, PopQA, arithmetic, and blind tasks. The run used 1,704 API calls covering 812,684 prompt tokens and 70,302 completion tokens for `$0.0505` total spend to establish an independent production cloud reference.

## Acknowledgment

- Rules read and accepted by: @felirami, 2026-12-05
