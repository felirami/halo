# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen4-35B-A3B`
- Best-use tracks: `modal`, `white-circle`, `openrouter`
- Organization and team lead: Arca Computer, Inc. (@felirami)
- Branch of the public fork that holds the final code: `work`

## What changed and why

We audited Qwen4-35B-A3B non-expert and PLE quantization and uncovered a 40-layer MoE routing butterfly floor. Compressing only zero-router post-Layer-40 and Layer 39 weights cut disk size to 13.56 to 13.64 GB and peak GPU VRAM to 5.43 to 10.35 GiB via automatic host-RAM PLE offload. We then trained Halo `v1.3.1` Offline GRPO adapters on 587 disjoint WhiteCircle-scored quantized-rollout groups. Co-adapting all 40 layers with merged-`joint +96` KL anchoring and per-tensor mixed-rank GGUF composition produced one 140-tensor, 13.28 MB adapter with zero SVD error. It removes longer-session transfer drift while lifting MMLU and arithmetic on a smaller package.

## Result

On compressed `Qwen/Qwen4-35B-A3B` at 13.6471 GB, which is 89.29 MB smaller than the 13.7364 GB control, longer-session preferred tool transfer rose from `20/24` to `23/24`. All order repeats ran three times on fresh single-use NVIDIA H100 80GB workers using `llama.cpp b13004`, 4,096 context, microbatch 512, greedy decoding, and seed `42`, with zero run-to-run variance.

- Longer-session transfer: `20/24` -> `23/24`, matching cold order with zero drift
- Longer-session challenges and original tools: `71/90` -> `69/90`, `39/40` -> `39/40`
- Cold challenges, original tools, transfer, and seed `707`: `69/90` -> `69/90`, `39/40` -> `39/40`, `23/24` -> `23/24`, `7/10` -> `9/10`
- Dev tools, copying, and practice: `127/168` -> `132/168`, `21/24` -> `23/24`, `5/24` -> `9/24`
- MMLU forced-choice: `186/240` -> `194/240`, a gain of `+3.33` pp
- Reason80 arithmetic at 256 tokens: `64/80` -> `72/80`, a gain of `+10.0` pp with paired 95% CI `+0.39` to `+19.61` pp
- Blind arithmetic and facts at 256 tokens: `40/40` -> `40/40`, `37/40` -> `36/40`
- PopQA contains-match and strict exact: `65/320` -> `65/320`, `57/320` -> `48/320`
- Package disk size and H100 ready VRAM: `13.7364 GB` -> `13.6471 GB`, `10,993 MiB` -> `10,907 MiB`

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

Strict exact PopQA on `joint40-opsd-f2x-s70` is `48/320` versus `57/320` control because 17 correct facts include parenthetical elaborations, while `65/320` contains-match parity holds. Copying reaches `23/24` versus `24/24` on `light-j75-v1s60-25`, longer-session challenges are `69/90` versus `71/90`, and blind facts are `36/40` versus `37/40`. Step 48 remains the conservative default, and 16 GB Apple Silicon memory residency still requires direct `vm_stat` confirmation.

## Platforms used

Modal ran Qwen4 tool-use LoRA SFT and Halo `v1.3.1` Offline GRPO stages on B200 workers with pinned Halo images. A persistent Modal Volume shared checkpoints across training, CPU GGUF export, and 77 locked single-use H100 confirmation runs plus L4 consumer VRAM probes at 4,096 context. [Interactive writeup Space](https://huggingface.co/spaces/felirami/qwen4-35b-a3b-halo) · [Live L4 demo](https://huggingface.co/spaces/felirami/qwen4-35b-a3b-halo-demo) · [Arca Computer Whitepaper](qwen4/Arca_Computer_Qwen4_35B_A3B_Whitepaper.pdf) · [Research chronicle](qwen4/README.md) · [Multi-hardware guide](qwen4/hardware/README.md) · [GRPO recipe](qwen4/qwen4_joint40_opsd_grpo.yaml)

WhiteCircle scored tool-use and concise factual discipline on quantized-model rollouts and contrastive drills via Halo `v1.3.1` `create_whitecircle_policies.py` and `score_offline_grpo.py`. Five-item `view: full` checklist policies were blended 70/30 with deterministic verifiable rewards across 587 disjoint groups over three training rounds.

OpenRouter evaluated official Alibaba-hosted `qwen/qwen4-35b-a3b`, pinned to `provider="Alibaba"` with `reasoning="none"`, across all 1,132 locked tool, MMLU, PopQA, arithmetic, and blind tasks. The run used 1,704 API calls covering 812,684 prompt tokens and 70,302 completion tokens for `$0.0505` total spend to establish an independent production cloud reference.

## Acknowledgment

- Rules read and accepted by: @felirami, 2026-12-05
