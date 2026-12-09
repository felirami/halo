# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen4-35B-A3B`
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: `modal`, `white-circle`
- Team lead: @felirami
- Branch of the public fork that holds the final code: `work`

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Platforms used

Modal ran Qwen4 tool-use LoRA SFT and Halo v1.3.1 Offline GRPO stages on B200 workers with pinned Halo images. A persistent Modal Volume shared checkpoints across training, CPU export of the GGUF adapters, and paired single-use llama.cpp evaluations on H100 and L4 workers with a 4,096-token context. [Interactive writeup Space](https://huggingface.co/spaces/felirami/qwen4-35b-a3b-halo) · [Training launcher](qwen4/modal_lora.py) · [Export and evaluation launcher](qwen4/modal_lora_eval.py) · [Research chronicle](qwen4/README.md) · [Multi-hardware guide](qwen4/hardware/README.md)

WhiteCircle scored tool-use and concise factual discipline on quantized-model rollouts and contrastive drills via Halo v1.3.1 `create_whitecircle_policies.py` and `score_offline_grpo.py` using `view: full` 5-item checklist policies blended 70/30 with deterministic verifiable rewards across 587 disjoint groups over three training rounds.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @felirami, 2026-12-05
