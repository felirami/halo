# Qwen4-35B-A3B for exact multi-step tool use

**Track** `ft-hf` · **Model** `Qwen/Qwen4-35B-A3B` · **Public fork branch** [felirami/halo — work](https://github.com/felirami/halo/tree/work)

[Model](https://huggingface.co/felirami/qwen4-halo-round7) · [Training and evaluation data](https://huggingface.co/datasets/felirami/qwen4-halo-round7-training) · [Writeup](https://huggingface.co/spaces/felirami/qwen4-35b-a3b-halo) · [X post](https://x.com/Felirami/status/2132345615946526829)

## What changed

We trained on mistakes collected from quantized rollouts. Halo offline GRPO updated both attention types on Modal using a mix of deterministic and White Circle rewards. We combined the new and parent tool adapters, then fitted a wording correction to reduce unwanted elaboration. The three files total 13,647,568,288 bytes. OpenRouter served a separate comparison.

## Result

Round 7 averaged **138/164** exact workflows, compared with **105/164** for the unadapted BF16 reference and **55/164** for our unadapted compressed model. A workflow needs the correct calls, arguments and exact final answer. We used one H100, llama.cpp b13004, one slot, 4,096 context, greedy decoding, reasoning off and seeds 42, 43 and 44. The [run log](qwen4/round7_scores.json) records every panel.

Against BF16, Round 7 [gained 48 workflows and lost 15](qwen4/README.md#results-on-the-same-164-workflows). The compressed model completed 143 correct tool sequences and Round 7 completed 138. Round 7 returned the exact requested answer after every correct sequence.

## Reproduce

From the root of the `work` branch in Halo hopper-1.3.1, run

```sh
python -B competition/qwen4/score_round7.py --arm all
```

The [manifest](submission.yaml) also supplies the same scorer as a verified archive for the original checkout. The [guide](qwen4/README.md) covers training, file hashes and runtime requirements.

## Reuse and limits

We used Qwen weights, ISTA-DASLab expert projections, Unsloth's BF16 conversion, Halo, Transformers and llama.cpp. The [writeup](https://huggingface.co/spaces/felirami/qwen4-35b-a3b-halo) links their revisions and the historical MMLU and PopQA checks. Our synthetic workflows were reused during development. Open factual recall and long-session challenges regressed against the earlier joint +96 package. The optional application client did not contribute to the headline score.

## Acknowledgment

- Rules read and accepted by: @felirami, 2026-12-05
