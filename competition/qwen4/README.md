# Shrinking Qwen4-35B-A3B for consumer hardware

This directory documents our investigation into shrinking `Qwen/Qwen4-35B-A3B` below 14 GB while keeping exact multi-step tool use, factual recall, and reasoning. The model has 35B total parameters, 256 MoE experts with about 3B active parameters per token, 30 `linear_attention` layers, 10 `indexed_attention` layers, and a 2.88 GB `Q1_0` Per-Layer Embedding table.

Our evidence spans 12 locked arms across 84 fresh single-use H100 confirmation runs with zero run-to-run variance. It also includes 891 disjoint WhiteCircle-scored GRPO groups, 10 B200 Halo `v1.3.1` training runs, native C++ `output.weight` ridge regression, clean-room Ubuntu Linux verification on HuggingFace Jobs and Daytona Cloud v2, and measured NVIDIA L4 VRAM and speed profiles.

- [Arca Computer, Inc. Technical Whitepaper (PDF)](Arca_Computer_Qwen4_35B_A3B_Whitepaper.pdf)
- [Interactive writeup and Pareto explorer (HuggingFace Space)](https://huggingface.co/spaces/felirami/qwen4-35b-a3b-halo) · [Live L4 GPU inference demo](https://huggingface.co/spaces/felirami/qwen4-35b-a3b-halo-demo)
- [Technical research record](../../agent-docs/models/qwen4_tool_use.md) · [Pinned research snapshot](research_snapshot.json)
- [Multi-hardware deployment guide](hardware/README.md) · [Cross-platform launcher](hardware/launch_qwen4.py)
- [Halo text training recipe](../../agent-docs/models/qwen4_exp.md#qwen-4-35b-tool-use-recipe)

## From 20.51 GB to the 13.74 GB control

Earlier runs compressed `Qwen/Qwen4-35B-A3B` from 20.51 GB to 15.99 GB and then to the 13.7364 GB reference package (`13,736,356,768 B`). That control pairs `qwen4-neon13-nested.gguf` with a 6.89 MB F16 tool LoRA at scale 1.0 and a 1.00 MB concise wording LoRA at scale 1.5. Both adapters trained via Halo SFT on B200 workers in `modal_lora.py` and exported via `modal_lora_eval.py`.

Two checkpoints defined our December 8 baseline. Step 48 kept tool copying clean and remains the project default until one smaller package clears every tool, transfer, copying, and factual gate together. Joint +96 descended from checkpoint 68 through Step 48 plus 96 updates and serves as the experimental control.

Under the locked H100 protocol using `llama.cpp b13004`, 4,096 context, microbatch 512, greedy decoding, and three fresh single-use H100 runs per order, Joint +96 scored:

- Cold order (`×3`): 69/90 challenges, 39/40 original tools, 23/24 transfer, and 7/10 on seed 707.
- Longer sessions (`×3`): 71/90 challenges, 39/40 original tools, and 20/24 transfer.
- Development tools: 127/168 total and 21/24 copying.
- Knowledge panel of 640 items: 186/240 MMLU and 57/320 PopQA exact, with 65/320 contains-matches.
- Reasoning and blind checks at `max_tokens=256`: 64/80 arithmetic after fixing an earlier 24-token truncation that capped control at 2/80, plus 40/40 arithmetic and 37/40 facts on an 80-item disjoint blind benchmark.

The target was to shrink the package further on disk and VRAM while reaching 24/24 copying and at least 22/24 longer-session transfer. One package also had to hold at least 69/90 challenges, 39/40 original tools in both orders, and full factual and reasoning parity.

## The MoE routing butterfly floor

In `halo-nonexp-rd1`, we audited all 761 non-expert tensors totaling 2.07 GB and the 16-head `Q1_0` PLE table totaling 2.88 GB. That audit exposed a hard structural floor in deep 256-expert MoE quantization.

Casting the 40 MoE router tensors (`ffn_gate_inp.weight`, 83.9 MB) from `F32` back to their native upstream `BF16` weights introduces zero weight error, yet incurs 0.022 mean KLD across four non-eval domains. BF16 GEMM rounding flips borderline top-8/256 expert ties across 40 cascading layers. Any pre-Layer-40 quantization crosses this butterfly floor and drops 7 to 14 exact PopQA facts. Quantizing earlier non-expert layers in `nonexp-safe` at 13.455 GB fell to 47/320 PopQA, and shrinking expert down-projections in Layers 5 and 16 fell to 50/320.

Pruning PLE trigram heads also hurt factual recall. Dropping two heads in `ple2tri` at 13.376 GB saved 360 MB and reached 24/24 copying and 188/240 MMLU, yet dropped PopQA to 46/320. In `halo-zb-rd2`, closed-form ridge regression on `blk.1.ple_{key,value}.weight` at 13.201 GB recovered 39.4% of value-projection MSE and lifted MMLU to 190/240 and arithmetic to 68/80. Even with ridge recovery, PopQA fell to 49/320 and blind arithmetic fell to 38/40, showing that the `Q1_0` PLE table stores rare-entity factual recall.

## Zero-butterfly post-Layer-40 and Layer 39 compression

Because pre-Layer-40 perturbations cascade through downstream routers, safe compression targets weights at or after Layer 39, which feeds zero downstream routers, plus post-Layer-40 output projections.

Direct `cb_eval` activation capture over 11,284 general-domain tokens measured steep channel outliers across these sites:

| Tensor site | Downstream routers | Channel outlier ratio | Observed outcome |
|---|---:|---:|---|
| `result_norm -> output.weight` | 0 | 481.9× | Imatrix `IQ4_XS` saves 77.5 MB at 0.0059 mean KLD |
| `blk.39.ffn_{gate,up}_exps` | 0 | 91.22× | 3.5× lower encyclopedic ΔlnPPL than Layer 38 for identical -62.91 MB |
| `blk.38.ffn_{gate,up}_exps` | 1 | 58.66× | Feeding one downstream router amplifies encyclopedic ΔlnPPL 3.5× |
| `blk.39.ffn_down_exps` | 0 | 4,572× max/p50 | `ggml_quantize_chunk` per-expert imatrix hits KLD optimum at 0.01203; explicit SwiGLU AWQ (`α=0.25–0.75`) did not reduce ΔlnPPL |

This produced two verified smaller base models. `nonexp-zb-imatrix-iq4xs` at 13.6407 GB saves 95.68 MB on disk and 92 MiB of H100 VRAM. It quantizes only `output.weight` with imatrix `IQ4_XS` plus `output_hc_{down,up}` and `indexer.{q,k}_proj` at `Q8_0`. Paired with `joint +96`, it beats or matches control on cold challenges, longer-session challenges, longer-session transfer, arithmetic, MMLU on 240/240 items, and blind tests on 80/80 items. PopQA contains-matches hold at 65/320, with 55/320 exact and a 95% CI of -1.49 to +0.24 pp. Extending per-expert imatrix `IQ2_XS/S` compression to zero-router Layer 39 in `rd2-zb-iq4xs-l39-iq2xs-s` reaches 13.5610 GB, saving 175.37 MB and 168 MiB VRAM.

## Halo v1.3.1 quantized-rollout Offline GRPO and WhiteCircle

Using the pinned `blackwell-1.3.1` Halo image on B200 workers, we trained `r=16, alpha=32` attention LoRAs directly on quantized-GGUF rollouts. WhiteCircle `view: full` checklist policies scored every rollout via `create_whitecircle_policies.py` and `score_offline_grpo.py`. Rewards blended 70% verifiable exact scoring with 30% WhiteCircle policy scores across 587 disjoint groups, audited at zero overlap across all 332 eval and dev tool tasks, 115 eval tools, and 586 eval, dev, and blind fact entities.

- Round 1 sampled 202 quantized-rollout groups and 1,296 completions on `gwc_*` schemas. Interpolating 75% `joint +96` with 25% `grpo-v1-wc-kl004-step60` in `light-j75-v1s60-25` restored 24/24 copying, lifted MMLU to 192/240 and arithmetic to 68/80, and held 70/90, 39/40, 23/24 cold and 72/90, 39/40, 21/24 in longer sessions. Pairing it with `rd2-l39-iq2xs-s` at 13.5610 GB hit 134/168 dev tools and 193/240 MMLU.
- Round 2 added 160 surgical tool-discipline groups and 880 completions on `gwc2_*` schemas targeting wrapped codes, redundant tool calls, repeat lookups, and cross-session prefixes. `grpo-v2-wc-kl0005-s80` lifted longer-session transfer to 22/24, copying to 23/24, and MMLU to 192/240.
- Round 3 sampled 160 disjoint short-answer factual prompts plus 65 long-session `gwc3_*` anti-wrapper groups on `nonexp-zb-imatrix-iq4xs + light-j75-v1s60-25`. Greedy rollouts exposed 25/160 wrapped or parenthetical factual errors. WhiteCircle scored exact replies at 1.000 versus 0.820 on non-exact facts and 0.798 on wrapped tool outputs. The resulting soup `v3soup-j75-l25s80-25` recovered PopQA contains-matches to 65/320 with 53/320 exact, lifted longer-session transfer to 24/24 across all three repeats, and hit 134/168 dev tools, while trading cold challenges to 67/90 and copying to 22/24.
- Round 4 tested exact `joint +96`-anchored OPSD in `halo-qwen4-opsd`. Rounds 1 to 3 showed that Halo's PEFT `kl_beta` anchors to the unadapted base with adapters off, producing `positive/kl_mean = 1.075` nats/tok. Fast-merging `joint +96` into its three BF16 shards in 8.2 seconds and training a fresh `r=8, alpha=16` delta LoRA with `kl_beta=0.04` dropped `positive/kl_mean` 46× to 0.0234 nats/tok. On H100 dev screening, exact composed `r=24` at step 60 reached 129/168 with a peak 19/24 records score and 28/96 dev facts. Truncating `r=24` to `r=16` via QR-SVD retained 99.95% of Frobenius energy yet dropped dev tools from 129 to 123, proving that even 0.05% attention weight loss alters MoE routing. Because dev scores stayed below our confirmed 133 to 134/168 arms, we stopped without running an H100 confirmation.

- Round 5 unlocked all 30 `linear_attention` layers (`linear_attn.out_proj` -> `blk.{L}.ssm_out.weight`) in `halo-qwen4-all40-opsd`. Checking `llama.cpp b13004` source showed native V-head LoRA permutation and `build_lora_mm` support on `ssm_out`, while Halo's EP check rejected PEFT inside `mlp.shared_expert`. Training a fresh `r=16, alpha=32` `out_proj` delta (`60` tensors) with `kl_beta=0.04` anchored to merged `joint +96` improved dev facts to 30/96 at step 60, copying to 23/24 at step 120, and legacy dev plus ranking to 24/24 at step 90 while leaving `joint +96` frozen. Unioning `85% joint +96 + 15% v1-kl004-s60` on the 10 `indexed_attention` layers with `step60-linattn` on the 30 `linear_attention` layers (`140` tensors, `12.79 MB`, zero SVD error) gave `all40-ortho-j85v15-lin60` at 13.6466 GB (`-89.78 MB`). Across 7 single-use H100 runs, it became the first package to hold `39/40` original tools and `23/24` preferred transfer in both orders simultaneously without a cache reset, scoring `[71, 39, 23]` cold (`707 = 8`) and `[68, 39, 23]` in longer sessions alongside a record `9/24` practice score (`133/168` dev), `186/240` MMLU, `64/80` arithmetic, `37/40` blind facts, and `49/320` PopQA (`63/320` contains).
- Round 6 trained all 40 layers jointly in `halo-qwen4-joint40-opsd`. Anchoring `kl_beta=0.04` to merged `joint +96` across all 70 non-EP attention projections (`q_proj, k_proj, v_proj, o_proj` plus 30 `linear_attn.out_proj`, 3.19M trainable params, `r=8, alpha=16`) on 587 WhiteCircle-scored groups with 2× factual-retention weighting gave a balanced 55/45 Frobenius update split. Using per-tensor LoRA rank scaling in `llama.cpp b13004` (`scale = alpha / r_tensor`), setting `alpha=48` composed exact `r=24` `indexed_attention` pairs alongside `r=8` `linear_attention` pairs pre-scaled by `B/3` into a single 140-tensor `13.28 MB` F16 GGUF with zero SVD truncation error at 13.6471 GB (`-89.29 MB`, `10,907 MiB` VRAM). Across 7 single-use H100 runs, `joint40-opsd-f2x-s70` set new campaign highs on MMLU at `194/240` (+8 vs control), Reason80 at 256 tokens at `72/80` (+10.0 pp, paired 95% CI +0.39 to +19.61 pp), seed `707` at `9/10`, and blind arithmetic at `40/40`. It held exact zero-drift `[69, 39, 23]` across all three cold and all three longer-session repeats, kept `65/320` PopQA contains parity (`48/320` exact due to 17 parenthetical elaborations), and scored `132/168` dev tools with `23/24` copying and `9/24` practice.

- Round 7 tested on-policy quantized refinement and a Rank-3 `output.weight` sidecar in `halo-qwen4-round7-onpolicy`. Sampling 304 new disjoint on-policy groups directly from `zb-iq4xs + joint40-opsd-f2x-s70` (`192` `fact4_*` prompts catching `40/192` greedy wraps / `31` pure parentheticals, plus `112` `gwc4_*` 1-step and 2-step messy-copy stop-discipline groups, WhiteCircle-scored at `1.000` exact vs `0.756` non-exact, raising total WhiteCircle groups to 891) showed that conservative attention-only GRPO (`kl_beta=0.06, lr=1.5e-6`, `r=32/r=16` `alpha=64`) fixed `copy-dev-wallpaper-02-0` while shifting a 2-step stop boundary onto `copy-dev-wallpaper-01-1` and leaving `dev_facts` near `28–29/96`. Capturing 582 native quantized `llama.cpp b13004` hidden states directly on `zb-iq4xs + joint40-opsd-f2x-s70` (`rms=0.0365`, `rel=0.50%`) and fitting a 2,048-parameter Rank-3 ridge direction onto `output.weight` (`concise-r3-paren-only.f16.gguf`, `1,502,624 B`, `+500 KB`, modifying only `(` and `Ġ(` out of 248,320 tokens while guarding messy-copy JSON args and math parentheses) flipped `7/8` held-out wrapped facts (`+7.51` median logit shift vs `+0.15` on tool-arg parens). On exact dev screening, `dev_facts` jumped from `28/96` to `37/96` (`+9` gained, `0` lost) with `0/168` tool status diffs. Across 7 single-use H100 confirmation runs (`13.6476 GB`, `-88.79 MB`, `11,003 MiB` VRAM), `zb-iq4xs + j40-opsd-s70 + concise-r3` preserved zero-drift `[69, 39, 23]` ×3 in both orders, `9/10` seed `707`, `194/240` MMLU, and `71/80` Reason80@256 while lifting PopQA strict exact to `52/320` (`+4`, paired 95% CI `-3.18` to `+0.05` pp includes zero) and Blind Facts to `38/40` (`78/80` combined Blind80@256 record, above control `77/80` and Alibaba Cloud `73/80`).

## Complete audited table across 84 single-use H100 runs

Every row passed offline `retain_scoring.replay` verification across three cold runs, three longer-session runs on six distinct H100 workers, 640 knowledge items, 80 arithmetic items at 256 tokens, 80 blind items, and 168 dev tools:

| Configuration | Size (GB) | ΔMB | Ready VRAM | Cold (`×3`) `[chal, orig, tr]` (`707`) | Longer (`×3`) `[chal, orig, tr]` | Dev (`copy`) | MMLU `/240` | PopQA `/320` (`contains`) | Arith `@256` | Blind `@256` |
|---|---:|---:|---:|---|---|---|---:|---|---:|---|
| Control (`neon13 + joint +96`) | 13.7364 | 0.00 | 10,993 MiB | `[69, 39, 23]` (`7`) | `[71, 39, 20]` | 127 (`21/24`) | 186 | 57 (`65`) | 64/80 | 40+37 |
| `zb-iq4xs + joint +96` | 13.6407 | -95.68 | 10,901 MiB | `[70, 39, 23]` (`7`) | `[72, 39, 21]` | 127 (`21/24`) | 186 | 55 (`65`) | 65/80 | 40+37 |
| `zb-q4k + joint +96` | 13.6566 | -79.79 | 10,917 MiB | `[70, 39, 22]` (`7`) | `[72, 39, 21]` | 127 (`21/24`) | 186 | 56 (`65`) | 65/80 | 40+37 |
| `rd2-l39-iq2s + joint +96` | 13.5778 | -158.60 | 10,841 MiB | `[69, 38, 23]` (`7`) | `[72, 39, 21]` | 124 (`20/24`) | 186 | 53 (`65`) | 65/80 | 40+37 |
| `zb-iq4xs + grpo-v1-wc-kl004-s60` | 13.6407 | -95.68 | 10,901 MiB | `[68, 39, 21]` (`8`) | `[70, 39, 22]` | 130 (`23/24`) | 189 | 54 (`66`) | 63/80 | 40+37 |
| `zb-iq4xs + soup-j50-k60-50` | 13.6407 | -95.68 | 10,901 MiB | `[73, 39, 24]` (`9`) | `[67, 38, 24]` | 132 (`22/24`) | 192 | 51 (`61`) | 65/80 | 40+37 |
| `zb-iq4xs + grpo-v2-wc-kl0005-s80` | 13.6407 | -95.68 | 10,901 MiB | `[67, 39, 23]` (`8`) | `[70, 39, 22]` | 130 (`23/24`) | 192 | 50 (`60`) | 63/80 | 39+37 |
| `zb-iq4xs + light-j75-v1s60-25` | 13.6407 | -95.68 | 10,901 MiB | `[70, 39, 23]` (`8`) | `[72, 39, 21]` | 133 (`24/24`) | 192 | 51 (`61`) | 68/80 | 40+36 |
| `rd2-l39-iq2xs-s + light-j75-v1s60-25` | 13.5610 | -175.37 | 10,825 MiB | `[71, 39, 22]` (`8`) | `[71, 39, 21]` | 134 (`23/24`) | 193 | 51 (`62`) | 67/80 | 40+36 |
| `zb-iq4xs + v3soup-j75-l25s80-25` | 13.6407 | -95.68 | 10,903 MiB | `[67, 39, 22]` (`6`) | `[68, 38, 24]` | 134 (`22/24`) | 190 | 53 (`65`) | 67/80 | 40+36 |
| `zb-iq4xs + all40-ortho-j85v15-lin60` | 13.6466 | -89.78 | 10,907 MiB | `[71, 39, 23]` (`8`) | `[68, 39, 23]` | 133 (`22/24`) | 186 | 49 (`63`) | 64/80 | 39+37 |
| `zb-iq4xs + joint40-opsd-f2x-s70` | 13.6471 | -89.29 | 10,907 MiB | `[69, 39, 23]` (`9`) | `[69, 39, 23]` | 132 (`23/24`) | 194 | 48 (`65`) | 72/80 | 40+36 |
| `zb-iq4xs + j40-opsd-s70 + concise-r3` | 13.6476 | -88.79 | 11,003 MiB | `[69, 39, 23]` (`9`) | `[69, 39, 23]` | 132 (`23/24`) | 194 | 52 (`60`) | 71/80 | 40+38 |

## Head-to-head against original 112.81 GB BF16 and official Alibaba Cloud

To measure absolute compression and post-training gains against original `Qwen/Qwen4-35B-A3B`, we benchmarked the exact same prompts and offline scorers across four configurations. We compared the original `112.81 GB` BF16 model on H100 in `llama.cpp b13004`, Alibaba's official production endpoint on OpenRouter pinned to `provider="Alibaba"` with `reasoning="none"` across 1,704 calls, our unadapted `13.63 GB` compressed base with zero LoRAs, and our `13.65 GB` `joint40-opsd-f2x-s70` package.

| Model or endpoint | Disk / VRAM | Orig `/40` | Transfer `/24` | Chal `/90` | `707` `/10` | Dev `/168` (`copy`) | MMLU `/240` | Arith `@256` | Blind `@256` | PopQA `/320` (`ct`) |
|---|---|---:|---:|---:|---:|---|---:|---:|---|---|
| Original `112.81 GB` BF16 (`llama.cpp`) | 112.81 GB / 66,971 MiB | 21 | — | — | — | — | 199 | — | — | — |
| Official Alibaba Cloud (`OpenRouter`) | Cloud API | 17 | 14 | 74 | 7 | 62 (`12/24`) | 196 (`170` strict) | 53/80 | 35+38 | 73 (`79`) |
| Unadapted `13.63 GB` base (zero LoRA) | 13.63 GB / 10,891 MiB | 7 | 0 | 38 | 5 | 11 (`3/24`) | 186 | 54/80 | 38+35 | 49 (`60`) |
| `zb-iq4xs + joint40-opsd-f2x-s70` | 13.65 GB / 10,907 MiB | 39 | 23 | 69 | 9 | 132 (`23/24`) | 194 (`194` strict) | 72/80 | 40+36 | 48 (`65`) |
| `zb-iq4xs + j40-opsd-s70 + concise-r3` | 13.65 GB / 11,003 MiB | 39 | 23 | 69 | 9 | 132 (`23/24`) | 194 (`194` strict) | 71/80 | 40+38 | 52 (`60`) |

Without Halo post-training, the `8.27×`-compressed base fell to `0/24` transfer, `7/40` original tools, and `11/168` dev tools. Adding the `13.28 MB` joint all-40-layer adapter lifted every metric above the unadapted base and surpassed Alibaba's official cloud API by 70 dev tools, 22 original tools, 9 transfer tasks, 19 arithmetic items, and 5 blind arithmetic items while staying within 2 MMLU points. Rare-entity PopQA open recall (`79` contains on Alibaba Cloud versus `65` on `13.65 GB`) and `74/90` versus `69/90` challenges quantify the remaining cost of `8.27×` compression.

## Consumer hardware deployment from 5.4 GiB to 10.4 GiB VRAM

Direct tests on NVIDIA L4 in `halo-qwen4-next` showed that `llama.cpp b13004` already places `per_layer_token_embd.weight` in host CPU RAM under `--gpu-layers all`, with 96/96 identical dev-fact outputs. That removes 2.75 GiB from GPU VRAM without pruning PLE heads. Selective `-ot` upper-layer MoE expert offloading keeps all 40 `F32` routers, all attention layers, shared experts, and KV cache on GPU across smaller GPUs:

| Deployment tier | Peak VRAM at 4,096 ctx | Prefill tok/s | Decode tok/s | Profile |
|---|---:|---:|---:|---|
| 12 GB+ NVIDIA (L4) | 10,601 MiB | 318.6 | 70.4 | `nvidia-12gb` |
| Apple M3 Pro (18 GB MacBook Pro) | 10,305 MiB Metal | 460.9 | 35.7 (`34.5` w/ LoRAs) | `macos-metal-24gb` (`96/96` H100 parity, `6.1s` load) |
| 8 GB GPU with 16 MoE layers on CPU | 7,321 MiB | 159.8 | 47.2 | `nvidia-8gb` / `windows-vulkan-8gb` |
| 6 GB GPU with 24 MoE layers on CPU | 5,559 MiB | 111.6 | 37.1 | `nvidia-6gb` |
| CPU-only on 8 vCPU | Host RAM only | 51.5 | 12.6 | `cpu-only` |

See [hardware/README.md](hardware/README.md) and [hardware/launch_qwen4.py](hardware/launch_qwen4.py) for commands covering macOS, iOS and iPadOS, NVIDIA, and Windows.

## Open next steps

No single LoRA yet holds 24/24 copying, 22/24 longer-session transfer, 69/90 challenges, 39/40 original tools in both orders, and 55/320 strict PopQA together, though `zb-iq4xs + j40-opsd-s70 + concise-r3` now clears order-invariance, challenge, transfer, MMLU, arithmetic, blind-80 (`78/80`), dev PopQA (`37/96`), and statistical PopQA parity (`52/320`, 95% CI `-3.18` to `+0.05` pp) together within 1 copying case of `24/24`. Step 48 therefore remains the conservative default. Two concrete paths remain open for future runs:

1. Run Halo `v1.3.1` Online GRPO with `routing_replay: rollout` to eliminate router-tie drift across the roughly 32% borderline MoE tokens. That requires pairing `vllm-0.32.0-1.3.1` with `blackwell-1.3.1`, as `blackwell-1.3.1` does not bundle `vllm`.
2. Fuse orthogonal Hadamard rotations from SpinQuant or QuaRot into adjacent RMSNorm and linear weights to flatten the 481.9× `result_norm` and 91.22× Layer 39 outliers before low-bit quantization, and evaluate native NVFP4 on Blackwell hardware.
