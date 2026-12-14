# Qwen4 35B tool use and compression

## December 13 submission candidate

The selected package is [Round 7](../../competition/qwen4/round7.json), at 13,647,568,288 bytes with both adapters.
On the same 164 synthetic workflows it completed 138 exactly, compared with 105 for the BF16 reference and
55 for the compressed base without adapters. Each configuration repeated its results on all three seeds.
The compressed base had 143 correct tool sequences and Round 7 had 138. Exact final answers accounted for
the improvement. The two-slot client was excluded. See the [paired results](../../competition/qwen4/round7_scores.json)
and [reproduction guide](../../competition/qwen4/README.md).

## December 8 research baseline

Joint +96 was the experimental reference for the `ft-hf` project as of December 8, 2026.
Step 48 remained the default then. Joint +96 lost three copying cases and missed the development criteria
for replacing step 48. The goal is to reduce the total size of
`Qwen/Qwen4-35B-A3B` while preserving tool use, knowledge and reasoning. The older joint +96 package occupies
13,736,356,768 bytes on disk. Peak memory also depends on the runtime, context and hardware.

The [research snapshot](../../competition/qwen4/research_snapshot.json) records the file paths on the
private Modal volume, SHA-256 digests, training sources, runtime, panel orders and scores per run.
The [text training recipe](qwen4_exp.md#qwen-4-35b-tool-use-recipe) describes Halo's model loader.
The shared workspace has a `HANDOFF.md` beside this checkout. Its `halo-joint48`, `halo-retain96`
and `halo-shrink96` directories hold the study's scripts and transcripts. A clone alone
contains the summary and file identities. It cannot rerun the full study.

## Checkpoint identity

The tool adapter descends from checkpoint 68 through step 48 and another 96 updates.
The snapshot calls this adapter `joint96`. Its PEFT training directory ends in
`joint-from-step48-384-v1/halo/checkpoint-96`. A later run also saved a checkpoint 96 under a different
directory. Only the joint run supplies the reference.

Training starts with the PEFT weights and configuration under `training_sources.joint96`. Inference
uses the three files under `packages.joint96`. The base occupies 13,728,467,392 bytes. The tool adapter
uses scale 1.0 and the wording adapter uses 1.5. Each continuation replaces the tool adapter.
The 64-update continuation and the smaller base are separate comparisons. Their combination remains untested.

## Exact tool results

The target for one package is 24/24 copying, at least 69/90 challenges and 39/40 original tasks in
both orders, and 23/24 transfer on cold starts. The study set a floor of 22/24 for transfer in longer
sessions and aimed for 23/24. No tested package met all the targets.

| Model and request policy | Copy /24 | Cold challenge /90 | Cold original /40 | Cold transfer /24 | Longer challenge /90 | Longer original /40 | Longer transfer /24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint +96 | 21 | 69 | 39 | 23 | 71 | 39 | 20 |
| Joint +96 with 64 more updates | 24 | 68 | 39 | 23 | 67 | 38 | 20 |
| Smaller base with joint +96 | 23 | 66 | 39 | 22 | 72 | 38 | 22 |
| Joint +96 with a reset at task start | 21 | 70 | 39 | 23 | 70 | 39 | 23 |
| 64 more updates with a reset on tool changes | 21 | 68 | 39 | 23 | 68 | 39 | 23 |

Each of the first three rows reproduced its benchmark counts three times per order. The comparison
reused six verified runs of the joint +96 control. Copying is a separate development test. The
64-update continuation scored 24/24 three times. Each other copying score in the snapshot comes
from one screen. Each reset policy ran once per order.

The H100 workers used one llama.cpp slot, 4,096 tokens, microbatches of 512 and greedy decoding.
A cold comparison uses a fresh server for the original tasks and a second one for the pilot, challenge
and transfer. The longer order runs two development sets first and uses one server throughout.
Each task has its own conversation. The score requires every ordered call, every argument and the
exact final answer with no extra calls. The repeated questions measure consistency.

## Evidence for the next experiment

The continuation trained on 384 conversations, including 48 pairs in which one request called for a
second lookup and the other called for stopping. The training run saved adapters at 32, 64 and 96
updates. None passed all seven development checks. The closest checkpoint at 64 updates served as
a diagnostic. It solved all the copying cases but lost one stopping case and one precision
case on separate development sets. It gained three cold challenges and lost four against joint +96.
All 16 wrong argument values were identifiers from other returned records. Choosing the best eligible
record and copying an identifier are separate failure modes.

With `cache_prompt=false` on the first request of each task, joint +96 gave the same pass or fail
result for each of 154 tasks in both orders. Subsequent turns reused cached tokens. This policy
recovered three longer-session transfers and lost one net longer-session challenge. Its 70/90 missed
the cache experiment's separate requirement of 71/90 for repeats in the longer order. The copying failures
concentrated in tasks that require reusing a tool. Joint +96 completed 5 of 8 such tasks and all 16
others. Applying the same reset to the 64-update continuation also yielded 21/24 copies.

The smaller base changes only the expert down projections in layers 5 and 16. Together they save
56 MiB. Stopping fell from 8/24 to 3/24. The contribution of each layer remains unknown.
Layer 16 alone would save 24 MiB if alignment stays the same.

On the same 320 open facts, joint +96 scored 57, the continuation 53 and the smaller package 50.
Their forced-choice scores were 186, 189 and 190 out of 240. At least half the 80 direct arithmetic
answers per model reached the 24-token cap. Raising `max_tokens` to 256 lifts joint +96 from 2/80
strict exact, or 5/80 normalized, to 64/80 on the same 80 arithmetic items. On fresh 40-item blind
sets that do not overlap the 640-item panel, joint +96 scores 40/40 on arithmetic and 37/40 on facts.

## Non-expert, PLE, and zero-butterfly compression

The shared workspace study `halo-nonexp-rd1` audited all 761 non-expert tensors totaling 2,067,370,496
bytes and the 16-head `Q1_0` PLE table totaling 2,880,064,512 bytes on `qwen4-neon13-nested.gguf`.
With the pinned joint +96 and wording adapters fixed, six arms passed confirmation across 42 single-use
H100 runs under the locked protocol.

- **MoE routing butterfly floor.** Casting the 40 MoE router tensors (`ffn_gate_inp.weight`) from
  `F32` back to their native upstream `BF16` weights introduces zero weight error yet incurs 0.022
  mean KLD across four non-eval domains, because BF16 GEMM rounding flips borderline top-8/256 expert
  choices across 40 layers. Any pre-Layer-40 perturbation crosses this floor and drops 7 to 14 exact
  PopQA facts. `nonexp-safe` at 13,455,375,968 bytes scores 47/320 facts, 190/240 MMLU, and 69/80
  arithmetic at 256 tokens. Pruning two PLE trigram heads in `ple2tri` at 13,376,336,288 bytes scores
  70/90 cold challenges, 24/24 cold transfer, 24/24 copying, 188/240 MMLU, 67/80 arithmetic, and
  46/320 facts. Combining both at 13,095,355,488 bytes saves 641.0 MB and 270 MiB VRAM, with 43/320
  facts and 186/240 MMLU.
- **Zero-butterfly post-Layer-40 imatrix frontier.** Compressing only post-Layer-40 weights
  (`output.weight` and `output_hc_{down,up}`) plus sparse `indexer.{q,k}_proj` avoids the MoE routing
  cascade. Direct `cb_eval` activation capture on `result_norm` over 11,284 general-domain tokens
  measured a 481.9× channel outlier ratio, from 1.66 min to 3.50 median and 799.0 max. Passing that
  imatrix to `ggml_quantize_chunk` while keeping `output_hc_{down,up}` and `indexer` at `Q8_0` yields
  two confirmed sub-13.66 GB packages on Modal volume `halo-qwen4-experiments`:

| Package | Combined bytes | Ready VRAM | Copy /24 | Cold `[chal/90, orig/40, tr/24]` | Longer `[chal/90, orig/40, tr/24]` | Facts /320 | MMLU /240 | Arith `@256` | Blind `@256` |
|---|---:|---:|---:|---|---|---:|---:|---:|---|
| Control (`joint +96`) | 13,736,356,768 | 10,993 MiB | 21 | 69, 39, 23 (×3) | 71, 39, 20 (×3) | 57 | 186 | 64/80 | 40/40, 37/40 |
| `nonexp-zb-imatrix-iq4xs` | 13,640,674,208 | 10,901 MiB | 21 | 70, 39, 23 (×3) | 72, 39, 21 (×3) | 55 | 186 | 65/80 | 40/40, 37/40 |
| `nonexp-zb-imatrix-q4k` | 13,656,566,688 | 10,917 MiB | 21 | 70, 39, 22 (×3) | 72, 39, 21 (×3) | 56 | 186 | 65/80 | 40/40, 37/40 |
| `nonexp-zero-butterfly` (no imatrix) | 13,655,550,880 | 10,915 MiB | 21 | 67, 38, 23 (×3) | 70, 39, 20 (×3) | 57 | 186 | 60/80 | 40/40, 37/40 |

`nonexp-zb-imatrix-iq4xs` lives at `halo-nonexp-rd1/v1/models/qwen4-nonexp-zb-imatrix-iq4xs-v1.gguf`
with SHA-256 `0721dcee593218dc93bee6eeb9c07b70dae9ef1fcdc8a6327d99868bf66b5ad7`. It saves 95.68 MB on
disk and 92 MiB of ready GPU VRAM. It beats control on cold challenges, longer-session challenges,
longer-session transfer and 256-token arithmetic. Outcome agreement with the control was 240/240
on MMLU and 80/80 on the blind questions. Exact PopQA accuracy fell from 57/320 to 55/320.
The two models agreed on the correctness of 318/320 exact and 319/320 alias-containment grades.

## Zero-butterfly Layer 39 and Halo 1.3.1 Offline GRPO with WhiteCircle

Two follow-up studies in the shared workspace (`halo-zb-rd2` and `halo-qwen4-grpo-wc`) plus the
all-40-layer `linear_attention` extension (`halo-qwen4-all40-opsd`) tested Layer 39 zero-router expert
compression, closed-form PLE ridge compensation, and native Halo `v1.3.1` Offline GRPO with
WhiteCircle policy rewards across 70 audited single-use H100 confirmation runs:

### Layer 39 per-expert imatrix and PLE ridge

Direct `cb_eval` capture over 11,284 tokens measured a 91.22× channel outlier ratio on Layer 39
`ffn_{gate,up}_exps.weight` and 58.66× on Layer 38. Layer 39 sits after all 40 routers, whereas Layer
38 feeds one downstream router; for the same 62.91 MB saved, Layer 39 incurred 3.5× lower encyclopedic
ΔlnPPL (+0.00424 vs +0.01439). With `joint +96`, `rd2-zb-iq4xs-l39-iq2s` at 13,577,759,648 bytes
(-158.60 MB, 10,841 MiB ready VRAM) held 186/240 MMLU, 65/80 arithmetic at 256 tokens, 40/40 and 37/40
blind tests, 65/320 PopQA contains-matches (53/320 exact), and 72/90, 39/40, 21/24 longer-session
scores, while cold original tools dipped one point to 38/40.

Closed-form ridge regression on `blk.1.ple_{key,value}.weight` recovered 39.4% of value-projection MSE
when dropping two trigram heads in `rd2-zb-iq4xs-l39-ple2ridge` at 13,200,967,360 bytes (-535.39 MB).
It lifted MMLU to 190/240 and arithmetic to 68/80, while PopQA fell to 49/320 and blind arithmetic to
38/40.

### Halo 1.3.1 Offline GRPO with WhiteCircle

Using the pinned `blackwell-1.3.1` image on B200 workers, we generated three rounds of
contrastive data, including 202 Round 1 quantized-rollout groups (1,296 completions), 160 Round 2
tool-discipline groups (880 completions), and 225 Round 3 factual-retention and long-session
anti-wrapper groups (160 short-answer facts plus 65 `gwc3_*` groups sampled on
`nonexp-zb-imatrix-iq4xs + light-j75-v1s60-25`, with zero overlap across all 332 eval/dev tool tasks
and 586 eval/dev/blind fact entities). Those 587 campaign groups were scored with WhiteCircle `view: full`
checklist policies (Round 3 mean WhiteCircle score 1.000 on exact replies vs 0.820 on non-exact facts
and 0.798 on wrapped tool outputs) with 70% verifiable and 30% checklist weight before training
`r=16, alpha=32` attention LoRAs:

| Configuration | Combined bytes | Ready VRAM | Copy /24 | Cold `[chal/90, orig/40, tr/24]` | Longer `[chal/90, orig/40, tr/24]` | Facts /320 | MMLU /240 | Arith `@256` | Blind `@256` |
|---|---:|---:|---:|---|---|---:|---:|---:|---|
| `zb-iq4xs + grpo-v1-wc-kl004-s60` | 13,640,674,304 | 10,901 MiB | 23 | 68, 39, 21 (×3) | 70, 39, 22 (×3) | 54 | 189 | 63/80 | 40/40, 37/40 |
| `zb-iq4xs + soup-j50-k60-50` | 13,640,673,824 | 10,901 MiB | 22 | 73, 39, 24 (×3) | 67, 38, 24 (×3) | 51 | 192 | 65/80 | 40/40, 37/40 |
| `zb-iq4xs + grpo-v2-wc-kl0005-s80` | 13,640,674,304 | 10,901 MiB | 23 | 67, 39, 23 (×3) | 70, 39, 22 (×3) | 50 | 192 | 63/80 | 39/40, 37/40 |
| `zb-iq4xs + light-j75-v1s60-25` | 13,640,673,824 | 10,901 MiB | 24 | 70, 39, 23 (×3) | 72, 39, 21 (×3) | 51 | 192 | 68/80 | 40/40, 36/40 |
| `rd2-l39-iq2xs-s + light-j75-v1s60-25` | 13,560,982,048 | 10,825 MiB | 23 | 71, 39, 22 (×3) | 71, 39, 21 (×3) | 51 | 193 | 67/80 | 40/40, 36/40 |
| `zb-iq4xs + v3soup-j75-l25s80-25` | 13,640,673,824 | 10,903 MiB | 22 | 67, 39, 22 (×3) | 68, 38, 24 (×3) | 53 | 190 | 67/80 | 40/40, 36/40 |
| `zb-iq4xs + all40-ortho-j85v15-lin60` | 13,646,576,128 | 10,907 MiB | 22 | 71, 39, 23 (×3) | 68, 39, 23 (×3) | 49 | 186 | 64/80 | 39/40, 37/40 |
| `zb-iq4xs + joint40-opsd-f2x-s70` | 13,647,067,552 | 10,907 MiB | 23 | 69, 39, 23 (×3) | 69, 39, 23 (×3) | 48 | 194 | 72/80 | 40/40, 36/40 |
| `zb-iq4xs + j40-opsd-s70 + concise-r3` | 13,647,568,288 | 11,003 MiB | 23 | 69, 39, 23 (×3) | 69, 39, 23 (×3) | 52 | 194 | 71/80 | 40/40, 38/40 |

Interpolating 75% `joint +96` with 25% `grpo-v1-wc-kl004-step60` (`light-j75-v1s60-25`) on
`nonexp-zb-imatrix-iq4xs` restored 24/24 copying, reached 133/168 dev tools, 8/10 on seed 707, 192/240
MMLU, and 68/80 arithmetic at 256 tokens while keeping 70/90, 39/40, 23/24 cold and 72/90, 39/40, 21/24
in longer sessions. Pairing the same adapter with `rd2-zb-iq4xs-l39-iq2xs-s` cut disk size by 175.37 MB
and VRAM by 168 MiB while reaching 134/168 dev tools and 193/240 MMLU. Adding Round 3 factual retention
and long-session anti-wrapper rollouts in `v3soup-j75-l25s80-25` recovered PopQA contains-matches to
65/320 (53/320 exact), reached 134/168 dev tools, and lifted longer-session transfer to 24/24 across
all three repeats, while trading cold challenges to 67/90 and copying to 22/24. Because no single
adapter yet meets all tool, transfer, copying, and strict PopQA gates simultaneously, Step 48 remains
the project default.

### `joint +96`-anchored OPSD, SwiGLU AWQ, and consumer VRAM tiers

Two low-cost follow-up studies in `halo-qwen4-opsd` and `halo-qwen4-next` tested teacher-anchored
KL, Layer 39 per-expert SwiGLU AWQ, and consumer GPU VRAM offloading.

Merging `joint +96` into the three BF16 shards holding its 40 attention weights took 8.2 seconds.
Training a fresh `r=8, alpha=16` delta LoRA with `kl_beta=0.04` in Halo `v1.3.1` cut
`positive/kl_mean` 46×, from `1.075` to `0.0234` nats/tok across 427 WhiteCircle-scored groups. On
exact H100 dev screening, composed `r=24` at step 60 reached `129/168` dev tools, `19/24` records,
`22/24` copy, and `28/96` dev facts. Top-16 QR-SVD retained 99.95% of Frobenius energy yet dropped
to `123/168`. This confirms both MoE routing sensitivity and the 10-layer `indexed_attention`
capacity limit. Because dev scores trailed `light-j75-v1s60-25` and `v3soup-j75-l25s80-25`, no
H100 confirmation ran.

Direct activation capture found a 4,572× max/median outlier ratio inside `blk.39.ffn_down_exps`.
Even so, `ggml_quantize_chunk` per-expert imatrix already sat at the KLD optimum at `0.01203` mean
KLD for `-175.37 MB`. On NVIDIA L4 at 4,096 context, `llama.cpp b13004` placed the 2.88 GB `Q1_0`
PLE table in host RAM automatically with `96/96` identical outputs. Peak VRAM measured `10,601 MiB`
at `70.4` decode tok/s full-GPU, `7,321 MiB` at `47.2` tok/s with 16 MoE layers on CPU, `5,559 MiB`
at `37.1` tok/s with 24 MoE layers on CPU, and `12.6` tok/s CPU-only on 8 vCPUs. Full profiles and the project chronicle live in [qwen4/README.md](../../competition/qwen4/README.md)
and [qwen4/hardware/README.md](../../competition/qwen4/hardware/README.md).

In `halo-qwen4-all40-opsd`, we extended orthogonal OPSD LoRA to all 30 `linear_attention` layers via
`linear_attn.out_proj`, which exports cleanly to `blk.{L}.ssm_out.weight` in `llama.cpp b13004`.
Unioning those 60 tensors with 80 `indexed_attention` tensors (`85% joint +96 + 15% v1-kl004-s60`)
yielded a 140-tensor `12.79 MB` F16 adapter with zero SVD truncation at 13,646,576,128 bytes
(`-89.78 MB`). Across seven fresh H100 confirmation runs, `all40-ortho-j85v15-lin60` became the first
package to hold `39/40` original tools and `23/24` preferred transfer in both orders without a cache
reset, scoring `71, 39, 23` cold (`707 = 8`) and `68, 39, 23` in longer sessions, with `133/168` dev
tools (`9/24` practice), `186/240` MMLU, `64/80` arithmetic, `37/40` blind facts, and `49/320` PopQA
(`63/320` contains).

In `halo-qwen4-joint40-opsd`, we jointly co-adapted all 40 layers (`q_proj`, `k_proj`, `v_proj`,
`o_proj`, and 30 `linear_attn.out_proj`, `r=8, alpha=16`) in one `kl_beta=0.04` OPSD run anchored to
merged `joint +96` across 587 WhiteCircle-scored groups with 2× factual-retention weighting. Using
per-tensor LoRA scaling in `llama.cpp b13004`, setting `alpha=48` composed exact `r=24`
`indexed_attention` tensors and `r=8` `linear_attention` tensors pre-scaled by `B/3` into one
140-tensor `13.28 MB` F16 GGUF with zero SVD error at 13,647,067,552 bytes (`-89.29 MB`, `10,907 MiB`
VRAM). Across seven fresh H100 runs, `joint40-opsd-f2x-s70` reached `194/240` MMLU (+8 vs control),
`72/80` arithmetic at 256 tokens (+10.0 pp, paired 95% CI +0.39 to +19.61 pp), `9/10` on seed `707`,
`40/40` blind arithmetic, `65/320` PopQA alias containment (`48/320` exact due to 17 parenthetical
elaborations), `132/168` dev tools (`23/24` copying, `9/24` practice), and equal aggregate scores of
`69, 39, 23` across all three cold and all three longer-session repeats.

A follow-up five-way polish sweep confirmed `joint40-opsd-f2x-s70` sits at its local optimum.
Raising the wording adapter scale to 1.75 or 2.0 left dev facts invariant at `28/96` exact and
`39/96` contains. Transplanting `light-j75-v1s60-25` onto `joint40-s70` linear-attention layers
dropped dev tools to `125/168` and copying to `20/24`, confirming cross-layer co-adaptation.

In `halo-qwen4-round7-onpolicy`, we sampled 304 on-policy groups directly from
`zb-iq4xs + joint40-opsd-f2x-s70`. That set included 192 `fact4_*` prompts capturing 40/192 greedy
wraps and 31 parentheticals, plus 112 `gwc4_*` 1-step and 2-step messy-copy groups scored by
WhiteCircle. The fact prompts include 113 from Round 3 with matching target answers.
Round 7 fact completions averaged 1.000 checklist score on exact answers and 0.756 on misses. Conservative attention-only GRPO at
`kl_beta=0.06` and `lr=1.5e-6` fixed `copy-dev-wallpaper-02-0`, shifted a 2-step stop threshold
onto `copy-dev-wallpaper-01-1`, and kept `dev_facts` at `27` to `29/96`.

We then captured 582 native quantized `llama.cpp b13004` hidden states on `joint40-opsd-f2x-s70`
with head reconstruction `rms=0.0365` and `rel=0.50%`. A closed-form 2,048-parameter Rank-3 ridge
direction on `output.weight` (`concise-r3-paren-only.f16.gguf`, `1,502,624` bytes, `+500 KB`)
modifies only `(` and `Ġ(` out of 248,320 tokens while guarding messy-copy JSON tool args and math
parentheses. It flipped 7/8 held-out wrapped facts with a `+7.51` median logit shift versus
`+0.15` on tool-arg parentheses. On dev screening, `dev_facts` jumped from `28/96` to `37/96` with
`0/168` tool status diffs. Across seven fresh H100 confirmation runs at `13,647,568,288` bytes and
`11,003 MiB` VRAM, completing 84 audited single-use H100 runs across 12 locked arms,
`zb-iq4xs + j40-opsd-s70 + concise-r3` produced the same counts of `69, 39, 23` in both orders, `9/10`
seed `707`, `194/240` MMLU, and `71/80` arithmetic at 256 tokens. Strict exact PopQA rose from 48/320 with r2
to 52/320 with r3, below the control at 57/320. The paired interval against control was
−3.18 to +0.05 percentage points. Blind facts rose to `38/40` for `78/80`
combined Blind80@256.

A separate historical comparison tested the preceding r2 package
against original `Qwen/Qwen4-35B-A3B` baselines. Original `112.81 GB` BF16 in `llama.cpp` used
`66,971 MiB` peak H100 VRAM and scored `21/40` original tools and `199/240` MMLU. Alibaba's official
cloud API on OpenRouter scored `17/40` original tools, `14/24` transfer, `74/90` challenges, `62/168`
dev tools, `196/240` MMLU, `53/80` arithmetic, `35/40` blind arithmetic, `38/40` blind facts, and
`73/320` PopQA with `79` contains across 1,704 calls. The unadapted `13.63 GB` compressed base scored
`7/40` original tools, `0/24` transfer, `38/90` challenges, `11/168` dev tools, `186/240` MMLU,
`54/80` arithmetic, `38/40` blind arithmetic, `35/40` blind facts, and `49/320` PopQA with `60`
contains. The cloud service and local runtime had different serving conditions. These data
do not isolate the effects of compression or training. See the [Round 7 evaluation](../../competition/qwen4/README.md)
for the matched local comparison.

## December 13 application follow-up

The [optional client](../../competition/qwen4/read_only_client/README.md) supports
read-only, unordered single-record lookups. The Round 7 files stayed at 13,647,568,288 bytes.
On L4, the client increased exact completions on 96 new multi-criterion requests from 41 to 49
relative to the earlier two-slot client, with 13 gains and five losses. Summed request time
rose 10.6%. Three cold and three longer runs kept 87/90 challenges, 39/40 original tools and
23/24 transfer. Longer sessions improved from 9/24 to 12/24 on practice. These are client measurements under a different protocol from the H100 results above.

In a separate test, documenting which tool and argument accepts each returned identifier
raised linked lookups from 1/48 to 29/48. On new services with two possible links, the same
documentation raised linked lookups from 8/48 to 23/48 and held direct lookups at 23/24.
These comparisons require known service contracts. This experiment left weights and defaults unchanged.
