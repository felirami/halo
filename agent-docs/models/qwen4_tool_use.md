# Qwen4 35B tool use and compression

Joint +96 is the experimental reference for the `ft-hf` project as of December 8, 2026.
Step 48 remains the default. Joint +96 lost three copying cases and missed the development criteria
for replacing step 48. The goal is to reduce the total size of
`Qwen/Qwen4-35B-A3B` while preserving tool use, knowledge and reasoning. The current package occupies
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
answers per model reached the 24-token cap. These short-answer checks leave general reasoning quality
unresolved. The benchmark and transfer panels have already informed research decisions. Fresh,
separately authored questions are needed for a claim about generalization.
