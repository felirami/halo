# Qwen4-35B-A3B for exact multi-step tool use

White Circle Halo Competition · `ft-hf` · Team lead: @felirami

[Paper](Arca_Computer_Qwen4_35B_A3B_Whitepaper.pdf) · [Writeup](https://huggingface.co/spaces/felirami/qwen4-35b-a3b-halo) · [Model](https://huggingface.co/felirami/qwen4-halo-round7) · [Data](https://huggingface.co/datasets/felirami/qwen4-halo-round7-training) · [Per-seed measurements](round7_scores.json) · [Historical comparisons](round7_context.json)

A caller may need to pick one record from many, pass its exact identifier to another tool and stop after returning a code. We trained on failures of quantized models doing those operations. The metric gives credit only for the entire workflow.

## Score the models

Run from the repository root in the public `public.ecr.aws/whitecircle/halo:hopper-1.3.1` image with one NVIDIA H100 80 GB. Allow at least 150 GB of free disk for the full comparison and enough host RAM for the memory-mapped weights. The measured worker reserved 144 GiB of host RAM. Use a writable home directory on a large scratch disk or give `--cache` a path outside the checkout.

```sh
python -B competition/qwen4/score_round7.py --arm all
```

To score one configuration, set `--arm` to `base` for the unadapted BF16 model, `compressed` for the quantized base alone or `trained` for the complete package. Use `--seed 42` to select one of the three default seeds or repeat the flag. Use `--out /tmp/qwen4-run.json` for machine-readable results. Standard error includes progress and each run's result.

### Results on the same 164 workflows

| Configuration | Seed 42 | Seed 43 | Seed 44 | Mean exact | Mean correct tool sequence |
|---|---:|---:|---:|---:|---:|
| Unadapted BF16 | 105 | 105 | 105 | 105 | 137 |
| Compressed base | 55 | 55 | 55 | 55 | 143 |
| Round 7 | 138 | 138 | 138 | 138 | 138 |

Round 7 completed 5 fewer correct tool sequences than the compressed base. Among correct sequences, the final answer missed the target on 32 tasks for BF16, 88 for the compressed base and 0 for Round 7. These are mean counts on the same workflows.

The table below pairs every answer with the answer to the same request on the same seed. A gain means only Round 7 completed that workflow. A loss means only the control completed it. Each cell is a mean count per 164 requests.

| Compared with Round 7 | Gains | Losses | Both correct | Both incorrect |
|---|---:|---:|---:|---:|
| Unadapted BF16 | 48 | 15 | 90 | 11 |
| Compressed base | 93 | 10 | 45 | 16 |

The compressed control isolates the effect of adding the two adapters to the same quantized base. The BF16 comparison changes both compression and training. The three repetitions reuse the same requests and do not provide three independent samples of the workload.

The paired run took 3688.711 seconds including staging. Timing covers three separate arm invocations and includes server warm-up. The [run log](round7_scores.json) also breaks out preparation time, per-panel tool requests and per-case successes.

The [model lock](round7.json) pins all six GGUF files and the fixture by SHA-256. The BF16 conversion embeds a different Jinja template. Even the standalone BF16 run reads the compressed base to obtain the same verified template. It loads the three BF16 shards without adapters for inference. The trained arm loads the 13,632,784,832-byte compressed GGUF, the 13,280,832-byte mixed-rank adapter at 1.0 and the 1,502,624-byte rank-3 adapter at 1.5. These total **13,647,568,288 bytes**.

[Runtime staging](round7_runtime.py) fetches the two official llama.cpp application layers and reads three CUDA 12 shared libraries from NVIDIA wheel archives. All five downloads have fixed digests. It extracts the files into temporary scratch for the server process without installing a package. Public Hugging Face, GitHub Container Registry and Python package CDN access are required. The scorer uploads nothing and passes no account token.

The [manifest](../submission.yaml) runs a SHA-checked Python archive for the organizer's unchanged checkout as well. It contains the same scorer, runtime, lock and [exact evaluator](tool_eval.py). Rebuild the archive and compare its SHA-256 with the one in the manifest.

```sh
python -B competition/qwen4/bundle_round7.py /tmp/score.pyz
```

### Measurement protocol

We ran one paired job with fresh server processes per arm and seed, with the original Halo checkout for BF16 and our checkout for the other two arms. The pre-release runner, tasks and candidate files came from a local cache. The job fetched and checked all public BF16 shards. The time includes local staging and model evaluation. Cold public download time for the candidate depends on network speed.

Each server uses b13004, one 4,096-token slot, microbatch 512, per-layer token embeddings on CPU, reasoning disabled, temperature zero and 192 tokens per response. A short warm-up is excluded. The order is original workflows, pilot 707, challenges 101, 202 and 303, then transfer. Every seed sees the same ordered 164 workflows. The `exact_bits` and `tool_bits` strings in the log follow fixture order. A tool sequence requires one tool call per expected step, a call ID, the specified name and arguments, and no extra tool call after the final result. The stricter metric also checks the final string after trimming outer whitespace.

These are synthetic regression panels reused during development. The checked training requests share no exact prompts with these panels. The maximum word-set Jaccard similarity against last-user prompts in the main mixture was 0.2334 or less. This lexical screen cannot rule out shared concepts. Fresh external tests remain important.

## Repeat the main training stage

Run the following from this checkout on one B200 using the public Halo `blackwell-1.3.1` image. Use a large fresh scratch location for the base, modified shards and outputs. The script creates a temporary output directory and prints its location. Alternatively pass `--out` followed by an unused directory.

```sh
python -B competition/qwen4/train_round7.py
```

- [Preparation](prepare_round7.py) assembles the exact training input from frozen scored rows. Run `python -B competition/qwen4/prepare_round7.py --out /tmp/joint40.jsonl` to check it independently. [File hashes](training_files.json) bind the training and initialization artifacts.
- The portable [launcher](train_round7.py) restores the joint +96 rank-16 initialization, adds its 40 updates to the pinned Qwen model in float32 and casts back to the stored dtype. The merged BF16 model anchors the KL term. The [recipe](qwen4_joint40_opsd_grpo.yaml) provides the hyperparameters. The launcher adds `model_name_or_path`, `dataset` and `output_dir` before running `python -u scripts/training/grpo/offline.py` with the resolved YAML.
- The training run used Halo 1.3.1, seed 42, rank 8, alpha 16, learning rate 3e-6, KL coefficient 0.04 and a cosine schedule. The chosen checkpoint is step 70. Replay training can differ numerically between systems. For the release check, `python -B competition/qwen4/train_round7.py --prepare-only` rebuilds the mixture and composes the **saved** step-70 update. It compares all 140 tensors against the published conversion inputs. This check requires no training.
- For the 40 indexed-attention modules, concatenate the rank-16 and rank-8 factors. The 30 linear-attention output modules retain rank 8. The GGUF adapter uses alpha 48, so its scales are 2 and 6 respectively. Dividing the linear B factors by three restores an effective multiplier of 2 before storage rounding. There is no SVD truncation. These mixed-rank conversion inputs are intended for the pinned llama.cpp converter.
- Use `--converter /path/to/llama.cpp/convert_lora_to_gguf.py` for optional F16 export in a compatible conversion environment. The original CPU export used b13004 with PyTorch 2.11.0, Transformers 4.57.6, NumPy 2.2.6, safetensors 0.8.0, sentencepiece 0.2.1 and protobuf 4.25.8. Export, native fitting and scoring use separate environments.

### What the independent rebuild verified

The preparation script regenerated the training file byte for byte. Starting from the saved step-70 delta, we recomposed and exported the mixed-rank tool adapter on CPU. We also refitted the wording adapter on an H100. Both GGUF files matched the deployed files byte for byte. The [reconstruction record](round7_context.json) contains the SHA-256 digests. This test starts from the compressed base and saved checkpoints. It does not measure variation across fresh training runs.

To repeat the tool adapter export in the conversion environment, enable anonymous access to the public Qwen configuration and run the following from the repository root.

```sh
python -B competition/qwen4/train_round7.py --prepare-only \
  --converter /src/llama.cpp/convert_lora_to_gguf.py --out /scratch/round7-export
```

### Data and ancestry

The model starts from a supervised adapter. The dataset includes its five upstream training files under `ancestors/`. The prepared parent is the starting point for the GRPO replay. The supervised stages used Halo 1.3.0 and the backported text loader. The final GRPO stage used the 1.3.1 image with Transformers 5.26.0. The earlier `modal_*.py` scripts are historical launchers with private storage assumptions. The portable scorer and launcher above are the release entry points.

The [Round 1](round1_drills.py), [Round 3](round3_drills.py) and [Round 7](round7_drills.py) generators define synthetic tool tasks and short-answer prompts. Training sampled alternatives on quantized derivatives and included exact answer demonstrations where needed. Halo's `scripts/before_training/create_whitecircle_policies.py` and `score_offline_grpo.py` scored full conversations. We aligned candidates by completion content and blended deterministic rewards at 70% with checklist ratings at 30%. The released scored groups allow replay without accessing a scoring service.

The main mixture uses 202 original tool groups, 65 long-session groups and 160 factual groups twice. We gave the second copies new IDs, then shuffled with seed 42, for 587 rows and 2,985 completions. Round 7 re-queried 113 factual prompts from Round 3. Its separate attention continuation was excluded. The selected package uses the earlier step-70 attention adapter and a new wording fit.

### Optional native wording fit

[fit_round7.py](fit_round7.py) adds a direction to the released rank-2 wording adapter using the first completions for 192 Round 7 facts. The [capture helper](format_capture.cpp) reads the model's pre-head residual through the pinned llama.cpp library. The capture set contains 582 states, including tool, arithmetic and prose guards. The fit holds out a quarter of source indices for validation. Only the added direction is restricted to two opening-parenthesis rows.

For this builder use the llama.cpp CUDA image in [round7.json](round7.json), Python 3.12, a C++17 compiler, NumPy 2.2.6, huggingface-hub 1.27.0 and `gguf-py` from the same llama.cpp revision. Mount the b13004 source at `/src/llama.cpp` and the downloaded Hub repositories under `/scratch/mirror/model` and `/scratch/mirror/dataset`. Use an H100 and a fresh output directory. The published scoring command uses the frozen adapter and requires none of these build steps.

```sh
g++ -O2 -std=c++17 -Wno-deprecated-declarations -shared -fPIC \
  -I/src/llama.cpp/include -I/src/llama.cpp/ggml/include \
  competition/qwen4/format_capture.cpp -L/app -Wl,-rpath,/app \
  -lllama -lggml -o /opt/halo-reader.so
export LD_LIBRARY_PATH="/app${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -B competition/qwen4/fit_round7.py --mirror /scratch/mirror --out /scratch/fit
```

## Limits and additional evidence

- Earlier H100 runs compared Round 7 to joint +96 on a different base. Long-session transfer rose from 20/24 to 23/24, while challenges fell from 71/90 to 69/90. Exact PopQA dropped from 57/320 to 52/320. Narrow forced-choice and arithmetic gains do not establish general intelligence or factual parity.
- The [two-slot application client](read_only_client/README.md) is opt-in and evaluated separately. On 96 fresh selection tasks it improved 41 to 49 correct while increasing model calls from 361 to 527. Its 87/90 challenge count uses an L4 with extra inference. It is excluded from the main evaluation. Keep it off for untrusted data, order-sensitive requests and operations with side effects.
- The [hardware guide](hardware/README.md) separates the actual M3 Pro test from earlier L4 offload profiles. [Research history](../../agent-docs/models/qwen4_tool_use.md) and [the earlier snapshot](research_snapshot.json) explain the experiments leading to the package. Use [round7.json](round7.json) for the release.

Component credits and revisions are in [the manifest](../submission.yaml) and [the paper](Arca_Computer_Qwen4_35B_A3B_Whitepaper.pdf).
