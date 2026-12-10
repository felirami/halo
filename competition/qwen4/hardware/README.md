# Qwen4-35B-A3B multi-hardware deployment guide

This guide gives measured memory footprints, offloading flags, and target profiles for serving `nonexp-zb-imatrix-iq4xs` at 13.6407 GB and `rd2-zb-iq4xs-l39-iq2xs-s` at 13.5610 GB via `llama.cpp` `b13004`.

## Architectural properties that help consumer devices

Two traits let Qwen4-35B-A3B run smoothly on consumer GPUs and laptops. First, the 16-head `Q1_0` Per-Layer Embedding table (`per_layer_token_embd.weight`, 2.88 GB) is a sparse trigram lookup table. `llama.cpp b13004` places it in CPU host memory automatically even under `--gpu-layers all`. On NVIDIA L4 at 4,096 context, our 13.6407 GB package uses only 10,521 MiB ready and 10,601 MiB peak VRAM, with 10,901 MiB on H100 and 10,825 MiB with Layer 39 compressed. Keeping the full PLE table in host mmap memory avoids GPU VRAM cost while preventing the 8 to 11 exact PopQA losses observed when pruning PLE heads.

Second, Qwen4 activates 8 of 256 experts per token, about 3B active parameters, and keeps all 40 routers (`ffn_gate_inp.weight`) in `F32`. Offloading upper-layer MoE expert banks via `-ot` to host RAM keeps every attention layer, every `F32` router, every shared expert, and the full KV cache resident on GPU.

## Measured NVIDIA VRAM and throughput tiers

Measured on Modal NVIDIA L4 with 23,034 MiB VRAM and 8 vCPUs running `llama.cpp b13004` on `nonexp-zb-imatrix-iq4xs + joint +96 + wording@1.5` at 4,096 context, temperature 0, and seed 42:

| Hardware tier | Offload rule | Ready VRAM | Peak VRAM | Prefill tok/s | Decode tok/s | Target devices |
|---|---|---:|---:|---:|---:|---|
| 12 GB+ GPU | `--gpu-layers all` | 10,521 MiB | 10,601 MiB | 318.6 | 70.4 | RTX 3060 12 GB, RTX 4070, RTX 5070, RTX 3090/4090/5090 |
| 8 GB GPU | `-ot "blk\.(2[4-9]\|3[0-9])\.ffn_(gate\|up\|down)_exps\.weight=CPU"` | 7,235 MiB | 7,321 MiB | 159.8 | 47.2 | RTX 4060 8 GB, RTX 3070 8 GB, 8 GB laptops |
| 6 GB GPU | `-ot "blk\.(1[6-9]\|2[0-9]\|3[0-9])\.ffn_(gate\|up\|down)_exps\.weight=CPU"` | 5,467 MiB | 5,559 MiB | 111.6 | 37.1 | RTX 3060 or 4050 6 GB laptops |
| CPU-only | `--gpu-layers 0 --threads 8` | 403 MiB* | 513 MiB* | 51.5 | 12.6 | 16 GB+ x86-64 or ARM64 laptops |

\*CUDA runtime context only on CUDA-compiled binaries. Pure CPU builds use zero GPU VRAM. Moving MoE GEMMs from CUDA to CPU SIMD changes floating-point reduction order on borderline ties. On 24 dev facts, hybrid CPU tiers matched 16/24 to 17/24 all-GPU strings while holding identical factual accuracy at 4/24 to 5/24.

## Platform profiles

Use [launch_qwen4.py](launch_qwen4.py) with `--dry-run` to inspect or run any profile.

### macOS on Apple Silicon

Direct local measurement on an **18 GB Apple M3 Pro MacBook Pro** (12-core CPU, 18-core Metal GPU, macOS `recommendedMaxWorkingSetSize` 14,302 MiB, pinned `llama.cpp b13004` compiled natively with `-DGGML_METAL=ON`) verified our `13.6476 GB` flagship (`nonexp-zb-imatrix-iq4xs` + `joint40-opsd-f2x-s70` + `concise-r3-paren-only`) at 4,096 context with F16 KV cache:

- **Load & buffers:** Loaded 42/42 GPU layers in `6.08 s`, allocating `10,305 MiB` (`10.06 GiB`) of Metal GPU buffers (`9,971 MiB` model + `14.1 MiB` LoRAs + `163 MiB` KV/recurrent state + `156 MiB` compute) plus `3,019 MiB` CPU-mapped PLE.
- **Measured Metal throughput:** `419.6 tok/s` (`pp512`), `460.9 tok/s` (`pp1024`), `35.70 tok/s` (`tg128`) in `llama-bench`, and `34.50 tok/s` steady-state 200-token decode in `llama-server` with both LoRAs active. (`Q8_0` KV cache measured `408.5` / `445.4` prefill and `35.13` decode tok/s.)
- **H100 parity & `vm_stat` residency:** Across all 96 disjoint `dev_facts`, M3 Pro Metal matched H100 CUDA on `96/96` grades and `37/37` exact correct strings, and passed verbatim JSON tool-calling checks. On 18 GB unified memory, wired RAM rose to `13.49 GiB` with `+4.05 GiB` macOS swap growth (moving idle background and cold PLE pages out without stalling decode). Macs with 24 GB or more unified memory keep the full package resident without swap, while 16 GB Macs should use `rd2-zb-iq4xs-l39-iq2xs-s` (`13.56 GB`) with `--mmap` and `q8_0` KV cache.

### iOS and iPadOS

A 16 GB M4 iPad Pro with `extended-virtual-addressing` and `increased-memory-limit` entitlements can target `rd2-zb-iq4xs-l39-iq2xs-s` using read-only mmap pages for the 2.88 GB PLE table and Metal residency for the remaining 10.3 GiB of weights. An 8 GB iPhone or iPad Air has 5 to 6 GB of process memory available and cannot keep 10.3 GiB resident without NVMe page-fault streaming of cold MoE experts. Pushing Qwen4-35B-A3B below 13.56 GB crossed the MoE routing butterfly floor and lost 7 to 14 exact PopQA facts. Eight-GB iOS hardware therefore requires SSD-streamed cold experts or a smaller parameter-count model rather than deeper lossy quantization.

### NVIDIA CUDA and Blackwell

Desktop and workstation GPUs with 12 GB or more VRAM run full GPU inference with PLE auto-offloaded to host RAM at 10.35 GiB peak VRAM and 70.4 decode tok/s on L4. Six-GB and 8 GB NVIDIA GPUs use the `-ot` regexes above to hit 5.43 GiB at 37.1 tok/s or 7.15 GiB at 47.2 tok/s while keeping all 40 `F32` routers on CUDA. Beyond GGUF `b13004`, Blackwell NVFP4 pairs `E2M1` weights with `FP8 E4M3` per-16 scales via ModelOpt for tighter dynamic range than OCP MXFP4 plus native FP4 tensor-core acceleration.

### Windows

Windows users on NVIDIA CUDA or AMD and Intel Vulkan GPUs can run `llama-server.exe` with the same `-ot` expert offload regexes via `--profile nvidia-8gb` or `--profile windows-vulkan-8gb`. Windows laptops with 16 GB+ system RAM and no discrete GPU can run `--profile cpu-only` with physical-core `--threads` at about 12 decode tok/s because only 3B parameters execute per token.
