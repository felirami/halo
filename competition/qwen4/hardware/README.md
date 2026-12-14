# Serving the Round 7 package

The [scored configuration](../round7.json) uses one NVIDIA H100, llama.cpp b13004, a 4,096-token context, microbatch 512 and one slot. The older [research note](../../../agent-docs/models/qwen4_tool_use.md) covers other versions. The figures below distinguish a measured setup from settings to try.

## Deploy the frozen files

Keep the base and both adapters together. Run the following in their directory after downloading [the model](https://huggingface.co/felirami/qwen4-halo-round7). The embedded template is the one specified by the lock.

```sh
llama-server --model qwen4-nonexp-zb-imatrix-iq4xs-v1.gguf \
  --lora-scaled joint40-step70.f16.gguf:1.0 \
  --lora-scaled concise-r3-paren-only.f16.gguf:1.5 \
  --host 127.0.0.1 --port 8080 --alias qwen4 \
  --ctx-size 4096 --ubatch-size 512 --parallel 1 \
  --device CUDA0 --gpu-layers all --load-mode mmap --lazy-mode off \
  -ot per_layer_token_embd=CPU --jinja --reasoning off
```

Check `/lora-adapters` locally before sending requests. A missing file or different scale changes the model. The [automated scorer](../score_round7.py) verifies digests, checks both scales and uses isolated local processes. The optional [read-only helper](../read_only_client/README.md) uses two dedicated slots and a different context allocation.

## What we measured

| Package and device | Measurement | Interpretation |
|---|---|---|
| Round 7 on H100 | 11,003 MiB ready | Earlier single-slot confirmation. Allocation at readiness can be below peak memory use |
| Round 7 on M3 Pro, 18 GB | 34.5 tokens/s for a 200-token generation | System swap use increased by 4,052.94 MiB during that run |
| Earlier 13.6407 GB package on L4 | 10,601 MiB peak, with PLE on CPU | An earlier adapter and wording version |
| Earlier package on L4, 16 upper expert layers on CPU | 7.15 GiB peak | Partial offload trades GPU memory for host memory, CPU work and transfers |
| Earlier package on L4, 24 upper expert layers on CPU | 5.43 GiB peak | An offload study on a 23,034 MiB L4, without a physical 6 GB device test |

The release files use 13,647,568,288 bytes on disk. That total excludes runtime, scratch space, key/value cache and the operating system. Memory mapping can cause page faults and swap. A comfortable fit on a 16 GB unified-memory machine remains unverified.

## Explore a different device

[launch_qwen4.py](launch_qwen4.py) constructs a command for local experimentation. Windows Vulkan, CPU-only and other memory tiers are suggestions. Inspect the output and test on the target device. A different backend, cache precision or offload plan may change task outcomes.

```sh
python -B competition/qwen4/hardware/launch_qwen4.py \
  --profile macos-metal-24gb --dry-run \
  --model /models/qwen4-nonexp-zb-imatrix-iq4xs-v1.gguf \
  --tool-lora /models/joint40-step70.f16.gguf \
  --word-lora /models/concise-r3-paren-only.f16.gguf
```

For Apple Silicon, check peak resident memory and the change in swap with the actual context, batch and concurrency. For CUDA, measure both startup and generation memory with the same settings. Before relying on a result, rerun representative tasks on that hardware.
