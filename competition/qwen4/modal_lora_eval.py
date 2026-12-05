"""Export and score a Halo LoRA on the pinned 20.513 GB Qwen 4 GGUF."""

import hashlib
import json
import logging
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal
from modal_baseline import CONTEXT, GPU, LLAMA_BUILD, cuda_devices, evaluate_checkpoint
from modal_baseline import image as server_image
from tool_eval import Task, tasks

logger = logging.getLogger(__name__)

LLAMA_REVISION = "a105b192467c08611c1a00aec4f322bb947275ee"
LLAMA_ARCHIVE_SHA256 = "c981a5d8ea67744e507bc39537a7dd06d0a318aae6cef4cf0bee9e4563b7ec8f"
LLAMA_SOURCE = Path("/opt/llama.cpp")
MODEL_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
STORAGE = Path("/mnt/qwen4")
BASE = STORAGE / "qwen4-iq2-q1_0-ple-v1.gguf"
BASE_BYTES = 20_513_271_136
DEPLOYMENT_BYTES = 21_000_000_000
BASE_CONFIG = STORAGE / "qwen4-hf" / MODEL_REVISION / "config.json"
RUNS = STORAGE / "qwen4-tool-lora"

app = modal.App("halo-qwen4-lora-eval")
volume = modal.Volume.from_name("halo-qwen4-experiments")
export_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl")
    .run_commands(
        f"curl -fsSL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{LLAMA_REVISION} -o /tmp/llama.tgz",
        f"echo '{LLAMA_ARCHIVE_SHA256}  /tmp/llama.tgz' | sha256sum -c -",
        f"mkdir -p {LLAMA_SOURCE}",
        f"tar -xzf /tmp/llama.tgz --strip-components=1 -C {LLAMA_SOURCE}",
        "rm /tmp/llama.tgz",
    )
    .pip_install("torch==2.11.0+cpu", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(
        "numpy==2.2.6",
        "transformers==4.57.6",
        "safetensors==0.8.0",
        "sentencepiece==0.2.1",
        "protobuf==4.25.8",
        "pyyaml==6.0.3",
        "requests==2.32.5",
        "tqdm==4.67.1",
    )
    .env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    .add_local_python_source("modal_baseline", "tool_eval")
)
eval_image = server_image.add_local_python_source("modal_baseline")


def require_run_path(value: str) -> Path:
    path = (STORAGE / value).resolve()
    run_root = RUNS.resolve()
    if not path.is_relative_to(run_root) or path == run_root:
        raise ValueError(f"Expected a training run artifact under {RUNS}")
    return path


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def count_attention_weights(weights: Path) -> int:
    from safetensors import safe_open  # noqa: PLC0415 - only the export image needs safetensors

    with safe_open(weights, framework="numpy") as source:
        names = source.keys()
    suffix = re.compile(r"\.layers\.\d+\.self_attn\.[qkvo]_proj\.lora_[AB]\.weight$")
    if not names or not all(suffix.search(name) for name in names):
        raise ValueError("The adapter must contain only Qwen 4 full-attention LoRA weights")
    return len(names)


def verify_adapter_gguf(path: Path, tensor_count: int) -> None:
    if not 0 < path.stat().st_size <= DEPLOYMENT_BYTES - BASE_BYTES:
        raise ValueError("The converted GGUF adapter must fit beside the base within 21 GB")
    with path.open("rb") as handle:
        header = handle.read(16)
    if len(header) != 16 or struct.unpack("<4sIQ", header) != (b"GGUF", 3, tensor_count):
        raise ValueError("The converted GGUF does not contain all PEFT tensors")


def convert_adapter(adapter: Path, config: Path, output: Path) -> None:
    with tempfile.TemporaryDirectory() as metadata_dir:
        # The converter indexes files under --base. It only needs config.json for LoRA.
        shutil.copyfile(config, Path(metadata_dir) / "config.json")
        subprocess.run(
            [
                sys.executable,
                str(LLAMA_SOURCE / "convert_lora_to_gguf.py"),
                "--base",
                metadata_dir,
                "--outtype",
                "f16",
                "--outfile",
                str(output),
                str(adapter),
            ],
            check=True,
            timeout=180,
        )


@app.function(image=export_image, volumes={str(STORAGE): volume}, cpu=2, memory=4096, timeout=300, max_containers=1)
def export_adapter(adapter_path: str) -> dict:
    folder = require_run_path(adapter_path)
    weights = folder / "adapter_model.safetensors"
    config = folder / "adapter_config.json"
    peft = json.loads(config.read_text())
    if (
        peft.get("peft_type") != "LORA"
        or peft.get("bias", "none") != "none"
        or any(peft.get(key) for key in ("use_dora", "use_rslora", "modules_to_save", "lora_bias", "alpha_pattern"))
    ):
        raise ValueError("The GGUF export supports a standard LoRA with one alpha and no extra trainable weights")
    tensor_count = count_attention_weights(weights)
    weights_sha256 = file_sha256(weights)
    config_sha256 = file_sha256(config)
    tag = hashlib.sha256(f"{weights_sha256}:{config_sha256}:{MODEL_REVISION}".encode()).hexdigest()[:16]
    output = folder / f"lora-{LLAMA_BUILD}-{tag}.f16.gguf"
    if output.is_file():
        verify_adapter_gguf(output, tensor_count)
    else:
        with tempfile.TemporaryDirectory(dir=folder) as temp_dir:
            staging = Path(temp_dir) / "lora.f16.gguf"
            convert_adapter(folder, BASE_CONFIG, staging)
            verify_adapter_gguf(staging, tensor_count)
            staging.replace(output)
        volume.commit()
    return {
        "file": str(output.relative_to(STORAGE.resolve())),
        "sha256": file_sha256(output),
        "bytes": output.stat().st_size,
        "peft_weights_sha256": weights_sha256,
        "peft_config_sha256": config_sha256,
        "rank": peft["r"],
        "alpha": peft["lora_alpha"],
        "tensors": tensor_count,
    }


@app.function(
    image=eval_image,
    volumes={str(STORAGE): volume},
    gpu=GPU,
    cpu=4,
    memory=24_576,
    timeout=30 * 60,
    scaledown_window=2,
)
def score_adapter(adapter_path: str, suite: str, suites: dict[str, list[Task]], seed: int, compare_base: bool) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    adapter = require_run_path(adapter_path)
    base_bytes = BASE.stat().st_size
    if base_bytes != BASE_BYTES:
        raise ValueError("The private GGUF differs in size from the paired baseline")
    adapter_bytes = adapter.stat().st_size
    if not 0 < adapter_bytes <= DEPLOYMENT_BYTES - base_bytes:
        raise ValueError("The GGUF adapter must fit beside the base within 21 GB")
    report = {
        "llama_build": LLAMA_BUILD,
        "llama_revision": LLAMA_REVISION,
        "gpu": GPU,
        "llama_devices": cuda_devices(),
        "context": CONTEXT,
        "suite": suite,
        "seed": seed,
        "base_file": BASE.name,
        "base_weight_bytes": base_bytes,
        "adapter_weight_bytes": adapter_bytes,
        "combined_weight_bytes": base_bytes + adapter_bytes,
    }
    reports = {name: {} for name in suites}
    limit = max(len(cases) for cases in suites.values())
    with tempfile.TemporaryDirectory(prefix="qwen4-eval-") as directory:
        local_base = Path(directory) / BASE.name
        if shutil.disk_usage(directory).free < base_bytes:
            raise OSError("Insufficient local scratch to stage the GGUF for paired scoring")
        logger.info("Staging the pinned GGUF on inference-node scratch")
        started = time.perf_counter()
        shutil.copyfile(BASE, local_base)
        if local_base.stat().st_size != base_bytes:
            raise OSError("The staged GGUF copy is incomplete")
        report["stage_seconds"] = time.perf_counter() - started
        if compare_base:
            logger.info("Scoring the base model on %s", ", ".join(suites))
            base_load, base_scores = evaluate_checkpoint(local_base, seed, limit, suites)
            for name, scores in base_scores.items():
                reports[name]["base"] = {"load_seconds": base_load, **scores}
        logger.info("Scoring the base with LoRA on %s", ", ".join(suites))
        lora_load, lora_scores = evaluate_checkpoint(local_base, seed, limit, suites, adapter=adapter)
        for name, scores in lora_scores.items():
            reports[name]["adapted"] = {"load_seconds": lora_load, "adapter_scale": 1, **scores}
    report["suites"] = reports
    if len(reports) == 1:
        report.update(reports[suite])
    return report


def suite_cases(suite: str) -> list[Task]:
    if suite == "smoke":
        return tasks()[:1]
    from tool_data import confirmation_tasks, dev_tasks, fresh_tasks  # noqa: PLC0415 - optional for a load smoke

    sources = {"dev": dev_tasks, "fresh": fresh_tasks, "confirmation": confirmation_tasks}
    if suite not in sources:
        raise ValueError("Choose smoke, dev, fresh or confirmation")
    cases = sources[suite]()
    if suite in ("fresh", "confirmation") and len(cases) != 40:
        raise ValueError(f"{suite} must score all 40 held-out tasks")
    return cases


@app.local_entrypoint()
def main(
    adapter_path: str, suite: str = "smoke", seed: int = 42, output: str = "", adapter_only: bool = False
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if adapter_only and suite != "dev":
        raise ValueError("Adapter-only scoring is for checkpoint selection on the development suite")
    names = ("fresh", "confirmation") if suite == "heldout" else (suite,)
    suites = {name: suite_cases(name) for name in names}
    destination = Path(output) if output else Path(tempfile.mkdtemp(prefix="halo-qwen4-lora-")) / f"{suite}.json"
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    exported = export_adapter.remote(adapter_path)
    report = score_adapter.remote(exported["file"], suite, suites, seed, suite != "smoke" and not adapter_only)
    report["adapter"] = exported
    with destination.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    for name, scores in report["suites"].items():
        for arm, score in scores.items():
            logger.info(
                "%s (%s)  %d/%d tool sequences, %d/%d exact answers",
                arm,
                name,
                score["tool_successes"],
                score["tasks"],
                score["task_successes"],
                score["tasks"],
            )
    logger.info("%.3f GB combined. Results in %s", report["combined_weight_bytes"] / 1e9, destination)
