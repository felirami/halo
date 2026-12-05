"""Build a Q1_0 table variant and compare it with AtomicChat IQ2 on Modal."""

import json
import logging
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal
from modal_baseline import CONTEXT, GPU, LLAMA_BUILD, VARIANTS, Variant, cuda_devices, download, evaluate_checkpoint
from modal_baseline import image as server_image
from tool_eval import holdout_tasks, tasks

logger = logging.getLogger(__name__)
ENGRAM = Variant(
    "unsloth/Qwen4-35B-A3B-GGUF",
    "85a51187d937d87d799be9a10fa30732ee31432c",
    (("engram/Qwen4-35B-A3B-engram-BF16.gguf_file", 40_960_917_696),),
)
STORAGE = Path("/mnt/qwen4")
CANDIDATE = STORAGE / "qwen4-iq2-q1_0-ple-v1.gguf"
BUILD_REPORT = CANDIDATE.with_suffix(".json")
GGUF_SOURCE = "gguf @ https://github.com/ggml-org/llama.cpp/archive/a105b192467c08611c1a00aec4f322bb947275ee.tar.gz#subdirectory=gguf-py"
volume = modal.Volume.from_name("halo-qwen4-experiments", create_if_missing=True, version=2)
app = modal.App("halo-qwen4-table-quantization")
build_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface-hub==1.27.0", GGUF_SOURCE)
    .env({"HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"})
    .add_local_python_source("modal_baseline", "tool_eval", "repack_ple")
)
eval_image = server_image.add_local_python_source("modal_baseline")


@app.function(
    image=build_image, volumes={str(STORAGE): volume}, cpu=6, memory=16_384, timeout=30 * 60, max_containers=1
)
def build_candidate() -> dict:
    if CANDIDATE.is_file() and BUILD_REPORT.is_file():
        report = json.loads(BUILD_REPORT.read_text())
        if CANDIDATE.stat().st_size == report["candidate_bytes"]:
            return report

    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        original = download(VARIANTS["iq2"], directory)
        engram = download(ENGRAM, directory)
        candidate = directory / CANDIDATE.name
        result = subprocess.check_output(
            [sys.executable, "-m", "repack_ple", str(original), str(engram), str(candidate)],
            text=True,
            timeout=20 * 60,
        )
        report = {
            **json.loads(result),
            "base_repo": VARIANTS["iq2"].repo,
            "base_revision": VARIANTS["iq2"].revision,
            "engram_repo": ENGRAM.repo,
            "engram_revision": ENGRAM.revision,
            "volume": "halo-qwen4-experiments",
            "file": CANDIDATE.name,
        }
        with tempfile.TemporaryDirectory(dir=STORAGE) as staging:
            staged_checkpoint = Path(staging) / CANDIDATE.name
            shutil.copyfile(candidate, staged_checkpoint)
            report["build_seconds"] = time.perf_counter() - started
            staged_report = Path(staging) / BUILD_REPORT.name
            staged_report.write_text(json.dumps(report, indent=2) + "\n")
            staged_checkpoint.replace(CANDIDATE)
            staged_report.replace(BUILD_REPORT)
        volume.commit()
    return report


@app.function(image=eval_image, volumes={str(STORAGE): volume}, gpu=GPU, cpu=4, memory=24_576, timeout=30 * 60)
def compare_variant(label: str, seed: int, limit: int) -> dict:
    devices = cuda_devices()
    with tempfile.TemporaryDirectory() as scratch:
        started = time.perf_counter()
        checkpoint = CANDIDATE if label == "q1-ple" else download(VARIANTS[label], Path(scratch))
        download_seconds = time.perf_counter() - started
        weight_bytes = checkpoint.stat().st_size
        load_seconds, reports = evaluate_checkpoint(
            checkpoint, seed, limit, {"baseline": tasks(), "holdout": holdout_tasks()}
        )
    return {
        "variant": label,
        "file": checkpoint.name,
        "weight_bytes": weight_bytes,
        "llama_build": LLAMA_BUILD,
        "context": CONTEXT,
        "gpu": GPU,
        "llama_devices": devices,
        "download_seconds": download_seconds,
        "load_seconds": load_seconds,
        "suites": reports,
    }


def save_result(path: Path, report: dict) -> None:
    with path.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")


@app.local_entrypoint()
def main(seed: int = 42, limit: int = 40, output: str = "") -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not 1 <= limit <= min(len(tasks()), len(holdout_tasks())):
        raise ValueError("Choose between 1 and 40 cases per suite")
    destination = Path(output) if output else Path(tempfile.mkdtemp(prefix="halo-qwen4-quantization-"))
    destination.mkdir(parents=True, exist_ok=True)
    report = build_candidate.remote()
    save_result(destination / "build.json", report)
    logger.info("Built and verified %.3f GB GGUF: %s", report["candidate_bytes"] / 1e9, report["file"])
    for label in ("q1-ple", "iq2"):
        report = compare_variant.remote(label, seed, limit)
        save_result(destination / f"{label}-{seed}.json", report)
        for suite, scores in report["suites"].items():
            logger.info(
                "%s (%s): %d/%d tool sequences, %d/%d exact answers",
                label,
                suite,
                scores["tool_successes"],
                scores["tasks"],
                scores["task_successes"],
                scores["tasks"],
            )
