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
BF16_EXPERTS = Variant(
    ENGRAM.repo,
    ENGRAM.revision,
    (
        ("BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf", 36_113_704_416),
        ("BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf", 35_736_365_888),
    ),
)
STORAGE = Path("/mnt/qwen4")
CANDIDATE = STORAGE / "qwen4-iq2-q1_0-ple-v1.gguf"
EXPERT_TARGETS = {"expert21": 21_270_000_000, "expert12": 12_000_000_000}
CANDIDATES = {"q1-ple": CANDIDATE, **{label: STORAGE / f"qwen4-q1-ple-{label}-v1.gguf" for label in EXPERT_TARGETS}}
GGUF_SOURCE = "gguf @ https://github.com/ggml-org/llama.cpp/archive/a105b192467c08611c1a00aec4f322bb947275ee.tar.gz#subdirectory=gguf-py"
volume = modal.Volume.from_name("halo-qwen4-experiments", create_if_missing=True, version=2)
app = modal.App("halo-qwen4-table-quantization")
build_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface-hub==1.27.0", GGUF_SOURCE)
    .env({"HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"})
    .add_local_python_source("modal_baseline", "tool_eval", "repack_ple", "repack_experts")
)
eval_image = server_image.add_local_python_source("modal_baseline")


def cached_build(checkpoint: Path) -> dict | None:
    report_path = checkpoint.with_suffix(".json")
    if checkpoint.is_file() and report_path.is_file():
        report = json.loads(report_path.read_text())
        if checkpoint.stat().st_size == report["candidate_bytes"]:
            return report
    return None


def store_checkpoint(source: Path, checkpoint: Path, report: dict, started: float) -> dict:
    report_path = checkpoint.with_suffix(".json")
    with tempfile.TemporaryDirectory(dir=STORAGE) as staging:
        staged_checkpoint = Path(staging) / checkpoint.name
        shutil.copyfile(source, staged_checkpoint)
        report = {
            **report,
            "build_seconds": time.perf_counter() - started,
            "volume": "halo-qwen4-experiments",
            "file": checkpoint.name,
        }
        staged_report = Path(staging) / report_path.name
        staged_report.write_text(json.dumps(report, indent=2) + "\n")
        staged_checkpoint.replace(checkpoint)
        staged_report.replace(report_path)
    volume.commit()
    return report


@app.function(
    image=build_image, volumes={str(STORAGE): volume}, cpu=6, memory=16_384, timeout=30 * 60, max_containers=1
)
def build_candidate() -> dict:
    cached = cached_build(CANDIDATE)
    if cached is not None:
        return cached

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
        }
        return store_checkpoint(candidate, CANDIDATE, report, started)


@app.function(
    image=build_image, volumes={str(STORAGE): volume}, cpu=8, memory=24_576, timeout=45 * 60, max_containers=1
)
def build_expert_candidates() -> dict[str, dict]:
    if cached_build(CANDIDATE) is None:
        raise FileNotFoundError("Build the Q1_0 table candidate before reallocating expert precision")
    reports = {}
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        shards = []
        for label, target in EXPERT_TARGETS.items():
            checkpoint = CANDIDATES[label]
            cached = cached_build(checkpoint)
            if cached is not None:
                reports[label] = cached
                continue
            started = time.perf_counter()
            if not shards:
                download(BF16_EXPERTS, directory)
                shards = [directory / name for name, _ in BF16_EXPERTS.files]
            output = directory / checkpoint.name
            result = subprocess.check_output(
                [sys.executable, "-m", "repack_experts", str(CANDIDATE), str(output), str(target), *map(str, shards)],
                text=True,
                timeout=24 * 60,
            )
            report = {**json.loads(result), "bf16_repo": BF16_EXPERTS.repo, "bf16_revision": BF16_EXPERTS.revision}
            reports[label] = store_checkpoint(output, checkpoint, report, started)
            sys.stdout.write(f"Stored {checkpoint.name} at {report['candidate_bytes'] / 1e9:.3f} GB\n")
            sys.stdout.flush()
    return reports


@app.function(image=eval_image, volumes={str(STORAGE): volume}, gpu=GPU, cpu=4, memory=24_576, timeout=30 * 60)
def compare_variant(label: str, seed: int, limit: int) -> dict:
    devices = cuda_devices()
    with tempfile.TemporaryDirectory() as scratch:
        started = time.perf_counter()
        checkpoint = CANDIDATES[label] if label in CANDIDATES else download(VARIANTS[label], Path(scratch))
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


def compare_models(destination: Path, labels: tuple[str, ...], seed: int, limit: int) -> None:
    for label in labels:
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


@app.local_entrypoint()
def main(seed: int = 42, limit: int = 40, output: str = "", experts: bool = False) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not 1 <= limit <= min(len(tasks()), len(holdout_tasks())):
        raise ValueError("Choose between 1 and 40 cases per suite")
    destination = Path(output) if output else Path(tempfile.mkdtemp(prefix="halo-qwen4-quantization-"))
    destination.mkdir(parents=True, exist_ok=True)
    if experts:
        for label, report in build_expert_candidates.remote().items():
            save_result(destination / f"{label}-build.json", report)
            logger.info("Built and verified %.3f GB GGUF: %s", report["candidate_bytes"] / 1e9, report["file"])
        compare_models(destination, tuple(EXPERT_TARGETS), seed, limit)
    else:
        report = build_candidate.remote()
        save_result(destination / "build.json", report)
        logger.info("Built and verified %.3f GB GGUF: %s", report["candidate_bytes"] / 1e9, report["file"])
        compare_models(destination, ("q1-ple", "iq2"), seed, limit)
