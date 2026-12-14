"""Run the pinned Qwen 4 tool-use comparison on Modal."""

import json
import logging
import subprocess
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass
from io import SEEK_END
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import modal
from tool_eval import Task, run, tasks

logger = logging.getLogger(__name__)

LLAMA_IMAGE = "ghcr.io/ggml-org/llama.cpp@sha256:091da9235dfb3f858649605f6fdc326ec41d8b0babb9ce510acff982b9745087"
LLAMA_BUILD = "b13004"
SERVER = "/app/llama-server"
ENDPOINT = "http://127.0.0.1:8080"
CONTEXT = 4096
GPU = "H100"


@dataclass(frozen=True)
class Variant:
    repo: str
    revision: str
    files: tuple[tuple[str, int], ...]


VARIANTS = {
    "q4": Variant(
        "ggml-org/Qwen4-35B-A3B-GGUF",
        "d41263c4956a3c8eaec6b6f3b7139b0f82fb7f2e",
        (
            ("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", 10_948_032),
            ("Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf", 27_989_660_224),
            ("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf", 4_897_230_240),
        ),
    ),
    "iq2": Variant(
        "AtomicChat/Qwen4-35B-A3B-GGUF",
        "10a32931bc6fe77cd89b8f1bb2cb930dc9c1dd23",
        (("Qwen4-35B-A3B-AD-IQ2-Quality-v2.gguf", 23_393_335_584),),
    ),
    "iq1": Variant(
        "AtomicChat/Qwen4-35B-A3B-GGUF",
        "10a32931bc6fe77cd89b8f1bb2cb930dc9c1dd23",
        (("Qwen4-35B-A3B-AD-IQ1-Quality-v2.gguf", 21_271_187_744),),
    ),
}

app = modal.App("halo-qwen4-baseline")
image = (
    modal.Image.from_registry(LLAMA_IMAGE, add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface-hub==1.27.0")
    .env({"HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"})
    .add_local_python_source("tool_eval")
)


def download(variant: Variant, directory: Path) -> Path:
    subprocess.run(
        [
            "hf",
            "download",
            variant.repo,
            *(name for name, _ in variant.files),
            "--revision",
            variant.revision,
            "--local-dir",
            str(directory),
        ],
        check=True,
        timeout=20 * 60,
    )
    for name, size in variant.files:
        if (directory / name).stat().st_size != size:
            raise RuntimeError(f"Checkpoint size differs from the pinned revision for {name}")
    return directory / variant.files[0][0]


def wait_until_ready(server: subprocess.Popen, timeout: int = 240) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"llama-server exited at startup with code {server.returncode}")
        with suppress(URLError, TimeoutError), urlopen(f"{ENDPOINT}/health", timeout=2) as response:
            if response.status == 200:
                return
        time.sleep(1)
    raise TimeoutError("llama-server did not become ready")


def cuda_devices() -> str:
    devices = subprocess.check_output([SERVER, "--list-devices"], stderr=subprocess.STDOUT, text=True, timeout=30)
    if "CUDA0" not in devices:
        raise RuntimeError(f"Expected a CUDA device from llama-server\n{devices}")
    return devices.strip()


def evaluate_checkpoint(
    checkpoint: Path, seed: int, limit: int, suites: dict[str, list[Task]], *, adapter: Path | None = None
) -> tuple[float, dict[str, dict]]:
    command = [
        SERVER,
        "--model",
        str(checkpoint),
        "--alias",
        "qwen4",
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
        "--ctx-size",
        str(CONTEXT),
        "--parallel",
        "1",
        "--device",
        "CUDA0",
        "--gpu-layers",
        "all",
        "--lazy-mode",
        "off",
        "--jinja",
        "--reasoning",
        "off",
    ]
    if adapter is not None:
        if not adapter.is_file():
            raise FileNotFoundError(adapter)
        command.extend(("--lora", str(adapter)))
    with (
        tempfile.TemporaryFile() as server_log,
        subprocess.Popen(command, stdout=server_log, stderr=subprocess.STDOUT) as server,
    ):
        try:
            started = time.perf_counter()
            wait_until_ready(server)
            load_seconds = time.perf_counter() - started
            if adapter is not None:
                with urlopen(f"{ENDPOINT}/lora-adapters", timeout=5) as response:
                    loaded = json.load(response)
                if len(loaded) != 1 or loaded[0]["path"] != str(adapter) or loaded[0]["scale"] != 1:
                    raise RuntimeError(f"llama-server did not activate the requested adapter at scale 1: {loaded!r}")
            reports = {
                name: run(ENDPOINT, "qwen4", seed, min(limit, len(cases)), cases) for name, cases in suites.items()
            }
        except Exception:
            log_end = server_log.seek(0, SEEK_END)
            server_log.seek(max(0, log_end - 8_192))
            logger.exception("llama-server log tail\n%s", server_log.read().decode(errors="replace"))
            raise
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    return load_seconds, reports


@app.function(image=image, gpu=GPU, cpu=4, memory=24_576, timeout=30 * 60)
def evaluate_variant(label: str, seed: int, limit: int) -> dict:
    variant = VARIANTS[label]
    devices = cuda_devices()
    with tempfile.TemporaryDirectory() as directory_name:
        directory = Path(directory_name)
        started = time.perf_counter()
        checkpoint = download(variant, directory)
        download_seconds = time.perf_counter() - started
        load_seconds, reports = evaluate_checkpoint(checkpoint, seed, limit, {"baseline": tasks()})
    return {
        **reports["baseline"],
        "variant": label,
        "repo": variant.repo,
        "revision": variant.revision,
        "files": dict(variant.files),
        "weight_bytes": sum(size for _, size in variant.files),
        "llama_build": LLAMA_BUILD,
        "context": CONTEXT,
        "gpu": GPU,
        "llama_devices": devices,
        "lazy_mode": "off",
        "download_seconds": download_seconds,
        "load_seconds": load_seconds,
    }


@app.local_entrypoint()
def main(models: str = "iq2,q4,iq1", seed: int = 42, limit: int = 40, output: str = "") -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    labels = models.split(",")
    if set(labels) - VARIANTS.keys() or len(labels) != len(set(labels)):
        raise ValueError("Choose distinct variants from q4, iq2 and iq1")
    if not 1 <= limit <= len(tasks()):
        raise ValueError(f"Expected between 1 and {len(tasks())} tasks")
    destination = Path(output) if output else Path(tempfile.mkdtemp(prefix="halo-qwen4-baseline-"))
    destination.mkdir(parents=True, exist_ok=True)
    paths = {label: destination / f"{label}-{seed}.json" for label in labels}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("The output directory already contains results for this comparison")

    for label in labels:
        report = evaluate_variant.remote(label, seed, limit)
        with paths[label].open("x") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
        logger.info(
            "%s: %d/%d tasks and %d/%d tool sequences. Results: %s",
            label,
            report["task_successes"],
            report["tasks"],
            report["tool_successes"],
            report["tasks"],
            paths[label],
        )
