"""Stage the pinned Qwen 4 checkpoint and run its Halo tool-use LoRA."""

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal
from tool_lora_checkpoints import REFINED, STEP_52, AdapterCheckpoint

MODEL_ID = "Qwen/Qwen4-35B-A3B"
REVISION = "849378c8db0d4537b7c6731738147378729d8920"
STORAGE = Path("/mnt/qwen4")
SNAPSHOT = STORAGE / "qwen4-hf" / REVISION
WORKSPACE = Path("/workspace")
PROJECT = Path("competition/qwen4")
BACKPORT = Path("halo/models/upstream/qwen4_moe")
LOADER_TEST = Path("tests/cpu/models/test_qwen4_moe_text_loading.py")
PLE_TEST = Path("tests/cpu/models/test_qwen4_moe_ple_q1_0.py")
HALO_IMAGE = "public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c"
GPU = "B200"
RUNS = STORAGE / "qwen4-tool-lora"
DATA_RECIPES = {
    "original": ("tool_data.py", None),
    "refine": ("tool_refine_data.py", STEP_52),
    "precision": ("tool_precision_data.py", REFINED),
}
SNAPSHOT_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "model-*.safetensors",
    "tokenizer-compat/tokenizer_config.json",
    "tokenizer-compat/tokenizer.json",
    "tokenizer-compat/chat_template.jinja",
)

app = modal.App("halo-qwen4-tool-lora")
volume = modal.Volume.from_name("halo-qwen4-experiments")
download_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface-hub==1.27.0")
    .env({"HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_XET_HIGH_PERFORMANCE": "1"})
)
halo_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "PYTHONPATH": str(WORKSPACE),
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)
if modal.is_local():
    repository = Path(__file__).resolve().parents[2]
    download_image = download_image.add_local_python_source("tool_lora_checkpoints")
    halo_image = halo_image.add_local_python_source("tool_lora_checkpoints")
    halo_image = halo_image.add_local_dir(repository / BACKPORT, str(WORKSPACE / BACKPORT), ignore=["__pycache__/"])
    halo_image = halo_image.add_local_file(repository / LOADER_TEST, str(WORKSPACE / LOADER_TEST))
    halo_image = halo_image.add_local_file(repository / PLE_TEST, str(WORKSPACE / PLE_TEST))
    training_image = halo_image.add_local_dir(repository / PROJECT, str(WORKSPACE / PROJECT), ignore=["__pycache__/"])
else:
    training_image = halo_image


@app.function(image=halo_image, cpu=4, memory=8192, timeout=15 * 60)
def check_loader() -> None:
    subprocess.run(
        ["python", "-c", "from importlib.metadata import version; print(version('transformers'))"],
        cwd=WORKSPACE,
        check=True,
    )
    subprocess.run(["python", "-m", "pytest", "-q", str(LOADER_TEST), str(PLE_TEST)], cwd=WORKSPACE, check=True)


@app.function(
    image=download_image,
    volumes={str(STORAGE): volume},
    cpu=8,
    memory=16384,
    timeout=45 * 60,
    max_containers=1,
)
def stage_checkpoint() -> dict:
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - only the download image has this dependency

    marker = SNAPSHOT / ".staged.json"
    if marker.exists():
        report = json.loads(marker.read_text())
        for name, size in report["files"].items():
            if (SNAPSHOT / name).stat().st_size != size:
                raise ValueError(f"Staged checkpoint size changed for {name}")
        return report

    required = 120_000_000_000
    if shutil.disk_usage(STORAGE).free < required:
        raise OSError(f"Need {required} free bytes on {STORAGE}")

    snapshot_download(
        MODEL_ID,
        revision=REVISION,
        allow_patterns=SNAPSHOT_FILES,
        local_dir=SNAPSHOT,
        max_workers=6,
        token=False,
    )
    index = json.loads((SNAPSHOT / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    files = {name: (SNAPSHOT / name).stat().st_size for name in shards}
    if sum(files.values()) < index["metadata"]["total_size"]:
        raise ValueError("Downloaded shards do not cover the checkpoint index")
    report = {"model": MODEL_ID, "revision": REVISION, "files": files, "bytes": sum(files.values())}
    marker.write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    return report


def checkpoint_text_view(snapshot: Path, destination: Path, *, ple_q1_0: bool = False) -> None:
    """Expose the released text tower and its compatible tokenizer without rewriting any weights."""
    config = json.loads((snapshot / "config.json").read_text())
    if config.get("model_type") != "qwen4_moe" or config["text_config"]["model_type"] != "qwen4_moe_text":
        raise ValueError("Expected the pinned Qwen 4 MoE checkpoint")
    text_config = {**config["text_config"], "architectures": ["Qwen4MoeForCausalLM"], "use_cache": False}
    if ple_q1_0:
        text_config["ple_q1_0"] = True
    (destination / "config.json").write_text(json.dumps(text_config, indent=2) + "\n")
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    files = {
        snapshot / name
        for name in {"model.safetensors.index.json", "generation_config.json", *index["weight_map"].values()}
    }
    files.update((snapshot / "tokenizer-compat").glob("*"))
    for source in sorted(files):
        if source.is_file():
            (destination / source.name).symlink_to(source)
    required = {
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
        *index["weight_map"].values(),
    }
    missing = sorted(name for name in required if not (destination / name).is_file())
    if missing:
        raise FileNotFoundError(f"Incomplete Qwen 4 text view: {missing}")


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def stage_adapter(parent: AdapterCheckpoint, destination: Path, settings: dict) -> None:
    """Initialize a new Halo run with the pinned adapter and a fresh trainer state."""
    # Transformers is available inside the training image.
    from transformers.trainer_callback import TrainerControl, TrainerState  # noqa: PLC0415

    destination.mkdir(exist_ok=False)
    for filename, digest in (
        ("adapter_config.json", parent.config_sha256),
        ("adapter_model.safetensors", parent.weights_sha256),
    ):
        target = destination / filename
        shutil.copyfile(STORAGE / parent.directory / filename, target)
        if sha256_file(target) != digest:
            raise ValueError(f"Parent checkpoint checksum differs for {filename} in {parent.directory}")
    # An explicit Halo resume uses this marker to accept the adapter-only initialization.
    state = TrainerState(
        train_batch_size=settings["per_device_train_batch_size"],
        logging_steps=settings["logging_steps"],
        save_steps=settings["save_steps"],
        stateful_callbacks=[TrainerControl()],
    )
    state.save_to_json(str(destination / "trainer_state.json"))


@app.function(
    image=training_image,
    gpu=GPU,
    cpu=8,
    memory=139264,
    volumes={str(STORAGE): volume},
    timeout=75 * 60,
    max_containers=1,
    scaledown_window=2,
)
def train_lora(
    run_name: str,
    steps: int,
    gradient_accumulation: int,
    row_limit: int | None,
    learning_rate: float,
    include_identifier_examples: bool = False,
    data_recipe: str = "original",
    ple_q1_0: bool = False,
) -> dict:
    import torch  # noqa: PLC0415
    import yaml  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415 - uses the dependencies from the official training image

    data_script, parent = DATA_RECIPES[data_recipe]
    if parent is not None and include_identifier_examples:
        raise ValueError("Choose one tool training corpus")
    if not (SNAPSHOT / ".staged.json").is_file():
        raise FileNotFoundError("Run stage before starting training")
    run_path = RUNS / run_name
    run_path.mkdir(parents=True, exist_ok=False)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"], check=True)
    subprocess.run(["df", "-h", str(STORAGE), "/tmp"], check=True)
    subprocess.run(["free", "-h"], check=True)

    project = WORKSPACE / PROJECT
    dataset = run_path / "train.jsonl"
    dataset_command = ["python", str(project / data_script), "--output", str(dataset)]
    if row_limit is not None:
        dataset_command.extend(("--limit", str(row_limit)))
    if include_identifier_examples:
        dataset_command.append("--include-identifier-examples")
    subprocess.run(dataset_command, check=True, cwd=WORKSPACE)
    with dataset.open() as rows:
        dataset_rows = sum(1 for _ in rows)

    started = time.perf_counter()
    output = run_path / "halo"
    launch_config = run_path / "sft.yaml"
    initialization = run_path / "initial-adapter"
    with tempfile.TemporaryDirectory(prefix="qwen4-text-") as model_dir:
        checkpoint_text_view(SNAPSHOT, Path(model_dir), ple_q1_0=ple_q1_0)
        settings = yaml.safe_load((project / "qwen4_tool_sft.yaml").read_text())
        settings.update(
            model_name_or_path=model_dir,
            dataset=[str(dataset)],
            output_dir=str(output),
            max_steps=steps,
            save_steps=max(1, steps // 2),
            save_total_limit=1 if steps == 1 else 2,
            gradient_accumulation_steps=gradient_accumulation,
            learning_rate=learning_rate,
        )
        if parent is not None:
            stage_adapter(parent, initialization, settings)
            settings["resume_from_checkpoint"] = str(initialization)
        launch_config.write_text(yaml.safe_dump(settings, sort_keys=False))
        command = ["python", "-u", str(project / "qwen4_sft.py"), str(launch_config)]
        timeout = 25 * 60 if steps == 1 else 69 * 60
        try:
            subprocess.run(command, cwd=WORKSPACE, check=True, timeout=timeout)
        finally:
            volume.commit()

    adapter = output / f"checkpoint-{steps}"
    state = json.loads((adapter / "trainer_state.json").read_text())
    if state["global_step"] != steps:
        raise RuntimeError(f"Halo saved step {state['global_step']} instead of {steps}")
    adapter_file = adapter / "adapter_model.safetensors"
    adapter_sha256 = sha256_file(adapter_file)
    if parent is not None:
        run_log = (output / "log/run.log").read_text(errors="replace")
        restored = "initial-adapter/adapter_model.safetensors (0 expert + 80 attention tensors)"
        if not any("Restored adapters from " in line and restored in line for line in run_log.splitlines()):
            raise RuntimeError("Halo did not report restoring all 80 tensors from the parent adapter")
        if adapter_sha256 == parent.weights_sha256:
            raise RuntimeError("The continued adapter is byte-identical to its initialization")
    with safe_open(adapter_file, framework="pt", device="cpu") as weights:
        keys = list(weights.keys())
        if len(keys) != 80 or any(".self_attn." not in key for key in keys):
            raise ValueError("Expected A and B matrices for the 40 full-attention projections")
        if not all(torch.isfinite(weights.get_tensor(key)).all() for key in keys):
            raise ValueError("The LoRA export contains non-finite weights")
        if not any(weights.get_tensor(key).count_nonzero() for key in keys if ".lora_B." in key):
            raise ValueError("Halo did not update the LoRA weights")
    retained_adapters = []
    for adapter_metadata in sorted(output.glob("checkpoint-*/adapter_config.json")):
        adapter_config = json.loads(adapter_metadata.read_text())
        adapter_config.update(base_model_name_or_path=MODEL_ID, revision=REVISION)
        adapter_metadata.write_text(json.dumps(adapter_config, indent=2) + "\n")
        retained_adapters.append(str(adapter_metadata.parent.relative_to(STORAGE)))
    result = {
        "model": MODEL_ID,
        "revision": REVISION,
        "image": HALO_IMAGE,
        "gpu": GPU,
        "steps": steps,
        "learning_rate": learning_rate,
        "data_recipe": data_recipe,
        "dataset_rows": dataset_rows,
        "dataset_sha256": sha256_file(dataset),
        "include_identifier_examples": include_identifier_examples,
        "initialized_from": parent.directory if parent is not None else None,
        "initial_adapter_sha256": parent.weights_sha256 if parent is not None else None,
        "ple_q1_0": ple_q1_0,
        "elapsed_seconds": time.perf_counter() - started,
        "peft_path": str(adapter.relative_to(STORAGE)),
        "peft_bytes": adapter_file.stat().st_size,
        "peft_sha256": adapter_sha256,
        "retained_adapters": retained_adapters,
        "logged_steps": state["log_history"],
    }
    (run_path / "training_result.json").write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    return result


@app.local_entrypoint()
def stage() -> None:
    sys.stdout.write(json.dumps(stage_checkpoint.remote(), indent=2) + "\n")


@app.local_entrypoint()
def preflight() -> None:
    check_loader.remote()


def validate_training_request(run_name: str, steps: int, learning_rate: float, output: str) -> None:
    if (
        not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", run_name)
        or not 1 <= steps <= 300
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("Use a lowercase run name, 1–300 steps, and a positive learning rate")
    if output and Path(output).exists():
        raise FileExistsError(output)


def write_training_report(report: dict, output: str) -> None:
    encoded = json.dumps(report, indent=2) + "\n"
    sys.stdout.write(encoded)
    if output:
        with Path(output).open("x") as destination:
            destination.write(encoded)


@app.local_entrypoint()
def train(
    run_name: str,
    steps: int = 1,
    learning_rate: float = 0.0001,
    output: str = "",
    include_identifier_examples: bool = False,
) -> None:
    validate_training_request(run_name, steps, learning_rate, output)
    if steps == 1:
        if learning_rate != 0.0001:
            raise ValueError("Use the smoke test learning rate so the first update is reproducible")
        report = train_lora.remote(run_name, steps, 1, 8, learning_rate, include_identifier_examples)
    else:
        report = train_lora.remote(run_name, steps, 4, None, learning_rate, include_identifier_examples)
    write_training_report(report, output)


def run_continuation(
    run_name: str, steps: int, learning_rate: float, ple_q1_0: bool, output: str, data_recipe: str
) -> None:
    validate_training_request(run_name, steps, learning_rate, output)
    report = train_lora.remote(
        run_name,
        steps,
        1 if steps == 1 else 4,
        8 if steps == 1 else None,
        learning_rate,
        data_recipe=data_recipe,
        ple_q1_0=ple_q1_0,
    )
    write_training_report(report, output)


@app.local_entrypoint()
def refine(
    run_name: str,
    steps: int = 48,
    learning_rate: float = 0.00003,
    ple_q1_0: bool = False,
    output: str = "",
) -> None:
    run_continuation(run_name, steps, learning_rate, ple_q1_0, output, "refine")


@app.local_entrypoint()
def precision(run_name: str, steps: int = 112, learning_rate: float = 0.00003, output: str = "") -> None:
    run_continuation(run_name, steps, learning_rate, True, output, "precision")
