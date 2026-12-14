"""Offline GRPO from the frozen joint +96 initialization and mixed-rank export."""

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import yaml
from huggingface_hub import snapshot_download
from prepare_round7 import D, checked_file, rebuild
from safetensors.torch import load_file, save_file

REPO = "Qwen/Qwen4-35B-A3B"
REV = "849378c8db0d4537b7c6731738147378729d8920"
INDEXED = re.compile(r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.lora_(A|B)\.weight$")
TENSOR = "adapter_model.safetensors"
CONFIG = "adapter_config.json"


def parent(local):

    cfg = json.loads(checked_file("model/joint96/" + CONFIG, local).read_text())
    if cfg["r"] != 16 or cfg["lora_alpha"] != 32:
        raise ValueError("Incorrect joint +96 initialization")
    pairs = {}
    for name, tensor in load_file(str(checked_file("model/joint96/" + TENSOR, local)), device="cpu").items():
        m = INDEXED.search(name)
        if not m:
            raise ValueError(name)
        pairs.setdefault((int(m[1]), m[2]), {})[m[3]] = (name, tensor)
    if len(pairs) != 40 or any(set(pair) != {"A", "B"} for pair in pairs.values()):
        raise ValueError("Incomplete parent")
    return cfg, pairs


def merge(snapshot, dest, pairs):
    """Apply the parent's 40 updates in float32, casting each result back to the original dtype."""
    dest.mkdir()
    mapping = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    updates = {}
    for layer, proj in sorted(pairs):
        suffix = f"layers.{layer}.self_attn.{proj}.weight"
        (key,) = [name for name in mapping if name.endswith(suffix) and "mtp" not in name]
        updates.setdefault(mapping[key], []).append((key, pairs[layer, proj]))
    for f in snapshot.iterdir():
        if f.name not in updates:
            os.symlink(f.resolve(), dest / f.name)
    for shard, entries in sorted(updates.items()):
        weights = load_file(str(snapshot / shard), device="cpu")
        for key, pair in entries:
            w = weights[key]
            delta = pair["B"][1].float() @ pair["A"][1].float()
            weights[key] = (w.float() + 2.0 * delta).to(w.dtype)
        save_file(weights, str(dest / shard), metadata={"format": "pt"})
        del weights


def compose(cfg, pairs, step, out):
    """Concatenate indexed updates and rescale the separate rank-8 linear attention factors."""
    tensors = load_file(str(step / TENSOR), device="cpu")
    step_config = json.loads((step / CONFIG).read_text())
    if len(tensors) != 140 or step_config["r"] != 8 or step_config["lora_alpha"] != 16:
        raise ValueError("Expected the 70-module rank-8 GRPO delta")
    joined = {}
    for name, tensor in tensors.items():
        match = INDEXED.search(name)
        if match:
            side = match[3]
            key, old = pairs[int(match[1]), match[2]][side]
            new = torch.cat([old.float(), tensor.float()], dim=0 if side == "A" else 1)
        elif ".linear_attn.out_proj.lora_" in name:
            key = name
            new = tensor.float() / 3.0 if name.endswith("lora_B.weight") else tensor
        else:
            raise ValueError(name)
        joined[key] = new.to(torch.bfloat16).contiguous()
    if len(joined) != 140 or sum(bool(INDEXED.search(k)) for k in joined) != 80:
        raise ValueError("Expected 40 indexed and 30 linear pairs")
    out.mkdir()
    save_file(joined, str(out / TENSOR))
    composed = {
        **cfg,
        "r": 24,
        "lora_alpha": 48,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "out_proj"],
    }
    (out / CONFIG).write_text(json.dumps(composed, indent=2) + "\n")


def configuration(root):
    cfg = yaml.safe_load((D / "qwen4_joint40_opsd_grpo.yaml").read_text())
    return {
        **cfg,
        "model_name_or_path": str(root / "merged"),
        "dataset": [str(root / "train_joint40_587.jsonl")],
        "output_dir": str(root / "halo"),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="Fresh directory on a large scratch disk")
    p.add_argument("--local", type=Path, help="Optional mirror with model/ and dataset/ subdirectories")
    p.add_argument(
        "--prepare-only",
        action="store_true",
        help="Verify and rebuild data, config and mixed-rank export using the saved delta",
    )
    p.add_argument(
        "--converter", type=Path, help="Optional b13004 convert_lora_to_gguf.py in a compatible environment"
    )
    args = p.parse_args()
    if args.out:
        root = args.out.resolve()
        root.mkdir(parents=True)
    else:
        root = Path(tempfile.mkdtemp(prefix="halo-joint40-"))
    logging.basicConfig(level=logging.INFO)
    logging.info("Writing training artifacts to %s", root)
    cfg, pairs = parent(args.local)
    (root / "train_joint40_587.jsonl").write_bytes(rebuild(args.local))
    recipe = root / "offline_grpo_joint40.yaml"
    recipe.write_text(yaml.safe_dump(configuration(root), sort_keys=False))
    if args.prepare_only:
        step = root / "saved"
        step.mkdir()
        for name in (CONFIG, TENSOR):
            (step / name).symlink_to(checked_file("model/step70/" + name, args.local))
    else:
        snapshot = Path(
            snapshot_download(
                REPO,
                revision=REV,
                token=False,
                allow_patterns=[
                    "config.json",
                    "generation_config.json",
                    "model.safetensors.index.json",
                    "model-*.safetensors",
                    "tokenizer-compat/*",
                ],
            )
        )
        merge(snapshot, root / "merged", pairs)
        subprocess.run(
            [sys.executable, "-B", "-u", "scripts/training/grpo/offline.py", str(recipe)], check=True, cwd=D.parents[1]
        )
        step = root / "halo/checkpoint-70"
    out = root / "step70-exact-joint40"
    compose(cfg, pairs, step, out)
    if args.prepare_only:
        ref = load_file(str(checked_file("model/composed/" + TENSOR, args.local)))
        got = load_file(str(out / TENSOR))
        if ref.keys() != got.keys() or any(not ref[k].equal(got[k]) for k in ref):
            raise ValueError("Composition differs from the measured checkpoint")
        logging.info("All 140 composed tensors match the frozen checkpoint")
    if args.converter:
        config = Path(snapshot_download(REPO, revision=REV, token=False, allow_patterns=["config.json"]))
        subprocess.run(
            [
                sys.executable,
                str(args.converter),
                "--base",
                str(config),
                "--outtype",
                "f16",
                "--outfile",
                str(root / "joint40-step70.f16.gguf"),
                str(out),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
