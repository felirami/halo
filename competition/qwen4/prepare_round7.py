"""Rebuild the exact Halo training mixture from the released scored source groups."""

import argparse
import hashlib
import json
from pathlib import Path
from random import Random

from huggingface_hub import hf_hub_download

D = Path(__file__).resolve().parent
LOCK = json.loads((D / "round7.json").read_text())
SOURCES = ("sources/train_grpo.jsonl", "sources/train_grpo_v3_balanced.jsonl")


def checked_file(name, local=None):
    pins = json.loads((D / "training_files.json").read_text())
    kind, file = name.split("/", 1)
    path = (
        local / name
        if local
        else Path(hf_hub_download(LOCK["dataset" if kind == "dataset" else "repo"], file, repo_type=kind, token=False))
    )
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != pins[name]["sha256"]:
            raise ValueError(f"Unexpected file {name}")
    return path.resolve()


def combine(rd1, rd3):
    facts = [row for row in rd3 if row["task_id"].startswith("fact3_")]
    sessions = [row for row in rd3 if row["task_id"].startswith("gwc3_")]
    combined = rd1 + sessions + facts + [{**r, "task_id": r["task_id"] + "_dup"} for r in facts]
    Random(42).shuffle(combined)
    return [
        {
            "task_id": r["task_id"],
            "prompt": r["prompt"],
            "completions": r["completions"],
            "rewards": [float(x) for x in r["rewards"]],
            "tools": r.get("tools"),
            "reasoning_effort": r.get("reasoning_effort", "off"),
        }
        for r in combined
    ]


def rebuild(local=None):
    def load(file):
        return [
            json.loads(line)
            for line in checked_file("dataset/" + file, local).read_text().splitlines()
            if line.strip()
        ]

    result = combine(*map(load, SOURCES))
    if len(result) != 587 or len({row["task_id"] for row in result}) != 587:
        raise ValueError("Group count or task ID collision")
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in result).encode()
    if checked_file("dataset/train_joint40_587.jsonl", local).read_bytes() != raw:
        raise ValueError("The rebuilt training mixture differs from the experiment")
    return raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="Optional local mirror with model/ and dataset/ subdirectories")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = rebuild(args.local)
    with args.out.open("xb") as f:
        f.write(raw)
