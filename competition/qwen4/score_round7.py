"""Run the pinned Round 7 tool-use evaluation without credentials or remote logging."""

import argparse
import hashlib
import json
import logging
import os
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from contextlib import contextmanager, suppress
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import round7_runtime as runtime
import tool_eval
from huggingface_hub import hf_hub_download

ARMS = ("base", "compressed", "trained")


def lockfile():
    if zipfile.is_zipfile(sys.argv[0]):
        with zipfile.ZipFile(sys.argv[0]) as z:
            return json.loads(z.read("round7.json"))
    return json.loads(Path(__file__).with_name("round7.json").read_bytes())


def tasks(raw, sha):
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("Unexpected evaluation fixture")
    panels = json.loads(raw)
    if [(name, len(rows)) for name, rows in panels.items()] != [
        ("regression", 40),
        ("707", 10),
        ("101", 30),
        ("202", 30),
        ("303", 30),
        ("transfer", 24),
    ]:
        raise ValueError("Unexpected panel order or size")
    return {
        key: [
            tool_eval.Task(**{**row, "steps": tuple(tool_eval.Step(**step) for step in row["steps"])}) for row in group
        ]
        for key, group in panels.items()
    }


def settings(arm, paths):
    if arm not in ARMS:
        raise ValueError(arm)
    model = paths["ref1" if arm == "base" else "A"]
    adapters = {str(paths["tool"]): 1.0, str(paths["word"]): 1.5} if arm == "trained" else {}
    return model, adapters


@contextmanager
def serve(server, template, arm, paths, seed):
    model, adapters = settings(arm, paths)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    cmd = [
        str(server),
        "-lv",
        "4",
        "-m",
        str(model),
        "--alias",
        "qwen4",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ctx-size",
        "4096",
        "--parallel",
        "1",
        "--ubatch-size",
        "512",
        "--device",
        "CUDA0",
        "--gpu-layers",
        "all",
        "--load-mode",
        "mmap",
        "--lazy-mode",
        "off",
        "-ot",
        "per_layer_token_embd=CPU",
        "--jinja",
        "--chat-template-file",
        str(template),
        "--reasoning",
        "off",
        "--no-warmup",
    ]
    for path, scale in adapters.items():
        cmd.extend(["--lora-scaled", f"{path}:{scale}"])
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(server.parent) + ":" + env.get("LD_LIBRARY_PATH", "")
    with tempfile.TemporaryFile() as log, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env) as p:
        try:
            until = time.monotonic() + 600
            while time.monotonic() < until:
                if p.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read().decode(errors="replace")[-1100:])
                with suppress(URLError, TimeoutError), urlopen(endpoint + "/health", timeout=3) as response:
                    if json.load(response).get("status") == "ok":
                        break
                time.sleep(0.25)
            else:
                raise TimeoutError("model loading")
            with urlopen(endpoint + "/lora-adapters", timeout=10) as response:
                active = {row["path"]: row["scale"] for row in json.load(response)}
            if active != adapters:
                raise ValueError("Incorrect LoRA stack")
            warm = {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "Return the letter K."}],
                "temperature": 0,
                "seed": seed,
                "max_tokens": 4,
            }
            req = Request(
                endpoint + "/v1/chat/completions",
                data=json.dumps(warm).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(req, timeout=420) as response:
                if not json.load(response)["choices"]:
                    raise RuntimeError("warm-up")
            yield endpoint
        finally:
            p.terminate()
            try:
                p.wait(timeout=12)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def score(endpoint, panels, seed):
    result = {}
    for panel, group in panels.items():
        calls = 0
        exact = []
        tools = []
        for task in group:

            def complete(messages, case=task):
                nonlocal calls
                calls += 1
                return tool_eval.chat_request(endpoint, "qwen4", seed, messages, tools=case.tools)

            outcome = tool_eval.evaluate(task, complete)
            exact.append(int(outcome.task_success))
            tools.append(int(outcome.tool_success))
        result[panel] = {
            "n": len(group),
            "requests": calls,
            "exact": sum(exact),
            "tools": sum(tools),
            "exact_bits": "".join(map(str, exact)),
            "tool_bits": "".join(map(str, tools)),
        }
        logging.info("%s %s/%s", panel, sum(exact), len(group))
    return result


def fixture(lock, cache):
    path = cache / "eval/tasks.json"
    if not path.exists():
        path = Path(hf_hub_download(lock["dataset"], "eval/tasks.json", repo_type="dataset", token=False))
    return tasks(path.read_bytes(), lock["eval_sha256"])


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=(*ARMS, "all"), default="all")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "halo-round7")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    lock = lockfile()
    arms = ARMS if args.arm == "all" else (args.arm,)
    seeds = args.seed or lock["seeds"]
    start = time.monotonic()
    panels = fixture(lock, args.cache)
    evidence = {"eval_sha256": lock["eval_sha256"], "seeds": seeds, "arms": arms, "runs": []}
    with tempfile.TemporaryDirectory(prefix="round7-") as tmp:
        scratch = Path(tmp)
        server = runtime.server_binary(scratch)
        paths = runtime.model_files(lock, arms, args.cache)
        template = scratch / "template.jinja"
        template.write_bytes(runtime.template_bytes(paths.get("A") or paths["ref1"], lock["template"]))
        evidence["stage_seconds"] = round(time.monotonic() - start, 3)
        for arm in arms:
            for seed in seeds:
                tick = time.monotonic()
                logging.info("starting %s %s", arm, seed)
                with serve(server, template, arm, paths, seed) as endpoint:
                    ready = time.monotonic()
                    values = score(endpoint, panels, seed)
                run = {
                    "arm": arm,
                    "seed": seed,
                    "panels": values,
                    "exact": sum(x["exact"] for x in values.values()),
                    "tools": sum(x["tools"] for x in values.values()),
                    "warm_seconds": round(ready - tick, 3),
                    "seconds": round(time.monotonic() - tick, 3),
                }
                logging.info("RUN %s", json.dumps(run, separators=(",", ":")))
                evidence["runs"].append(run)
    evidence["seconds"] = round(time.monotonic() - start, 3)
    if args.out:
        args.out.write_text(json.dumps(evidence, indent=2) + "\n")
    logging.info("RESULT %s", json.dumps({a: [r["exact"] for r in evidence["runs"] if r["arm"] == a] for a in arms}))


if __name__ == "__main__":
    main()
