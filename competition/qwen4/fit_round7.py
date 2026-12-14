"""Recreate the additional output direction using the pinned native llama.cpp b13004 runtime."""

import argparse
import contextlib
import ctypes as C
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import gguf
import numpy as np
import round7_drills as r7
from prepare_round7 import LOCK, checked_file
from round7_runtime import check, template_bytes

ENDPOINT = "http://127.0.0.1:8080"
log = logging.info


class Reader:
    def __init__(self, model, adapter, hidden):
        self.lib = library = C.CDLL("/opt/halo-reader.so")
        self.i = C.POINTER(C.c_int)
        self.f = C.POINTER(C.c_float)
        library.open_reader.argtypes = [C.c_char_p, C.c_char_p, C.c_int, self.i]
        library.open_reader.restype = C.c_void_p
        library.tokens.argtypes = [C.c_void_p, C.c_char_p, C.c_int, self.i, C.c_int]
        library.tokens.restype = C.c_int
        library.forward.argtypes = [C.c_void_p, self.i, C.c_int, self.i, C.c_int, self.f, self.f]
        library.forward.restype = C.c_int
        library.close_reader.argtypes = [C.c_void_p]
        library.close_reader.restype = None
        library.errstr.argtypes = []
        library.errstr.restype = C.c_char_p
        dims = np.zeros(3, np.int32)
        self.handle = library.open_reader(
            str(model).encode(), str(adapter).encode(), int(hidden), dims.ctypes.data_as(self.i)
        )
        if not self.handle:
            raise RuntimeError(library.errstr())
        self.vocab, self.width, self.emb = map(int, dims)
        self.hidden = hidden
        if not (240000 < self.vocab < 260000 and self.emb == 2048 and self.width in (2048, 4096, 8192, 16384, 32768)):
            raise ValueError(dims)

    def close(self):
        if self.handle:
            self.lib.close_reader(self.handle)
            self.handle = None


def _build_math_guards() -> list[tuple[str, str, str]]:
    """64 strictly synthetic multi-step arithmetic prefixes captured right before `(` or ` /`."""
    out = []
    templates = [
        (
            "A warehouse starts with {a} crates. Each day {b} trucks add {c} crates and {d} crates are shipped. How many crates after {k} days?",
            "After {k} days: {a} + {k} * ",
        ),
        (
            "A train travels {a} km in the morning. For each of the next {k} hours it covers {b} km plus a {c} km bonus stretch. Total distance?",
            "Total distance = {a} + {k} × ",
        ),
        (
            "An orchard has {a} baskets. Workers pack {b} red apples and {c} green apples per basket for {k} rows. How many apples?",
            "We compute {k} × ",
        ),
        (
            "A baker mixes {a} g of flour and {b} g of sugar, then divides the mixture equally into {c} trays. Grams per tray?",
            "Total weight = {a} + {b} = {s}, divided equally: {s}",
        ),
    ]
    for i in range(64):
        t_idx = i % len(templates)
        a = 12 + (i * 7) % 45
        b = 3 + (i * 5) % 14
        c = 2 + (i * 3) % 11
        d = 1 + (i * 2) % 5
        k = 2 + (i % 6)
        q_tpl, p_tpl = templates[t_idx]
        q = q_tpl.format(a=a, b=b, c=c, d=d, k=k) + "\n\nReply with just the short answer."
        pref = p_tpl.format(a=a, b=b, c=c, d=d, k=k, s=a + b)
        out.append((f"math_guard_{i:02d}", q, pref))
    return out


def _build_prose_guards() -> list[tuple[str, str, str]]:
    """48 ordinary explanation prefixes captured right before legitimate parentheticals."""
    pairs = [
        ("Briefly explain how photosynthesis works.", "Photosynthesis converts sunlight into chemical energy"),
        ("Explain what a compiler does in software engineering.", "A compiler translates high-level source code"),
        ("Summarize the role of mitochondria in biology.", "Mitochondria generate adenosine triphosphate"),
        ("Explain what HTTP status code 404 means.", "HTTP 404 indicates that the requested resource"),
        ("Describe the difference between RAM and storage.", "Random-access memory"),
        ("Explain what GDP measures in economics.", "Gross domestic product"),
        ("Briefly describe how GPS determines location.", "The Global Positioning System"),
        ("Explain what an API is.", "An application programming interface"),
        ("Describe what DNA replication accomplishes.", "Deoxyribonucleic acid"),
        ("Explain how LED lighting saves energy.", "A light-emitting diode"),
        ("Briefly explain what pH measures.", "The pH scale measures hydrogen ion activity"),
        ("Describe what an MRI scanner uses.", "Magnetic resonance imaging"),
    ]
    out = []
    for i in range(48):
        q, pref = pairs[i % len(pairs)]
        if i >= len(pairs):
            q = f"In two sentences, {q[0].lower()}{q[1:]}"
        out.append((f"prose_guard_{i:02d}", q, pref))
    return out


def post(route, data):
    req = Request(ENDPOINT + route, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=95) as f:
        return json.load(f)


@contextlib.contextmanager
def server(d, model, adapter):
    t = d / "reference-template.jinja"
    t.write_bytes(template_bytes(model, LOCK["template"]))
    cmd = [
        "/app/llama-server",
        "--model",
        str(model),
        "--lora",
        str(adapter),
        "--alias",
        "qwen4",
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
        "--ctx-size",
        "4096",
        "--parallel",
        "1",
        "--device",
        "CUDA0",
        "--gpu-layers",
        "all",
        "--lazy-mode",
        "off",
        "--jinja",
        "--chat-template-file",
        str(t),
        "--reasoning",
        "off",
        "--no-warmup",
    ]
    env = {**os.environ, "LD_LIBRARY_PATH": "/app:" + os.environ.get("LD_LIBRARY_PATH", "")}
    with (
        tempfile.TemporaryFile() as stream,
        subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, cwd="/app", env=env) as srv,
    ):
        try:
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline and srv.poll() is None:
                with contextlib.suppress(URLError, TimeoutError), urlopen(ENDPOINT + "/health", timeout=3) as f:
                    if json.load(f).get("status") == "ok":
                        break
                time.sleep(0.25)
            else:
                stream.seek(0)
                detail = stream.read().decode(errors="replace")[-620:]
                raise RuntimeError(f"Template server failed to start, return code {srv.poll()}\n{detail}")
            with urlopen(ENDPOINT + "/lora-adapters", timeout=10) as f:
                rows = json.load(f)
            if {r["path"]: r["scale"] for r in rows} != {str(adapter): 1}:
                raise ValueError("LoRA scale")
            yield
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()
                srv.wait()


def body(msg, tools=None):
    x = {"model": "qwen4", "messages": msg, "seed": 42, "temperature": 0, "max_tokens": 64}
    if tools:
        x.update(tools=tools, tool_choice="auto", parallel_tool_calls=False)
    return x


def capture_and_fit_r3(mirror, out):
    t0 = time.monotonic()

    def source(name):
        item = LOCK["package"][name]
        return check(mirror / "model" / item["file"], item["sha256"], item["bytes"])

    m, a = source("A"), source("tool")
    w2 = checked_file("model/auxiliary/qwen4-concise-role-r2.f16.gguf", mirror)
    facts = r7.build_fact_prompts_r7()
    gwc4 = r7.build_gwc4_tasks()
    math_guards = _build_math_guards()
    prose_guards = _build_prose_guards()
    scored = checked_file("dataset/sources/r7_wc_scored.jsonl", mirror)
    rows_in = [json.loads(line) for line in scored.read_text().splitlines() if line.strip()]
    greedy_by_id = {
        r["task_id"]: (r["completions"][0][0].get("content") or "").strip()
        for r in rows_in
        if r["task_id"].startswith("fact4_")
    }
    if set(greedy_by_id) != {item["task_id"] for item in facts}:
        raise ValueError("Incomplete factual anchors")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        # Step 1: Render exact chat-template prefixes via llama-server /apply-template
        rendered: list[tuple[str, str, str, str]] = []  # (split, ident, kind, full_prompt_text)
        with server(d, m, a):
            # A. Positive states: fact4_* bare answer boundaries!
            for fi, item in enumerate(facts):
                split = "val" if (fi % 4 == 0) else "fit"
                base_p = post("/apply-template", body([{"role": "user", "content": item["prompt_text"]}]))["prompt"]

                # Guard: start-of-answer position (before generating first token)
                if fi % 3 == 0:
                    rendered.append((split, item["task_id"] + "#start", "guard_fact_start", base_p))

                # Positive 1: exact on-policy pre-parenthetical boundary when greedy wrapped!
                gtxt = greedy_by_id.get(item["task_id"], "")
                m_sep = re.search(r"(\s*\(|\s*/\s*|\s*—\s*|\s*–\s*)", gtxt)
                if m_sep and m_sep.start() > 0:
                    prefix_before_sep = gtxt[: m_sep.start()].rstrip()
                    rendered.append(
                        (split, item["task_id"] + "#onpolicy_wrap", "pos_onpolicy_wrap", base_p + prefix_before_sep)
                    )
                else:
                    # Positive 2: bare gold entity boundary (reinforces stop vs paren on clean facts too)
                    gold_cap = (
                        item["gold"][0].upper() + item["gold"][1:]
                        if item["gold"] and item["gold"][0].islower()
                        else item["gold"]
                    )
                    rendered.append((split, item["task_id"] + "#bare_end", "pos_bare_end", base_p + gold_cap))

            # B. High-priority Guard 1: messy-copy tool calls (`gwc4_*`) right before `(` or ` /` inside JSON args!
            for ti, task in enumerate(gwc4):
                split = "val" if (ti % 4 == 0) else "fit"
                base_p = post("/apply-template", body(task["prefix"], task["tools"]))["prompt"]
                s0 = task["steps"][0]
                args_json = json.dumps(s0["arguments"], ensure_ascii=False)
                tc_prefix = f"<tool_call>\n<function={s0['name']}>\n"
                # Capture right before ` (` or ` /` in the argument values!
                for k, v in s0["arguments"].items():
                    if not isinstance(v, str):
                        continue
                    for pat, tag in ((r"\s*\(", "paren"), (r"\s*/", "slash")):
                        mm = re.search(pat, v)
                        if mm and mm.start() > 0:
                            # Standard Qwen4 tool-call parameter stream up to the boundary
                            partial = f"{base_p}{tc_prefix}<parameter={k}>\n{v[: mm.start()]}"
                            rendered.append((split, f"{task['task_id']}#tc_{k}_{tag}", "guard_tool_arg", partial))
                            # Also guard JSON-formatted style just in case
                            idx_v = args_json.find(v)
                            if idx_v >= 0:
                                j_partial = f"{base_p}{args_json[: idx_v + mm.start()]}"
                                rendered.append(
                                    (split, f"{task['task_id']}#json_{k}_{tag}", "guard_tool_arg", j_partial)
                                )
                # Also guard bare-code final turn start
                if ti % 2 == 0:
                    rendered.append((split, f"{task['task_id']}#tstart", "guard_tool_start", base_p))

            # C. High-priority Guard 2: synthetic arithmetic reasoning right before `(` or ` /`!
            for mi, (mid, mq, mpref) in enumerate(math_guards):
                split = "val" if (mi % 4 == 0) else "fit"
                base_p = post("/apply-template", body([{"role": "user", "content": mq}]))["prompt"]
                rendered.append((split, mid, "guard_math", base_p + mpref))

            # D. Guard 3: ordinary prose explanations right before legitimate `(`!
            for pi, (pid, pq, ppref) in enumerate(prose_guards):
                split = "val" if (pi % 4 == 0) else "fit"
                base_p = post("/apply-template", body([{"role": "user", "content": pq}]))["prompt"]
                rendered.append((split, pid, "guard_prose", base_p + ppref))

        log(f"Rendered {len(rendered)} native states ({time.monotonic() - t0:.1f}s)")

        # Step 2: Inspect GGUF vocab to find exact paren / em-dash / slash token IDs & EOS token ID!
        gx = gguf.GGUFReader(m)
        ts = {t.name: t for t in gx.tensors}
        vocab = gx.fields["tokenizer.ggml.tokens"].contents()
        eos_id = int(gx.fields["tokenizer.ggml.eos_token_id"].contents())
        log(f"GGUF vocab={len(vocab)}, eos_id={eos_id} ({vocab[eos_id]!r})")

        # Identify exact parenthetical/em-dash tokens and slash tokens
        paren_forms = {"(", "Ġ(", " (", "（", "Ġ（", "—", "Ġ—", " —", "–", "Ġ–", " –"}
        slash_forms = {"/", "Ġ/", " /"}
        paren_ids = sorted(i for i, s in enumerate(vocab) if s in paren_forms)
        slash_ids = sorted(i for i, s in enumerate(vocab) if s in slash_forms)
        # Also catch any space+open-paren variants like " (" with leading byte-level BPE space
        assert len(paren_ids) >= 2, f"Too few paren tokens found: {[(i, vocab[i]) for i in paren_ids]}"

        # Verify ZERO protected tokens (A-D, digits, eos) are in paren_ids or slash_ids!
        protected_forms = set("ABCD0123456789") | {f"Ġ{c}" for c in "ABCD0123456789"}
        protected_ids = {i for i, s in enumerate(vocab) if s in protected_forms} | {eos_id}
        assert not (set(paren_ids) & protected_ids)
        assert not (set(slash_ids) & protected_ids)

        all_tracked = sorted(set(paren_ids) | set(slash_ids) | {eos_id})
        log(f"Paren/dash tokens ({len(paren_ids)}): {[(i, vocab[i]) for i in paren_ids]}")
        log(f"Slash tokens ({len(slash_ids)}): {[(i, vocab[i]) for i in slash_ids]}")

        # Step 3: Native C++ llama.cpp b13004 forward pass capturing exact pre-head residual `x` and logits `z`!
        rd = Reader(m, a, True)
        rd.lib.bare_tokens.argtypes = rd.lib.tokens.argtypes
        rd.lib.bare_tokens.restype = C.c_int

        def tok(s: str, special: bool) -> np.ndarray:
            b = s.encode("utf-8")
            out = np.empty(len(b) + 64, np.int32)
            fn = rd.lib.tokens if special else rd.lib.bare_tokens
            n = fn(rd.handle, b, len(b), out.ctypes.data_as(rd.i), out.size)
            if n <= 0 or n > out.size:
                raise ValueError((s[:40], n))
            return out[:n].copy()

        z_buf = np.empty((1, rd.vocab), np.float32)
        x_buf = np.empty((1, rd.width), np.float32)
        xs, z_tracked, z_eos_arr, z_max_other_arr, meta_rows = [], [], [], [], []
        idx_arr = np.array(all_tracked, dtype=np.int64)
        try:
            for j, (split, ident, kind, prompt_txt) in enumerate(rendered):
                v = tok(prompt_txt, True)
                n = len(v)
                if n > 1024:
                    v = np.ascontiguousarray(v[-1024:])
                    n = len(v)
                pos = np.array([n - 1], np.int32)
                rc = rd.lib.forward(
                    rd.handle,
                    v.ctypes.data_as(rd.i),
                    n,
                    pos.ctypes.data_as(rd.i),
                    1,
                    z_buf.ctypes.data_as(rd.f),
                    x_buf.ctypes.data_as(rd.f),
                )
                if rc or not np.isfinite(z_buf).all() or not np.isfinite(x_buf).all():
                    raise RuntimeError((rd.lib.errstr(), ident))
                xs.append(x_buf[0].copy())
                z_tracked.append(z_buf[0, idx_arr].copy())
                z_eos_arr.append(float(z_buf[0, eos_id]))
                zz = z_buf[0].copy()
                zz[idx_arr] = -1e10
                z_max_other_arr.append(float(zz.max()))
                meta_rows.append((split, ident, kind))
                if (j + 1) % 150 == 0 or j + 1 == len(rendered):
                    log(f"  Captured {j + 1}/{len(rendered)} native states ({time.monotonic() - t0:.1f}s)")
        finally:
            rd.close()

        # Step 4: Exact native output_hc_* head reconstruction in float64 & verify against captured logits!
        def deq(name: str) -> np.ndarray:
            t = ts[name]
            return np.asarray(gguf.dequantize(t.data, t.tensor_type), dtype=np.float32)

        gamma = deq("output_hc_norm.weight").reshape(4, 2048)
        down = deq("output_hc_down.weight")
        up = deq("output_hc_up.weight")
        eps = float(
            next(f.contents() for k, f in gx.fields.items() if k.endswith(".attention.layer_norm_rms_epsilon"))
        )

        X = np.stack(xs, axis=0)  # (N, 8192)
        h = X.reshape(-1, 4, 2048)
        h = h / np.sqrt((h**2).mean(axis=-1, keepdims=True) + eps) * gamma
        h = h.reshape(-1, 8192)
        g = (h @ down.T) / 4.0
        silu_g = g / (1.0 + np.exp(-np.clip(g, -60.0, 60.0)))
        sig_u = 1.0 / (1.0 + np.exp(-np.clip(silu_g @ up.T, -60.0, 60.0)))
        h = (h * sig_u).reshape(-1, 4, 2048).mean(axis=1)  # (N, 2048)

        w_out = ts["output.weight"]
        wq_tracked = np.asarray(gguf.dequantize(w_out.data[idx_arr], w_out.tensor_type), dtype=np.float32)
        probe = h[:32] @ wq_tracked.T
        Z_tr = np.stack(z_tracked, axis=0)
        rms = float(np.sqrt(np.mean((probe - Z_tr[:32]) ** 2)))
        rel = float(rms / max(1e-6, float(Z_tr[:32].std())))
        log(f"Native output head reconstruction check: rms={rms:.4f}, rel={rel:.4f}")
        assert rms < 0.65 and rel < 0.065, f"Head reconstruction mismatch: rms={rms}, rel={rel}"

        # Load existing rank-2 WORD sidecar (`qwen4-concise-role-r2.f16.gguf`) so directions 0 & 1 stay 100% EXACT!
        r2 = gguf.GGUFReader(w2)
        r2_t = {t.name: np.array(t.data, copy=True) for t in r2.tensors}
        a_old = r2_t["output.weight.lora_a"]  # (2, 2048) F16
        b_old = r2_t["output.weight.lora_b"]  # (248320, 2) F16
        assert a_old.shape == (2, 2048) and b_old.shape == (len(vocab), 2)

        # Step 5: Fit BOTH Rank-3 variants (`paren-only` and `paren-slash`) via closed-form weighted ridge regression!
        rows = np.array(meta_rows)
        is_fit = rows[:, 0] == "fit"
        is_val = rows[:, 0] == "val"
        is_pos_wrap = rows[:, 2] == "pos_onpolicy_wrap"
        is_pos_bare = rows[:, 2] == "pos_bare_end"
        is_pos = is_pos_wrap | is_pos_bare
        z_eos = np.array(z_eos_arr, dtype=np.float64)

        x64 = h.astype(np.float64)
        U = np.sqrt((x64[is_fit] ** 2).mean(axis=0))
        floor = float(np.quantile(U, 0.08))
        U = np.maximum(U, max(floor, 1e-5))
        u = x64 / U / (2048.0**0.5)

        out_dir = out
        out_dir.mkdir(parents=True, exist_ok=True)
        arch = gx.fields["general.architecture"].contents()
        FIXED_SCALE = 1.5

        for vname, v_ids in (("concise-r3-paren-only", paren_ids),):
            col_idxs = [all_tracked.index(tid) for tid in v_ids]
            z_bad_max = Z_tr[:, col_idxs].max(axis=1).astype(np.float64)

            # Target shift at scale=1.0 so that at external scale=1.5, shift = 1.5*(h @ a2) clears margin cleanly!
            # For on-policy wraps: strong margin (+6 above z_bad - z_eos, clipped [7, 16]).
            # For bare-end facts: modest protective margin (+4 above z_bad - z_eos, clipped [4, 10]).
            # For ALL guards (tool_arg, math, prose, start): 0.0!
            desired = np.zeros(len(rows), dtype=np.float64)
            desired[is_pos_wrap] = np.clip(z_bad_max[is_pos_wrap] - z_eos[is_pos_wrap] + 6.0, 7.0, 16.0) / FIXED_SCALE
            desired[is_pos_bare] = np.clip(z_bad_max[is_pos_bare] - z_eos[is_pos_bare] + 4.0, 4.0, 10.0) / FIXED_SCALE

            weight = np.ones(len(rows), dtype=np.float64)
            n_pos_fit = int((is_fit & is_pos).sum())
            group_weights = {
                "pos_onpolicy_wrap": 2.0,
                "pos_bare_end": 0.8,
                "guard_tool_arg": 2.0,
                "guard_math": 2.0,
                "guard_prose": 1.0,
                "guard_fact_start": 0.4,
                "guard_tool_start": 0.4,
            }
            for k, gw in group_weights.items():
                m_k = is_fit & (rows[:, 2] == k)
                if m_k.any():
                    weight[m_k] = gw * n_pos_fit / float(m_k.sum())

            sw = np.sqrt(weight[is_fit])
            A_mat = u[is_fit] * sw[:, None]
            rhs = sw * desired[is_fit]
            reg = 0.12
            gram = A_mat @ A_mat.T + reg * np.eye(len(rhs), dtype=np.float64)
            co = np.linalg.solve(gram, rhs)
            direction = ((A_mat.T @ co) / U / (2048.0**0.5)).astype(np.float16)

            # Evaluate held-out validation metrics at external scale = 1.5!
            shift15 = FIXED_SCALE * (h @ direction.astype(np.float32))
            val_wrap = is_val & is_pos_wrap
            is_val & is_pos_bare
            is_val & (rows[:, 2] == "guard_tool_arg")
            is_val & (rows[:, 2] == "guard_math")
            is_val & (rows[:, 2] == "guard_prose")

            before_wrap_eos_wins = int((z_eos[val_wrap] > z_bad_max[val_wrap]).sum())
            after_wrap_eos_wins = int((z_eos[val_wrap] > (z_bad_max[val_wrap] - shift15[val_wrap])).sum())

            logging.info("Validation EOS wins %d to %d", before_wrap_eos_wins, after_wrap_eos_wins)
            # Assemble exact Rank-3 GGUF (alpha = 3.0 -> internal scale = 3.0/3 = 1.0; dirs 0 & 1 BYTE-FOR-BYTE UNCHANGED!)
            av = np.vstack([a_old, direction.reshape(1, 2048)]).astype(np.float16)
            bv = np.zeros((len(vocab), 3), dtype=np.float16)
            bv[:, :2] = b_old
            bv[v_ids, 2] = -1.0
            assert np.array_equal(av[:2], a_old) and np.array_equal(bv[:, :2], b_old)
            assert not np.any(bv[sorted(protected_ids), 2])

            gguf_p = d / f"{vname}.f16.gguf"
            wr = gguf.GGUFWriter(gguf_p, arch)
            wr.add_name(f"Qwen4 concise role + anti-parenthetical ({vname})")
            wr.add_type(gguf.GGUFType.ADAPTER)
            wr.add_string(gguf.Keys.Adapter.TYPE, "lora")
            wr.add_float32(gguf.Keys.Adapter.LORA_ALPHA, 3.0)
            wr.add_tensor("output.weight.lora_a", av)
            wr.add_tensor("output.weight.lora_b", bv)
            wr.write_header_to_file()
            wr.write_kv_data_to_file()
            wr.write_tensors_to_file()
            wr.close()

            ck = gguf.GGUFReader(gguf_p)
            assert len(ck.tensors) == 2 and all(
                np.array_equal(u_t, t.data) for u_t, t in zip((av, bv), ck.tensors, strict=True)
            )

            with gguf_p.open("rb") as src, (out_dir / gguf_p.name).open("xb") as dst:
                shutil.copyfileobj(src, dst)
            log("Fitted %s", out_dir / gguf_p.name)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, required=True, help="Root with downloaded model/ and dataset/ folders")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    capture_and_fit_r3(args.mirror.resolve(), args.out.resolve())
