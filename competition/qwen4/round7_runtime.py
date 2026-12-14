"""Stage the pinned llama.cpp server and GGUF files in scratch. No package installation."""

import hashlib
import json
import logging
import os
import shutil
import struct
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

# /app layers from the linux/amd64 b13004 image in round7.json.
LAYERS = (
    "bdf9de8fd864bfea3f6dad7668184163ff9b05c15fcc99c3c62261f8deed4710",
    "f10215cc2926b5df6c16818a7200b4fcfc024e875934271c81c11a9a4dc9a94a",
)
# Halo uses CUDA 13. Read only the three CUDA 12 shared libraries needed by b13004.
LIBS = (
    (
        "https://files.pythonhosted.org/packages/0d/9b/a997b638fcd068ad6e4d53b8551a7d30fe8b404d6f1804abf1df69838932/"
        "nvidia_cuda_runtime_cu12-12.8.90-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
        "adade8dcbd0edf427b7204d480d6066d33902cab2a4707dcfc48a2d0fd44ab90",
        ["libcudart.so.12"],
    ),
    (
        "https://files.pythonhosted.org/packages/dc/61/e24b560ab2e2eaeb3c839129175fb330dfcfc29e5203196e5541a4c44682/"
        "nvidia_cublas_cu12-12.8.4.1-py3-none-manylinux_2_27_x86_64.whl",
        "8ac4e771d5a348c551b2a426eda6193c19aa630236b418086020df5ba9667142",
        ["libcublas.so.12", "libcublasLt.so.12"],
    ),
)
BLOCK = 8 << 20


def check(path, sha, size=None):
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"Unexpected byte count for {path.name}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
    return path


def retrieve(uri, path, sha):
    for attempt in range(3):
        try:
            with urlopen(uri, timeout=90) as response, path.open("wb") as out:
                shutil.copyfileobj(response, out, BLOCK)
            return check(path, sha)
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def server_binary(scratch):
    """Extract only the digest-verified application and libraries. Scratch must be fresh."""
    ticket = "https://ghcr.io/token?service=ghcr.io&scope=repository:ggml-org/llama.cpp:pull"
    with urlopen(ticket, timeout=45) as response:
        anonymous = json.load(response)["token"]
    for digest in LAYERS:
        req = Request(f"https://ghcr.io/v2/ggml-org/llama.cpp/blobs/sha256:{digest}")
        req.add_unredirected_header("Authorization", f"Bearer {anonymous}")
        blob = retrieve(req, scratch / digest, digest)
        with tarfile.open(blob) as f:
            members = [m for m in f if Path(m.name).parts[:1] == ("app",)]
            f.extractall(scratch, members, filter="data")
        blob.unlink()
    folder = scratch / "app"
    server = folder / "llama-server"
    server.chmod(0o755)
    for url, sha, names in LIBS:
        wheel = retrieve(url, scratch / sha, sha)
        with zipfile.ZipFile(wheel) as z:
            for name in names:
                (key,) = [k for k in z.namelist() if k.endswith("/lib/" + name)]
                with z.open(key) as src, (folder / name).open("xb") as dst:
                    shutil.copyfileobj(src, dst, BLOCK)
        wheel.unlink()
    return server


def public_file(meta, dest):
    """Anonymous, revision-pinned range reads with retry and full-file verification."""
    url = "https://huggingface.co/{repo}/resolve/{revision}/{file}".format(**meta)
    size = meta["bytes"]
    with dest.open("xb") as out:
        out.truncate(size)

        def fetch(start):
            stop = min(size, start + (128 << 20))
            pos = start
            for attempt in range(5):
                try:
                    req = Request(url, headers={"Range": f"bytes={pos}-{stop - 1}", "User-Agent": "halo-round7/1.0"})
                    with urlopen(req, timeout=90) as src:
                        if src.status != 206 or src.headers.get("Content-Range") != f"bytes {pos}-{stop - 1}/{size}":
                            raise OSError("Invalid range")
                        while pos < stop:
                            data = src.read(min(BLOCK, stop - pos))
                            if not data or os.pwrite(out.fileno(), data, pos) != len(data):
                                raise OSError("Short range")
                            pos += len(data)
                    return
                except OSError as exc:
                    if attempt == 4:
                        raise RuntimeError(
                            f"{dest.name} byte {pos} HTTP {getattr(exc, 'code', 'read failure')}"
                        ) from None
                    time.sleep(2**attempt)

        with ThreadPoolExecutor(6) as pool:
            list(pool.map(fetch, range(0, size, 128 << 20)))
    return check(dest, meta["sha256"], size)


def model_files(lock, arms, cache):
    # Even the standalone BF16 arm uses A's template. BF16's embedded Jinja differs.
    selected = {"A": lock["package"]["A"]}
    if "base" in arms:
        selected.update(lock["original"])
    if "trained" in arms:
        selected.update(lock["package"])
    paths = {}
    for key, item in selected.items():
        path = cache / item["file"]
        path.parent.mkdir(exist_ok=True, parents=True)
        logging.info("checking %s", item["file"])
        if path.exists():
            check(path, item["sha256"], item["bytes"])
        else:
            tmp = path.with_suffix(f".part.{os.getpid()}")
            public_file({"repo": lock["repo"], "revision": "main", **item}, tmp)
            tmp.replace(path)
        paths[key] = path
    return paths


def template_bytes(path, expected):
    """The template is a GGUF v3 string field. Check its SHA before passing it to Jinja."""
    with path.open("rb") as f:
        header = f.read(32 << 20)
    key = b"tokenizer.chat_template"
    field = struct.pack("<Q", len(key)) + key + struct.pack("<I", 8)
    if header[:4] != b"GGUF" or header.count(field) != 1:
        raise ValueError("Missing or ambiguous template")
    start = header.index(field) + len(field)
    (length,) = struct.unpack_from("<Q", header, start)
    template = header[start + 8 : start + 8 + length]
    if hashlib.sha256(template).hexdigest() != expected:
        raise ValueError("Unexpected chat template")
    return template
