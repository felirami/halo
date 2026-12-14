"""Make an inspectable deterministic copy of the evaluation code for checkouts without this directory."""

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

FILES = ("round7_runtime.py", "score_round7.py", "round7.json", "tool_eval.py")


def bundle(out):
    root = Path(__file__).resolve().parent
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as z:
        for name in FILES:
            z.writestr(zipfile.ZipInfo(name), (root / name).read_bytes())
        z.writestr(zipfile.ZipInfo("__main__.py"), b"from score_round7 import main\nmain()\n")
    return hashlib.sha256(out.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    sys.stdout.write(bundle(parser.parse_args().out) + "\n")
