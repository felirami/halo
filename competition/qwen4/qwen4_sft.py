"""Run Halo SFT with the Qwen 4 MoE text loader registered."""

import runpy
from pathlib import Path

from halo.models.upstream.qwen4_moe.registration import register_qwen4_moe_text

if __name__ == "__main__":
    register_qwen4_moe_text()
    runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/training/sft.py"), run_name="__main__")
