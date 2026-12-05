"""Pin the adapters used as parents of Qwen 4 continuation runs."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AdapterCheckpoint:
    directory: str
    weights_sha256: str
    config_sha256: str
    gguf_sha256: str


STEP_52 = AdapterCheckpoint(
    "qwen4-tool-lora/tools-r16-104/halo/checkpoint-52",
    "64425108b7f062fb2bd01d76b6b82378413057bb69db7f9e3fe7dd9388d69e51",
    "def98f27d680ff55cbc41c58734ecd58daa6c043a77c59ca3b529dfe066f88e5",
    "5efff5adea6f729017ec64c88eabf1336fd966152db34bac8d4834321ff870e5",
)
REFINED = AdapterCheckpoint(
    "qwen4-tool-lora/refine-step52-q1-48/halo/checkpoint-24",
    "bdc1822fd5973f7c9aa9293964dc65117c1181298481603038e7520262eda569",
    "def98f27d680ff55cbc41c58734ecd58daa6c043a77c59ca3b529dfe066f88e5",
    "fd3ac15d73e8077328ebd6df220717c174ac827d9c7d76f86d88d10952a09b74",
)
