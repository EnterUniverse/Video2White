"""Portable paths for the final inference pipeline. Environment overrides are optional."""

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = Path(os.environ.get("V2W_MODELS", ROOT / "models")).expanduser().resolve()
MONST3R = ROOT / "third_party" / "monst3r"
PAPER = ROOT / "src" / "prompts" / "CineRecon-L1.txt"
AGENT_MODEL = os.environ.get("V2W_AGENT_MODEL", "gpt-6.1-sol")


def executable(override, name):
    request = os.environ.get(override, name)
    binary = shutil.which(request)
    if not binary:
        raise FileNotFoundError(f"Cannot find {request!r}. Add {name} to PATH or set {override}.")
    return binary


def blender():
    return executable("BLENDER_BIN", "blender")


def ffmpeg():
    return executable("FFMPEG_BIN", "ffmpeg")
