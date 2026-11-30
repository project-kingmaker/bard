"""Custom metadata module for stable-audio-tools.

Reads the corresponding JSON lore file from 'lore'/ and returns
a {\"prompt\": ...} dict for conditioning.

Usage in dataset_config.json:
    {
        "custom_metadata_module": "metadata_module.py"
    }
"""

import json
import os


# Relative path from this module to the lore/ directory
_LORE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lore')


def get_custom_metadata(info, audio):
    """Build conditioning metadata from lore JSON.

    Args:
        info: dict with keys like "relpath", "seconds_start",
              "seconds_total", "padding_mask", etc.
        audio: torch tensor of the audio sample

    Returns:
        dict merged into metadata passed to the model
    """
    # Build the lore JSON path: lore/<basename>.json
    relpath = info.get("relpath", "")
    base = os.path.splitext(relpath)[0]  # strip .wav
    lore_path = os.path.join(_LORE_DIR, base + ".json")

    try:
        with open(lore_path, encoding="utf-8") as f:
            lore = json.load(f)
        prompt = lore.get("prompt", "")
    except Exception:
        prompt = ""

    return {
        "prompt": prompt,
        "seconds_start": info.get("seconds_start", 0),
        "seconds_total": info.get("seconds_total", 40),
    }
