#!/usr/bin/env python3
"""Prepare training data for Stable Audio 3.0 Small (sm-music).

Scans the `training/` directory for WAV + sidecar (.wav.txt) pairs,
resamples audio to 44.1 kHz, cleans prompts by stripping filler phrases,
and outputs everything stable-audio-tools needs to start fine-tuning.

Usage:
    python3 training/stable_audio_prepare.py             # defaults
    python3 training/stable_audio_prepare.py -o /some/path
    python3 training/stable_audio_prepare.py --dry-run
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

# ── Defaults ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = PROJECT_ROOT / "training"
DEFAULT_OUTPUT = PROJECT_ROOT / "stable_audio_data"

# Stable Audio 3.0 Small target
SR = 44100          # sample rate (Hz)
DURATION_SEC = 40   # sample size in seconds
NUM_SAMPLES = SR * DURATION_SEC  # 1,764,000

# ── Filler phrase patterns to strip from model_description ────────────────
# Each entry is (pattern, replacement). Use capture groups + backrefs
# to preserve the article/first word after the filler.
FILLER_PATTERNS = [
    # Combined: strips entire preamble + captures first word
    (r"^In the jazz recording,\s*I can identify\s+([a-zA-Z]+)", r"\1"),
    (r"^In this jazz recording,\s*I can identify\s+([a-zA-Z]+)", r"\1"),
    (r"^The jazz recording\s+features?\s+([a-zA-Z]+)", r"\1"),
    # Standalone "I can identify" (catches remainder after prefix removal)
    (r"^I can identify\s+([a-zA-Z]+)", r"\1"),
    # Standalone prefixes (leave any following text intact)
    (r"^In the jazz recording,\s*", ""),
    (r"^In this jazz recording,\s*", ""),
    (r"^The recording\s+features?\s*", ""),
    (r"^The audio\s+features?\s*", ""),
    (r"^This is a jazz recording\.?\s*", ""),
]


def strip_fillers(text: str) -> str:
    """Remove common filler phrases from model_description."""
    cleaned = text.strip()
    for pattern, replacement in FILLER_PATTERNS:
        cleaned = re.sub(pattern, replacement, cleaned, count=1, flags=re.IGNORECASE)
    # Clean up double spaces or leftover leading whitespace
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


# ── Helpers ───────────────────────────────────────────────────────────────

def run_ffmpeg(args: list[str], **kw) -> None:
    """Run ffmpeg, raise on failure."""
    subprocess.run(["ffmpeg", "-y"] + args, check=True,
                     capture_output=True, text=True, **kw)


def resample_audio(src: Path, dst: Path) -> None:
    """Convert a 16 kHz mono WAV → 44.1 kHz mono WAV."""
    run_ffmpeg([
        "-i", str(src),
        "-ar", str(SR),
        "-ac", "1",          # mono (sm-music is mono)
        "-c:a", "pcm_s16le", # 16-bit PCM WAV
        str(dst),
    ])


def parse_sidecar(sidecar_path: Path) -> dict:
    """Parse a .wav.txt sidecar and return structured dict."""
    text = sidecar_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    genre = key = bpm_raw = ""
    desc_lines: list[str] = []
    in_desc = False

    for line in lines:
        if line.startswith("genre:"):
            genre = line[len("genre:"):].strip()
        elif line.startswith("key:"):
            key = line[len("key:"):].strip()
        elif line.startswith("bpm:"):
            bpm_raw = line[len("bpm:"):].strip()
        elif line.startswith("model_description:"):
            in_desc = True
            # Check for inline content after '|'
            rest = line[len("model_description:"):].strip()
            if rest == "|" or rest == "| ":
                continue
            else:
                desc_lines.append(rest)
        elif in_desc:
            # Indented continuation or fenced block content
            stripped = line.lstrip()
            if stripped == "":
                desc_lines.append("")
            else:
                desc_lines.append(stripped)

    raw_description = "\n".join(desc_lines).strip()
    cleaned_description = strip_fillers(raw_description)

    return {
        "genre": genre,
        "key": key,
        "bpm": int(bpm_raw) if bpm_raw.isdigit() else 0,
        "raw_description": raw_description,
        "cleaned_description": cleaned_description,
    }


def build_prompt(parsed: dict) -> str:
    """Build a Stable Audio-compatible prompt from parsed sidecar."""
    genre = parsed["genre"]
    key = parsed["key"].upper()
    bpm = parsed["bpm"]

    # Structured prefix that matches Stable Audio's conditioning style
    structured = f"A {genre} in {key} at {bpm} BPM."

    # Cleaned description
    desc = parsed["cleaned_description"]

    # Combine: structured prefix + cleaned description
    if desc and not desc.startswith(structured):
        prompt = f"{structured} {desc}"
    elif desc:
        prompt = structured + " " + desc
    else:
        prompt = structured

    # Final cleanup: remove excessive whitespace
    prompt = re.sub(r"\s{2,}", " ", prompt).strip()
    return prompt


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Prepare Stable Audio training data from sidecar files."
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=DEFAULT_OUTPUT,
        help="Output directory (default: stable_audio_data/)"
    )
    parser.add_argument(
        "--dry-run", "-n", action="store_true",
        help="Scan and report but do not convert audio"
    )
    parser.add_argument(
        "--training-dir", "-d", type=Path, default=TRAINING_DIR,
        help="Training directory with WAV + sidecars (default: training/)"
    )
    args = parser.parse_args()

    output_dir = Path(args.output)
    training_dir = Path(args.training_dir)
    dry_run = args.dry_run

    # ── Find WAV + sidecar pairs ──────────────────────────────────────
    wav_files = sorted(training_dir.glob("*.wav"))
    wav_files = [p for p in wav_files if not p.name.endswith(".wav.txt")]

    pairs = []
    skipped_no_sidecar = []
    skipped_sidecar_parse_error = []

    for wav in wav_files:
        sidecar = wav.with_suffix(".wav.txt")
        if not sidecar.exists():
            skipped_no_sidecar.append(wav.name)
            continue
        try:
            parsed = parse_sidecar(sidecar)
            prompt = build_prompt(parsed)
            pairs.append((wav, sidecar, parsed, prompt))
        except Exception as exc:
            print(f"  PARSE ERROR for {wav.name}: {exc}", file=sys.stderr)
            skipped_sidecar_parse_error.append((wav.name, str(exc)))

    total = len(pairs)
    print(f"Found {total} WAV + sidecar pair(s)")
    if skipped_no_sidecar:
        print(f"  Skipped {len(skipped_no_sidecar)} (no sidecar)")
    if skipped_sidecar_parse_error:
        print(f"  Skipped {len(skipped_sidecar_parse_error)} (parse error)")

    if total == 0:
        print("No pairs found. Nothing to do.", file=sys.stderr)
        sys.exit(0)

    # ── Create output structure ───────────────────────────────────────
    if not dry_run:
        audio_dir = output_dir / "audio"
        lore_dir = output_dir / "lore"
        audio_dir.mkdir(parents=True, exist_ok=True)
        lore_dir.mkdir(parents=True, exist_ok=True)

    # ── Convert audio + write lore ────────────────────────────────────
    for i, (wav, sidecar, parsed, prompt) in enumerate(pairs, 1):
        base = wav.stem  # e.g. track_01_bird_blues_f_140bpm_seg01_21s

        # Write lore JSON
        lore = {
            "prompt": prompt,
            "genre": parsed["genre"],
            "key": parsed["key"],
            "bpm": parsed["bpm"],
            "raw_description": parsed["raw_description"],
            "cleaned_description": parsed["cleaned_description"],
            "source_sidecar": sidecar.name,
        }

        if dry_run:
            status = f"[DRY RUN] {base}"
        else:
            dst_wav = audio_dir / f"{base}.wav"
            dst_lore = lore_dir / f"{base}.json"

            resample_audio(wav, dst_wav)
            dst_lore.write_text(
                json.dumps(lore, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            status = f"[{i}/{total}] {base}"

        print(f"  {status}")

    print()

    if dry_run:
        print("Dry run complete. Re-run without --dry-run to convert.")
        return

    # ── Write dataset_config.json ─────────────────────────────────────
    rel_audio = str((output_dir / "audio").relative_to(output_dir))
    rel_meta_module = str("metadata_module.py")

    dataset_config = {
        "dataset_type": "audio_dir",
        "datasets": [
            {
                "id": "jazz_blues_training",
                "path": rel_audio,
                "custom_metadata_module": rel_meta_module,
                "weight": 1.0,
            }
        ],
        "random_crop": True,
        "volume_norm": True,
        "volume_norm_param": [-16, 2],
        "strip_silence": False,
        "drop_last": True,
    }

    (output_dir / "dataset_config.json").write_text(
        json.dumps(dataset_config, indent=2) + "\n", encoding="utf-8"
    )
    print("Wrote dataset_config.json")

    # ── Write metadata_module.py ──────────────────────────────────────
    lore_dir_rel = str((output_dir / "lore").relative_to(output_dir))

    metadata_module_text = f'''"""Custom metadata module for stable-audio-tools.

Reads the corresponding JSON lore file from {repr(lore_dir_rel)}/ and returns
a {{\\"prompt\\": ...}} dict for conditioning.

Usage in dataset_config.json:
    {{
        "custom_metadata_module": "metadata_module.py"
    }}
"""

import json
import os


# Relative path from this module to the lore/ directory
_LORE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), {repr(lore_dir_rel)})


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

    return {{
        "prompt": prompt,
        "seconds_start": info.get("seconds_start", 0),
        "seconds_total": info.get("seconds_total", {DURATION_SEC}),
    }}
'''

    (output_dir / "metadata_module.py").write_text(
        metadata_module_text, encoding="utf-8"
    )
    print("Wrote metadata_module.py")

    # ── Write model_config_sm_music.json ──────────────────────────────
    model_config = {
        "model_type": "diffusion_cond",
        "sample_size": NUM_SAMPLES,
        "sample_rate": SR,
        "audio_channels": 1,  # mono (sm-music)
        "model": {
            "pretransform": {
                "type": "autoencoder",
                "iterate_batch": True,
                "config": {
                    "encoder": {
                        "type": "oobleck",
                        "config": {
                            "in_channels": 1,
                            "channels": 64,
                            "c_mults": [1, 2, 4, 8],
                            "strides": [2, 4, 8, 8],
                            "latent_dim": 64,
                            "use_snake": True,
                        },
                    },
                    "decoder": {
                        "type": "oobleck",
                        "config": {
                            "out_channels": 1,
                            "channels": 64,
                            "c_mults": [1, 2, 4, 8],
                            "strides": [2, 4, 8, 8],
                            "latent_dim": 32,
                            "use_snake": True,
                            "final_tanh": False,
                        },
                    },
                    "bottleneck": {"type": "vae"},
                    "latent_dim": 32,
                    "downsampling_ratio": 1024,
                    "io_channels": 1,
                },
            },
            "conditioning": {
                "configs": [
                    {
                        "id": "prompt",
                        "type": "t5",
                        "config": {
                            "t5_model_name": "t5-base",
                            "max_length": 77,
                            "project_out": True,
                        },
                    },
                    {
                        "id": "seconds_start",
                        "type": "number",
                        "config": {"min_val": 0, "max_val": 512},
                    },
                    {
                        "id": "seconds_total",
                        "type": "number",
                        "config": {"min_val": 0, "max_val": 512},
                    },
                ],
                "cond_dim": 512,
            },
            "diffusion": {
                "cross_attention_cond_ids": [
                    "prompt", "seconds_start", "seconds_total"
                ],
                "global_cond_ids": ["seconds_start", "seconds_total"],
                "type": "dit",
                "config": {
                    "io_channels": 32,
                    "embed_dim": 768,
                    "depth": 12,
                    "num_heads": 12,
                    "cond_token_dim": 512,
                    "global_cond_dim": 768,
                    "project_cond_tokens": False,
                    "transformer_type": "continuous_transformer",
                },
            },
            "io_channels": 32,
        },
        "training": {
            "use_ema": True,
            "log_loss_info": False,
            "optimizer_configs": {
                "diffusion": {
                    "optimizer": {
                        "type": "AdamW",
                        "config": {
                            "lr": 5e-5,
                            "betas": [0.9, 0.999],
                            "weight_decay": 1e-3,
                        },
                    },
                    "scheduler": {
                        "type": "InverseLR",
                        "config": {
                            "inv_gamma": 1000000,
                            "power": 0.5,
                            "warmup": 0.99,
                        },
                    },
                }
            },
            "demo": {
                "demo_every": 2000,
                "demo_steps": 250,
                "num_demos": 4,
                "demo_cond": [
                    {
                        "prompt": "A bird blues in F at 140 BPM",
                        "seconds_start": 0,
                        "seconds_total": 21,
                    },
                    {
                        "prompt": "A burning swing in Bb at 190 BPM",
                        "seconds_start": 0,
                        "seconds_total": 26,
                    },
                    {
                        "prompt": "A slow ballad in C at 76 BPM",
                        "seconds_start": 0,
                        "seconds_total": 23,
                    },
                    {
                        "prompt": "A spiced blues in Db at 130 BPM",
                        "seconds_start": 0,
                        "seconds_total": 21,
                    },
                ],
                "demo_cfg_scales": [3, 6, 9],
            },
        },
    }

    (output_dir / "model_config_sm_music.json").write_text(
        json.dumps(model_config, indent=2) + "\n", encoding="utf-8"
    )
    print("Wrote model_config_sm_music.json")

    # ── Summary ───────────────────────────────────────────────────────
    print()
    print(f"Done! {total} sample(s) prepared in {output_dir}")
    print()
    print("Next steps:")
    print("  1. Install stable-audio-tools:")
    print("     pip install stable-audio-tools[train]")
    print("  2. Login to Weights & Biases:")
    print("     wandb login")
    print("  3. Train:")
    print(f"     cd <stable-audio-tools>/")
    print(f"     python3 train.py "
          f"--dataset-config {output_dir / 'dataset_config.json'} "
          f"--model-config {output_dir / 'model_config_sm_music.json'} "
          f"--name jazz_blues_sm_music")


if __name__ == "__main__":
    main()
