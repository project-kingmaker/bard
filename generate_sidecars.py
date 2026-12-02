#!/usr/bin/env python3
"""Batch-generate sidecar.txt files for audio segments using Qwen2-Audio-7B-Instruct (MLX).

Usage:
    python3 generate_sidecars.py
"""

import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path

try:
    from mlx_audio.stt.utils import load_model
except ImportError:
    print("Install mlx-audio: pip install mlx-audio", file=sys.stderr)
    sys.exit(1)

# ── Config ──────────────────────────────────────────────────────────────
AUDIO_DIR = Path(__file__).parent / "training"
CONCURRENT = 2          # parallel model requests
MODEL_NAME = "mlx-community/Qwen2-Audio-7B-Instruct-4bit"

# Prompt — enriched with ID3 metadata when available
MODEL_PROMPT = (
    "This is a {genre} track by {artist}, from the album '{album}'.\n"
    "Track {track_index}: \"{title}\" in {key} at {bpm} BPM, swing {swing}%.\n"
    "Describe what instruments you hear, any solos or transitions, and the overall mood.\n"
    "Include approximate timestamps for notable events within this segment."
)

SIDECAR_TEMPLATE = """genre: {genre}
key: {key}
bpm: {bpm}
swing: {swing}
title: {title}
artist: {artist}
album: {album}
model_description: |
{model_description}
"""


# ── Helpers ─────────────────────────────────────────────────────────────
def parse_filename(name: str) -> tuple[str, str, int]:
    """Extract (genre, key, bpm) from a training segment filename.

    track_01_bird_blues_f_140bpm_seg01_21s.wav  →  ('bird blues', 'F', 140)
    track_25_burning_swing_bb_190bpm_seg02_26s.wav →  ('burning swing', 'BB', 190)
    """
    base = re.sub(r"_seg\d{2}_\ds\.wav$", "", name)
    m = re.match(r"track_\d+_(.+)_([a-zA-Z#]+)_(\d+)bpm", base)
    if not m:
        raise ValueError(f"Cannot parse filename: {name}")
    genre = m.group(1).replace("_", " ")
    key = m.group(2)
    bpm = int(m.group(3))
    return genre, key, bpm


def load_track_metadata(segment_path: Path) -> dict:
    """Load metadata from the .meta.json sidecar created by soundtrack_to_training.py.

    Returns a dict with genre, key, bpm, plus optional title, artist, album, swing.
    Falls back to filename parsing if no .meta.json exists.
    """
    meta_path = segment_path.with_suffix(segment_path.suffix + ".meta.json")

    if meta_path.exists():
        try:
            with open(meta_path, encoding="utf-8") as f:
                raw = json.load(f)
            # Flatten: genre from TCON, key/bpm from COMM if present
            genre = raw.get("genre", "Unknown")
            key = raw.get("key", "Unknown")
            bpm = raw.get("bpm", 0)
            swing = raw.get("swing", "N/A")
            title = raw.get("title", "Unknown")
            artist = raw.get("artist", "Unknown")
            album = raw.get("album", "Unknown")
            track_index = raw.get("track_number", "?")

            return {
                "genre": genre,
                "key": key,
                "bpm": bpm,
                "swing": swing,
                "title": title,
                "artist": artist,
                "album": album,
                "track_index": track_index,
            }
        except Exception:
            pass

    # Fallback: parse from filename
    genre, key, bpm = parse_filename(segment_path.name)
    genre_display = genre
    return {
        "genre": genre_display,
        "key": key,
        "bpm": bpm,
        "swing": "N/A",
        "title": "Unknown",
        "artist": "Unknown",
        "album": "Unknown",
        "track_index": "?",
    }


def build_prompt(metadata: dict) -> str:
    """Format the model prompt with available metadata."""
    return MODEL_PROMPT.format(
        genre=metadata["genre"],
        key=metadata["key"],
        bpm=metadata["bpm"],
        swing=metadata["swing"],
        title=metadata["title"],
        artist=metadata["artist"],
        album=metadata["album"],
        track_index=metadata["track_index"],
    )


def convert_mp3_to_wav(audio_path: Path) -> Path:
    """If audio is MP3, convert to WAV; otherwise return as-is (WAV)."""
    if audio_path.suffix == ".mp3":
        wav = audio_path.with_suffix(".wav")
        if wav.exists():
            return wav
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(audio_path), "-ac", "1", "-ar", "16000",
             "-c:a", "pcm_s16le", str(wav)],
            check=True, capture_output=True,
        )
        return wav
    return audio_path  # already WAV


async def process_one(audio_path: Path) -> str:
    """Analyze one audio file and write sidecar. Returns status string."""
    wav = convert_mp3_to_wav(audio_path)
    meta = load_track_metadata(audio_path)
    genre = meta["genre"]
    key = meta["key"]
    bpm = meta["bpm"]

    prompt = build_prompt(meta)

    try:
        result = model.generate(str(wav), prompt=prompt)
        desc = result.text if hasattr(result, "text") else str(result)
        indented = "\n".join("    " + line for line in desc.splitlines())

        content = SIDECAR_TEMPLATE.format(
            genre=genre, key=key, bpm=bpm, swing=meta["swing"],
            title=meta["title"], artist=meta["artist"], album=meta["album"],
            model_description=indented,
        )
    except Exception as exc:
        content = (
            f"genre: {genre}\nkey: {key}\nbpm: {bpm}\nswing: {meta['swing']}\n"
            f"title: {meta['title']}\nartist: {meta['artist']}\nalbum: {meta['album']}\n"
            f"model_description: |\n    ERROR: {exc}\n"
        )

    sidecar = audio_path.with_suffix(".wav.txt")
    sidecar.write_text(content, encoding="utf-8")

    if "ERROR" in content:
        return f"✗ ({sidecar.name})"
    return f"✓ ({sidecar.name})"


# ── Main ────────────────────────────────────────────────────────────────
model = None


async def worker(items: list[Path], start: int, end: int):
    """Worker processes a slice of items concurrently."""
    tasks = []
    for audio in items[start:end]:
        tasks.append(process_one(audio))
    for audio, coro in zip(items[start:end], asyncio.as_completed(tasks)):
        status = await coro
        print(f"  {status}", flush=True)


async def main():
    global model

    print(f"Loading {MODEL_NAME} ...", flush=True)
    model = load_model(MODEL_NAME)
    print("Model loaded.\n", flush=True)

    audio_files = sorted(
        p for p in AUDIO_DIR.glob("*.wav")
        if not p.name.endswith(".wav.txt")
    )

    if not audio_files:
        print("No .wav files found in", AUDIO_DIR)
        sys.exit(0)

    print(f"Found {len(audio_files)} segments.\n", flush=True)

    # Process in overlapping batches: at most CONCURRENT items run at once.
    # Each batch's tasks run concurrently, then we move to the next batch.
    batch_size = CONCURRENT
    completed = 0

    for start in range(0, len(audio_files), batch_size):
        end = min(start + batch_size, len(audio_files))
        batch = audio_files[start:end]

        print(f"  Batch [{completed + 1}/{len(audio_files)}] {len(batch)} items...", flush=True)

        # Launch all items in this batch concurrently
        coros = [process_one(audio) for audio in batch]
        for coro in asyncio.as_completed(coros):
            status = await coro
            completed += 1
            print(f"    [{completed}/{len(audio_files)}] {status}", flush=True)

    print(f"\nDone. {len(audio_files)} segments processed.")


if __name__ == "__main__":
    asyncio.run(main())
