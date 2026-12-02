#!/usr/bin/env python3
"""Slice soundtracks into 30-second WAV training segments."""

import json
import math
import os
import re
import subprocess
import sys

SILENCE_THRESHOLD = -30  # dB
SILENCE_DURATION = 0.5   # seconds
MAX_SEGMENT = 30         # seconds (all segments must fit Qwen2-Audio-7B-Instruct limit)
AUDIO_DIR = os.path.join(os.path.dirname(__file__), "tracks")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "training")

try:
    from mutagen.mp3 import MP3
    from mutagen.id3 import ID3
    HAS_MUTAGEN = True
except ImportError:
    HAS_MUTAGEN = False


def get_track_metadata(mp3_path: str) -> dict | None:
    """Extract ID3 metadata from an MP3 file.

    Returns a dict with title, artist, album, genre, key, bpm, swing,
    track_number, and source_duration — or None on failure.
    """
    if not HAS_MUTAGEN:
        return None
    try:
        audio = MP3(mp3_path)
        tags = audio.tags
        if not tags:
            return None

        def tag(key, default=""):
            try:
                return str(tags.get(key, default)) if key in tags else default
            except Exception:
                return default

        info = {
            "title": tag("TIT2"),
            "artist": tag("TPE1"),
            "album": tag("TALB"),
            "genre": tag("TCON"),
            "track_number": tag("TRCK", "0"),
            "source_duration": audio.info.length,
        }

        # Extract key, bpm, swing from COMM (comment) tag like:
        # "Key: C, BPM: 75, Swing: 58%"
        comment = tag("COMM::und", "") or tag("COMM", "")
        if comment:
            import re as _re
            km = _re.search(r"Key:\s*([A-Za-z0-9#]+)", comment)
            bm = _re.search(r"BPM:\s*(\d+)", comment)
            sm = _re.search(r"Swing:\s*(\d+)%", comment)
            if km:
                info["key"] = km.group(1)
            if bm:
                info["bpm"] = int(bm.group(1))
            if sm:
                info["swing"] = int(sm.group(1))

        return info
    except Exception:
        return None


def write_meta_json(segment_wav_path: str, track_meta: dict,
                    segment_index: int, segment_start: float,
                    segment_duration: float) -> str:
    """Write a .meta.json sidecar next to the WAV segment."""
    meta_path = segment_wav_path + ".meta.json"
    meta = {
        **track_meta,
        "segment_index": segment_index,
        "segment_start": round(segment_start, 2),
        "segment_duration": round(segment_duration, 2),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta_path


def run(cmd: list[str], **kw):
    """Run a subprocess, silently on success; raise on failure."""
    return subprocess.run(cmd, check=True, capture_output=True, **kw)


def get_duration(path: str) -> float:
    """Return the duration of an audio file in seconds."""
    out = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "csv=p=0",
            path,
        ],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def detect_silence(path: str) -> list[dict]:
    """Return list of silence regions detected by ffmpeg."""
    result = subprocess.run(
        [
            "ffmpeg", "-i", path,
            "-af", f"silencedetect=noise={SILENCE_THRESHOLD}dB:d={SILENCE_DURATION}",
            "-f", "null", "-",
        ],
        capture_output=True, text=True,
    )
    regions: list[dict] = []
    for line in result.stderr.splitlines():
        m = re.match(r".*silence_start:\s*([\d.]+)", line)
        if m:
            regions.append({"start": float(m.group(1))})
        m = re.match(r".*silence_end:\s*([\d.]+)\s*\|\s*silence_duration:\s*([\d.]+)", line)
        if m:
            if regions:
                regions[-1]["end"] = float(m.group(1))
                regions[-1]["duration"] = float(m.group(2))
    return regions


def trim_silence(path: str, regions: list[dict], total_duration: float) -> float:
    """Trim leading and trailing silence. Returns the trim end time."""
    # Leading silence: regions where start == 0 (or very close)
    leading_end = 0.0
    for r in regions:
        if r["start"] < 0.01:
            leading_end = r.get("end", 0)

    # Trailing silence: regions that extend to the end
    trailing_start = total_duration
    for r in regions:
        if abs(r.get("end", r["start"]) - total_duration) < 0.1:
            trailing_start = r["start"]

    trim_end = trailing_start if trailing_start < total_duration else total_duration

    return leading_end, trim_end


def slice_track(
    input_path: str,
    output_dir: str,
    leading_end: float,
    trim_end: float,
    track_meta: dict | None,
) -> list[str]:
    """Slice the trimmed audio into ~30s segments.

    Returns list of output WAV paths.  Writes a .meta.json beside each WAV.
    """
    trimmed_duration = trim_end - leading_end

    # Divide into equal ~30s segments; the last segment gets any remainder
    count = math.ceil(trimmed_duration / MAX_SEGMENT)

    segment_duration = trimmed_duration / count

    base = os.path.splitext(os.path.basename(input_path))[0]

    output_files: list[str] = []
    for i in range(count):
        out_path = os.path.join(output_dir, f"{base}_seg{i+1:02d}_{segment_duration:.0f}s.wav")

        start = leading_end + i * segment_duration
        # Last segment: include any remainder to avoid cutting mid-track silently
        end = trim_end if i == count - 1 else start + segment_duration

        duration_out = end - start
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", input_path,
                "-ss", str(start),
                "-to", str(end),
                "-ac", "1",            # mono for training data
                "-ar", "16000",         # 16 kHz for MLX audio model
                "-c:a", "pcm_s16le",    # WAV PCM 16-bit (MLX requirement)
                "-map_metadata", "-1",  # strip metadata (keep source clean)
                out_path,
            ],
            check=True, capture_output=True,
        )
        output_files.append(out_path)

        # Write metadata sidecar if available
        if track_meta:
            write_meta_json(out_path, track_meta, i + 1, start, duration_out)

    return output_files


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    mp3_files = sorted(
        f for f in os.listdir(AUDIO_DIR)
        if f.lower().endswith(".mp3") and not f.endswith(".mp3.import")
    )

    if not mp3_files:
        print(f"No MP3 files found in {AUDIO_DIR}")
        sys.exit(1)

    total_segments = 0

    for mp3 in mp3_files:
        path = os.path.join(AUDIO_DIR, mp3)
        print(f"Processing {mp3} ...", end=" ", flush=True)

        # Read source track metadata (preserves ID3 tags)
        track_meta = get_track_metadata(path)

        duration = get_duration(path)

        regions = detect_silence(path)
        leading_end, trim_end = trim_silence(path, regions, duration)

        actual_duration = trim_end - leading_end
        trimmed_note = ""
        if leading_end > 0 or (trim_end - duration) < -0.01:
            parts = []
            if leading_end > 0.01:
                parts.append(f"+{leading_end:.1f}s silence")
            if trim_end < duration - 0.01:
                parts.append(f"-{duration - trim_end:.1f}s silence")
            trimmed_note = f" ({', '.join(parts)}, {actual_duration:.1f}s)"

        files = slice_track(path, OUTPUT_DIR, leading_end, trim_end, track_meta)

        print(f"{actual_duration:.1f}s → {len(files)} segment(s){trimmed_note}")
        total_segments += len(files)

    print(f"\nDone! {total_segments} segments written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
