#!/usr/bin/env python3
"""Slice soundtracks into 30–45 second training segments."""

import math
import os
import re
import subprocess
import sys

SILENCE_THRESHOLD = -30  # dB
SILENCE_DURATION = 0.5   # seconds
MIN_SEGMENT = 30         # seconds
MAX_SEGMENT = 45         # seconds
AUDIO_DIR = os.path.join(os.path.dirname(__file__), "soundtracks")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "training")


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
) -> list[str]:
    """Slice the trimmed audio into 30–45s segments. Returns list of output files."""
    trimmed_duration = trim_end - leading_end

    # Determine segment count so each segment is between MIN_SEGMENT and MAX_SEGMENT
    if trimmed_duration < MIN_SEGMENT:
        # Track is too short to split meaningfully
        count = 1
    else:
        # Start with the maximum number of segments (each >= MIN_SEGMENT)
        count = max(1, math.floor(trimmed_duration / MIN_SEGMENT))
        # If that makes segments too long (> MAX_SEGMENT), increase count
        while trimmed_duration / count > MAX_SEGMENT:
            count += 1
        # If we can't fit all segments in the range, force 1
        if count > 1 and trimmed_duration / count < MIN_SEGMENT:
            count = 1

    segment_duration = trimmed_duration / count

    base = os.path.splitext(os.path.basename(input_path))[0]

    output_files: list[str] = []
    for i in range(count):
        out_path = os.path.join(output_dir, f"{base}_seg{i+1:02d}_{segment_duration:.0f}s.mp3")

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
                "-ar", "22050",         # sample rate
                "-b:a", "64k",          # low-bitrate MP3 (training data, not performance)
                "-map_metadata", "-1",  # strip metadata
                out_path,
            ],
            check=True, capture_output=True,
        )
        output_files.append(out_path)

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

        files = slice_track(path, OUTPUT_DIR, leading_end, trim_end)

        print(f"{actual_duration:.1f}s → {len(files)} segment(s){trimmed_note}")
        total_segments += len(files)

    print(f"\nDone! {total_segments} segments written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
