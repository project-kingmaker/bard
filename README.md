# bard

## Script

### `soundtrack_to_training.py`

Slices audio tracks from `soundtracks/` into 30–45 second segments for training, and writes them to `training/`.

#### Usage

```bash
python3 soundtrack_to_training.py
```

#### How it works

For each `.mp3` file in `soundtracks/`:

1. **Detect silence** — runs `ffmpeg silencedetect` (threshold: -30 dB, minimum duration: 0.5 s) to find silent regions at the start and end of the track.
2. **Trim silence** — removes the leading and trailing silence, keeping only the musical content.
3. **Segment** — divides the cleaned audio into equal-length segments so each falls in the 30–45 second range.
   - Tracks that fit two segments do so.
   - Tracks under ~60 seconds after trimming are kept whole (a 30 s minimum per segment is enforced).

#### Output

Segments are written to `training/` with the naming pattern:

```
training/<trackname>_seg<N>_<duration>s.mp3
```

Examples:
```
track_01_bird_blues_f_140bpm_seg01_32s.mp3
track_01_bird_blues_f_140bpm_seg02_32s.mp3
track_22_minor_blues_f_138bpm_seg01_51s.mp3   (single-segment track)
```

#### Audio properties

| Property | Value |
|---|---|
| Channels | Mono (1) |
| Sample rate | 22050 Hz |
| Bitrate | 64 kbps MP3 |
| Metadata | Stripped |

These settings optimise the files for training data rather than playback quality.

#### Configurable parameters

All are near the top of `soundtrack_to_training.py`:

| Variable | Default | Meaning |
|---|---|---|
| `SILENCE_THRESHOLD` | `-30` dB | Volume level below which audio is considered silent |
| `SILENCE_DURATION` | `0.5` s | Minimum silent period to be detected |
| `MIN_SEGMENT` | `30` s | Shortest allowed segment |
| `MAX_SEGMENT` | `45` s | Longest allowed segment |
| `AUDIO_DIR` | `soundtracks/` | Input directory |
| `OUTPUT_DIR` | `training/` | Output directory |
