#!/usr/bin/env python3
"""
Test generation with the trained LoRA model vs base model.
Compares audio from both models on the same prompts.
"""
import json, torch, numpy as np, scipy.io.wavfile, time, glob, os
from pathlib import Path
from transformers import AutoProcessor, MusicgenForConditionalGeneration
from peft import PeftModel
import warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

MODEL_NAME = "facebook/musicgen-small"
LORA_PATH = Path("musicgen_lora_training/final")
OUTPUT_DIR = Path("generated")

def generate_audio(prompt, model, processor, max_new_tokens=1024, guidance_scale=3.0, seed=42):
    """Generate audio from a prompt. Returns (audio_np, duration, gen_time)."""
    torch.manual_seed(seed)
    inputs = processor(text=[prompt], padding=True, return_tensors="pt")
    start = time.time()
    audio_values = model.generate(**inputs, do_sample=True,
                                   guidance_scale=guidance_scale,
                                   max_new_tokens=max_new_tokens)
    elapsed = time.time() - start
    sr = model.config.sampling_rate
    audio_np = audio_values[0, 0].cpu().numpy()
    duration = audio_np.shape[0] / sr
    return audio_np, duration, elapsed


def collect_prompts():
    """Collect text prompts from lore JSON files."""
    # Try various paths
    for pattern in ["jazz_blues/lore/*.json", "jazz_blues/*.wav.json", "jazz_blues/*.json"]:
        files = sorted(glob.glob(pattern))
        if files:
            prompts = []
            for f in files:
                with open(f) as fh:
                    lore = json.load(fh)
                if "prompt" in lore:
                    prompts.append(lore["prompt"])
            if prompts:
                return prompts
    return []


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    sr = 32000

    prompts = collect_prompts()
    if not prompts:
        print("No prompts found in jazz_blues/ directory!")
        print("Expected JSON files with 'prompt' field as sidecars to WAV files.")
        return

    print(f"Found {len(prompts)} prompts")

    processor = AutoProcessor.from_pretrained(MODEL_NAME)

    # --- Base model (no LoRA) ---
    print("\n" + "="*60)
    print("GENERATING WITH BASE MODEL (no LoRA)")
    print("="*60)
    base_model = MusicgenForConditionalGeneration.from_pretrained(MODEL_NAME)

    for i, prompt in enumerate(prompts[:5]):
        print(f"\n[{i+1}/5] {prompt[:70]}...")
        try:
            audio, duration, gen_time = generate_audio(prompt, base_model, processor, max_new_tokens=1024)
            name = ''.join(c if c.isalnum() or c == '_' else '_' for c in prompt[:30])
            out = OUTPUT_DIR / f"base_{i:02d}_{name}.wav"
            scipy.io.wavfile.write(str(out), sr, (audio * 32767).astype(np.int16))
            print(f"  {out.name} ({duration:.1f}s, {gen_time:.1f}s gen)")
        except Exception as e:
            print(f"  ERROR: {e}")

    # --- LoRA model ---
    print("\n" + "="*60)
    print("GENERATING WITH LoRA MODEL")
    print("="*60)

    if not LORA_PATH.exists():
        print(f"No LoRA checkpoint at {LORA_PATH}")
        print("Run train_musicgen.py first.")
        return

    print(f"Loading LoRA from {LORA_PATH}...")
    base = MusicgenForConditionalGeneration.from_pretrained(MODEL_NAME)
    lora_model = PeftModel.from_pretrained(base, LORA_PATH)

    for i, prompt in enumerate(prompts[:5]):
        print(f"\n[{i+1}/5] {prompt[:70]}...")
        try:
            audio, duration, gen_time = generate_audio(prompt, lora_model, processor, max_new_tokens=1024)
            name = ''.join(c if c.isalnum() or c == '_' else '_' for c in prompt[:30])
            out = OUTPUT_DIR / f"lora_{i:02d}_{name}.wav"
            scipy.io.wavfile.write(str(out), sr, (audio * 32767).astype(np.int16))
            print(f"  {out.name} ({duration:.1f}s, {gen_time:.1f}s gen)")
        except Exception as e:
            print(f"  ERROR: {e}")

    print("\n" + "="*60)
    print("DONE! Generated files in generated/")
    print("="*60)

    # List generated files
    files = sorted(list(OUTPUT_DIR.glob("*.wav")))
    print(f"\nGenerated {len(files)} audio files:")
    for f in files:
        print(f"  {f.name} ({f.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
