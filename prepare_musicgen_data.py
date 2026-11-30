#!/usr/bin/env python3
"""
Prepare MusicGen training data from jazz/blues WAV files.
- Load WAV files, resample to 32kHz
- Encode with MusicGen's Encodec (4 codebooks)
- Load text prompts from lore JSON sidecars
- Save pre-encoded tokens + text for fast training
"""
import json, torch, torchaudio, numpy as np
from pathlib import Path
from transformers import MusicgenForConditionalGeneration, AutoProcessor
import warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

DATA_DIR = Path("jazz_blues")
OUTPUT_DIR = Path("dataset")
DEVICE = "cpu"

NUM_CODEBOOKS = 4

def main():
    print("Loading MusicGen for encoding...")
    model = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small")
    model = model.to(DEVICE)
    model.eval()
    audio_encoder = model.audio_encoder
    
    processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
    text_encoder = model.text_encoder
    text_encoder.eval()
    
    wav_files = sorted(DATA_DIR.glob("*.wav"))
    print(f"Found {len(wav_files)} WAV files")
    
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    for i, wav_path in enumerate(wav_files):
        json_path = wav_path.with_suffix(".json")
        if not json_path.exists():
            continue
        
        with open(json_path) as f:
            lore = json.load(f)
        
        prompt = lore["prompt"]
        
        waveform, sr = torchaudio.load(wav_path)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != 32000:
            waveform = torchaudio.functional.resample(waveform, sr, 32000)
        
        # Encode audio -> 4 codebooks
        with torch.no_grad():
            enc_output = audio_encoder.encode(waveform.to(DEVICE).unsqueeze(0))
            audio_codes = enc_output.audio_codes
        
        # audio_codes: [1, 1, 4, num_frames] -> squeeze to [4, num_frames]
        audio_codes = audio_codes.squeeze(0).squeeze(0)  # [4, num_frames]
        num_frames = audio_codes.shape[1]
        
        # For the model: decoder_input_ids needs shape [num_codebooks * num_frames] flattened
        # as [num_codebooks, num_frames] (each codebook is a row)
        # This is what the forward pass expects: (batch_size * num_codebooks, seq_len)
        # with batch_size=1: (num_codebooks, seq_len) = (4, num_frames)
        
        # For labels: shape should be (batch_size, seq_len, num_codebooks) = (1, num_frames, 4)
        # We save the flattened interleaved tokens for convenience
        flat_tokens = audio_codes.flatten()  # [num_frames * 4] interleaved
        
        # Encode text (T5)
        with torch.no_grad():
            text_inputs = processor(text=[prompt], padding=True, return_tensors="pt")
            text_embeds = text_encoder(**text_inputs.to(DEVICE)).last_hidden_state
            text_attn_mask = text_inputs["attention_mask"]
        
        torch.save({
            "audio_codes": flat_tokens,           # interleaved [num_frames * 4]
            "audio_codes_2d": audio_codes,        # [4, num_frames]
            "text_embeds": text_embeds,           # [1, text_seq, 768]
            "text_attn_mask": text_attn_mask,     # [1, text_seq]
            "prompt": prompt,
            "num_frames": num_frames,
            "wav_path": wav_path.name,
        }, OUTPUT_DIR / f"{wav_path.stem}.pt")
        
        if (i + 1) % 20 == 0:
            print(f"  Processed {i+1}/{len(wav_files)}: {wav_path.name} ({num_frames} frames, {flat_tokens.numel()} tokens)")
    
    print(f"\nDone! Saved {len(wav_files)} samples to {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
