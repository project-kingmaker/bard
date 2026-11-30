#!/usr/bin/env python3
"""
Train MusicGen-small with LoRA on jazz/blues dataset.
- LoRA on decoder attention q_proj and k_proj only
- Frozen text_encoder (T5-small) and audio_encoder (Encodec)
- Calls decoder directly with correct attention masks
"""
import json, math, time
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import MusicgenForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model
import warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# Config
MODEL_NAME = "facebook/musicgen-small"
DATA_DIR = Path("dataset")
OUTPUT_DIR = Path("musicgen_lora_training")
EPOCHS = 10
BATCH_SIZE = 1
LR = 2e-4
WARMUP_STEPS = 100
SAVE_EVERY = 2
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
NUM_CODEBOOKS = 4
TOKEN_TRUNCATION = 3000

torch.manual_seed(42)


def call_musicgen_decoder(model, audio_codes, text_embeds):
    """Run one training step through the decoder directly."""
    bsz = audio_codes.shape[0]
    frames = audio_codes.shape[2]
    
    decoder_input_ids = audio_codes.reshape(bsz * NUM_CODEBOOKS, frames)
    decoder_attn_mask = torch.ones(bsz, frames, device=DEVICE)
    
    encoder_hidden_states = text_embeds
    if text_embeds.shape[-1] != model.config.decoder.hidden_size:
        encoder_hidden_states = model.enc_to_dec_proj(text_embeds)
    
    encoder_attn_mask = torch.ones(bsz, text_embeds.shape[1], device=DEVICE, dtype=torch.long)
    labels = audio_codes.transpose(1, 2)  # [bsz, frames, 4]
    
    decoder_outputs = model.decoder(
        input_ids=decoder_input_ids,
        attention_mask=decoder_attn_mask,
        encoder_hidden_states=encoder_hidden_states,
        encoder_attention_mask=encoder_attn_mask,
        labels=labels,
        use_cache=False,
    )
    
    return decoder_outputs.loss, decoder_outputs


def create_dataloader():
    from torch.utils.data import Dataset, DataLoader

    data_files = sorted(DATA_DIR.glob("*.pt"))

    class MusicGenDataset(Dataset):
        def __init__(self, data_files, max_tokens=TOKEN_TRUNCATION):
            self.samples = []
            for f in data_files:
                data = torch.load(f, map_location="cpu", weights_only=False)
                tokens_2d = data["audio_codes_2d"][:NUM_CODEBOOKS, :max_tokens // NUM_CODEBOOKS]
                self.samples.append({
                    "audio_codes_2d": tokens_2d,
                    "text_embeds": data["text_embeds"].squeeze(0),
                    "text_attn_mask": data["text_attn_mask"].squeeze(0),
                    "prompt": data["prompt"],
                })
            print(f"Loaded {len(self.samples)} samples from {DATA_DIR}")

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            s = self.samples[idx]
            return {
                "audio_codes_2d": s["audio_codes_2d"],
                "text_embeds": s["text_embeds"],
                "text_attn_mask": s["text_attn_mask"],
                "prompt": s["prompt"],
            }

    return DataLoader(
        MusicGenDataset(data_files),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )


def get_lr_scheduler(optimizer, total_steps):
    from torch.optim.lr_scheduler import LambdaLR

    def lr_lambda(current_step):
        if current_step < WARMUP_STEPS:
            return current_step / WARMUP_STEPS
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * (current_step - WARMUP_STEPS) / (total_steps - WARMUP_STEPS))))

    return LambdaLR(optimizer, lr_lambda)


def main():
    print(f"Device: {DEVICE}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Epochs: {EPOCHS}")
    print(f"  LR: {LR}")
    print(f"  Num codebooks: {NUM_CODEBOOKS}")

    OUTPUT_DIR.mkdir(exist_ok=True)

    # Load base model
    print(f"\nLoading {MODEL_NAME}...")
    base_model = MusicgenForConditionalGeneration.from_pretrained(MODEL_NAME)
    base_model = base_model.to(DEVICE)
    for name, param in base_model.named_parameters():
        if 'text_encoder' in name or 'audio_encoder' in name:
            param.requires_grad = False

    # Apply LoRA to base model
    print("Applying LoRA...")
    lora_config = LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "k_proj"],
        lora_dropout=0.1, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_config)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Trainable params: {trainable_params:,} ({trainable_params/total_params*100:.2f}%)")
    print(f"  Total params: {total_params:,}")

    # Check for resume checkpoint (best one from previous runs)
    checkpoint_path = OUTPUT_DIR / "checkpoint_epoch_008"
    if checkpoint_path.exists():
        print(f"\nFound checkpoint at {checkpoint_path}, resuming...")
        # Load the LoRA adapter saved by save_pretrained
        from peft import PeftModel, PeftModelForCausalLM
        try:
            # Load the state dict directly from checkpoint (avoids double-wrapping)
            model.load_state_dict(torch.load(checkpoint_path / "model_state.pt", weights_only=False))
            # Re-enable gradients on LoRA params
            for name, param in model.named_parameters():
                if 'lora' in name:
                    param.requires_grad = True
            print(f"  Resumed LoRA weights from epoch 8")
        except Exception as e:
            print(f"  Failed to load checkpoint: {e}")
    else:
        checkpoint_path = None

    dataloader = create_dataloader()
    steps_per_epoch = len(dataloader)
    total_steps = steps_per_epoch * EPOCHS
    print(f"  Steps per epoch: {steps_per_epoch}")
    print(f"  Total steps: {total_steps}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR, weight_decay=0.01,
    )
    scheduler = get_lr_scheduler(optimizer, total_steps)

    model.train()
    global_step = 0
    best_loss = float('inf')
    start_epoch = 9 if checkpoint_path else 1

    for epoch in range(start_epoch, EPOCHS + 1):
        epoch_start = time.time()
        epoch_loss = 0.0

        for batch_idx, batch in enumerate(dataloader):
            audio_codes = batch["audio_codes_2d"].to(DEVICE)
            text_embeds = batch["text_embeds"].to(DEVICE)

            loss, _ = call_musicgen_decoder(model, audio_codes, text_embeds)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            global_step += 1

            if (batch_idx + 1) % 10 == 0 or batch_idx == 0:
                lr = scheduler.get_last_lr()[0]
                elapsed = time.time() - epoch_start
                print(f"  Epoch {epoch:2d}/{EPOCHS} Step {global_step:5d} "
                      f"Loss: {loss.item():.4f} LR: {lr:.2e} "
                      f"Time: {elapsed:.1f}s")

        avg_loss = epoch_loss / len(dataloader)
        epoch_time = time.time() - epoch_start
        print(f"  Epoch {epoch:2d}/{EPOCHS} Avg Loss: {avg_loss:.4f} Time: {epoch_time:.1f}s")

        # Save checkpoint (LoRA adapter)
        ckpt_path = OUTPUT_DIR / f"checkpoint_epoch_{epoch:03d}"
        model.save_pretrained(ckpt_path)
        
        # Also save plain state dict for reliable resumption
        torch.save(model.state_dict(), ckpt_path / "model_state.pt")
        print(f"  Saved checkpoint to {ckpt_path}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_path = OUTPUT_DIR / "best"
            model.save_pretrained(best_path)
            print(f"  New best loss: {best_loss:.4f} -> {best_path}")

    # Save final model
    final_path = OUTPUT_DIR / "final"
    model.save_pretrained(final_path)
    print(f"\nTraining complete!")
    print(f"  Best loss: {best_loss:.4f}")
    print(f"  Final model: {final_path}")


if __name__ == "__main__":
    main()
