#!/usr/bin/env python3
"""
Fine-tune Meta MMS-TTS Yiddish (facebook/mms-tts-ydd) on OmniASR data.

Uses the VITS architecture from the MMS-TTS pre-trained checkpoint.
The model already knows Yiddish phonotactics and Hebrew script --
fine-tuning with OmniASR data improves quality and speaker diversity.

Based on the ylacombe/finetune-hf-vits methodology.
"""

import argparse
import json
import os
from pathlib import Path

import torch
import torchaudio
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    VitsModel,
    VitsConfig,
)


class YiddishTTSDataset(Dataset):
    """Dataset for Yiddish TTS fine-tuning from preprocessed OmniASR data."""

    def __init__(self, data_dir: str, tokenizer, sample_rate: int = 16000,
                 max_audio_len: int = 16000 * 15):
        self.data_dir = Path(data_dir)
        self.tokenizer = tokenizer
        self.sample_rate = sample_rate
        self.max_audio_len = max_audio_len

        # Load metadata
        metadata_path = self.data_dir / "metadata.json"
        with open(metadata_path, encoding="utf-8") as f:
            self.metadata = json.load(f)

        print(f"Loaded {len(self.metadata)} samples from {data_dir}")

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        entry = self.metadata[idx]
        audio_path = self.data_dir / entry["audio_file"]

        # Load audio
        waveform, sr = torchaudio.load(str(audio_path))
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
        waveform = waveform.squeeze(0)

        # Truncate if too long
        if waveform.shape[0] > self.max_audio_len:
            waveform = waveform[:self.max_audio_len]

        # Tokenize text
        text = entry["text"]
        inputs = self.tokenizer(text, return_tensors="pt")
        input_ids = inputs["input_ids"].squeeze(0)

        return {
            "input_ids": input_ids,
            "waveform": waveform,
            "text": text,
        }


def collate_fn(batch):
    """Collate batch with padding."""
    input_ids = [item["input_ids"] for item in batch]
    waveforms = [item["waveform"] for item in batch]

    # Pad input_ids
    max_text_len = max(ids.shape[0] for ids in input_ids)
    padded_ids = torch.zeros(len(batch), max_text_len, dtype=torch.long)
    text_lengths = torch.zeros(len(batch), dtype=torch.long)
    for i, ids in enumerate(input_ids):
        padded_ids[i, :ids.shape[0]] = ids
        text_lengths[i] = ids.shape[0]

    # Pad waveforms
    max_wav_len = max(w.shape[0] for w in waveforms)
    padded_wavs = torch.zeros(len(batch), max_wav_len)
    wav_lengths = torch.zeros(len(batch), dtype=torch.long)
    for i, wav in enumerate(waveforms):
        padded_wavs[i, :wav.shape[0]] = wav
        wav_lengths[i] = wav.shape[0]

    return {
        "input_ids": padded_ids,
        "input_lengths": text_lengths,
        "waveform": padded_wavs,
        "waveform_lengths": wav_lengths,
    }


def train(config_path: str):
    """Run MMS-TTS fine-tuning."""

    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)

    train_cfg = config["training"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load pre-trained MMS-TTS Yiddish model
    model_name = config["model"]["name"]
    print(f"Loading pre-trained model: {model_name}")
    model = VitsModel.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = model.to(device)

    # Create datasets
    train_dir = Path(train_cfg["output_dir"]).parent.parent / "yiddish_processed" / "train"
    eval_dir = Path(train_cfg["output_dir"]).parent.parent / "yiddish_processed" / "eval"

    # Allow overriding data dirs via environment
    train_dir = Path(os.environ.get("TRAIN_DATA_DIR", str(train_dir)))
    eval_dir = Path(os.environ.get("EVAL_DATA_DIR", str(eval_dir)))

    sample_rate = config["dataset"]["target_sample_rate"]

    train_dataset = YiddishTTSDataset(str(train_dir), tokenizer, sample_rate=sample_rate)
    eval_dataset = YiddishTTSDataset(str(eval_dir), tokenizer, sample_rate=sample_rate)

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg["num_workers"],
        collate_fn=collate_fn,
        pin_memory=True,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=train_cfg["num_workers"],
        collate_fn=collate_fn,
        pin_memory=True,
    )

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        betas=(train_cfg["adam_beta1"], train_cfg["adam_beta2"]),
        weight_decay=train_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizer, gamma=train_cfg["lr_decay"]
    )

    # Training loop
    output_dir = Path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    scaler = torch.amp.GradScaler("cuda") if train_cfg["mixed_precision"] == "fp16" else None
    best_eval_loss = float("inf")

    print(f"\nStarting training for {train_cfg['num_epochs']} epochs")
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Eval samples:  {len(eval_dataset)}")
    print(f"  Batch size:    {train_cfg['batch_size']}")
    print(f"  Learning rate: {train_cfg['learning_rate']}")
    print()

    for epoch in range(1, train_cfg["num_epochs"] + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{train_cfg['num_epochs']}"):
            input_ids = batch["input_ids"].to(device)
            waveform = batch["waveform"].to(device)

            optimizer.zero_grad()

            if scaler:
                with torch.amp.autocast("cuda"):
                    outputs = model(
                        input_ids=input_ids,
                        labels=waveform,
                    )
                    loss = outputs.loss if hasattr(outputs, "loss") else outputs[0]
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["max_grad_norm"])
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(
                    input_ids=input_ids,
                    labels=waveform,
                )
                loss = outputs.loss if hasattr(outputs, "loss") else outputs[0]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["max_grad_norm"])
                optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)

        # Evaluation
        model.eval()
        eval_loss = 0.0
        n_eval = 0
        with torch.no_grad():
            for batch in eval_loader:
                input_ids = batch["input_ids"].to(device)
                waveform = batch["waveform"].to(device)
                outputs = model(input_ids=input_ids, labels=waveform)
                loss = outputs.loss if hasattr(outputs, "loss") else outputs[0]
                eval_loss += loss.item()
                n_eval += 1

        avg_eval_loss = eval_loss / max(n_eval, 1)

        print(f"  Epoch {epoch}: train_loss={avg_loss:.4f}, eval_loss={avg_eval_loss:.4f}, lr={scheduler.get_last_lr()[0]:.2e}")

        # Save checkpoint
        if epoch % train_cfg["save_every_n_epochs"] == 0:
            ckpt_dir = output_dir / f"checkpoint-epoch-{epoch}"
            model.save_pretrained(str(ckpt_dir))
            tokenizer.save_pretrained(str(ckpt_dir))
            print(f"  -> Saved checkpoint: {ckpt_dir}")

        # Save best model
        if avg_eval_loss < best_eval_loss:
            best_eval_loss = avg_eval_loss
            best_dir = output_dir / "best"
            model.save_pretrained(str(best_dir))
            tokenizer.save_pretrained(str(best_dir))
            print(f"  -> New best model (eval_loss={avg_eval_loss:.4f})")

    # Save final model
    final_dir = output_dir / "final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"\nTraining complete! Final model saved to: {final_dir}")
    print(f"Best model (eval_loss={best_eval_loss:.4f}) saved to: {output_dir / 'best'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune MMS-TTS on Yiddish data")
    parser.add_argument(
        "--config", type=str, default="/app/configs/mms_finetune.json",
        help="Path to training config JSON",
    )
    args = parser.parse_args()
    train(args.config)
