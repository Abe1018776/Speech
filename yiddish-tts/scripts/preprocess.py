#!/usr/bin/env python3
"""
Preprocess downloaded OmniASR Yiddish audio for MMS-TTS VITS fine-tuning.

Steps:
1. Resample audio to 16000 Hz (MMS-TTS native rate)
2. Normalize audio levels
3. Trim silence
4. Filter by duration (0.5-15 seconds)
5. Generate training/validation split
6. Create VITS-compatible dataset format
"""

import argparse
import json
import random
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm


def preprocess_audio(
    input_path: str,
    output_sample_rate: int = 16000,
    min_duration: float = 0.5,
    max_duration: float = 15.0,
    trim_db: int = 30,
) -> np.ndarray | None:
    """Load, resample, normalize, and trim a single audio file."""
    try:
        audio, sr = librosa.load(input_path, sr=output_sample_rate, mono=True)

        # Trim leading/trailing silence
        audio_trimmed, _ = librosa.effects.trim(audio, top_db=trim_db)

        duration = len(audio_trimmed) / output_sample_rate
        if duration < min_duration or duration > max_duration:
            return None

        # Normalize to [-1, 1]
        peak = np.abs(audio_trimmed).max()
        if peak > 0:
            audio_trimmed = audio_trimmed / peak * 0.95

        return audio_trimmed
    except Exception as e:
        print(f"  Error processing {input_path}: {e}")
        return None


def preprocess_dataset(
    data_dir: str,
    output_dir: str,
    eval_ratio: float = 0.1,
    sample_rate: int = 16000,
):
    """Preprocess the full Yiddish dataset for MMS-TTS VITS fine-tuning."""
    data_path = Path(data_dir)
    out_path = Path(output_dir)

    train_dir = out_path / "train" / "wavs"
    eval_dir = out_path / "eval" / "wavs"
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Load metadata
    metadata_path = data_path / "metadata.json"
    with open(metadata_path, encoding="utf-8") as f:
        metadata = json.load(f)

    print(f"Processing {len(metadata)} samples at {sample_rate} Hz...")

    processed = []
    skipped = 0

    for entry in tqdm(metadata, desc="Preprocessing"):
        audio_path = data_path / entry["audio_file"]
        audio = preprocess_audio(str(audio_path), output_sample_rate=sample_rate)

        if audio is None:
            skipped += 1
            continue

        processed.append({
            "audio": audio,
            "text": entry["text"],
            "duration": len(audio) / sample_rate,
            "filename": Path(entry["audio_file"]).stem,
            "speaker_id": entry.get("speaker_id", "speaker_0"),
        })

    print(f"\nProcessed: {len(processed)} | Skipped: {skipped}")

    # Shuffle and split
    random.seed(42)
    random.shuffle(processed)
    split_idx = int(len(processed) * (1 - eval_ratio))
    train_data = processed[:split_idx]
    eval_data = processed[split_idx:]

    def save_split(data, split_dir, split_name):
        meta_entries = []
        total_dur = 0.0
        for item in tqdm(data, desc=f"Saving {split_name}"):
            wav_path = split_dir / f"{item['filename']}.wav"
            sf.write(str(wav_path), item["audio"], sample_rate)
            total_dur += item["duration"]
            meta_entries.append({
                "audio_file": f"wavs/{item['filename']}.wav",
                "text": item["text"],
                "speaker_name": item["speaker_id"],
                "language": "yi",
                "duration": round(item["duration"], 2),
            })

        # Write metadata CSV (pipe-delimited for VITS)
        csv_path = split_dir.parent / "metadata.csv"
        with open(csv_path, "w", encoding="utf-8") as f:
            for entry in meta_entries:
                wav_name = Path(entry["audio_file"]).stem
                f.write(f"{wav_name}|{entry['text']}|{entry['speaker_name']}\n")

        # Write metadata JSON
        json_path = split_dir.parent / "metadata.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(meta_entries, f, ensure_ascii=False, indent=2)

        return len(meta_entries), total_dur

    n_train, dur_train = save_split(train_data, train_dir, "train")
    n_eval, dur_eval = save_split(eval_data, eval_dir, "eval")

    print(f"\nPreprocessing complete!")
    print(f"  Train: {n_train} samples, {dur_train/60:.1f} min -> {out_path / 'train'}")
    print(f"  Eval:  {n_eval} samples, {dur_eval/60:.1f} min -> {out_path / 'eval'}")
    print(f"  Total: {(dur_train + dur_eval)/60:.1f} min ({(dur_train + dur_eval)/3600:.2f} hrs)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess Yiddish audio for MMS-TTS")
    parser.add_argument("--data-dir", type=str, default="/app/data/yiddish")
    parser.add_argument("--output-dir", type=str, default="/app/data/yiddish_processed")
    parser.add_argument("--eval-ratio", type=float, default=0.1)
    parser.add_argument("--sample-rate", type=int, default=16000)
    args = parser.parse_args()

    preprocess_dataset(args.data_dir, args.output_dir, args.eval_ratio, args.sample_rate)
