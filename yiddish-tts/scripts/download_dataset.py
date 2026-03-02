#!/usr/bin/env python3
"""
Download the Yiddish (ydd_Hebr) subset from Meta's OmniASR corpus on Hugging Face.

Dataset: facebook/omnilingual-asr-corpus
Subset:  ydd_Hebr (Eastern Yiddish, Hebrew script)
License: CC-BY-4.0

The dataset contains ~3,000 samples (~12.8 hours) of spontaneous Yiddish speech
recorded at 16 kHz mono in FLAC format.

Columns: audio, raw_text, language, iso_639_3, iso_15924, glottocode,
         prompt_id, prompt, speaker_id, segment_id
"""

import argparse
import json
import os
from pathlib import Path

import soundfile as sf
from datasets import load_dataset
from tqdm import tqdm


def download_yiddish_dataset(output_dir: str, max_samples: int | None = None):
    """Download and save the OmniASR Yiddish dataset to disk."""

    output_path = Path(output_dir)
    audio_dir = output_path / "wavs"
    audio_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Downloading OmniASR Yiddish Dataset")
    print("=" * 60)
    print(f"Dataset:  facebook/omnilingual-asr-corpus")
    print(f"Subset:   ydd_Hebr (Eastern Yiddish)")
    print(f"Expected: ~3,000 samples, ~12.8 hours")
    print(f"Output:   {output_path}")
    print()

    # Load the dataset with ydd_Hebr (Eastern Yiddish, Hebrew script)
    dataset = None
    for lang_code in ["ydd_Hebr", "yid_Hebr", "yih_Hebr"]:
        try:
            print(f"Trying language code: {lang_code}...")
            dataset = load_dataset(
                "facebook/omnilingual-asr-corpus",
                lang_code,
                trust_remote_code=True,
            )
            print(f"  -> Loaded successfully with code: {lang_code}")
            break
        except Exception as e:
            print(f"  -> Not found: {e}")
            continue

    if dataset is None:
        print("\nERROR: Could not find Yiddish subset in OmniASR corpus.")
        print("Please verify the config name at:")
        print("  https://huggingface.co/datasets/facebook/omnilingual-asr-corpus")
        return

    # Process all available splits
    metadata = []
    speakers = set()
    total_duration = 0.0
    sample_count = 0

    for split_name in dataset:
        split_data = dataset[split_name]
        print(f"\nProcessing split: {split_name} ({len(split_data)} samples)")

        for i, sample in enumerate(tqdm(split_data, desc=f"  {split_name}")):
            if max_samples and sample_count >= max_samples:
                break

            # Extract audio (FLAC at 16kHz)
            audio = sample["audio"]
            audio_array = audio["array"]
            sample_rate = audio["sampling_rate"]

            # Save as WAV for compatibility
            filename = f"ydd_{split_name}_{i:05d}.wav"
            audio_path = audio_dir / filename
            sf.write(str(audio_path), audio_array, sample_rate)

            # Extract text - OmniASR uses 'raw_text' column
            text = sample.get("raw_text", sample.get("text", sample.get("sentence", "")))
            speaker_id = sample.get("speaker_id", "unknown")
            speakers.add(speaker_id)

            duration = len(audio_array) / sample_rate
            total_duration += duration

            metadata.append({
                "audio_file": f"wavs/{filename}",
                "text": text,
                "duration": round(duration, 2),
                "sample_rate": sample_rate,
                "split": split_name,
                "speaker_id": speaker_id,
                "language": sample.get("language", "ydd_Hebr"),
                "prompt": sample.get("prompt", ""),
                "original_index": i,
            })

            sample_count += 1

        if max_samples and sample_count >= max_samples:
            break

    # Save metadata as JSON
    metadata_path = output_path / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    # Save pipe-delimited metadata for VITS training
    csv_path = output_path / "metadata.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        for entry in metadata:
            wav_name = Path(entry["audio_file"]).stem
            f.write(f"{wav_name}|{entry['text']}|{entry['speaker_id']}\n")

    # Save speaker list
    speaker_path = output_path / "speakers.json"
    with open(speaker_path, "w", encoding="utf-8") as f:
        json.dump(sorted(list(speakers)), f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Download complete!")
    print(f"{'=' * 60}")
    print(f"  Total samples:  {sample_count}")
    print(f"  Total duration: {total_duration/3600:.2f} hours ({total_duration/60:.1f} min)")
    print(f"  Speakers:       {len(speakers)}")
    print(f"  Audio files:    {audio_dir}")
    print(f"  Metadata JSON:  {metadata_path}")
    print(f"  Metadata CSV:   {csv_path}")
    print(f"  Speakers file:  {speaker_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download OmniASR Yiddish dataset")
    parser.add_argument(
        "--output-dir", type=str, default="/app/data/yiddish",
        help="Directory to save the dataset",
    )
    parser.add_argument(
        "--max-samples", type=int, default=None,
        help="Maximum number of samples to download (None = all)",
    )
    args = parser.parse_args()
    download_yiddish_dataset(args.output_dir, args.max_samples)
