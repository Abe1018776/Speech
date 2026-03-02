#!/usr/bin/env python3
"""
Run inference with the fine-tuned MMS-TTS Yiddish model.

Supports:
- Single text-to-speech generation
- Batch processing from a file
- Adjustable speaking rate and noise parameters
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoTokenizer, VitsModel


def load_model(model_path: str, device: str = "auto"):
    """Load the fine-tuned MMS-TTS model."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading model from: {model_path}")
    model = VitsModel.from_pretrained(model_path).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model.eval()

    print(f"Model loaded on {device}")
    return model, tokenizer, device


def synthesize(
    model,
    tokenizer,
    text: str,
    device: str,
    speaking_rate: float = 1.0,
    noise_scale: float = 0.667,
    noise_scale_duration: float = 0.8,
) -> tuple[np.ndarray, int]:
    """Generate speech from Yiddish text."""
    inputs = tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        output = model(
            **inputs,
            speaking_rate=speaking_rate,
            noise_scale=noise_scale,
            noise_scale_w=noise_scale_duration,
        )

    waveform = output.waveform[0].cpu().numpy()
    sample_rate = model.config.sampling_rate
    return waveform, sample_rate


def main():
    parser = argparse.ArgumentParser(description="Yiddish TTS inference")
    parser.add_argument(
        "--model-path", type=str,
        default="/app/checkpoints/yiddish-mms-tts/best",
        help="Path to fine-tuned model (or 'facebook/mms-tts-ydd' for base)",
    )
    parser.add_argument("--text", type=str, help="Yiddish text to synthesize")
    parser.add_argument(
        "--input-file", type=str,
        help="JSON file with list of texts to synthesize",
    )
    parser.add_argument("--output-dir", type=str, default="/app/output")
    parser.add_argument("--speaking-rate", type=float, default=1.0)
    parser.add_argument("--noise-scale", type=float, default=0.667)
    parser.add_argument("--noise-scale-duration", type=float, default=0.8)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    model, tokenizer, device = load_model(args.model_path, args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    texts = []
    if args.text:
        texts = [args.text]
    elif args.input_file:
        with open(args.input_file, encoding="utf-8") as f:
            data = json.load(f)
            texts = data if isinstance(data, list) else [item["text"] for item in data]
    else:
        # Demo texts in Yiddish
        texts = [
            "שלום וועלט",
            "וואס מאכסטו",
            "איך רעד יידיש",
        ]
        print("No input specified, using demo texts.")

    print(f"\nSynthesizing {len(texts)} utterances...")

    for i, text in enumerate(texts):
        print(f"  [{i+1}/{len(texts)}] {text[:50]}...")
        waveform, sample_rate = synthesize(
            model, tokenizer, text, device,
            speaking_rate=args.speaking_rate,
            noise_scale=args.noise_scale,
            noise_scale_duration=args.noise_scale_duration,
        )

        output_path = output_dir / f"output_{i:04d}.wav"
        sf.write(str(output_path), waveform, sample_rate)
        duration = len(waveform) / sample_rate
        print(f"         -> {output_path} ({duration:.2f}s)")

    print(f"\nDone! Generated {len(texts)} audio files in {output_dir}")


if __name__ == "__main__":
    main()
