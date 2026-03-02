# Yiddish Text-to-Speech (TTS) System

A complete pipeline for training and deploying a Yiddish TTS model using
**Meta MMS-TTS** fine-tuned on the OmniASR Yiddish dataset (`ydd_Hebr`).

## Overview

This project:
1. Downloads the Yiddish subset (`ydd_Hebr`) from Meta's [Omnilingual ASR Corpus](https://huggingface.co/datasets/facebook/omnilingual-asr-corpus)
2. Preprocesses ~3,000 audio samples for TTS training
3. Fine-tunes the MMS-TTS Yiddish checkpoint (`facebook/mms-tts-ydd`) using VITS fine-tuning
4. Serves the model via a FastAPI endpoint on RunPod GPU

## Top 5 Easiest TTS Models to Train

| Rank | Model | Min Data | GPU Needed | Low-Resource | Notes |
|------|-------|----------|------------|-------------|-------|
| 1 | **Piper TTS** | 5 min audio | 8 GB VRAM | Excellent | VITS-based, runs on CPU at inference |
| 2 | **SpeechT5** | ~10 hrs | 4 GB VRAM | Good | HuggingFace Trainer integration |
| 3 | **XTTS v2** | Seconds (clone) | 16 GB VRAM | Good (related langs) | 17 languages, Gradio fine-tune UI |
| 4 | **F5-TTS** | 10-60 min | 10 GB VRAM | Good | No phoneme alignment needed |
| 5 | **Orpheus TTS** | ~3 hrs | 16 GB VRAM | Moderate | Llama-based, LoRA fine-tuning |

## Why MMS-TTS for Yiddish? (Sub-Agent Research Finding)

A dedicated research sub-agent evaluated 8 TTS models for Yiddish suitability.
**MMS-TTS was the clear winner** over XTTS v2 and others:

| Criteria | MMS-TTS | XTTS v2 | VITS | Piper | SpeechT5 |
|----------|---------|---------|------|-------|----------|
| Pre-trained Yiddish | Yes (`mms-tts-ydd`) | No | No | No | No |
| Hebrew script support | Native | No (needs tokenizer retrain) | Via graphemes | Via pygoruut | Needs conversion |
| Min fine-tune data | 80-150 samples | 100+ hours | 50-150 samples | 5 min | ~10K samples |
| Model size | 83M params | 443M params | ~83M | 5-32M | 143M |
| Fine-tune time | ~20 minutes | Hours-days | Hours | Hours | Hours |
| License | CC-BY-NC 4.0 | MPL-2.0 | MIT | MIT | MIT |

### Key Advantages of MMS-TTS for Yiddish
- **Pre-trained Yiddish checkpoint exists** (`facebook/mms-tts-ydd`) - trained on ~32 hrs of Yiddish audio
- **Extraordinary data efficiency** - 80-150 samples minimum; our ~3,000 samples = 20-40x the minimum
- **Handles Hebrew script natively** - no transliteration or custom phonemizer needed
- **Proven for low-resource languages** - successfully used for Shan, Marma, Thai, Faroese
- **Simple infrastructure** - single GPU, ~20 minutes of fine-tuning, full HuggingFace integration

### Why NOT XTTS v2 for Yiddish
- BPE tokenizer does NOT include Hebrew characters (requires retraining)
- Adding a new language requires 100+ hours of data (we have ~3,000 samples)
- Hebrew is not among the 17 supported languages

## Dataset

- **Source**: `facebook/omnilingual-asr-corpus` -> subset `ydd_Hebr`
- **Language code**: `ydd_Hebr` (Eastern Yiddish, Hebrew script)
- **Expected samples**: ~3,000 audio-text pairs
- **License**: CC-BY-4.0
- **Additional**: REYD corpus (4,892 clips, ~8 hrs, 3 speakers) available for augmentation

## Quick Start

```bash
# Build the Docker image
docker build -t yiddish-tts .

# Run locally with GPU
docker run --gpus all -p 8000:8000 yiddish-tts

# Or deploy to RunPod
python scripts/deploy_runpod.py
```

## Project Structure

```
yiddish-tts/
├── Dockerfile                  # GPU-enabled Docker image
├── requirements.txt            # Python dependencies
├── configs/
│   └── mms_finetune.json       # MMS-TTS fine-tuning configuration
├── scripts/
│   ├── download_dataset.py     # Download OmniASR Yiddish data
│   ├── preprocess.py           # Preprocess audio for TTS training
│   ├── train.py                # Fine-tune MMS-TTS Yiddish
│   ├── inference.py            # Run inference / generate speech
│   ├── api_server.py           # FastAPI server for TTS endpoint
│   └── deploy_runpod.py        # RunPod deployment script
└── data/                       # Downloaded and processed data
```

## API Usage

Once deployed, the API exposes:

```bash
# Generate speech from text
curl -X POST http://<endpoint>:8000/tts \
  -H "Content-Type: application/json" \
  -d '{"text": "שלום וועלט", "language": "yi"}' \
  --output output.wav

# Health check
curl http://<endpoint>:8000/health
```

## Two-Tier Strategy

### Tier 1: Fine-tune MMS-TTS (recommended first approach)
- Load `facebook/mms-tts-ydd` pre-trained checkpoint
- Fine-tune using `ylacombe/finetune-hf-vits` methodology
- Evaluate output quality with OmniASR test samples

### Tier 2: Train VITS from scratch (if Tier 1 quality is insufficient)
- Combine OmniASR data + REYD corpus (~8,000+ samples)
- Use Hebrew grapheme-level input (following REYD methodology)
- Train VITS with multi-speaker support

## References

- [OmniASR Paper](https://arxiv.org/abs/2511.09690)
- [OmniASR Dataset](https://huggingface.co/datasets/facebook/omnilingual-asr-corpus)
- [Meta MMS-TTS Yiddish](https://huggingface.co/facebook/mms-tts-ydd)
- [REYD Yiddish TTS (Interspeech 2022)](https://www.isca-archive.org/interspeech_2022/webber22_interspeech.html)
- [finetune-hf-vits](https://github.com/ylacombe/finetune-hf-vits)
- [Piper TTS](https://github.com/rhasspy/piper)
- [SpeechT5](https://huggingface.co/microsoft/speecht5_tts)
- [XTTS v2](https://huggingface.co/coqui/XTTS-v2)
- [F5-TTS](https://github.com/SWivid/F5-TTS)
- [Orpheus TTS](https://github.com/canopyai/Orpheus-TTS)
