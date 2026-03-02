#!/usr/bin/env python3
"""
FastAPI server for Yiddish TTS using fine-tuned MMS-TTS model.

Endpoints:
  POST /tts          - Generate speech from Yiddish text
  GET  /health       - Health check
  GET  /model-info   - Model and configuration info
"""

import io
import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

app = FastAPI(
    title="Yiddish TTS API",
    description="Text-to-Speech for Yiddish using fine-tuned Meta MMS-TTS (facebook/mms-tts-ydd)",
    version="1.0.0",
)

# Global model state
_model = None
_tokenizer = None
_device = None
_config = None


class TTSRequest(BaseModel):
    text: str = Field(..., description="Yiddish text to synthesize (Hebrew script)")
    speaking_rate: float = Field(1.0, ge=0.5, le=2.0, description="Speaking rate multiplier")
    noise_scale: float = Field(0.667, ge=0.0, le=1.0, description="Noise scale for variation")
    noise_scale_duration: float = Field(0.8, ge=0.0, le=1.0, description="Duration noise scale")
    output_format: str = Field("wav", description="Output format: wav or mp3")


class TTSResponse(BaseModel):
    text: str
    duration_seconds: float
    sample_rate: int
    generation_time_ms: float


def load_model():
    """Load the MMS-TTS model on startup."""
    global _model, _tokenizer, _device, _config

    # Load config
    config_path = os.environ.get("CONFIG_PATH", "/app/configs/mms_finetune.json")
    if Path(config_path).exists():
        with open(config_path, encoding="utf-8") as f:
            _config = json.load(f)
    else:
        _config = {"model": {"name": "facebook/mms-tts-ydd"}, "inference": {}}

    _device = "cuda" if torch.cuda.is_available() else "cpu"

    # Try fine-tuned model first, fall back to base
    model_path = os.environ.get("MODEL_PATH", "/app/checkpoints/yiddish-mms-tts/best")
    if not Path(model_path).exists():
        model_path = _config["model"]["name"]
        print(f"No fine-tuned model found, using base: {model_path}")

    from transformers import AutoTokenizer, VitsModel

    print(f"Loading model: {model_path} on {_device}")
    _model = VitsModel.from_pretrained(model_path).to(_device)
    _tokenizer = AutoTokenizer.from_pretrained(model_path)
    _model.eval()
    print("Model loaded successfully!")


@app.on_event("startup")
async def startup():
    load_model()


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model_loaded": _model is not None,
        "device": str(_device),
        "gpu_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


@app.get("/model-info")
async def model_info():
    return {
        "model": _config.get("model", {}).get("name", "unknown"),
        "architecture": "VITS (MMS-TTS)",
        "language": "Yiddish (ydd_Hebr)",
        "parameters": _config.get("model", {}).get("parameters", "83M"),
        "sample_rate": _model.config.sampling_rate if _model else 16000,
        "device": str(_device),
        "config": _config,
    }


@app.post("/tts")
async def text_to_speech(request: TTSRequest):
    if _model is None or _tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    start_time = time.time()

    # Tokenize and generate
    inputs = _tokenizer(request.text, return_tensors="pt").to(_device)

    with torch.no_grad():
        output = _model(
            **inputs,
            speaking_rate=request.speaking_rate,
            noise_scale=request.noise_scale,
            noise_scale_w=request.noise_scale_duration,
        )

    waveform = output.waveform[0].cpu().numpy()
    sample_rate = _model.config.sampling_rate
    generation_time = (time.time() - start_time) * 1000
    duration = len(waveform) / sample_rate

    # Write to buffer
    buffer = io.BytesIO()
    sf.write(buffer, waveform, sample_rate, format="WAV")
    buffer.seek(0)

    return StreamingResponse(
        buffer,
        media_type="audio/wav",
        headers={
            "Content-Disposition": f"attachment; filename=yiddish_tts_output.wav",
            "X-Duration-Seconds": str(round(duration, 3)),
            "X-Sample-Rate": str(sample_rate),
            "X-Generation-Time-Ms": str(round(generation_time, 1)),
        },
    )


@app.post("/tts/json")
async def text_to_speech_json(request: TTSRequest):
    """Return TTS metadata without the audio (for testing)."""
    if _model is None or _tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start_time = time.time()
    inputs = _tokenizer(request.text, return_tensors="pt").to(_device)

    with torch.no_grad():
        output = _model(
            **inputs,
            speaking_rate=request.speaking_rate,
            noise_scale=request.noise_scale,
            noise_scale_w=request.noise_scale_duration,
        )

    waveform = output.waveform[0].cpu().numpy()
    sample_rate = _model.config.sampling_rate
    generation_time = (time.time() - start_time) * 1000

    return TTSResponse(
        text=request.text,
        duration_seconds=round(len(waveform) / sample_rate, 3),
        sample_rate=sample_rate,
        generation_time_ms=round(generation_time, 1),
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("HOST", "0.0.0.0")
    uvicorn.run(app, host=host, port=port)
