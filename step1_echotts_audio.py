#!/usr/bin/env python3
"""
Step 1: Generate 100 English audio files using EchoTTS (no speaker reference).

Reads the first 100 items from the TTS manifest. Each item gets a unique
rng_seed so the model produces a distinct random voice. Because speaker_audio
is None, EchoTTS generates conversational voices from its training data.

Output: echotts_audio/{speaker_id}.wav (44.1 kHz mono)
"""

import json
import os
import re
import logging
from pathlib import Path
from functools import partial

import torch
import torchaudio

BASE_DIR = Path(__file__).parent.resolve()
AUDIO_DIR = BASE_DIR / "echotts_audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

_tts_manifest_env = os.environ.get("TTS_MANIFEST")
if not _tts_manifest_env:
    raise RuntimeError("TTS_MANIFEST environment variable is not set.")
TTS_MANIFEST = Path(_tts_manifest_env)

SAMPLE_RATE = 44100


def setup_logging():
    log_path = BASE_DIR / "step1_echotts.log"
    logger = logging.getLogger("echotts")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.addHandler(logging.StreamHandler())
    logger.addHandler(logging.FileHandler(str(log_path)))
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    for h in logger.handlers:
        h.setFormatter(fmt)
    return logger


def sanitize_text(text: str) -> str:
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'\(.*?\)', '', text)
    text = re.sub(r'\b[Hh]a[Hh]a[Hh]?a?\b', '', text)
    text = re.sub(r'\b[Hh]eh[Hh]?e?h?\b', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def main():
    logger = setup_logging()

    # Load first 100 texts
    with open(TTS_MANIFEST, "r", encoding="utf-8") as f:
        manifest = json.load(f)[:100]

    logger.info(f"Loaded {len(manifest)} texts")

    # Skip already generated
    to_generate = []
    for item in manifest:
        speaker_id = item["id"].replace("en_speaker_", "echo_speaker_")
        out_path = AUDIO_DIR / f"{speaker_id}.wav"
        if not out_path.exists():
            to_generate.append((item, speaker_id))

    if not to_generate:
        logger.info("All audio already generated!")
        return

    logger.info(f"Will generate {len(to_generate)} audio files ({100 - len(to_generate)} already exist)")

    # Load EchoTTS models
    logger.info("Loading EchoTTS models...")
    from echo_tts.inference import (
        load_model_from_hf,
        load_fish_ae_from_hf,
        load_pca_state_from_hf,
        sample_pipeline,
        sample_euler_cfg_independent_guidances,
    )

    model = load_model_from_hf(delete_blockwise_modules=True)
    fish_ae = load_fish_ae_from_hf()
    pca_state = load_pca_state_from_hf()
    logger.info("Models loaded!")

    # Sampler — tuned for conversational output
    sample_fn = partial(
        sample_euler_cfg_independent_guidances,
        num_steps=40,
        cfg_scale_text=3.0,
        cfg_scale_speaker=8.0,
        cfg_min_t=0.5,
        cfg_max_t=1.0,
        truncation_factor=None,
        rescale_k=None,
        rescale_sigma=None,
        speaker_kv_scale=None,
        speaker_kv_max_layers=None,
        speaker_kv_min_t=None,
        sequence_length=640,
    )

    stats = {"success": 0, "failed": 0}
    total = len(to_generate)

    for idx, (item, speaker_id) in enumerate(to_generate):
        text = sanitize_text(item["text"])
        if not text:
            stats["failed"] += 1
            logger.warning(f"[{idx+1}/{total}] {speaker_id} — empty text, skipping")
            continue

        logger.info(f"[{idx+1}/{total}] {speaker_id} [seed={idx}]: {text[:60]}...")

        try:
            audio_out, _ = sample_pipeline(
                model=model,
                fish_ae=fish_ae,
                pca_state=pca_state,
                sample_fn=sample_fn,
                text_prompt=text,
                speaker_audio=None,
                rng_seed=idx,
            )

            out_path = AUDIO_DIR / f"{speaker_id}.wav"
            torchaudio.save(str(out_path), audio_out[0].cpu(), SAMPLE_RATE)
            duration = audio_out.shape[-1] / SAMPLE_RATE
            stats["success"] += 1
            logger.info(f"  -> {out_path.name} ({duration:.1f}s)")

        except Exception as e:
            stats["failed"] += 1
            logger.error(f"  {speaker_id} FAILED: {e}")

    # Save manifest for this pipeline
    echo_manifest = []
    for i, item in enumerate(manifest):
        speaker_id = item["id"].replace("en_speaker_", "echo_speaker_")
        audio_path = AUDIO_DIR / f"{speaker_id}.wav"
        echo_manifest.append({
            "id": speaker_id,
            "text": item["text"],
            "emotion": item.get("emotion", ""),
            "echotts_audio": str(audio_path) if audio_path.exists() else "",
        })

    with open(BASE_DIR / "echotts_manifest.json", "w", encoding="utf-8") as f:
        json.dump(echo_manifest, f, ensure_ascii=False, indent=2)

    logger.info("=" * 60)
    logger.info("FINAL SUMMARY")
    logger.info(f"Success: {stats['success']}/{total} ({stats['failed']} failed)")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
