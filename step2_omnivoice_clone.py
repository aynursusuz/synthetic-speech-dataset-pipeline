#!/usr/bin/env python3
"""
Step 2: Voice-clone with OmniVoice using the EchoTTS audio as reference.

Reads the first 100 items from the clone manifest (distinct texts from
those used in step 1) and, for each one, clones the voice from the matching
EchoTTS output produced in step 1.

Output: omnivoice_clone/{clone_id}.wav (24 kHz mono)
"""

import json
import os
import re
import logging
from pathlib import Path

import torch
import torchaudio
from omnivoice import OmniVoice

BASE_DIR = Path(__file__).parent.resolve()
ECHO_AUDIO_DIR = BASE_DIR / "echotts_audio"
CLONE_DIR = BASE_DIR / "omnivoice_clone"
CLONE_DIR.mkdir(parents=True, exist_ok=True)

_clone_manifest_env = os.environ.get("CLONE_MANIFEST")
if not _clone_manifest_env:
    raise RuntimeError("CLONE_MANIFEST environment variable is not set.")
CLONE_MANIFEST_SRC = Path(_clone_manifest_env)

SAMPLE_RATE = 24000
MAX_RETRIES = 3

# Audio quality thresholds
MAX_SILENCE_RATIO = 0.25
MIN_MEAN_AMPLITUDE = 0.02
MIN_DURATION_PER_CHAR = 0.03
MIN_MID_ENERGY_RATIO = 0.08


def setup_logging():
    log_path = BASE_DIR / "step2_omnivoice.log"
    logger = logging.getLogger("omnivoice_clone")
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


def check_audio_quality(wav: torch.Tensor, sr: int, text: str) -> tuple[bool, list[str]]:
    issues = []
    abs_wav = wav.abs()
    duration = wav.shape[-1] / sr

    silence = (abs_wav < 0.01).float().mean().item()
    if silence > MAX_SILENCE_RATIO:
        issues.append(f"silence:{silence:.0%}")

    mean_amp = abs_wav.mean().item()
    if mean_amp < MIN_MEAN_AMPLITUDE:
        issues.append(f"low_amp:{mean_amp:.4f}")

    dur_per_char = duration / max(len(text), 1)
    if dur_per_char < MIN_DURATION_PER_CHAR:
        issues.append(f"short:{dur_per_char:.3f}s/char")

    if wav.shape[-1] > 2048:
        spec = torch.fft.rfft(wav[0].unfold(0, 2048, 512), dim=-1).abs()
        freqs = torch.linspace(0, sr / 2, spec.shape[-1])
        low = spec[:, freqs < 1000].mean().item()
        mid = spec[:, (freqs >= 1000) & (freqs < 4000)].mean().item()
        if low > 0:
            ratio = mid / low
            if ratio < MIN_MID_ENERGY_RATIO:
                issues.append(f"muffled:{ratio:.3f}")

    return len(issues) == 0, issues


def main():
    logger = setup_logging()

    # Load EchoTTS manifest
    echo_manifest_path = BASE_DIR / "echotts_manifest.json"
    if not echo_manifest_path.exists():
        logger.error("EchoTTS manifest not found. Run step1_echotts_audio.py first!")
        return

    with open(echo_manifest_path, "r", encoding="utf-8") as f:
        echo_manifest = json.load(f)

    # Load first 100 clone texts (unused)
    with open(CLONE_MANIFEST_SRC, "r", encoding="utf-8") as f:
        clone_texts = json.load(f)[:100]

    # Build lookup: echo speaker → {text, audio}
    echo_lookup = {}
    for item in echo_manifest:
        echo_lookup[item["id"]] = {
            "text": item["text"],
            "audio": item.get("echotts_audio", ""),
        }

    logger.info(f"Loaded {len(echo_manifest)} echo items, {len(clone_texts)} clone texts")

    # Filter to items that need generation
    to_generate = []
    for i, item in enumerate(clone_texts):
        clone_id = item["id"].replace("en_clone_", "echo_clone_")
        ref_id = f"echo_speaker_{i:04d}"
        out_path = CLONE_DIR / f"{clone_id}.wav"
        if not out_path.exists():
            to_generate.append((item, clone_id, ref_id))

    if not to_generate:
        logger.info("All clones already generated!")
        return

    logger.info(f"Will generate {len(to_generate)} clones ({100 - len(to_generate)} already exist)")

    # Load OmniVoice
    logger.info("Loading OmniVoice model...")
    model = OmniVoice.from_pretrained(
        "k2-fsa/OmniVoice",
        device_map="cuda:0",
        dtype=torch.float16,
    )
    logger.info("OmniVoice loaded!")

    stats = {"passed_first": 0, "passed_retry": 0, "used_best": 0, "failed": 0, "no_ref": 0}
    total = len(to_generate)

    for idx, (item, clone_id, ref_id) in enumerate(to_generate):
        clone_text = sanitize_text(item["text"])
        if not clone_text:
            stats["failed"] += 1
            logger.warning(f"[{idx+1}/{total}] {clone_id} — empty text, skipping")
            continue

        ref_info = echo_lookup.get(ref_id, {})
        ref_audio_path = ref_info.get("audio", "")
        ref_text = sanitize_text(ref_info.get("text", ""))

        if not ref_audio_path or not Path(ref_audio_path).exists():
            stats["no_ref"] += 1
            logger.error(f"[{idx+1}/{total}] {clone_id} — ref audio not found: {ref_id}")
            continue

        logger.info(f"[{idx+1}/{total}] {clone_id} (clone from {ref_id}): {clone_text[:50]}...")

        try:
            prompt = model.create_voice_clone_prompt(
                ref_audio=ref_audio_path,
                ref_text=ref_text,
            )
        except Exception as e:
            stats["failed"] += 1
            logger.error(f"  Failed to create clone prompt: {e}")
            continue

        best_audio = None
        best_score = -1

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                # Same settings as existing OmniVoice pipeline
                audio = model.generate(
                    text=clone_text,
                    voice_clone_prompt=prompt,
                    language="English",
                    num_step=32,
                    denoise=True,
                    class_temperature=0.0,
                    postprocess_output=True,
                )
                wav = audio[0].cpu()

                passed, issues = check_audio_quality(wav, SAMPLE_RATE, clone_text)
                abs_wav = wav.abs()
                score = abs_wav.mean().item() * (1 - (abs_wav < 0.01).float().mean().item())

                if passed:
                    logger.info(f"  attempt {attempt} PASSED (score={score:.4f})")
                    best_audio = wav
                    if attempt == 1:
                        stats["passed_first"] += 1
                    else:
                        stats["passed_retry"] += 1
                    break

                logger.warning(f"  attempt {attempt} FAILED: {', '.join(issues)} (score={score:.4f})")
                if score > best_score:
                    best_score = score
                    best_audio = wav

            except Exception as e:
                logger.warning(f"  attempt {attempt}/{MAX_RETRIES} error: {e}")

        if best_audio is None:
            stats["failed"] += 1
            logger.error(f"  {clone_id} COMPLETELY FAILED")
            continue

        if attempt == MAX_RETRIES and best_score >= 0:
            stats["used_best"] += 1
            logger.warning(f"  all attempts failed, using best (score={best_score:.4f})")

        out_path = CLONE_DIR / f"{clone_id}.wav"
        torchaudio.save(str(out_path), best_audio, SAMPLE_RATE)
        duration = best_audio.shape[-1] / SAMPLE_RATE
        logger.info(f"  -> {out_path.name} ({duration:.1f}s)")

    # Save clone manifest
    clone_manifest = []
    for i, item in enumerate(clone_texts):
        clone_id = item["id"].replace("en_clone_", "echo_clone_")
        audio_path = CLONE_DIR / f"{clone_id}.wav"
        clone_manifest.append({
            "id": clone_id,
            "text": item["text"],
            "emotion": item.get("emotion", ""),
            "ref_speaker_id": f"echo_speaker_{i:04d}",
            "omnivoice_audio": str(audio_path) if audio_path.exists() else "",
        })

    with open(BASE_DIR / "clone_manifest.json", "w", encoding="utf-8") as f:
        json.dump(clone_manifest, f, ensure_ascii=False, indent=2)

    logger.info("=" * 60)
    logger.info("FINAL SUMMARY")
    logger.info(f"Stats: {stats}")
    generated = stats["passed_first"] + stats["passed_retry"] + stats["used_best"]
    logger.info(f"Generated: {generated}/{total} ({stats['failed']} failed, {stats['no_ref']} missing ref)")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
