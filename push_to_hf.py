#!/usr/bin/env python3
"""
Publish the combined EchoTTS + OmniVoice clone dataset to HuggingFace.

Merges the outputs of step 1 (100 EchoTTS samples) and step 2 (100 OmniVoice
clones) into a single dataset with columns: audio, text, speaker_id.
"""

import json
import os
from pathlib import Path
from datasets import Dataset, Audio

BASE_DIR = Path(__file__).parent.resolve()

REPO_NAME = os.environ.get("HF_REPO_ID")
if not REPO_NAME:
    raise RuntimeError("HF_REPO_ID environment variable is not set.")

README = """---
language:
- en
license: cc-by-4.0
task_categories:
- text-to-speech
tags:
- echo-tts
- omnivoice
- synthetic
- tts
- voice-cloning
- english
- conversational
---

# EchoTTS + OmniVoice English

Synthetic English conversational speech dataset with 200 audio samples.

- **100 EchoTTS** — unique random voices generated with [EchoTTS](https://github.com/jordandare/echo-tts) (no speaker reference, seed-based voice diversity)
- **100 OmniVoice clones** — voice clones using EchoTTS audio as reference, generated with [OmniVoice](https://github.com/k2-fsa/OmniVoice)
- **EchoTTS sample rate:** 44.1 kHz
- **OmniVoice sample rate:** 24 kHz
- **Language:** English
"""


def main():
    rows = []

    # EchoTTS audio
    echo_manifest_path = BASE_DIR / "echotts_manifest.json"
    with open(echo_manifest_path, "r", encoding="utf-8") as f:
        echo_manifest = json.load(f)

    for item in echo_manifest:
        audio_path = item.get("echotts_audio", "")
        if audio_path and Path(audio_path).exists():
            rows.append({
                "audio": audio_path,
                "text": item["text"],
                "speaker_id": item["id"],
            })

    echo_count = len(rows)
    print(f"EchoTTS audio: {echo_count} rows")

    # OmniVoice clones
    clone_manifest_path = BASE_DIR / "clone_manifest.json"
    with open(clone_manifest_path, "r", encoding="utf-8") as f:
        clone_manifest = json.load(f)

    clone_count = 0
    for item in clone_manifest:
        audio_path = item.get("omnivoice_audio", "")
        if audio_path and Path(audio_path).exists():
            rows.append({
                "audio": audio_path,
                "text": item["text"],
                "speaker_id": item["id"],
            })
            clone_count += 1

    print(f"OmniVoice clones: {clone_count} rows")
    print(f"Total: {len(rows)} rows")

    # Create dataset
    ds = Dataset.from_list(rows)
    ds = ds.cast_column("audio", Audio())

    # Push
    print(f"Pushing to {REPO_NAME}...")
    ds.push_to_hub(REPO_NAME, private=False)

    # Upload README
    from huggingface_hub import HfApi
    api = HfApi()
    api.upload_file(
        path_or_fileobj=README.encode(),
        path_in_repo="README.md",
        repo_id=REPO_NAME,
        repo_type="dataset",
    )

    print(f"Done! https://huggingface.co/datasets/{REPO_NAME}")


if __name__ == "__main__":
    main()
