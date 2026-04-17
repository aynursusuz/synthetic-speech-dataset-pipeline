# Synthetic Speech Dataset Pipeline

A three-step pipeline that generates a synthetic English conversational
speech dataset and publishes it to the Hugging Face Hub.

The dataset contains 200 audio samples:

- **100 EchoTTS samples** — unique voices produced from distinct random
  seeds, without any reference speaker.
- **100 OmniVoice voice clones** — generated using each EchoTTS sample as
  the reference audio.

Each row exposes `audio`, `text`, and `speaker_id` columns.

## Requirements

- Python 3.10+
- CUDA-capable GPU
- [EchoTTS](https://github.com/jordandare/echo-tts)
- [OmniVoice](https://github.com/k2-fsa/OmniVoice)
- Python packages listed in `requirements.txt`

## Setup

1. Install the Python dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Install the `echo_tts` and `omnivoice` packages from their upstream
   repositories, following their respective instructions.

3. Copy `.env.example` to `.env` and fill in the required values:

   | Variable          | Purpose                                           |
   |-------------------|---------------------------------------------------|
   | `HF_TOKEN`        | Hugging Face access token with write scope       |
   | `HF_REPO_ID`      | Target dataset repository (e.g. `user/dataset`)   |
   | `TTS_MANIFEST`    | Path to the input manifest used by step 1         |
   | `CLONE_MANIFEST`  | Path to the input manifest used by step 2         |

   Load the variables into the current shell:

   ```bash
   set -a && source .env && set +a
   ```

### Input manifest format

Both manifests are JSON arrays of objects with the following shape:

```json
[
  {
    "id": "en_speaker_0000",
    "text": "Example sentence.",
    "emotion": "neutral"
  }
]
```

Step 1 reads the first 100 entries from `TTS_MANIFEST`. Step 2 reads the
first 100 entries from `CLONE_MANIFEST` and pairs each one with the
matching EchoTTS sample from step 1.

## Usage

```bash
# 1. Generate 100 EchoTTS audio samples (44.1 kHz).
python step1_echotts_audio.py

# 2. Generate 100 OmniVoice clones using the EchoTTS samples as reference (24 kHz).
python step2_omnivoice_clone.py

# 3. Publish the combined dataset to the Hugging Face Hub.
python push_to_hf.py
```

## Outputs

| Path                       | Description                                 |
|----------------------------|---------------------------------------------|
| `echotts_audio/`           | 100 WAV files at 44.1 kHz (EchoTTS)         |
| `omnivoice_clone/`         | 100 WAV files at 24 kHz (OmniVoice clones)  |
| `echotts_manifest.json`    | Metadata for the EchoTTS samples            |
| `clone_manifest.json`      | Metadata for the OmniVoice clones           |
