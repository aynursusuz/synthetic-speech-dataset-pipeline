# Synthetic Speech Dataset Pipeline

A three-step pipeline that generates a synthetic English conversational
speech dataset and publishes it to the Hugging Face Hub.

The dataset contains 200 samples: 100 unique EchoTTS voices produced
from distinct random seeds, plus 100 OmniVoice clones generated from
those EchoTTS samples as reference audio. Each row exposes `audio`,
`text`, and `speaker_id` columns.

## Requirements

- Python 3.10+
- CUDA-capable GPU
- [EchoTTS](https://github.com/jordandare/echo-tts) and
  [OmniVoice](https://github.com/k2-fsa/OmniVoice) installed from their
  upstream repositories
- Python packages in `requirements.txt`

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then fill in the values
set -a && source .env && set +a
```

| Variable         | Purpose                                           |
|------------------|---------------------------------------------------|
| `HF_TOKEN`       | Hugging Face access token with write scope        |
| `HF_REPO_ID`     | Target dataset repository (e.g. `user/dataset`)   |
| `TTS_MANIFEST`   | Input manifest used by step 1                     |
| `CLONE_MANIFEST` | Input manifest used by step 2                     |

Each manifest is a JSON array of objects with `id`, `text`, and an
optional `emotion` field. The first 100 entries of each are used.

## Usage

```bash
python step1_echotts_audio.py     # 100 EchoTTS samples (44.1 kHz)
python step2_omnivoice_clone.py   # 100 OmniVoice clones (24 kHz)
python push_to_hf.py              # publish the combined dataset
```
