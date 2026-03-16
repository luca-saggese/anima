# Anime Gradio (anima-preview)

Gradio app per generare una singola immagine con il modello `anima-preview`.

## Requisiti

- GPU NVIDIA con driver compatibili CUDA 12.8
- Accesso ai pesi su Hugging Face (se privati)

## Variabili ambiente

- `HF_HOME` (default: `/huggingface`)
- `HF_MODEL_REPO` (default: `circlestone-labs/Anima`) - repo Hugging Face che contiene `anima-preview.safetensors`
- `HF_MODEL_FILE` (default: `anima-preview.safetensors`)
- `HF_TEXT_ENCODER_REPO` (default: `HF_MODEL_REPO`) - repo con `qwen_3_06b_base`
- `HF_TEXT_ENCODER_SUBFOLDER` (opzionale)
- `HF_TEXT_ENCODER_FILE` (default: `qwen_3_06b_base.safetensors`)
- `HF_VAE_REPO` (default: `HF_MODEL_REPO`) - repo con `qwen_image_vae`
- `HF_VAE_SUBFOLDER` (opzionale)
- `HF_VAE_FILE` (default: `qwen_image_vae.safetensors`)
- `APPLY_TEXT_ENCODER_2` (default: `false`) - se la pipeline ha `text_encoder_2`
- `MODEL_SOURCE` (`single_file` o `diffusers`, default: `single_file`)
- `PIPELINE_TYPE` (`auto`, `sdxl`, `sd15`, default: `auto`)
- `HF_TOKEN` (opzionale, per repo privati)

## Build e run con Docker

```bash
docker build -t anime-gradio .

# monta la cache HF in /huggingface
docker run --gpus all -p 7860:7860 \
  -e HF_HOME=/huggingface \
  -e HF_MODEL_REPO=circlestone-labs/Anima \
  -e HF_MODEL_FILE=anima-preview.safetensors \
  -e HF_TEXT_ENCODER_REPO=circlestone-labs/Anima \
  -e HF_TEXT_ENCODER_FILE=qwen_3_06b_base.safetensors \
  -e HF_VAE_REPO=circlestone-labs/Anima \
  -e HF_VAE_FILE=qwen_image_vae.safetensors \
  -e HF_TOKEN=YOUR_TOKEN \
  -v /path/to/hf-cache:/huggingface \
  anime-gradio
```

Apri `http://localhost:7860`.

## Run locale

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
pip install -r requirements.txt

export HF_MODEL_REPO=ORG/REPO
python -m app.main
```

## Note

- Se il modello non e` in formato diffusers, lascia `MODEL_SOURCE=single_file`.
- Se l'auto-detect non funziona, imposta `PIPELINE_TYPE=sdxl` o `PIPELINE_TYPE=sd15`.
- Per Anima, imposta anche `HF_TEXT_ENCODER_REPO` e `HF_VAE_REPO` come da MODEL_README.
- Se i repo dei componenti non includono config compatibili con `transformers`, l'app usera` gli encoder/vae di default del modello.
