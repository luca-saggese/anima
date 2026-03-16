import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    hf_home: str
    hf_token: str
    model_repo: str
    model_file: str
    model_source: str
    pipeline_type: str
    torch_dtype: str
    device: str

    text_encoder_repo: str
    text_encoder_subfolder: str
    text_encoder_file: str
    vae_repo: str
    vae_subfolder: str
    vae_file: str
    apply_text_encoder_2: bool

    default_prompt: str
    default_negative: str
    default_steps: int
    default_cfg: float
    default_width: int
    default_height: int
    default_seed: int


def load_settings() -> Settings:
    hf_home = os.getenv("HF_HOME", "/huggingface")
    hf_token = os.getenv("HF_TOKEN", "")
    model_repo = os.getenv("HF_MODEL_REPO", "circlestone-labs/Anima")
    model_file = os.getenv("HF_MODEL_FILE", "anima-preview.safetensors")
    model_source = os.getenv("MODEL_SOURCE", "single_file")
    pipeline_type = os.getenv("PIPELINE_TYPE", "auto")
    torch_dtype = os.getenv("TORCH_DTYPE", "float16")
    device = os.getenv("DEVICE", "cuda")

    text_encoder_repo = os.getenv("HF_TEXT_ENCODER_REPO", "")
    text_encoder_subfolder = os.getenv("HF_TEXT_ENCODER_SUBFOLDER", "")
    text_encoder_file = os.getenv("HF_TEXT_ENCODER_FILE", "qwen_3_06b_base.safetensors")
    vae_repo = os.getenv("HF_VAE_REPO", "")
    vae_subfolder = os.getenv("HF_VAE_SUBFOLDER", "")
    vae_file = os.getenv("HF_VAE_FILE", "qwen_image_vae.safetensors")
    apply_text_encoder_2 = os.getenv("APPLY_TEXT_ENCODER_2", "false").lower() in (
        "1",
        "true",
        "yes",
    )

    default_prompt = os.getenv(
        "DEFAULT_PROMPT",
        "masterpiece, best quality, 1girl, fern (sousou no frieren), purple hair, black robe",
    )
    default_negative = os.getenv(
        "DEFAULT_NEGATIVE",
        "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts",
    )
    default_steps = int(os.getenv("DEFAULT_STEPS", "30"))
    default_cfg = float(os.getenv("DEFAULT_CFG", "4"))
    default_width = int(os.getenv("DEFAULT_WIDTH", "896"))
    default_height = int(os.getenv("DEFAULT_HEIGHT", "1152"))
    default_seed = int(os.getenv("DEFAULT_SEED", "807882066"))

    return Settings(
        hf_home=hf_home,
        hf_token=hf_token,
        model_repo=model_repo,
        model_file=model_file,
        model_source=model_source,
        pipeline_type=pipeline_type,
        torch_dtype=torch_dtype,
        device=device,
        text_encoder_repo=text_encoder_repo,
        text_encoder_subfolder=text_encoder_subfolder,
        text_encoder_file=text_encoder_file,
        vae_repo=vae_repo,
        vae_subfolder=vae_subfolder,
        vae_file=vae_file,
        apply_text_encoder_2=apply_text_encoder_2,
        default_prompt=default_prompt,
        default_negative=default_negative,
        default_steps=default_steps,
        default_cfg=default_cfg,
        default_width=default_width,
        default_height=default_height,
        default_seed=default_seed,
    )
