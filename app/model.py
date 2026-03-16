import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from diffusers import AutoPipelineForText2Image
from diffusers import AutoencoderKL
from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

from .config import Settings


@dataclass
class LoadedPipeline:
    pipe: object
    device: str
    dtype: torch.dtype


def _torch_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    return torch.float32


def _resolve_model_path(settings: Settings) -> Optional[Path]:
    if settings.model_source != "single_file":
        return None

    if not settings.model_repo:
        raise ValueError("HF_MODEL_REPO is required for single_file models")

    os.environ["HF_HOME"] = settings.hf_home
    return Path(
        hf_hub_download(
            repo_id=settings.model_repo,
            filename=settings.model_file,
            local_dir=settings.hf_home,
            local_dir_use_symlinks=False,
            token=settings.hf_token or None,
        )
    )


def _download_optional_file(settings: Settings, repo: str, filename: str) -> Optional[Path]:
    if not repo or not filename:
        return None

    os.environ["HF_HOME"] = settings.hf_home
    return Path(
        hf_hub_download(
            repo_id=repo,
            filename=filename,
            local_dir=settings.hf_home,
            local_dir_use_symlinks=False,
            token=settings.hf_token or None,
        )
    )


def _load_single_file(model_path: Path, settings: Settings, dtype: torch.dtype):
    if settings.pipeline_type == "sdxl":
        return StableDiffusionXLPipeline.from_single_file(
            model_path,
            torch_dtype=dtype,
            use_safetensors=True,
        )
    if settings.pipeline_type == "sd15":
        return StableDiffusionPipeline.from_single_file(
            model_path,
            torch_dtype=dtype,
            use_safetensors=True,
        )

    # Auto: try SDXL first, then SD 1.5
    try:
        return StableDiffusionXLPipeline.from_single_file(
            model_path,
            torch_dtype=dtype,
            use_safetensors=True,
        )
    except Exception:
        return StableDiffusionPipeline.from_single_file(
            model_path,
            torch_dtype=dtype,
            use_safetensors=True,
        )


def _load_diffusers_repo(settings: Settings, dtype: torch.dtype):
    if not settings.model_repo:
        raise ValueError("HF_MODEL_REPO is required for diffusers models")

    os.environ["HF_HOME"] = settings.hf_home
    return AutoPipelineForText2Image.from_pretrained(
        settings.model_repo,
        torch_dtype=dtype,
        use_safetensors=True,
        token=settings.hf_token or None,
    )


def _load_text_encoder(settings: Settings, dtype: torch.dtype):
    repo = settings.text_encoder_repo or settings.model_repo
    if not repo:
        return None, None

    _download_optional_file(settings, repo, settings.text_encoder_file)
    os.environ["HF_HOME"] = settings.hf_home
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            repo,
            subfolder=settings.text_encoder_subfolder or None,
            cache_dir=settings.hf_home,
            token=settings.hf_token or None,
            trust_remote_code=True,
        )
        text_encoder = AutoModel.from_pretrained(
            repo,
            subfolder=settings.text_encoder_subfolder or None,
            cache_dir=settings.hf_home,
            torch_dtype=dtype,
            token=settings.hf_token or None,
            trust_remote_code=True,
        )
        return tokenizer, text_encoder
    except Exception as exc:
        print(f"Text encoder load skipped: {exc}")
        return None, None


def _load_vae(settings: Settings, dtype: torch.dtype):
    repo = settings.vae_repo or settings.model_repo
    if not repo:
        return None

    vae_file = _download_optional_file(settings, repo, settings.vae_file)
    os.environ["HF_HOME"] = settings.hf_home

    try:
        if vae_file and hasattr(AutoencoderKL, "from_single_file"):
            return AutoencoderKL.from_single_file(
                vae_file,
                torch_dtype=dtype,
                use_safetensors=True,
            )

        return AutoencoderKL.from_pretrained(
            repo,
            subfolder=settings.vae_subfolder or None,
            cache_dir=settings.hf_home,
            torch_dtype=dtype,
            token=settings.hf_token or None,
        )
    except Exception as exc:
        print(f"VAE load skipped: {exc}")
        return None


def load_pipeline(settings: Settings) -> LoadedPipeline:
    dtype = _torch_dtype(settings.torch_dtype)
    device = settings.device if torch.cuda.is_available() else "cpu"

    if settings.model_source == "diffusers":
        pipe = _load_diffusers_repo(settings, dtype)
    else:
        model_path = _resolve_model_path(settings)
        pipe = _load_single_file(model_path, settings, dtype)

    tokenizer, text_encoder = _load_text_encoder(settings, dtype)
    vae = _load_vae(settings, dtype)

    if tokenizer is not None and hasattr(pipe, "tokenizer"):
        pipe.tokenizer = tokenizer
        if settings.apply_text_encoder_2 and hasattr(pipe, "tokenizer_2"):
            pipe.tokenizer_2 = tokenizer

    if text_encoder is not None and hasattr(pipe, "text_encoder"):
        pipe.text_encoder = text_encoder
        if settings.apply_text_encoder_2 and hasattr(pipe, "text_encoder_2"):
            pipe.text_encoder_2 = text_encoder

    if vae is not None and hasattr(pipe, "vae"):
        pipe.vae = vae

    if hasattr(pipe, "safety_checker"):
        pipe.safety_checker = None

    if device == "cuda":
        pipe.to(device)
        if hasattr(pipe, "enable_xformers_memory_efficient_attention"):
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                pass
    else:
        pipe.to(device)

    return LoadedPipeline(pipe=pipe, device=device, dtype=dtype)


def run_inference(
    loaded: LoadedPipeline,
    prompt: str,
    negative_prompt: str,
    seed: int,
    steps: int,
    cfg: float,
    width: int,
    height: int,
):
    if seed < 0:
        seed = torch.seed() % 2**32

    generator = torch.Generator(device=loaded.device).manual_seed(seed)

    result = loaded.pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=steps,
        guidance_scale=cfg,
        width=width,
        height=height,
        generator=generator,
    )

    return result.images[0], seed
