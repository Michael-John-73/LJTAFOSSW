"""SD 2.1 base latent generation (DDIM 50, guidance 3.0, 512) with diffusers.

Latents are the scaled final denoised latents (pipeline output_type='latent'),
stored once in a memory-mapped array and decoded later by D0 / D_k.
"""
from __future__ import annotations

import numpy as np
import torch


def load_pipeline(cfg: dict, device, dtype=torch.float16):
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    if getattr(device, "type", None) != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Stable Diffusion generation requires CUDA; CPU fallback is disabled")
    pipe = StableDiffusionPipeline.from_pretrained(cfg["paths"]["sd_diffusers"], torch_dtype=dtype,
                                                   safety_checker=None, requires_safety_checker=False)
    if cfg["generation"]["scheduler"] != "DDIM":
        raise ValueError(f"unsupported scheduler {cfg['generation']['scheduler']!r}; plan fixes DDIM")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


@torch.inference_mode()
def generate_tensor(pipe, prompts: list[str], seeds: list[int], cfg: dict) -> torch.Tensor:
    """Generate directly into CUDA memory for the follow-up data path."""
    pipe.scheduler.alphas_cumprod = pipe.scheduler.alphas_cumprod.to(pipe.device)
    pipe.scheduler.final_alpha_cumprod = pipe.scheduler.final_alpha_cumprod.to(pipe.device)
    return _sample(pipe, prompts, seeds, cfg)


def generate(pipe, prompts: list[str], seeds: list[int], cfg: dict) -> np.ndarray:
    return _sample(pipe, prompts, seeds, cfg).float().cpu().numpy()


@torch.inference_mode()
def _sample(pipe, prompts: list[str], seeds: list[int], cfg: dict) -> torch.Tensor:
    g = cfg["generation"]
    gens = [torch.Generator(device=pipe.device).manual_seed(int(s)) for s in seeds]
    out = pipe(prompts, num_inference_steps=g["steps"], guidance_scale=g["guidance_scale"],
               height=g["resolution"], width=g["resolution"], generator=gens, output_type="latent")
    return out.images


@torch.inference_mode()
def diffusers_decode(pipe_vae, latents: torch.Tensor, sf: float) -> torch.Tensor:
    """Reference decode in [-1,1] for the E0 AutoencoderKL equality check (fp32)."""
    return pipe_vae.decode(latents / sf).sample
