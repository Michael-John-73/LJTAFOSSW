"""Wrapper around the official Stable Signature `finetune_ldm_decoder.py`.

What is reused unchanged: the module's `train()` and `val()` functions, its loss
definitions (copied from `main()` verbatim, see LOSS_* below), utils.get_dataloader,
utils.parse_params/build_optimizer, utils_img transforms, the per-key decoder copy
(encoder/quant_conv -> Identity, all params trainable) and the whitened torchscript
extractor.
What differs from `main()`: (1) the key comes from our registry instead of
torch.randint; (2) the fine-tuned decoder is used to decode assigned latents and then
discarded instead of being saved as a checkpoint; (3) only `first_stage_model.*` of
the SD2.1 checkpoint is loaded into AutoencoderKL (E0 checks equality with diffusers).
"""
from __future__ import annotations

import argparse
import os
import sys
from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import progress

SD2_DDCONFIG = {"double_z": True, "z_channels": 4, "resolution": 256, "in_channels": 3,
                "out_ch": 3, "ch": 128, "ch_mult": [1, 2, 4, 4], "num_res_blocks": 2,
                "attn_resolutions": [], "dropout": 0.0}


def _run_with_progress(loader, desc, fn, *args):
    output = sys.stdout
    log_only = redirect_stdout(output._f) if isinstance(output, progress._Tee) else nullcontext()
    with progress._Bar(
        loader, desc=desc, unit="batch", file=output, ascii=True, dynamic_ncols=True,
        mininterval=1.0, leave=False,
        bar_format=("{desc} {percentage:3.0f}%|{bar}|{n_fmt}/{total_fmt} "
                    "경과 {elapsed} 남음 {remaining} 현재 {now} 종료 {end}{gpu}"),
    ) as bar, log_only:
        return fn(bar, *args)


class _CachedDS(torch.utils.data.Dataset):
    """Transformed items of `ds` held in memory (the official transforms are deterministic)."""

    def __init__(self, ds, transform_on_cuda=False):
        from concurrent.futures import ThreadPoolExecutor

        if transform_on_cuda:
            # Do not dispatch CUDA preprocessing to CPU worker threads.
            self.items = [ds[i] for i in range(len(ds))]
        else:
            with ThreadPoolExecutor(max(2, (os.cpu_count() or 8) // 2)) as ex:
                self.items = list(ex.map(ds.__getitem__, range(len(ds))))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def _cached_loader(loader, transform_on_cuda=False):
    """Same DataLoader settings over an in-memory copy of its dataset: identical batches
    and RNG draws, but no PNG decoding/resizing per key."""
    from torch.utils.data import DataLoader, RandomSampler
    return DataLoader(_CachedDS(loader.dataset, transform_on_cuda), batch_size=loader.batch_size,
                      shuffle=isinstance(loader.sampler, RandomSampler), num_workers=0,
                      pin_memory=True, drop_last=loader.drop_last, collate_fn=loader.collate_fn)


def _import_official(repo: str):
    repo = str(Path(repo).resolve())
    for p in (os.path.join(repo, "src"), repo):
        if p not in sys.path:
            sys.path.insert(0, p)
    cwd = os.getcwd()
    os.chdir(repo)  # the module appends the relative path 'src' at import time
    try:
        import finetune_ldm_decoder as ss  # noqa: E402
        import utils  # noqa: E402
        import utils_img  # noqa: E402
        from ldm.models.autoencoder import AutoencoderKL  # noqa: E402
        from loss.loss_provider import LossProvider  # noqa: E402
    finally:
        os.chdir(cwd)
    ss.save_image = _safe_save_image(ss.save_image)
    return ss, utils, utils_img, AutoencoderKL, LossProvider


def _safe_save_image(save_fn, tries: int = 5, wait_s: float = 0.5):
    """The official train()/val() write throw-away preview PNGs; a transient Windows file
    error there (e.g. OSError 22) must not abort a key's fine-tune. Retry, then skip."""
    import time

    def wrapped(*args, **kwargs):
        for t in range(tries):
            try:
                return save_fn(*args, **kwargs)
            except OSError as e:
                if t == tries - 1:
                    print(f"\n[ss_official] preview image not saved (skipped): {e}", flush=True)
                    return None
                time.sleep(wait_s * (t + 1))
    return wrapped


def key_seed(cfg: dict, key_id: int) -> int:
    """Per-key torch seed for the official train() call (E0 and E1 use the same rule)."""
    return cfg["seeds"]["ss_finetune"] * 100003 + int(key_id)


IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)


class Extractor:
    """Frozen official extractor only (E1 bit checks, E2 feature cache). Input uint8 RGB;
    normalisation equals utils_img.normalize_img (ImageNet mean/std)."""

    def __init__(self, cfg: dict, device: torch.device):
        self.dev = device
        self.msg = torch.jit.load(cfg["paths"]["extractor"], map_location=device).eval()
        for p in self.msg.parameters():
            p.requires_grad = False
        self.mean = torch.tensor(IMNET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMNET_STD, device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, imgs_u8: torch.Tensor) -> torch.Tensor:
        x = imgs_u8.to(self.dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
        return self.msg((x - self.mean) / self.std).float()


def load_sd2_autoencoder(AutoencoderKL, ckpt_path: str) -> nn.Module:
    ae = AutoencoderKL(ddconfig=SD2_DDCONFIG, lossconfig={"target": "torch.nn.Identity"}, embed_dim=4)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    fs = {k[len("first_stage_model."):]: v for k, v in sd.items() if k.startswith("first_stage_model.")}
    missing, unexpected = ae.load_state_dict(fs, strict=False)
    missing = [m for m in missing if not m.startswith("loss.")]
    if missing or unexpected:
        raise RuntimeError(f"first_stage weights mismatch: missing={missing} unexpected={unexpected}")
    return ae


class Official:
    def __init__(self, cfg: dict, device: torch.device, work_dir: Path, *, vq_transform=None,
                 cuda_optimizer=False):
        P, so = cfg["paths"], cfg["ss_official"]
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Stable Signature execution requires CUDA; CPU fallback is disabled")
        self.cfg, self.so, self.dev = cfg, so, device
        self.cuda_optimizer = cuda_optimizer
        (self.ss, self.utils, self.uimg, AE, LossProvider) = _import_official(P["ss_repo"])
        self.ss.device = device
        self.sf = cfg["generation"]["latent_scaling_factor"]
        torch.manual_seed(cfg["seeds"]["ss_finetune"])
        torch.cuda.manual_seed_all(cfg["seeds"]["ss_finetune"])
        np.random.seed(cfg["seeds"]["ss_finetune"])
        self.ae = load_sd2_autoencoder(AE, P["sd_ckpt"]).eval().to(device)
        self.msg = torch.jit.load(P["extractor"]).to(device).eval()
        for p in [*self.msg.parameters(), *self.ae.parameters()]:
            p.requires_grad = False
        nbit = self.msg(torch.zeros(1, 3, 128, 128, device=device)).shape[-1]
        if nbit != so["num_bits"]:
            raise RuntimeError(f"extractor outputs {nbit} bits")
        from torchvision import transforms
        vq = vq_transform or transforms.Compose([transforms.Resize(so["img_size"]),
                                                  transforms.CenterCrop(so["img_size"]),
                                                  transforms.ToTensor(), self.uimg.normalize_vqgan])
        # same construction and order as main(): train subset drawn once with np seed.
        # Windows: num_workers=0 (spawn would restart workers for every key). Batches are
        # identical: the loader draws its base seed and RandomSampler seed from the torch RNG
        # the same way for any worker count, and these transforms are deterministic.
        nw = 0 if os.name == "nt" else 4
        self.train_loader = self.utils.get_dataloader(P["ss_train_dir"], vq, so["batch_size"],
                                                      num_imgs=so["batch_size"] * so["steps"],
                                                      shuffle=True, num_workers=nw, collate_fn=None)
        self.val_loader = self.utils.get_dataloader(P["ss_val_dir"], vq, so["batch_size"] * 4,
                                                    num_imgs=so["val_images"], shuffle=False,
                                                    num_workers=nw, collate_fn=None)
        self.light_val = self.utils.get_dataloader(P["ss_val_dir"], vq, so["light_val_images"],
                                                   num_imgs=so["light_val_images"], shuffle=False,
                                                   num_workers=min(nw, 2), collate_fn=None)
        # images decoded once and kept in RAM; train/val/light_val reuse them for every key
        transform_on_cuda = vq_transform is not None
        self.train_loader = _cached_loader(self.train_loader, transform_on_cuda)
        self.val_loader = _cached_loader(self.val_loader, transform_on_cuda)
        self.light_val = _cached_loader(self.light_val, transform_on_cuda)
        self.vqgan_to_imnet = transforms.Compose([self.uimg.unnormalize_vqgan, self.uimg.normalize_img])
        # ---- LOSS_W / LOSS_I: verbatim from main() for loss_w='bce', loss_i='watson-vgg'
        assert so["loss_w"] == "bce" and so["loss_i"] == "watson-vgg"
        self.loss_w = lambda decoded, keys, temp=10.0: F.binary_cross_entropy_with_logits(decoded * temp, keys, reduction="mean")
        provider = LossProvider()
        cwd = os.getcwd()
        os.chdir(P["ss_repo"])
        try:
            loss_percep = provider.get_loss_function("Watson-VGG", colorspace="RGB", pretrained=True, reduction="sum")
        finally:
            os.chdir(cwd)
        loss_percep = loss_percep.to(device)
        self.loss_i = lambda imgs_w, imgs: loss_percep((1 + imgs_w) / 2.0, (1 + imgs) / 2.0) / imgs_w.shape[0]
        self.work = Path(work_dir)
        (self.work / "imgs").mkdir(parents=True, exist_ok=True)

    def params(self) -> argparse.Namespace:
        so = self.so
        return argparse.Namespace(steps=so["steps"], warmup_steps=so["warmup_steps"],
                                  lambda_w=so["lambda_w"], lambda_i=so["lambda_i"],
                                  log_freq=so["log_freq"], save_img_freq=so["save_img_freq"],
                                  imgs_dir=str(self.work / "imgs"), num_bits=so["num_bits"])

    def finetune(self, key01: np.ndarray, seed: int) -> tuple[nn.Module, dict]:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        key = torch.tensor(key01[None, :], dtype=torch.float32, device=self.dev)
        ldm_decoder = deepcopy(self.ae)
        ldm_decoder.encoder = nn.Identity()
        ldm_decoder.quant_conv = nn.Identity()
        ldm_decoder.to(self.dev)
        for p in ldm_decoder.parameters():
            p.requires_grad = True
        optim_params = self.utils.parse_params(self.so["optimizer"])
        if self.cuda_optimizer and optim_params["name"] == "AdamW":
            # CUDA keeps both the moments and the step counter on the GPU.
            optim_params["fused"] = True
        optimizer = self.utils.build_optimizer(model_params=ldm_decoder.parameters(), **optim_params)
        stats = _run_with_progress(self.train_loader, "SS 학습", self.ss.train, optimizer, self.loss_w,
                                   self.loss_i, self.ae, ldm_decoder, self.msg, self.vqgan_to_imnet,
                                   key, self.params())
        ldm_decoder.eval()
        for p in ldm_decoder.parameters():
            p.requires_grad = False
        del optimizer
        return ldm_decoder, stats

    def official_val(self, ldm_decoder: nn.Module, key01: np.ndarray) -> dict:
        key = torch.tensor(key01[None, :], dtype=torch.float32, device=self.dev)
        torch.cuda.empty_cache()
        with torch.no_grad():
            return _run_with_progress(self.val_loader, "SS 검증", self.ss.val, self.ae, ldm_decoder,
                                      self.msg, self.vqgan_to_imnet, key, self.params())

    @torch.inference_mode()
    def light_val_stats(self, ldm_decoder: nn.Module, key01: np.ndarray) -> dict:
        # chunks of the official val batch size: 64 images in one VAE pass exceed 16 GB VRAM;
        # free the fine-tune cache first (as official_val does) or Windows spills to shared memory
        torch.cuda.empty_cache()
        keys = torch.tensor(key01, device=self.dev).bool()[None]
        bits, psnrs = [], []
        for imgs in next(iter(self.light_val)).split(self.so["batch_size"] * 4):
            imgs = imgs.to(self.dev)
            z = self.ae.encode(imgs).mode()
            d0 = self.ae.decode(z)
            w = ldm_decoder.decode(z)
            dec = self.msg(self.vqgan_to_imnet(w))
            bits.append((~torch.logical_xor(dec > 0, keys)).float().mean(1))
            psnrs.append(self.uimg.psnr(w, d0))
        bit, psnr = torch.cat(bits), torch.cat(psnrs)
        return {"val64_bit_acc": float(bit.mean()), "val64_word_acc": float((bit == 1).float().mean()),
                "val64_psnr": float(psnr.mean())}

    @torch.inference_mode()
    def decode(self, decoder: nn.Module, latents: torch.Tensor) -> torch.Tensor:
        """latents: pipeline-scaled (B,4,64,64). Returns uint8 (B,512,512,3) on CUDA."""
        x = decoder.decode(latents.to(self.dev).float() / self.sf)
        x = torch.clamp((x + 1) / 2, 0, 1)
        return (x * 255).round().to(torch.uint8).permute(0, 2, 3, 1)

    @torch.inference_mode()
    def extract(self, imgs_u8: torch.Tensor) -> torch.Tensor:
        """imgs uint8 (B,H,W,3) -> raw extractor output (B,48); ImageNet normalisation."""
        x = imgs_u8.to(self.dev).permute(0, 3, 1, 2).float() / 255
        x = self.uimg.normalize_img(x)
        return self.msg(x).float()
