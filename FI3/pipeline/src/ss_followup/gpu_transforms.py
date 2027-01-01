"""CUDA image transforms for the follow-up run. Scratch PNGs are read separately."""
from __future__ import annotations

import ctypes as C
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torchvision import io
import torchvision

from prc_ss.manifests import TRANSFORMS

BACKEND = "cuda_torch_bicubic_nvjpeg_420_v1"
JPEG_QUALITIES = {"jpeg80": 80, "jpeg50": 50, "jpeg35": 35, "resize05_jpeg50": 50}
_CSS_420 = 2
_INPUT_RGBI = 5


class _Image(C.Structure):
    _fields_ = [("channel", C.c_void_p * 4), ("pitch", C.c_size_t * 4)]


class CudaJpeg:
    """Encode JPEG with explicit 4:2:0 sampling and decode batched JPEG on CUDA."""

    def __init__(self, device: torch.device):
        if device.type != "cuda":
            raise ValueError("CUDA JPEG requires a CUDA device")
        self.device = device
        lib_dir = Path(torchvision.__file__).parent
        names = sorted(lib_dir.glob("nvjpeg64_*.dll")) if os.name == "nt" else []
        path = str(names[-1]) if names else ("nvjpeg64_12.dll" if os.name == "nt" else "libnvjpeg.so.12")
        try:
            self.lib = C.CDLL(path)
        except OSError as error:
            raise RuntimeError(f"CUDA JPEG requires the nvJPEG library: {path}") from error

        ptr, pptr, integer = C.c_void_p, C.POINTER(C.c_void_p), C.c_int
        signatures = {
            "CreateSimple": (pptr,),
            "Destroy": (ptr,),
            "EncoderStateCreate": (ptr, pptr, ptr),
            "EncoderStateDestroy": (ptr,),
            "EncoderParamsCreate": (ptr, pptr, ptr),
            "EncoderParamsDestroy": (ptr,),
            "EncoderParamsSetQuality": (ptr, integer, ptr),
            "EncoderParamsSetSamplingFactors": (ptr, integer, ptr),
            "EncoderParamsSetOptimizedHuffman": (ptr, integer, ptr),
            "EncodeImage": (ptr, ptr, ptr, C.POINTER(_Image), integer, integer, integer, ptr),
            "EncodeRetrieveBitstream": (ptr, ptr, ptr, C.POINTER(C.c_size_t), ptr),
        }
        self.calls = {}
        for name, args in signatures.items():
            fn = getattr(self.lib, "nvjpeg" + name)
            fn.argtypes, fn.restype = args, integer
            self.calls[name] = fn

        self.handle, self.state, self.params = ptr(), ptr(), ptr()
        self.quality = None
        try:
            stream = torch.cuda.current_stream(self.device).cuda_stream
            self._call("CreateSimple", C.byref(self.handle))
            self._call("EncoderStateCreate", self.handle, C.byref(self.state), stream)
            self._call("EncoderParamsCreate", self.handle, C.byref(self.params), stream)
            self._call("EncoderParamsSetSamplingFactors", self.params, _CSS_420, stream)
            self._call("EncoderParamsSetOptimizedHuffman", self.params, 0, stream)
        except BaseException:
            self.close()
            raise

    def _call(self, name, *args):
        status = self.calls[name](*args)
        if status == 5:
            raise torch.cuda.OutOfMemoryError(f"nvjpeg{name}: allocator failure")
        if status:
            raise RuntimeError(f"nvjpeg{name} failed (status {status})")

    def close(self):
        if self.params:
            self.calls["EncoderParamsDestroy"](self.params)
            self.params = C.c_void_p()
        if self.state:
            self.calls["EncoderStateDestroy"](self.state)
            self.state = C.c_void_p()
        if self.handle:
            self.calls["Destroy"](self.handle)
            self.handle = C.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        try:
            torch.cuda.current_stream(self.device).synchronize()
        finally:
            self.close()

    def roundtrip(self, images: torch.Tensor, quality: int) -> torch.Tensor:
        stream = torch.cuda.current_stream(images.device)
        if self.quality != quality:
            self._call("EncoderParamsSetQuality", self.params, quality, stream.cuda_stream)
            self.quality = quality
        images = images.contiguous()
        h, w = images.shape[1:3]
        streams = []
        for rgb in images.unbind(0):
            source = _Image()
            source.channel[0], source.pitch[0] = rgb.data_ptr(), rgb.stride(0)
            self._call("EncodeImage", self.handle, self.state, self.params, C.byref(source),
                       _INPUT_RGBI, w, h, stream.cuda_stream)
            size = C.c_size_t()
            self._call("EncodeRetrieveBitstream", self.handle, self.state, None, C.byref(size),
                       stream.cuda_stream)
            stream.synchronize()
            # The JPEG decoder API accepts compressed host buffers and outputs GPU pixels.
            data = torch.empty(size.value, dtype=torch.uint8, device="cpu", pin_memory=True)
            self._call("EncodeRetrieveBitstream", self.handle, self.state, data.data_ptr(), C.byref(size),
                       stream.cuda_stream)
            stream.synchronize()
            streams.append(data[:size.value])
        decoded = io.decode_jpeg(streams, mode=io.ImageReadMode.RGB, device=images.device)
        return torch.stack(decoded).permute(0, 2, 3, 1).contiguous()


def resize_rgb(images: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if images.device.type != "cuda":
        raise ValueError("bicubic resize requires CUDA pixels")
    values = F.interpolate(images.permute(0, 3, 1, 2).float(), size=size, mode="bicubic",
                           align_corners=False, antialias=True)
    return values.round_().clamp_(0, 255).to(torch.uint8).permute(0, 2, 3, 1)


def query_features(ext, jpeg: CudaJpeg, bank: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
                   alpha: torch.Tensor, groups: list[tuple[int, torch.Tensor]]) -> torch.Tensor:
    if bank.device.type != "cuda":
        raise ValueError("query transforms require CUDA pixels")
    weight = alpha[:, None, None, None]
    mixed = (bank[a].float() * weight + bank[b].float() * (1 - weight)).round_().clamp_(0, 255).to(torch.uint8)
    for code, rows in groups:
        name = TRANSFORMS[code]
        if name == "none":
            continue
        result = mixed[rows]
        if name in ("resize05", "resize05_jpeg50"):
            h, w = result.shape[1:3]
            result = resize_rgb(resize_rgb(result, (h // 2, w // 2)), (h, w))
        if name in JPEG_QUALITIES:
            result = jpeg.roundtrip(result, JPEG_QUALITIES[name])
        mixed[rows] = result
    return ext(mixed)


def cuda_vq_image(image, size: int, device: torch.device) -> torch.Tensor:
    """Decode file pixels on the host and resize/crop/normalise on CUDA."""
    rgb = torch.from_numpy(np.array(image, dtype=np.uint8)).to(device).unsqueeze(0)
    h, w = rgb.shape[1:3]
    if min(h, w) != size:
        shape = (size, int(size * w / h)) if h <= w else (int(size * h / w), size)
        rgb = resize_rgb(rgb, shape)
    h, w = rgb.shape[1:3]
    top, left = round((h - size) / 2), round((w - size) / 2)
    inputs = rgb[0, top:top + size, left:left + size].permute(2, 0, 1).float()
    return inputs.div_(255).sub_(0.5).div_(0.5).cpu()
