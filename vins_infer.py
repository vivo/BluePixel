#!/usr/bin/env python3
"""BluePixel image-editing inference (Single-GPU Resident & Low-VRAM Quantized).

The numerics mirror the production inference pipeline:

    denoising steps : [1000, 750, 500, 250] (4 steps)
    sigma shift     : mu_mode="training" (exponential, resolution only)
    sampler         : CPS (eta = 0.9) on top of FlowMatchEulerDiscreteScheduler
    guidance        : always disabled (guidance=None, matching the release config)
    components      : transformer fp32/bf16 (or int8 weight-only W8A16),
                      VAE fp32, text encoder bf16 (or fp8mixed), latents bf16
    resolution      : native 64-multiple alignment in [3000^2, 4096^2],
                      closest 4K bucket outside that range; full-frame resize (no crop)
    ref latents     : AutoencoderDC (64x compression), scaling_factor norm

Two supported inference profiles:
  1. Full-resident single-card (NVIDIA H20 / Kunlunxin P800):
     All components stay resident in device memory (``--no-offload``).
  2. Low-VRAM NVIDIA GPU (12GB-24GB):
     INT8 weight-only DiT (Triton W8A16) + quantized Qwen3-8B text encoder
     (``qwen_3_8b_fp8mixed.safetensors``) + ``--vae-tiling`` + ``--offload``.

Usage:
    # Mode 1: Full-resident single-card (H20 / P800)
    python vins_infer.py --model-dir /path/to/BluePixel-Turbo \
        --jsonl assets/test_examples.jsonl --out-dir ./output

    # Mode 2: Low-VRAM NVIDIA GPU (INT8 DiT + FP8Mixed Qwen3 + tiling + offload)
    python vins_infer.py --model-dir /path/to/BluePixel-Turbo-INT8 \
        --base-model-dir /path/to/BluePixel-Turbo \
        --text-encoder-path /path/to/qwen_3_8b_fp8mixed.safetensors \
        --vae-tiling --offload \
        --jsonl assets/test_examples.jsonl --out-dir ./output_low_vram
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import os.path as osp
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

from diffusers import (
    AutoencoderDC,
    FlowMatchEulerDiscreteScheduler,
    Flux2Transformer2DModel,
)
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteSchedulerOutput,
)
from transformers import Qwen2TokenizerFast, Qwen3Config, Qwen3ForCausalLM, Qwen3Model

DTYPE_MAP = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}

DEFAULT_BUCKET_RATIOS = (
    "1:1", "1:4", "1:8", "2:3", "3:2", "3:4", "4:1",
    "4:3", "4:5", "5:4", "8:1", "9:16", "16:9", "21:9",
)
DEFAULT_BUCKET_AREA = 4096 * 4096
DEFAULT_BUCKET_MULTIPLE = 64
DEFAULT_DENOISING_STEPS = [1000, 750, 500, 250]
EDIT_MIN_NATIVE_AREA = 3000 * 3000
EDIT_MAX_NATIVE_AREA = 4096 * 4096


# ---------------------------------------------------------------------------
# Resolution buckets
# ---------------------------------------------------------------------------
def parse_ratio(value: str) -> tuple[int, int]:
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid bucket ratio {value!r}; expected W:H")
    width, height = int(parts[0]), int(parts[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid bucket ratio {value!r}; values must be positive")
    divisor = math.gcd(width, height)
    return width // divisor, height // divisor


class ResolutionBucketSet:
    """Aligned target resolutions built with Klein's area convention."""

    def __init__(
        self,
        ratios=DEFAULT_BUCKET_RATIOS,
        *,
        target_area: int = DEFAULT_BUCKET_AREA,
        multiple: int = DEFAULT_BUCKET_MULTIPLE,
        min_side: int = 64,
    ) -> None:
        if target_area <= 0:
            raise ValueError("target_area must be positive")
        if multiple <= 0 or min_side <= 0:
            raise ValueError("multiple and min_side must be positive")
        self.target_area = int(target_area)
        self.multiple = int(multiple)
        self.min_side = max(int(min_side), self.multiple)
        self.ratio_pairs = tuple(parse_ratio(r) for r in ratios)
        if not self.ratio_pairs:
            raise ValueError("At least one resolution bucket is required")
        self.buckets = tuple(
            self._make_bucket(i, pair) for i, pair in enumerate(self.ratio_pairs)
        )

    def _make_bucket(self, bucket_id: int, pair: tuple[int, int]) -> dict[str, Any]:
        ratio_w, ratio_h = pair
        ratio = ratio_w / ratio_h
        raw_width = math.sqrt(self.target_area * ratio)
        raw_height = math.sqrt(self.target_area / ratio)
        width = max(self.min_side, int(raw_width) // self.multiple * self.multiple)
        height = max(self.min_side, int(raw_height) // self.multiple * self.multiple)
        while width * height > self.target_area and width > self.min_side:
            width -= self.multiple
        while width * height > self.target_area and height > self.min_side:
            height -= self.multiple
        return {
            "bucket_id": bucket_id,
            "ratio": f"{ratio_w}:{ratio_h}",
            "width": width,
            "height": height,
        }

    def __len__(self) -> int:
        return len(self.buckets)

    def __iter__(self):
        return iter(self.buckets)

    def __getitem__(self, bucket_id: int) -> dict[str, Any]:
        return self.buckets[bucket_id]

    def select(self, width: int, height: int) -> dict[str, Any]:
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image size: {width}x{height}")
        image_ratio = width / height
        return min(
            self.buckets,
            key=lambda b: abs(math.log(image_ratio) - math.log(b["width"] / b["height"])),
        )


# ---------------------------------------------------------------------------
# Image preprocessing / latents
# ---------------------------------------------------------------------------
def resolve_edit_target_size(
    src_width: int,
    src_height: int,
    *,
    bucket_width: int,
    bucket_height: int,
    multiple: int = DEFAULT_BUCKET_MULTIPLE,
    min_native_area: int = EDIT_MIN_NATIVE_AREA,
    max_native_area: int = EDIT_MAX_NATIVE_AREA,
) -> tuple[int, int]:
    """Resolve the inference target ``(width, height)`` for an edit input image.

    Mirrors ``image_edit_xpu_NEW`` standalone inference sizing:
      - If ``src_width * src_height`` is outside ``[3000*3000, 4096*4096]``,
        full-frame resize directly to the closest aspect-ratio bucket
        ``(bucket_width, bucket_height)``.
      - If ``src_width * src_height`` is within ``[3000*3000, 4096*4096]``
        (inclusive), round ``src_width`` and ``src_height`` independently to
        multiples of ``multiple`` (64) and full-frame resize (never crop) to
        that size, while keeping ``target_w * target_h <= max_native_area``.
    """
    if src_width <= 0 or src_height <= 0:
        raise ValueError(f"Invalid image size: {src_width}x{src_height}")
    if multiple <= 0:
        raise ValueError(f"multiple must be positive, got {multiple}")

    area = src_width * src_height
    if area < min_native_area or area > max_native_area:
        return int(bucket_width), int(bucket_height)

    target_w = max(multiple, ((src_width + multiple // 2) // multiple) * multiple)
    target_h = max(multiple, ((src_height + multiple // 2) // multiple) * multiple)
    while target_w * target_h > max_native_area and (target_w > multiple or target_h > multiple):
        if (target_w - src_width) >= (target_h - src_height) and target_w > multiple:
            target_w -= multiple
        elif target_h > multiple:
            target_h -= multiple
        else:
            break
    return target_w, target_h


def preprocess_ref_image_pil(
    image: Image.Image,
    target_height: int,
    target_width: int,
    resize_mode: str = "resize",
) -> torch.Tensor:
    """Preprocess a PIL image to ``(target_height, target_width)`` in ``[-1, 1]``.

    Supports two explicit modes:
      - ``"resize"`` (inference default): full-frame BICUBIC resize to
        ``(target_width, target_height)`` without cropping (skips resampling
        when ``image.size`` already matches the target).
      - ``"crop"`` (training/dataset convention): cover-scale + center-crop.
    """
    if target_height <= 0 or target_width <= 0:
        raise ValueError(
            f"target_height and target_width must be positive, got {target_width}x{target_height}"
        )
    if resize_mode not in ("resize", "crop"):
        raise ValueError(
            f"Unsupported resize_mode={resize_mode!r}; expected 'resize' or 'crop'"
        )

    if image.mode != "RGB":
        image = image.convert("RGB")

    src_w, src_h = image.size
    if resize_mode == "crop":
        scale = max(target_width / src_w, target_height / src_h)
        new_w = int(round(src_w * scale))
        new_h = int(round(src_h * scale))
        if (new_w, new_h) != (src_w, src_h):
            image = image.resize((new_w, new_h), Image.BICUBIC)

        left = (new_w - target_width) // 2
        top = (new_h - target_height) // 2
        if (new_w, new_h) != (target_width, target_height):
            image = image.crop((left, top, left + target_width, top + target_height))
    elif (src_w, src_h) != (target_width, target_height):
        image = image.resize((target_width, target_height), Image.BICUBIC)

    array = np.array(image, dtype="uint8", copy=True)
    array = torch.from_numpy(array).float() / 255.0
    array = array.permute(2, 0, 1).contiguous()
    return array * 2.0 - 1.0


def pack_flux2_latents(latents: torch.Tensor) -> torch.Tensor:
    batch_size, num_channels, height, width = latents.shape
    return latents.reshape(batch_size, num_channels, height * width).permute(0, 2, 1).contiguous()


def unpack_flux2_latents(tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
    batch_size, num_tokens, num_channels = tokens.shape
    if num_tokens != height * width:
        raise ValueError(
            f"Token count mismatch when unpacking latents: got {num_tokens}, expected {height * width}"
        )
    return tokens.permute(0, 2, 1).reshape(batch_size, num_channels, height, width).contiguous()


def _prepare_text_ids(prompt_embeds: torch.Tensor) -> torch.Tensor:
    batch_size, seq_len, _ = prompt_embeds.shape
    out_ids = []
    for _ in range(batch_size):
        coords = torch.cartesian_prod(
            torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(seq_len)
        )
        out_ids.append(coords)
    return torch.stack(out_ids)


def _prepare_latent_ids(latents: torch.Tensor) -> torch.Tensor:
    batch_size, _, height, width = latents.shape
    device = latents.device
    latent_ids = torch.cartesian_prod(
        torch.arange(1, device=device),
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        torch.arange(1, device=device),
    )
    return latent_ids.unsqueeze(0).expand(batch_size, -1, -1)


def _build_ref_image_ids_dcae(ref_latents: torch.Tensor, t_scale: int = 10, t_index: int = 0) -> torch.Tensor:
    batch_size, _, height, width = ref_latents.shape
    device = ref_latents.device
    t = torch.arange(1, device=device) * 0 + (t_scale + t_scale * t_index)
    coords = torch.cartesian_prod(
        t,
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        torch.arange(1, device=device),
    )
    return coords.unsqueeze(0).expand(batch_size, -1, -1)


# ---------------------------------------------------------------------------
# Text encoding
# ---------------------------------------------------------------------------
@torch.no_grad()
def encode_prompts(
    prompts: list[str],
    text_encoder: nn.Module,
    tokenizer: Qwen2TokenizerFast,
    device: torch.device,
    max_sequence_length: int = 512,
    hidden_states_layers: tuple[int, int, int] = (9, 18, 27),
    output_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    texts = []
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        texts.append(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )

    tokenized = tokenizer(
        texts,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=max_sequence_length,
    )
    input_ids = tokenized["input_ids"].to(device)
    attention_mask = tokenized["attention_mask"].to(device)

    outputs = text_encoder(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
    )
    target_dtype = output_dtype if output_dtype is not None else getattr(text_encoder, "dtype", torch.bfloat16)
    stacked = torch.stack([outputs.hidden_states[k] for k in hidden_states_layers], dim=1)
    stacked = stacked.to(dtype=target_dtype, device=device)

    batch_size, num_layers, seq_len, hidden_dim = stacked.shape
    prompt_embeds = stacked.permute(0, 2, 1, 3).reshape(batch_size, seq_len, num_layers * hidden_dim)
    text_ids = _prepare_text_ids(prompt_embeds).to(device)
    return prompt_embeds, text_ids


# ---------------------------------------------------------------------------
# Sigma schedule
# ---------------------------------------------------------------------------
def compute_empirical_mu(image_seq_len: int, num_steps: int) -> float:
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if image_seq_len > 4300:
        return float(a2 * image_seq_len + b2)
    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1
    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    return float(a * num_steps + b)


def compute_training_mu(image_seq_len: int, seq_len_cap: float = 4096.0) -> float:
    effective_seq_len = min(float(image_seq_len), seq_len_cap)
    return float(0.00016927 * effective_seq_len + 0.45666666)


def _time_shift_exponential(mu: float, sigma: float, t: torch.Tensor) -> torch.Tensor:
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


def _time_shift_linear(mu: float, sigma: float, t: torch.Tensor) -> torch.Tensor:
    return mu / (mu + (1 / t - 1) ** sigma)


def compute_sigmas(
    denoising_step_list: list[int],
    scheduler_config: Any,
    image_seq_len: int,
    num_steps: int | None = None,
    mu_mode: str = "training",
) -> list[float]:
    steps = denoising_step_list[:num_steps] if num_steps is not None else list(denoising_step_list)
    if not steps:
        raise ValueError("denoising_step_list must contain at least one step.")

    num_train_timesteps = int(getattr(scheduler_config, "num_train_timesteps", 1000))
    raw_sigmas = torch.tensor(
        [float(s) / float(num_train_timesteps) for s in steps], dtype=torch.float32
    )

    use_dynamic = bool(getattr(scheduler_config, "use_dynamic_shifting", False))
    if mu_mode == "training":
        mu = compute_training_mu(image_seq_len=image_seq_len)
    elif mu_mode == "empirical":
        mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=len(steps))
    elif use_dynamic:
        mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=len(steps))
    else:
        mu = None

    if mu is None:
        shift = float(getattr(scheduler_config, "shift", 1.0))
        shifted = shift * raw_sigmas / (1 + (shift - 1) * raw_sigmas)
    else:
        time_shift_type = str(getattr(scheduler_config, "time_shift_type", "exponential")).lower()
        if time_shift_type == "linear":
            shifted = _time_shift_linear(mu, 1.0, raw_sigmas)
        else:
            shifted = _time_shift_exponential(mu, 1.0, raw_sigmas)

    shift_terminal = getattr(scheduler_config, "shift_terminal", None)
    if shift_terminal:
        one_minus_z = 1 - shifted
        scale = one_minus_z[-1] / (1 - float(shift_terminal))
        shifted = 1 - (one_minus_z / scale)

    return [float(s.item()) for s in shifted]


# ---------------------------------------------------------------------------
# CPS scheduler
# ---------------------------------------------------------------------------
class CPSScheduler(FlowMatchEulerDiscreteScheduler):
    """Flow-matching CPS step with controllable stochasticity via eta."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._eta: float = 0.0

    def set_eta(self, eta: float) -> None:
        self._eta = eta

    @property
    def eta(self) -> float:
        return self._eta

    def set_timesteps(self, num_inference_steps=None, device=None, sigmas=None, mu=None) -> None:
        if sigmas is not None:
            sigmas = torch.tensor(sigmas, dtype=torch.float32)
            if len(sigmas) == 0 or sigmas[-1] != 0.0:
                sigmas = torch.cat([sigmas, torch.zeros(1)])
            timesteps = sigmas[:-1] * self.config.num_train_timesteps
            self.timesteps = timesteps.to(device=device)
            self.sigmas = sigmas.to(device=device)
            self.num_inference_steps = len(self.timesteps)
            self._step_index = None
            self._begin_index = None
            return

        if mu is None:
            super().set_timesteps(num_inference_steps=num_inference_steps, device=device)
        else:
            try:
                super().set_timesteps(num_inference_steps=num_inference_steps, device=device, mu=mu)
            except TypeError:
                super().set_timesteps(num_inference_steps=num_inference_steps, device=device)

    def step(self, model_output, timestep, sample, generator=None, return_dict=True):
        if self.step_index is None:
            self._init_step_index(timestep)

        sigma = self.sigmas[self.step_index]
        sigma_next = self.sigmas[self.step_index + 1]

        sample_f32 = sample.to(torch.float32)
        v_pred_f32 = model_output.to(torch.float32)

        x0 = sample_f32 - sigma * v_pred_f32
        eps = sample_f32 + (1.0 - sigma) * v_pred_f32

        if sigma_next == 0.0 or self._eta == 0.0:
            prev_sample = sample_f32 + (sigma_next - sigma) * v_pred_f32
        else:
            rho = sigma_next * math.sin(self._eta * math.pi / 2)
            eps_coeff = sigma_next * math.cos(self._eta * math.pi / 2)
            prev_mean = (1.0 - sigma_next) * x0 + eps_coeff * eps
            noise = torch.randn(
                sample.shape, generator=generator, device=sample.device, dtype=torch.float32
            )
            prev_sample = prev_mean + rho * noise

        prev_sample = prev_sample.to(model_output.dtype)
        self._step_index += 1

        if not return_dict:
            return (prev_sample,)
        return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=prev_sample)


# ---------------------------------------------------------------------------
# Device & runtime helpers (CUDA / H20 & Kunlunxin P800)
# ---------------------------------------------------------------------------
def _resolve_device(device_spec: str | torch.device) -> torch.device:
    if isinstance(device_spec, torch.device):
        return device_spec
    spec = str(device_spec).strip()
    if spec.lower() == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu")
        return torch.device("cpu")
    return torch.device(spec)


def _is_xpu_runtime(device: torch.device) -> bool:
    if device.type == "xpu":
        return True
    if os.environ.get("XPU_FORCE_SHARED_DEVICE_CONTEXT", "").strip() == "1":
        return True
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            name = torch.cuda.get_device_name(device).lower()
            if any(tok in name for tok in ("xpu", "kunlun", "p800")):
                return True
        except Exception:
            pass
    return False


def _empty_cache(device: torch.device | None = None) -> None:
    if device is None or device.type == "cuda":
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    elif device.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()


def _seed_device(device: torch.device, seed: int) -> None:
    torch.manual_seed(seed)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    elif device.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)


def _to_cpu(device: torch.device, *modules: nn.Module | None) -> None:
    for module in modules:
        if module is not None:
            module.to("cpu")
    _empty_cache(device)


def _to_device(device: torch.device, *modules: nn.Module | None) -> None:
    for module in modules:
        if module is not None:
            module.to(device)


def _set_submodule(root: nn.Module, name: str, new: nn.Module) -> None:
    parent_name, _, child = name.rpartition(".")
    parent = root.get_submodule(parent_name) if parent_name else root
    setattr(parent, child, new)


# ---------------------------------------------------------------------------
# INT8 weight-only linear + Triton W8A16 kernel
# ---------------------------------------------------------------------------
try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:

    @triton.jit
    def _w8a16_matmul_jit(
        a_ptr,
        b_ptr,
        scale_ptr,
        bias_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bn,
        stride_bk,
        stride_cm,
        stride_cn,
        HAS_BIAS: tl.constexpr,
        EVEN_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ):
        """Fused W8A16 GEMM: C = (A @ B_int8^T) * scale + bias."""
        pid = tl.program_id(axis=0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        m_mask = offs_am[:, None] < M
        n_mask_2d = offs_bn[None, :] < N

        for k in range(0, tl.cdiv(K, BLOCK_K)):
            if EVEN_K:
                a = tl.load(a_ptrs, mask=m_mask, other=0.0)
                b_i8 = tl.load(b_ptrs, mask=n_mask_2d, other=0)
            else:
                k_remaining = K - k * BLOCK_K
                a = tl.load(a_ptrs, mask=m_mask & (offs_k[None, :] < k_remaining), other=0.0)
                b_i8 = tl.load(b_ptrs, mask=(offs_k[:, None] < k_remaining) & n_mask_2d, other=0)
            b = b_i8.to(a.dtype)
            acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        n_mask = offs_bn < N
        scale = tl.load(scale_ptr + offs_bn, mask=n_mask, other=1.0).to(tl.float32)
        acc = acc * scale[None, :]
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_bn, mask=n_mask, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]

        c = acc.to(c_ptr.dtype.element_ty)
        c_ptrs = c_ptr + (offs_am[:, None] * stride_cm + offs_bn[None, :] * stride_cn)
        c_mask = (offs_am[:, None] < M) & (offs_bn[None, :] < N)
        tl.store(c_ptrs, c, mask=c_mask)

    _w8a16_small_m_kernel = triton.autotune(
        configs=[
            triton.Config(
                {"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8},
                num_stages=3,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8},
                num_stages=3,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8},
                num_stages=3,
                num_warps=4,
            ),
        ],
        key=["N", "K"],
    )(_w8a16_matmul_jit)

    _w8a16_large_m_kernel = triton.autotune(
        configs=[
            triton.Config(
                {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8},
                num_stages=3,
                num_warps=8,
            ),
            triton.Config(
                {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8},
                num_stages=4,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8},
                num_stages=4,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8},
                num_stages=3,
                num_warps=4,
            ),
        ],
        key=["N", "K"],
    )(_w8a16_matmul_jit)


def triton_w8a16_available() -> bool:
    disabled = os.environ.get("INT8_DISABLE_TRITON", "").strip().lower() in {
        "1", "true", "yes", "on",
    }
    return _TRITON_AVAILABLE and not disabled


def w8a16_linear_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute fused W8A16 linear projection on CUDA using Triton."""
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is required for native CUDA W8A16 execution")

    orig_shape = x.shape
    in_features = orig_shape[-1]
    out_features = weight.shape[0]
    x_2d = x.reshape(-1, in_features)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m, k = x_2d.shape
    if m == 0:
        return x.new_empty(*orig_shape[:-1], out_features)

    if not weight.is_contiguous():
        weight = weight.contiguous()
    if not weight_scale.is_contiguous():
        weight_scale = weight_scale.contiguous()
    if bias is not None and not bias.is_contiguous():
        bias = bias.contiguous()

    out = torch.empty((m, out_features), device=x_2d.device, dtype=x_2d.dtype)
    grid = lambda meta: (
        triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(out_features, meta["BLOCK_N"]),
    )
    kernel = _w8a16_small_m_kernel if m <= 512 else _w8a16_large_m_kernel
    kernel[grid](
        x_2d,
        weight,
        weight_scale,
        bias if bias is not None else weight_scale,
        out,
        m,
        out_features,
        k,
        x_2d.stride(0),
        x_2d.stride(1),
        weight.stride(0),
        weight.stride(1),
        out.stride(0),
        out.stride(1),
        HAS_BIAS=bias is not None,
        EVEN_K=(k % 64 == 0),
    )
    return out.reshape(*orig_shape[:-1], out_features)


class Int8Linear(nn.Module):
    """Weight-only int8 linear with per-output-channel scale (Triton W8A16 + PyTorch fallback)."""

    def __init__(self, in_features: int, out_features: int, has_bias: bool):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.empty(out_features, dtype=torch.float32))
        if has_bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and self.weight.device == x.device
            and self.weight_scale.device == x.device
            and triton_w8a16_available()
            and not _is_xpu_runtime(x.device)
        ):
            bias = self.bias
            if bias is not None and (bias.device != x.device or bias.dtype != x.dtype):
                bias = bias.to(device=x.device, dtype=x.dtype)
            return w8a16_linear_triton(x, self.weight, self.weight_scale, bias)

        w = self.weight.to(device=x.device, dtype=x.dtype)
        y = F.linear(x, w)
        del w
        y = y * self.weight_scale.to(device=x.device, dtype=x.dtype)
        if self.bias is not None:
            y = y + self.bias.to(device=x.device, dtype=x.dtype)
        return y


def read_quantization_config(module_dir: str) -> dict | None:
    cfg_path = osp.join(module_dir, "config.json")
    if not osp.isfile(cfg_path):
        return None
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg.get("quantization_config") or None


def _patch_klein_guidance_forward(transformer: nn.Module) -> None:
    """Restore Klein's guidance=None behavior on older Diffusers releases (e.g. 0.36.0)."""
    import inspect
    import textwrap

    source = textwrap.dedent(inspect.getsource(type(transformer).forward))
    if "guidance = guidance.to(hidden_states.dtype) * 1000" not in source:
        return
    if "self.time_guidance_embed(timestep, guidance)" not in source:
        return
    source = source.replace(
        "    guidance = guidance.to(hidden_states.dtype) * 1000\n",
        "    if guidance is not None:\n"
        "        guidance = guidance.to(hidden_states.dtype) * 1000\n",
        1,
    )
    source = source.replace(
        "temb = self.time_guidance_embed(timestep, guidance)",
        "temb = self.time_guidance_embed.time_proj(timestep)\n"
        "    temb = self.time_guidance_embed.timestep_embedder(temb.to(timestep.dtype))",
        1,
    )
    namespace = dict(vars(inspect.getmodule(type(transformer))))
    exec(source, namespace)
    transformer.forward = namespace["forward"].__get__(transformer, type(transformer))


def load_int8_transformer(transformer_dir: str, compute_dtype: torch.dtype) -> nn.Module:
    """Build the transformer with Int8Linear layers and load int8 weights."""
    with open(osp.join(transformer_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    qcfg = cfg.pop("quantization_config")
    qkeys = set(qcfg["quantized_keys"])
    suffix = qcfg.get("scale_suffix", "_scale")
    for key in [k for k in cfg if k.startswith("_")]:
        cfg.pop(key)

    with torch.device("meta"):
        model = Flux2Transformer2DModel.from_config(cfg)

    n_replaced = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and f"{name}.weight" in qkeys:
            _set_submodule(
                model,
                name,
                Int8Linear(module.in_features, module.out_features, module.bias is not None),
            )
            n_replaced += 1
    if n_replaced != len(qkeys):
        raise RuntimeError(
            f"int8 layer mismatch: replaced {n_replaced} Linear modules, "
            f"but quantization_config lists {len(qkeys)} keys"
        )

    state = {}
    for shard in sorted(glob.glob(osp.join(transformer_dir, "*.safetensors"))):
        with safe_open(shard, "pt", device="cpu") as f:
            for key in f.keys():
                state[key] = f.get_tensor(key)
    missing_scales = [k for k in qkeys if (k + suffix) not in state]
    if missing_scales:
        raise RuntimeError(f"missing scale tensors for {len(missing_scales)} quantized weights")

    # Diffusers 0.36.x creates an unused guidance_embedder even when guidance_embeds=False.
    if (
        hasattr(model, "time_guidance_embed")
        and hasattr(model.time_guidance_embed, "guidance_embedder")
        and not any(k.startswith("time_guidance_embed.guidance_embedder.") for k in state)
    ):
        del model.time_guidance_embed.guidance_embedder

    model.load_state_dict(state, strict=True, assign=True)

    leftover = [
        n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta
    ]
    if leftover:
        raise RuntimeError(f"tensors still on meta after load: {leftover[:5]}")

    for p in model.parameters():
        p.data = p.data.to(compute_dtype)
    for module in model.modules():
        if isinstance(module, Int8Linear):
            module.weight = module.weight.contiguous()
            module.weight_scale = module.weight_scale.to(torch.float32).contiguous()

    _patch_klein_guidance_forward(model)
    return model


# ---------------------------------------------------------------------------
# Quantized Qwen3 Text Encoder (ComfyUI fp8mixed: FP8 + NVFP4 + BF16)
# ---------------------------------------------------------------------------
_E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_E2M1_LUT_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _e2m1_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    lut = _E2M1_LUT_CACHE.get(key)
    if lut is None:
        lut = torch.tensor(_E2M1_VALUES, device=device, dtype=dtype)
        _E2M1_LUT_CACHE[key] = lut
    return lut


def _from_blocked(blocked_matrix: torch.Tensor, num_rows: int, num_cols: int) -> torch.Tensor:
    """Reverse cuBLAS 128x4 tiled block-scale swizzle back to (num_rows, num_cols)."""
    n_row_blocks = (num_rows + 127) // 128
    n_col_blocks = (num_cols + 3) // 4
    padded_rows = n_row_blocks * 128
    padded_cols = n_col_blocks * 4

    step1 = blocked_matrix.reshape(-1, 32, 16)
    step2 = step1.reshape(-1, 32, 4, 4).transpose(1, 2)
    step3 = step2.reshape(n_row_blocks, n_col_blocks, 4, 32, 4)
    step4 = step3.reshape(n_row_blocks, n_col_blocks, 128, 4)
    step5 = step4.permute(0, 2, 1, 3)
    unblocked = step5.reshape(padded_rows, padded_cols)
    return unblocked[:num_rows, :num_cols]


class FP8Linear(nn.Module):
    """Weight-only float8_e4m3fn linear with per-tensor float32 scale."""

    def __init__(self, in_features: int, out_features: int, has_bias: bool):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer(
            "weight", torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn)
        )
        self.register_buffer("weight_scale", torch.ones((), dtype=torch.float32))
        if has_bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(device=x.device).to(dtype=x.dtype)
        w = w * self.weight_scale.to(device=x.device, dtype=x.dtype)
        bias = self.bias.to(device=x.device, dtype=x.dtype) if self.bias is not None else None
        y = F.linear(x, w, bias)
        del w
        return y


class NVFP4Linear(nn.Module):
    """Weight-only NVFP4 (E2M1 packed uint8 + cuBLAS-blocked FP8 block scale) linear."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool,
        *,
        storage_shape: tuple[int, int] | None = None,
        scale_shape: tuple[int, int] | None = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        padded_rows = ((out_features + 15) // 16) * 16
        padded_cols = ((in_features + 15) // 16) * 16
        w_shape = storage_shape or (padded_rows, padded_cols // 2)
        s_shape = scale_shape or (
            ((padded_rows + 127) // 128) * 128,
            ((padded_cols // 16 + 3) // 4) * 4,
        )
        self.register_buffer("weight", torch.empty(w_shape, dtype=torch.uint8))
        self.register_buffer("weight_scale", torch.empty(s_shape, dtype=torch.float8_e4m3fn))
        self.register_buffer("weight_scale_2", torch.ones((), dtype=torch.float32))
        if has_bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

    def dequantize(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        hi = (self.weight >> 4).to(torch.long)
        lo = (self.weight & 0x0F).to(torch.long)
        nibbles = torch.stack([hi, lo], dim=-1).view(self.weight.shape[0], -1)
        lut = _e2m1_lut(device, dtype)
        unpacked = lut[nibbles.to(device=device)]

        rows, cols = unpacked.shape
        block_scales = _from_blocked(
            self.weight_scale.to(device=device).to(dtype=dtype),
            num_rows=rows,
            num_cols=cols // 16,
        )
        total_scale = self.weight_scale_2.to(device=device, dtype=dtype) * block_scales
        w = (unpacked.reshape(rows, -1, 16) * total_scale.unsqueeze(-1)).reshape(rows, cols)
        if rows != self.out_features or cols != self.in_features:
            w = w[: self.out_features, : self.in_features]
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize(x.device, x.dtype)
        bias = self.bias.to(device=x.device, dtype=x.dtype) if self.bias is not None else None
        y = F.linear(x, w, bias)
        del w
        return y


def _parse_comfy_quant_format(tensor: torch.Tensor) -> str | None:
    try:
        raw = bytes(tensor.detach().cpu().to(torch.uint8).tolist()).decode("utf-8")
        info = json.loads(raw)
        fmt = info.get("format")
        return str(fmt) if fmt else None
    except Exception:
        return None


def load_quantized_text_encoder(
    text_encoder_path: str,
    base_dir: str,
    compute_dtype: torch.dtype,
) -> nn.Module:
    """Load a quantized Qwen3 text encoder (ComfyUI fp8mixed .safetensors or quantized dir)."""
    if osp.isdir(text_encoder_path):
        qcfg = read_quantization_config(text_encoder_path)
        if qcfg and "quantized_keys" in qcfg:
            config = Qwen3Config.from_pretrained(text_encoder_path)
            qkeys = set(qcfg["quantized_keys"])
            suffix = qcfg.get("scale_suffix", "_scale")
            with torch.device("meta"):
                model = Qwen3ForCausalLM(config)
            for name, module in list(model.named_modules()):
                if isinstance(module, nn.Linear) and f"{name}.weight" in qkeys:
                    _set_submodule(
                        model,
                        name,
                        Int8Linear(module.in_features, module.out_features, module.bias is not None),
                    )
            state: dict[str, torch.Tensor] = {}
            for shard in sorted(glob.glob(osp.join(text_encoder_path, "*.safetensors"))):
                with safe_open(shard, "pt", device="cpu") as f:
                    for key in f.keys():
                        state[key] = f.get_tensor(key)
            missing_scales = [k for k in qkeys if (k + suffix) not in state]
            if missing_scales:
                raise RuntimeError(f"missing scale tensors for {len(missing_scales)} TE weights")
            model.load_state_dict(state, strict=True, assign=True)
            if hasattr(model, "model") and hasattr(model.model, "rotary_emb"):
                rotary_cls = type(model.model.rotary_emb)
                try:
                    model.model.rotary_emb = rotary_cls(config=config, device=torch.device("cpu"))
                except TypeError:
                    model.model.rotary_emb = rotary_cls(config=config).to(torch.device("cpu"))
            for p in model.parameters():
                p.data = p.data.to(compute_dtype)
            for module in model.modules():
                if isinstance(module, Int8Linear):
                    module.weight = module.weight.contiguous()
                    module.weight_scale = module.weight_scale.to(torch.float32).contiguous()
            return model
        return Qwen3ForCausalLM.from_pretrained(text_encoder_path, torch_dtype=compute_dtype)

    if not osp.isfile(text_encoder_path):
        raise FileNotFoundError(f"Quantized text encoder not found: {text_encoder_path}")

    te_cfg_dir = osp.join(base_dir, "text_encoder")
    if not osp.isfile(osp.join(te_cfg_dir, "config.json")):
        raise FileNotFoundError(
            f"text_encoder/config.json not found under {base_dir}; "
            "needed to instantiate Qwen3 architecture for single-file text encoder"
        )
    config = Qwen3Config.from_pretrained(te_cfg_dir)

    raw_state: dict[str, torch.Tensor] = {}
    with safe_open(text_encoder_path, "pt", device="cpu") as f:
        for key in f.keys():
            raw_state[key] = f.get_tensor(key)

    has_model_prefix = any(k.startswith("model.") for k in raw_state)
    state = {}
    quant_formats: dict[str, str] = {}
    for key, val in raw_state.items():
        if key.startswith("lm_head."):
            continue
        norm_key = key[len("model."):] if (has_model_prefix and key.startswith("model.")) else key
        if norm_key.endswith(".comfy_quant"):
            mod_name = norm_key[: -len(".comfy_quant")]
            fmt = _parse_comfy_quant_format(val)
            if fmt:
                quant_formats[mod_name] = fmt
            continue
        if norm_key.endswith(".scale_weight"):
            norm_key = norm_key[: -len(".scale_weight")] + ".weight_scale"
        state[norm_key] = val

    with torch.device("meta"):
        model = Qwen3Model(config)

    n_fp8 = 0
    n_nvfp4 = 0
    n_int8 = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        fmt = quant_formats.get(name)
        w_key = f"{name}.weight"
        if fmt is None and w_key in state:
            w_tensor = state[w_key]
            if w_tensor.dtype == torch.float8_e4m3fn:
                fmt = "float8_e4m3fn"
            elif f"{name}.weight_scale_2" in state:
                fmt = "nvfp4"
            elif w_tensor.dtype == torch.int8:
                fmt = "int8_tensorwise"

        if fmt == "float8_e4m3fn":
            if f"{name}.weight_scale" not in state:
                state[f"{name}.weight_scale"] = torch.ones((), dtype=torch.float32)
            _set_submodule(
                model,
                name,
                FP8Linear(module.in_features, module.out_features, module.bias is not None),
            )
            n_fp8 += 1
        elif fmt == "nvfp4":
            w_shape = tuple(state[w_key].shape) if w_key in state else None
            s_key = f"{name}.weight_scale"
            s_shape = tuple(state[s_key].shape) if s_key in state else None
            if f"{name}.weight_scale_2" not in state:
                state[f"{name}.weight_scale_2"] = torch.ones((), dtype=torch.float32)
            _set_submodule(
                model,
                name,
                NVFP4Linear(
                    module.in_features,
                    module.out_features,
                    module.bias is not None,
                    storage_shape=w_shape,
                    scale_shape=s_shape,
                ),
            )
            n_nvfp4 += 1
        elif fmt == "int8_tensorwise":
            _set_submodule(
                model,
                name,
                Int8Linear(module.in_features, module.out_features, module.bias is not None),
            )
            n_int8 += 1
        elif fmt is not None:
            raise ValueError(f"Unsupported text encoder quantization format {fmt!r} at {name}")

    model.load_state_dict(state, strict=True, assign=True)
    if hasattr(model, "rotary_emb"):
        rotary_cls = type(model.rotary_emb)
        try:
            model.rotary_emb = rotary_cls(config=config, device=torch.device("cpu"))
        except TypeError:
            model.rotary_emb = rotary_cls(config=config).to(torch.device("cpu"))

    leftover = [
        n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta
    ]
    if leftover:
        raise RuntimeError(f"tensors still on meta after loading quantized TE: {leftover[:5]}")

    for p in model.parameters():
        p.data = p.data.to(compute_dtype)
    for module in model.modules():
        if isinstance(module, FP8Linear):
            module.weight = module.weight.contiguous()
            module.weight_scale = module.weight_scale.to(torch.float32).contiguous()
        elif isinstance(module, NVFP4Linear):
            module.weight = module.weight.contiguous()
            module.weight_scale = module.weight_scale.contiguous()
            module.weight_scale_2 = module.weight_scale_2.to(torch.float32).contiguous()
        elif isinstance(module, Int8Linear):
            module.weight = module.weight.contiguous()
            module.weight_scale = module.weight_scale.to(torch.float32).contiguous()

    print(
        f"[Load] quantized text_encoder={text_encoder_path}: "
        f"fp8={n_fp8}, nvfp4={n_nvfp4}, int8={n_int8}"
    )
    return model


# ---------------------------------------------------------------------------
# VAE Tiling & Low-VRAM Offload
# ---------------------------------------------------------------------------
def enable_vae_tiling(
    vae: nn.Module,
    tile_min: int = 1024,
    tile_stride: int | None = None,
) -> dict[str, int]:
    if not hasattr(vae, "enable_tiling"):
        raise RuntimeError("VAE tiling requires AutoencoderDC.enable_tiling()")
    if tile_stride is None:
        tile_stride = max(64, tile_min - (128 if tile_min <= 1024 else 256))
    ratio = int(getattr(vae, "spatial_compression_ratio", 64) or 64)
    if tile_min <= 0 or tile_stride <= 0 or tile_stride >= tile_min:
        raise ValueError(f"VAE tile sizes require 0 < tile_stride < tile_min, got {tile_stride}/{tile_min}")
    if tile_min % ratio or tile_stride % ratio:
        raise ValueError(
            f"VAE tile sizes must be divisible by spatial_compression_ratio={ratio}: "
            f"min={tile_min} stride={tile_stride}"
        )
    vae.enable_tiling(
        tile_sample_min_height=tile_min,
        tile_sample_min_width=tile_min,
        tile_sample_stride_height=tile_stride,
        tile_sample_stride_width=tile_stride,
    )
    return {"tile_min": tile_min, "tile_stride": tile_stride, "latent_tile": tile_min // ratio}


def _enable_sequential_offload(module: nn.Module, execution_device: torch.device) -> str:
    try:
        from accelerate import cpu_offload
    except ImportError as exc:
        raise RuntimeError("Sequential offload requires the accelerate package") from exc
    module.to("cpu")
    cpu_offload(module, execution_device=execution_device, offload_buffers=True)
    return "accelerate.cpu_offload(offload_buffers=True)"


def configure_offload(
    *,
    device: torch.device,
    text_encoder: nn.Module,
    vae: nn.Module,
    transformer: nn.Module,
    offload: bool = False,
    is_int8: bool = False,
    is_quantized_te: bool = False,
    te_seq_offload: bool | None = None,
    transformer_resident: bool | None = None,
    transformer_seq_offload: bool = False,
    vae_tiling: bool = False,
    vae_tile_min: int = 1024,
    vae_tile_stride: int | None = None,
) -> dict[str, Any]:
    if transformer_seq_offload and not offload:
        raise ValueError("--transformer-seq-offload requires --offload")
    if te_seq_offload is True and not offload:
        raise ValueError("--te-seq-offload requires --offload")

    resolved_te_seq = offload if te_seq_offload is None else bool(te_seq_offload and offload)
    if transformer_seq_offload:
        resolved_dit_resident = False
    elif transformer_resident is not None:
        resolved_dit_resident = bool(transformer_resident)
    else:
        resolved_dit_resident = (not offload) or (is_int8 and not transformer_seq_offload)

    info: dict[str, Any] = {
        "offload": offload,
        "te_seq_offload": resolved_te_seq,
        "transformer_resident": resolved_dit_resident,
        "transformer_seq_offload": transformer_seq_offload,
        "vae_tiling": vae_tiling,
    }
    if vae_tiling:
        info.update(enable_vae_tiling(vae, tile_min=vae_tile_min, tile_stride=vae_tile_stride))

    if not offload:
        _to_device(device, text_encoder, vae, transformer)
        return info

    _to_cpu(device, vae)
    if resolved_te_seq:
        info["te_offload"] = _enable_sequential_offload(text_encoder, device)
    else:
        _to_cpu(device, text_encoder)

    if transformer_seq_offload:
        info["transformer_offload"] = _enable_sequential_offload(transformer, device)
    elif resolved_dit_resident:
        _to_device(device, transformer)
    else:
        _to_cpu(device, transformer)

    return info


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def _resolve_torch_dtype(name: str) -> torch.dtype:
    if name not in DTYPE_MAP:
        raise ValueError(f"Unknown dtype {name!r}; choose from {sorted(DTYPE_MAP)}")
    return DTYPE_MAP[name]


def load_pipeline(
    model_dir: str,
    base_model_dir: str | None = None,
    device: str | torch.device = "cuda",
    dtype: str = "bf16",
    transformer_dtype: str = "auto",
    int8_compute_dtype: str = "bf16",
    text_encoder_path: str | None = None,
    vae_tiling: bool = False,
    vae_tile_min: int = 1024,
    vae_tile_stride: int | None = None,
    offload: bool = False,
    te_seq_offload: bool | None = None,
    transformer_resident: bool | None = None,
    transformer_seq_offload: bool = False,
) -> "BluePixelPipeline":
    """Load a BluePixel model (full-resident H20/P800 or low-VRAM quantized CUDA)."""
    if int8_compute_dtype not in ("fp32", "bf16"):
        raise ValueError(f"int8_compute_dtype must be fp32|bf16, got {int8_compute_dtype!r}")
    if transformer_dtype not in ("auto", "fp32", "bf16"):
        raise ValueError(f"transformer_dtype must be auto|fp32|bf16, got {transformer_dtype!r}")

    resolved_device = _resolve_device(device)
    is_xpu = _is_xpu_runtime(resolved_device)
    component_dtype = _resolve_torch_dtype(dtype)
    base_dir = base_model_dir or model_dir
    transformer_dir = osp.join(model_dir, "transformer")
    if not osp.isdir(transformer_dir):
        raise FileNotFoundError(f"transformer/ not found under {model_dir}")

    qcfg = read_quantization_config(transformer_dir)
    is_int8 = qcfg is not None
    if is_int8 and is_xpu:
        raise RuntimeError(
            "INT8 W8A16 transformer is not supported on Kunlunxin XPU/P800; "
            "use the non-quantized FP32/BF16 model instead."
        )

    dense_dit_dtype = (
        torch.bfloat16 if transformer_dtype == "bf16" else torch.float32
    )

    print(f"[Load] device={resolved_device} (xpu_runtime={is_xpu})")
    print(f"[Load] model_dir={model_dir}")
    print(f"[Load] base_model_dir={base_dir}")
    print(
        f"[Load] transformer={'int8' if is_int8 else ('bf16' if dense_dit_dtype == torch.bfloat16 else 'fp32')}"
    )

    if is_int8:
        transformer = load_int8_transformer(
            transformer_dir, DTYPE_MAP[int8_compute_dtype]
        )
        print(
            f"[Load] int8 transformer: {len(qcfg['quantized_keys'])} Int8Linear layers, "
            f"compute dtype={int8_compute_dtype}, triton_w8a16={triton_w8a16_available()}"
        )
    else:
        transformer = Flux2Transformer2DModel.from_pretrained(
            model_dir, subfolder="transformer", torch_dtype=dense_dit_dtype
        )

    vae = AutoencoderDC.from_pretrained(base_dir, subfolder="vae", torch_dtype=torch.float32)

    is_quantized_te = bool(text_encoder_path)
    if text_encoder_path:
        text_encoder = load_quantized_text_encoder(
            text_encoder_path, base_dir=base_dir, compute_dtype=component_dtype
        )
    else:
        text_encoder = Qwen3ForCausalLM.from_pretrained(
            base_dir, subfolder="text_encoder", torch_dtype=component_dtype
        )

    tokenizer = Qwen2TokenizerFast.from_pretrained(base_dir, subfolder="tokenizer")
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(base_dir, subfolder="scheduler")

    for module in (vae, text_encoder, transformer):
        module.requires_grad_(False)
        module.eval()

    offload_info = configure_offload(
        device=resolved_device,
        text_encoder=text_encoder,
        vae=vae,
        transformer=transformer,
        offload=offload,
        is_int8=is_int8,
        is_quantized_te=is_quantized_te,
        te_seq_offload=te_seq_offload,
        transformer_resident=transformer_resident,
        transformer_seq_offload=transformer_seq_offload,
        vae_tiling=vae_tiling,
        vae_tile_min=vae_tile_min,
        vae_tile_stride=vae_tile_stride,
    )
    print(f"[Load] memory/offload config: {offload_info}")

    return BluePixelPipeline(
        transformer=transformer,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        scheduler=scheduler,
        weight_dtype=component_dtype,
        device=resolved_device,
        is_int8=is_int8,
        offload=offload,
        te_seq_offload=bool(offload_info["te_seq_offload"]),
        transformer_resident=bool(offload_info["transformer_resident"]),
        transformer_seq_offload=bool(offload_info["transformer_seq_offload"]),
    )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class BluePixelPipeline:
    def __init__(
        self,
        transformer: nn.Module,
        vae: nn.Module,
        text_encoder: nn.Module,
        tokenizer: Any,
        scheduler: FlowMatchEulerDiscreteScheduler,
        weight_dtype: torch.dtype,
        device: torch.device,
        is_int8: bool,
        offload: bool = False,
        te_seq_offload: bool = False,
        transformer_resident: bool = True,
        transformer_seq_offload: bool = False,
    ) -> None:
        self.transformer = transformer
        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.scheduler = scheduler
        self.weight_dtype = weight_dtype
        self.device = device
        self.is_int8 = is_int8
        self.offload = offload
        self.te_seq_offload = te_seq_offload
        self.transformer_resident = transformer_resident
        self.transformer_seq_offload = transformer_seq_offload
        self.num_train_timesteps = int(getattr(scheduler.config, "num_train_timesteps", 1000))
        self.x0_scheduler = CPSScheduler.from_config(scheduler.config)
        self.last_mu_mode: str | None = None
        self.last_image_seq_len: int | None = None

    def _model_dtype(self) -> torch.dtype:
        try:
            return next(self.transformer.parameters()).dtype
        except StopIteration:
            return torch.float32

    @torch.no_grad()
    def _encode_ref_image(
        self,
        image_path: str,
        bucket_set: ResolutionBucketSet,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with Image.open(image_path) as image:
            pil = image.convert("RGB")
        bucket = bucket_set.select(*pil.size)
        if bucket_set.target_area >= EDIT_MIN_NATIVE_AREA:
            target_w, target_h = resolve_edit_target_size(
                *pil.size,
                bucket_width=bucket["width"],
                bucket_height=bucket["height"],
                multiple=bucket_set.multiple,
                min_native_area=EDIT_MIN_NATIVE_AREA,
                max_native_area=min(EDIT_MAX_NATIVE_AREA, bucket_set.target_area),
            )
        else:
            target_w, target_h = bucket["width"], bucket["height"]

        ref_tensor = preprocess_ref_image_pil(
            pil, target_height=target_h, target_width=target_w, resize_mode="resize"
        )
        ref_pixels = ref_tensor.unsqueeze(0).to(device=self.vae.device, dtype=self.vae.dtype)

        latents = self.vae.encode(ref_pixels)[0]
        latents = latents * self.vae.config.scaling_factor
        ref_ids = _build_ref_image_ids_dcae(latents, t_scale=10, t_index=0)
        ref_tokens = pack_flux2_latents(latents)
        return ref_tokens, ref_ids

    @torch.no_grad()
    def _predict_noise(
        self,
        noisy_latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        timesteps: torch.Tensor,
        text_ids: torch.Tensor,
        ref_tokens: torch.Tensor,
        ref_ids: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, _, height, width = noisy_latents.shape
        latent_ids = _prepare_latent_ids(noisy_latents)
        model_dtype = self._model_dtype()
        packed = pack_flux2_latents(noisy_latents).to(model_dtype)

        model_timestep = timesteps.to(device=noisy_latents.device, dtype=packed.dtype)
        model_timestep = model_timestep / float(self.num_train_timesteps)

        full_hidden = torch.cat(
            [packed, ref_tokens.to(device=noisy_latents.device, dtype=model_dtype)], dim=1
        )
        full_ids = torch.cat([latent_ids, ref_ids.to(device=noisy_latents.device)], dim=1)

        pred = self.transformer(
            hidden_states=full_hidden,
            timestep=model_timestep,
            guidance=None,
            encoder_hidden_states=prompt_embeds.to(
                device=noisy_latents.device, dtype=model_dtype
            ),
            txt_ids=text_ids.to(device=noisy_latents.device),
            img_ids=full_ids,
            return_dict=False,
        )[0]
        pred_tokens = pred[:, : packed.size(1), :]
        return unpack_flux2_latents(pred_tokens, height=height, width=width).to(
            noisy_latents.dtype
        )

    @torch.no_grad()
    def _decode(self, latents: torch.Tensor) -> list[Image.Image]:
        latents = (latents / self.vae.config.scaling_factor).to(
            device=self.vae.device, dtype=self.vae.dtype
        )
        image = self.vae.decode(latents, return_dict=False)[0]
        image = (image / 2 + 0.5).clamp(0, 1)
        array = (
            (image * 255)
            .round()
            .clamp(0, 255)
            .to(torch.uint8)
            .cpu()
            .permute(0, 2, 3, 1)
            .numpy()
        )
        return [Image.fromarray(x) for x in array]

    @torch.no_grad()
    def generate(
        self,
        image_path: str,
        instruction: str,
        seed: int = 42,
        num_steps: int = 4,
        denoising_step_list: list[int] | None = None,
        cps_eta: float = 0.9,
        mu_mode: str = "training",
        bucket_set: ResolutionBucketSet | None = None,
        sigma_image_seq_len: int | None = None,
    ) -> Image.Image:
        """Generate one edited image for a single (image, instruction) pair.

        Classifier-free guidance is intentionally not exposed: the released
        distilled checkpoints are evaluated with `guidance_scale=1.0`, i.e. a
        single conditional forward pass (`guidance=None`).
        """
        denoising_step_list = denoising_step_list or DEFAULT_DENOISING_STEPS
        bucket_set = bucket_set or ResolutionBucketSet()

        self.x0_scheduler.set_eta(cps_eta)

        if self.offload and not self.te_seq_offload:
            _to_device(self.device, self.text_encoder)
        try:
            prompt_embeds, text_ids = encode_prompts(
                prompts=[instruction],
                text_encoder=self.text_encoder,
                tokenizer=self.tokenizer,
                device=self.device,
                output_dtype=self.weight_dtype,
            )
        finally:
            if self.offload and not self.te_seq_offload:
                _to_cpu(self.device, self.text_encoder)
            elif self.offload:
                _empty_cache(self.device)

        if self.offload:
            _empty_cache(self.device)
            _to_device(self.device, self.vae)
        try:
            ref_tokens, ref_ids = self._encode_ref_image(image_path, bucket_set)
        finally:
            if self.offload:
                _to_cpu(self.device, self.vae)

        effective_seq_len = (
            sigma_image_seq_len if sigma_image_seq_len is not None else int(ref_ids.shape[1])
        )
        sigmas = compute_sigmas(
            denoising_step_list=denoising_step_list,
            scheduler_config=self.scheduler.config,
            image_seq_len=effective_seq_len,
            num_steps=min(num_steps, len(denoising_step_list)),
            mu_mode=mu_mode,
        )
        actual_steps = min(num_steps, len(sigmas))
        self.last_mu_mode = mu_mode
        self.last_image_seq_len = effective_seq_len

        self.x0_scheduler.set_timesteps(sigmas=sigmas)
        self.x0_scheduler._step_index = 0

        generator = torch.Generator(device=self.device).manual_seed(seed)
        latent_h = int(ref_ids[..., 1].max().item()) + 1
        latent_w = int(ref_ids[..., 2].max().item()) + 1
        latent_channels = self.transformer.config.in_channels
        x_t = torch.randn(
            1,
            latent_channels,
            latent_h,
            latent_w,
            device=self.device,
            dtype=self.weight_dtype,
            generator=generator,
        )
        x0 = x_t

        if self.offload and not self.transformer_seq_offload and not self.transformer_resident:
            _to_device(self.device, self.transformer)
        try:
            for idx in range(actual_steps):
                t = self.x0_scheduler.timesteps[idx]
                t_batch = t.expand(1).to(device=self.device, dtype=torch.float32)

                v_pred = self._predict_noise(
                    x_t, prompt_embeds, t_batch, text_ids, ref_tokens, ref_ids
                )

                step_output = self.x0_scheduler.step(v_pred, t, x_t, return_dict=True)
                sigma = self.x0_scheduler.sigmas[idx]
                x0 = (x_t.float() - sigma * v_pred.float()).to(self.weight_dtype)
                x_t = step_output.prev_sample
        finally:
            if self.offload and not self.transformer_seq_offload and not self.transformer_resident:
                _to_cpu(self.device, self.transformer)

        if self.offload:
            _empty_cache(self.device)
            _to_device(self.device, self.vae)
        try:
            decoded = self._decode(x0)[0]
        finally:
            if self.offload:
                _to_cpu(self.device, self.vae)
        return decoded


# ---------------------------------------------------------------------------
# Dataset / output helpers
# ---------------------------------------------------------------------------
def load_jsonl_dataset(
    dataset_path: str,
    image_field: str = "image_name",
    prompt_field: str = "edit_prompt",
    task_types: list[str] | None = None,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if isinstance(item, dict):
                samples.append(item)
    if task_types is not None:
        task_set = set(task_types)
        samples = [s for s in samples if s.get("task_type", "") in task_set]
    return samples


def _flatten_path(path: str) -> str:
    return path.lstrip("/").replace("/", "_")


def _is_complete(path: str) -> bool:
    return osp.isfile(path) and osp.getsize(path) > 0


def _atomic_save(image: Image.Image, path: str) -> None:
    os.makedirs(osp.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    fmt = "JPEG" if path.lower().endswith((".jpg", ".jpeg")) else "PNG"
    kwargs = {"quality": 95} if fmt == "JPEG" else {}
    image.save(tmp, format=fmt, **kwargs)
    os.replace(tmp, path)


def _write_results_jsonl(dataset_path: str, seed_dir: str, image_field: str) -> str:
    results_path = osp.join(seed_dir, "results.jsonl")
    with open(dataset_path, "r", encoding="utf-8") as fin, open(
        results_path, "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            flat_name = _flatten_path(obj.get(image_field, ""))
            obj["edit_image"] = osp.abspath(osp.join(seed_dir, flat_name))
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    return results_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def positive_int(value: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"must be a positive integer: {value!r}") from None
    if result < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer: {value!r}")
    return result


def nonnegative_float(value: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"must be non-negative: {value!r}") from None
    if result < 0:
        raise argparse.ArgumentTypeError(f"must be non-negative: {value!r}")
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="BluePixel 4-step image editing inference (Resident H20/P800 & Low-VRAM Quantized CUDA)"
    )
    p.add_argument("--model-dir", type=str, required=True,
                   help="Model directory; int8 is auto-detected from transformer/config.json")
    p.add_argument("--base-model-dir", type=str, default=None,
                   help="Optional directory holding vae/text_encoder/tokenizer/scheduler "
                        "(defaults to --model-dir)")
    p.add_argument("--text-encoder-path", type=str, default=None,
                   help="Optional quantized Qwen3 text encoder (.safetensors like "
                        "qwen_3_8b_fp8mixed.safetensors, or a quantized text_encoder dir)")
    p.add_argument("--jsonl", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda",
                   help="Target device ('cuda', 'cuda:0', 'auto', 'xpu', 'cpu')")
    p.add_argument("--image-field", type=str, default="image_name")
    p.add_argument("--instruction-field", type=str, default="edit_prompt")
    p.add_argument("--task-types", type=str, nargs="*", default=None)
    p.add_argument("--start-idx", type=int, default=0)
    p.add_argument("--num-samples", type=int, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", type=str, default=None,
                   help="Comma-separated seed list, e.g. 0,42,777")
    p.add_argument("--steps", type=positive_int, default=4)
    p.add_argument("--denoising-step-list", type=int, nargs="+", default=DEFAULT_DENOISING_STEPS)
    p.add_argument("--cps-eta", type=nonnegative_float, default=0.9)
    p.add_argument("--mu-mode", type=str, choices=["none", "empirical", "training"],
                   default="training")
    p.add_argument("--sigma-image-seq-len", type=int, default=None)
    p.add_argument("--dtype", type=str, choices=sorted(DTYPE_MAP), default="bf16",
                   help="Dtype for text encoder and latent storage")
    p.add_argument("--transformer-dtype", type=str, choices=["auto", "fp32", "bf16"], default="auto",
                   help="Dtype for non-quantized DiT transformer ('auto' loads fp32)")
    p.add_argument("--int8-compute-dtype", type=str, choices=["fp32", "bf16"], default="bf16",
                   help="Compute dtype for INT8 DiT ('bf16' enables Triton W8A16 kernel on CUDA)")
    p.add_argument("--bucket-ratios", type=str, nargs="+", default=list(DEFAULT_BUCKET_RATIOS))
    p.add_argument("--bucket-area", type=int, default=DEFAULT_BUCKET_AREA)
    p.add_argument("--bucket-multiple", type=int, default=DEFAULT_BUCKET_MULTIPLE)
    p.add_argument("--vae-tiling", action="store_true",
                   help="Enable AutoencoderDC tiling to reduce VAE peak VRAM")
    p.add_argument("--vae-tile-min", type=positive_int, default=1024,
                   help="VAE tile sample size (must be divisible by 64)")
    p.add_argument("--vae-tile-stride", type=positive_int, default=None,
                   help="VAE tile stride (defaults to 896 for tile_min<=1024; divisible by 64)")
    p.add_argument("--offload", action="store_true",
                   help="Enable CPU/GPU stage offload for low-VRAM GPUs (default: full-resident)")
    p.add_argument("--no-offload", dest="offload", action="store_false")
    p.add_argument("--te-seq-offload", dest="te_seq_offload", action="store_true", default=None,
                   help="Use Accelerate layer-wise CPU offload for text encoder (requires --offload)")
    p.add_argument("--no-te-seq-offload", dest="te_seq_offload", action="store_false")
    p.add_argument("--transformer-resident", dest="transformer_resident", action="store_true", default=None,
                   help="Keep DiT resident on GPU under --offload (default: True for INT8)")
    p.add_argument("--no-transformer-resident", dest="transformer_resident", action="store_false")
    p.add_argument("--transformer-seq-offload", action="store_true",
                   help="Use Accelerate layer-wise CPU offload for DiT (requires --offload)")
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--no-results-jsonl", dest="results_jsonl", action="store_false")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    seeds = (
        [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        if args.seeds
        else [args.seed]
    )
    if not seeds:
        raise SystemExit("[ERROR] empty seed list")

    bucket_set = ResolutionBucketSet(
        args.bucket_ratios, target_area=args.bucket_area, multiple=args.bucket_multiple
    )

    samples = load_jsonl_dataset(
        args.jsonl, args.image_field, args.instruction_field, args.task_types
    )
    total = len(samples)
    start_idx = args.start_idx
    end_idx = min(start_idx + args.num_samples, total) if args.num_samples else total
    samples = samples[start_idx:end_idx]
    if args.limit:
        samples = samples[: args.limit]

    plan: dict[str, Any] = {
        "model_dir": args.model_dir,
        "base_model_dir": args.base_model_dir or args.model_dir,
        "text_encoder_path": args.text_encoder_path,
        "dataset": args.jsonl,
        "eval_range": [start_idx, end_idx, total],
        "output_dir": args.out_dir,
        "device": args.device,
        "seeds": seeds,
        "steps": args.steps,
        "denoising_step_list": args.denoising_step_list[: args.steps],
        "cps_eta": args.cps_eta,
        "mu_mode": args.mu_mode,
        "dtype": args.dtype,
        "transformer_dtype": args.transformer_dtype,
        "int8_compute_dtype": args.int8_compute_dtype,
        "vae_tiling": args.vae_tiling,
        "vae_tile_min": args.vae_tile_min,
        "vae_tile_stride": args.vae_tile_stride,
        "offload": args.offload,
        "te_seq_offload": args.te_seq_offload,
        "transformer_resident": args.transformer_resident,
        "transformer_seq_offload": args.transformer_seq_offload,
        "bucket_area": args.bucket_area,
        "bucket_multiple": args.bucket_multiple,
    }
    print(json.dumps(plan, indent=2, ensure_ascii=False))

    if args.dry_run:
        return

    pipe = load_pipeline(
        model_dir=args.model_dir,
        base_model_dir=args.base_model_dir,
        device=args.device,
        dtype=args.dtype,
        transformer_dtype=args.transformer_dtype,
        int8_compute_dtype=args.int8_compute_dtype,
        text_encoder_path=args.text_encoder_path,
        vae_tiling=args.vae_tiling,
        vae_tile_min=args.vae_tile_min,
        vae_tile_stride=args.vae_tile_stride,
        offload=args.offload,
        te_seq_offload=args.te_seq_offload,
        transformer_resident=args.transformer_resident,
        transformer_seq_offload=args.transformer_seq_offload,
    )

    total_fail = 0
    for seed in seeds:
        seed_dir = osp.join(args.out_dir, f"seed{seed}")
        os.makedirs(seed_dir, exist_ok=True)

        items = [
            (sample, osp.join(seed_dir, _flatten_path(sample.get(args.image_field, ""))))
            for sample in samples
        ]
        pending = [
            (position, sample, path)
            for position, (sample, path) in enumerate(items)
            if not (args.resume and _is_complete(path))
        ]

        print(f"\n[seed {seed}] done={len(items) - len(pending)} pending={len(pending)} -> {seed_dir}")
        if not pending:
            if args.results_jsonl:
                path = _write_results_jsonl(args.jsonl, seed_dir, args.image_field)
                print(f"[seed {seed}] results.jsonl -> {path}")
            continue

        _seed_device(pipe.device, seed)

        success = fail = 0
        total_time = 0.0
        for batch_idx, (position, sample, out_path) in enumerate(pending):
            instruction = sample.get(args.instruction_field, sample.get("prompt", ""))
            image_path = sample.get(args.image_field, sample.get("image", ""))
            t0 = time.time()
            try:
                image = pipe.generate(
                    image_path=image_path,
                    instruction=instruction,
                    seed=seed + batch_idx,
                    num_steps=args.steps,
                    denoising_step_list=args.denoising_step_list,
                    cps_eta=args.cps_eta,
                    mu_mode=args.mu_mode,
                    bucket_set=bucket_set,
                    sigma_image_seq_len=args.sigma_image_seq_len,
                )
                _atomic_save(image, out_path)
                success += 1
                total_time += time.time() - t0
                print(
                    f"[seed {seed}] {position + 1}/{len(items)} "
                    f"{time.time() - t0:.2f}s -> {out_path}"
                )
            except Exception as exc:
                fail += 1
                print(f"[seed {seed}] {position + 1}/{len(items)} FAILED {image_path}: {exc}")

        if args.results_jsonl:
            path = _write_results_jsonl(args.jsonl, seed_dir, args.image_field)
            print(f"[seed {seed}] results.jsonl -> {path}")

        avg = total_time / max(success, 1)
        print(
            f"\n[seed {seed} Done] success={success} fail={fail} "
            f"avg={avg:.2f}s/sample -> {seed_dir}"
        )
        total_fail += fail

    if total_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
