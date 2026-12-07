"""Unit tests for the released-inference numerics in vins_infer.py.

These lock down the pieces that must match the reference release pipeline:
resolution buckets, sigma schedule, CPS step, and INT8 detection/loading.
"""
from __future__ import annotations

import math

import pytest
import torch

import vins_infer as vi


class _SchedulerConfig:
    num_train_timesteps = 1000
    use_dynamic_shifting = True
    time_shift_type = "exponential"
    shift = 3.0
    shift_terminal = None


def test_bucket_set_matches_reference_construction():
    buckets = vi.ResolutionBucketSet(target_area=16777216, multiple=64)
    assert len(buckets) == len(vi.DEFAULT_BUCKET_RATIOS)
    square = buckets.select(1000, 1000)
    assert square["width"] == square["height"] == 4096
    assert square["width"] % 64 == 0
    for bucket in buckets:
        assert bucket["width"] % 64 == 0
        assert bucket["height"] % 64 == 0
        assert bucket["width"] * bucket["height"] <= 16777216


def test_bucket_selects_by_closest_log_aspect_ratio():
    buckets = vi.ResolutionBucketSet(target_area=1048576, multiple=64)
    # 3:1 is closest to 7:3 (0.251) rather than 4:1 (0.288) in log space.
    wide = buckets.select(1920, 640)
    assert wide["ratio"] == "7:3"
    tall = buckets.select(640, 1920)
    assert tall["ratio"] == "1:4"


def test_training_mu_is_resolution_only_and_capped():
    assert vi.compute_training_mu(4096) == pytest.approx(0.00016927 * 4096 + 0.45666666)
    assert vi.compute_training_mu(65536) == vi.compute_training_mu(4096)


def test_sigmas_for_reference_schedule():
    sigmas = vi.compute_sigmas(
        [1000, 750, 500, 250],
        _SchedulerConfig(),
        image_seq_len=4096,
        num_steps=4,
        mu_mode="training",
    )
    assert len(sigmas) == 4
    mu = vi.compute_training_mu(4096)
    expected_first = math.exp(mu) / (math.exp(mu) + (1 / 1.0 - 1) ** 1.0)
    assert sigmas[0] == pytest.approx(expected_first)
    assert all(b < a for a, b in zip(sigmas, sigmas[1:]))


def test_none_mu_mode_uses_static_shift():
    sigmas = vi.compute_sigmas(
        [1000, 500],
        _SchedulerConfig(),
        image_seq_len=4096,
        num_steps=2,
        mu_mode="none",
    )
    shift = 3.0
    expected = shift * 1.0 / (1 + (shift - 1) * 1.0)
    assert sigmas[0] == pytest.approx(expected)


def test_cps_step_matches_euler_when_eta_zero():
    scheduler = vi.CPSScheduler()
    scheduler.set_timesteps(sigmas=[0.75, 0.5])
    scheduler._step_index = 0
    sample = torch.randn(1, 4, 8, 8)
    velocity = torch.randn(1, 4, 8, 8)

    out = scheduler.step(velocity, scheduler.timesteps[0], sample, return_dict=False)[0]
    expected = sample + (torch.tensor(0.5) - torch.tensor(0.75)) * velocity
    assert torch.allclose(out.float(), expected.float(), atol=1e-6)


def test_cps_step_is_deterministic_reproducible_with_eta():
    def run():
        scheduler = vi.CPSScheduler()
        scheduler.set_eta(0.9)
        scheduler.set_timesteps(sigmas=[0.75, 0.5])
        scheduler._step_index = 0
        g = torch.Generator().manual_seed(7)
        return scheduler.step(
            torch.zeros(1, 4, 4, 4), scheduler.timesteps[0], torch.zeros(1, 4, 4, 4),
            generator=g, return_dict=False,
        )[0]

    assert torch.equal(run(), run())


def test_cps_step_has_no_noise_at_terminal_sigma():
    scheduler = vi.CPSScheduler()
    scheduler.set_eta(1.0)
    scheduler.set_timesteps(sigmas=[0.25, 0.0])
    scheduler._step_index = 0
    sample = torch.randn(1, 4, 4, 4)
    velocity = torch.randn(1, 4, 4, 4)
    out = scheduler.step(velocity, scheduler.timesteps[0], sample, return_dict=False)[0]
    expected = sample + (torch.tensor(0.0) - torch.tensor(0.25)) * velocity
    assert torch.allclose(out.float(), expected.float(), atol=1e-6)


def test_latent_ids_layout():
    latents = torch.zeros(1, 128, 3, 5)
    ids = vi._prepare_latent_ids(latents)
    assert ids.shape == (1, 15, 4)
    assert ids[0, :, 0].unique().tolist() == [0]
    assert ids[0, :, 3].unique().tolist() == [0]


def test_ref_image_ids_start_at_scale():
    latents = torch.zeros(1, 128, 2, 2)
    ids = vi._build_ref_image_ids_dcae(latents, t_scale=10, t_index=0)
    assert ids.shape == (1, 4, 4)
    assert ids[..., 0].unique().tolist() == [10]


def test_pack_unpack_roundtrip():
    latents = torch.randn(2, 128, 4, 6)
    tokens = vi.pack_flux2_latents(latents)
    assert tokens.shape == (2, 24, 128)
    back = vi.unpack_flux2_latents(tokens, height=4, width=6)
    assert torch.equal(back, latents)


def test_unpack_rejects_wrong_token_count():
    with pytest.raises(ValueError, match="Token count mismatch"):
        vi.unpack_flux2_latents(torch.zeros(1, 7, 128), height=4, width=6)


def test_preprocess_ref_image_is_normalized_and_sized():
    from PIL import Image

    image = Image.new("RGB", (100, 50), color=(255, 0, 0))
    tensor = vi.preprocess_ref_image_pil(image, target_height=64, target_width=64)
    assert tuple(tensor.shape) == (3, 64, 64)
    assert float(tensor.min()) >= -1.0
    assert float(tensor.max()) <= 1.0
    assert float(tensor[0].min()) == pytest.approx(1.0)


def test_int8_linear_dequantizes_and_applies_bias():
    linear = vi.Int8Linear(4, 3, has_bias=True)
    weight = torch.tensor(
        [[1, -2, 3, -4], [0, 1, 0, -1], [2, 2, -2, -2]], dtype=torch.int8
    )
    linear.weight.copy_(weight)
    linear.weight_scale.copy_(torch.tensor([0.5, 2.0, 1.0]))
    linear.bias.data.copy_(torch.tensor([1.0, -1.0, 0.0]))

    x = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
    out = linear(x)
    expected = torch.nn.functional.linear(x, weight.float()) * torch.tensor([0.5, 2.0, 1.0])
    expected = expected + torch.tensor([1.0, -1.0, 0.0])
    assert torch.allclose(out, expected)


def test_read_quantization_config_returns_none_for_fp32_dir(tmp_path):
    transformer_dir = tmp_path / "transformer"
    transformer_dir.mkdir()
    (transformer_dir / "config.json").write_text('{"in_channels": 128}', encoding="utf-8")
    assert vi.read_quantization_config(str(transformer_dir)) is None


def test_read_quantization_config_detects_int8(tmp_path):
    transformer_dir = tmp_path / "transformer"
    transformer_dir.mkdir()
    (transformer_dir / "config.json").write_text(
        '{"quantization_config": {"quant_method": "int8_weight_only", '
        '"quantized_keys": ["a.weight"], "scale_suffix": "_scale"}}',
        encoding="utf-8",
    )
    cfg = vi.read_quantization_config(str(transformer_dir))
    assert cfg["quant_method"] == "int8_weight_only"
    assert cfg["quantized_keys"] == ["a.weight"]


def test_load_pipeline_rejects_bad_int8_compute_dtype(tmp_path):
    with pytest.raises(ValueError, match="int8_compute_dtype"):
        vi.load_pipeline(str(tmp_path), int8_compute_dtype="int4")


def test_load_pipeline_requires_transformer_dir(tmp_path):
    with pytest.raises(FileNotFoundError, match="transformer/"):
        vi.load_pipeline(str(tmp_path))


def test_resolve_edit_target_size_uses_bucket_outside_native_pixel_range():
    assert vi.resolve_edit_target_size(
        3072, 2304, bucket_width=4672, bucket_height=3520, multiple=64
    ) == (4672, 3520)
    assert vi.resolve_edit_target_size(
        2999, 3000, bucket_width=4096, bucket_height=4096, multiple=64
    ) == (4096, 4096)
    assert vi.resolve_edit_target_size(
        4097, 4096, bucket_width=4096, bucket_height=4096, multiple=64
    ) == (4096, 4096)
    assert vi.resolve_edit_target_size(
        6000, 4000, bucket_width=4992, bucket_height=3328, multiple=64
    ) == (4992, 3328)


def test_resolve_edit_target_size_aligns_to_64_inside_native_pixel_range():
    assert vi.resolve_edit_target_size(
        3072, 4096, bucket_width=3520, bucket_height=4672, multiple=64
    ) == (3072, 4096)
    assert vi.resolve_edit_target_size(
        4096, 4096, bucket_width=4096, bucket_height=4096, multiple=64
    ) == (4096, 4096)
    assert vi.resolve_edit_target_size(
        3000, 3000, bucket_width=4096, bucket_height=4096, multiple=64
    ) == (3008, 3008)
    assert vi.resolve_edit_target_size(
        3000, 4000, bucket_width=3520, bucket_height=4672, multiple=64
    ) == (3008, 4032)

    w, h = vi.resolve_edit_target_size(
        4065, 4127, bucket_width=4096, bucket_height=4096, multiple=64
    )
    assert w % 64 == 0 and h % 64 == 0
    assert w * h <= 4096 * 4096


def test_preprocess_ref_image_resize_preserves_full_frame_without_crop():
    import numpy as np
    from PIL import Image

    arr = np.zeros((1024, 768, 3), dtype=np.uint8)
    arr[:1, :, :] = [255, 0, 0]
    arr[-1:, :, :] = [0, 255, 0]
    img = Image.fromarray(arr)

    cropped = vi.preprocess_ref_image_pil(img, target_height=1168, target_width=880, resize_mode="crop")
    resized = vi.preprocess_ref_image_pil(img, target_height=1168, target_width=880, resize_mode="resize")

    assert cropped.shape == (3, 1168, 880)
    assert resized.shape == (3, 1168, 880)
    assert cropped[0, 0, :].max().item() < 0.0
    assert resized[0, 0, :].mean().item() > 0.8
    assert cropped[1, -1, :].max().item() < 0.0
    assert resized[1, -1, :].mean().item() > 0.8


def test_preprocess_ref_image_skips_resample_on_exact_size_and_validates_mode():
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(128, 192, 3), dtype=np.uint8)
    img = Image.fromarray(arr)

    out = vi.preprocess_ref_image_pil(img, target_height=128, target_width=192, resize_mode="resize")
    expected = torch.from_numpy(arr).float().permute(2, 0, 1) / 255.0 * 2.0 - 1.0
    assert torch.allclose(out, expected)

    with pytest.raises(ValueError, match="Unsupported resize_mode"):
        vi.preprocess_ref_image_pil(img, target_height=128, target_width=192, resize_mode="pad")


def test_fp8_linear_dequantizes_and_applies_scale():
    layer = vi.FP8Linear(4, 2, has_bias=False)
    raw = torch.tensor([[1.0, -2.0, 0.5, 4.0], [-1.0, 0.0, 2.0, -0.5]], dtype=torch.float8_e4m3fn)
    layer.weight.copy_(raw)
    layer.weight_scale.copy_(torch.tensor(0.25))

    x = torch.tensor([[1.0, 1.0, 1.0, 1.0]], dtype=torch.bfloat16)
    out = layer(x)
    expected = torch.nn.functional.linear(x, raw.to(torch.bfloat16) * torch.tensor(0.25, dtype=torch.bfloat16))
    assert torch.allclose(out, expected)


def test_nvfp4_linear_dequantizes_hi_first_and_unblocks_scales():
    # Two E2M1 values per byte (hi_first): nibble 0x2 -> 1.0, 0x3 -> 1.5, 0xA -> -1.0
    layer = vi.NVFP4Linear(16, 1, has_bias=False, storage_shape=(1, 8), scale_shape=(128, 4))
    layer.weight.fill_(0x23)  # alternating 1.0 and 1.5 across 16 cols
    block_scales = torch.zeros(128, 4, dtype=torch.float8_e4m3fn)
    block_scales[0, 0] = torch.tensor(2.0, dtype=torch.float8_e4m3fn)
    # _from_blocked reads [0, 0] for row=0, col=0; verify round-trip
    layer.weight_scale.copy_(block_scales)
    layer.weight_scale_2.copy_(torch.tensor(0.5))

    w = layer.dequantize(torch.device("cpu"), torch.float32)
    assert tuple(w.shape) == (1, 16)
    expected = torch.tensor([[1.0, 1.5] * 8], dtype=torch.float32)
    assert torch.allclose(w, expected)


def test_load_quantized_text_encoder_fp8mixed_single_file(tmp_path):
    import json
    from safetensors.torch import save_file

    base_dir = tmp_path / "base"
    te_dir = base_dir / "text_encoder"
    te_dir.mkdir(parents=True)
    cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "attention_bias": False,
        "rms_norm_eps": 1e-6,
    }
    (te_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    def qmeta(fmt: str) -> torch.Tensor:
        return torch.tensor(list(json.dumps({"format": fmt}).encode("utf-8")), dtype=torch.uint8)

    state = {
        "model.embed_tokens.weight": torch.randn(32, 16, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(16, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones(16, dtype=torch.bfloat16),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(16, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_norm.weight": torch.ones(8, dtype=torch.bfloat16),
        "model.layers.0.self_attn.k_norm.weight": torch.ones(8, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": torch.ones(16, 16).to(torch.float8_e4m3fn),
        "model.layers.0.self_attn.q_proj.weight_scale": torch.tensor(0.5, dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.comfy_quant": qmeta("float8_e4m3fn"),
        "model.layers.0.self_attn.k_proj.weight": torch.full((16, 8), 0x22, dtype=torch.uint8),
        "model.layers.0.self_attn.k_proj.weight_scale": torch.ones(128, 4).to(torch.float8_e4m3fn),
        "model.layers.0.self_attn.k_proj.weight_scale_2": torch.tensor(0.5, dtype=torch.float32),
        "model.layers.0.self_attn.k_proj.comfy_quant": qmeta("nvfp4"),
        "model.layers.0.self_attn.v_proj.weight": torch.ones(16, 16).to(torch.float8_e4m3fn),
        "model.layers.0.self_attn.v_proj.weight_scale": torch.tensor(0.5, dtype=torch.float32),
        "model.layers.0.self_attn.v_proj.comfy_quant": qmeta("float8_e4m3fn"),
        "model.layers.0.self_attn.o_proj.weight": torch.ones(16, 16).to(torch.float8_e4m3fn),
        "model.layers.0.self_attn.o_proj.weight_scale": torch.tensor(0.5, dtype=torch.float32),
        "model.layers.0.self_attn.o_proj.comfy_quant": qmeta("float8_e4m3fn"),
        "model.layers.0.mlp.gate_proj.weight": torch.ones(32, 16).to(torch.float8_e4m3fn),
        "model.layers.0.mlp.gate_proj.weight_scale": torch.tensor(0.5, dtype=torch.float32),
        "model.layers.0.mlp.gate_proj.comfy_quant": qmeta("float8_e4m3fn"),
        "model.layers.0.mlp.up_proj.weight": torch.ones(32, 16).to(torch.float8_e4m3fn),
        "model.layers.0.mlp.up_proj.weight_scale": torch.tensor(0.5, dtype=torch.float32),
        "model.layers.0.mlp.up_proj.comfy_quant": qmeta("float8_e4m3fn"),
        "model.layers.0.mlp.down_proj.weight": torch.randn(16, 32, dtype=torch.bfloat16),
    }
    te_file = tmp_path / "qwen_3_8b_fp8mixed.safetensors"
    save_file(state, str(te_file))

    te = vi.load_quantized_text_encoder(str(te_file), str(base_dir), torch.bfloat16)
    assert isinstance(te.layers[0].self_attn.q_proj, vi.FP8Linear)
    assert isinstance(te.layers[0].self_attn.k_proj, vi.NVFP4Linear)
    assert isinstance(te.layers[0].mlp.down_proj, torch.nn.Linear)
    assert not any(t.is_meta for t in list(te.parameters()) + list(te.buffers()))

    out = te(
        input_ids=torch.tensor([[1, 2]], dtype=torch.long),
        attention_mask=torch.tensor([[1, 1]], dtype=torch.long),
        output_hidden_states=True,
        use_cache=False,
    )
    assert len(out.hidden_states) == 2
    assert out.hidden_states[-1].shape == (1, 2, 16)


def test_vae_tiling_and_offload_configuration():
    class FakeVae(torch.nn.Module):
        spatial_compression_ratio = 64

        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(1, 1)

        def enable_tiling(self, **kwargs):
            self.tiling_kwargs = kwargs

    vae = FakeVae()
    info = vi.enable_vae_tiling(vae, tile_min=1024, tile_stride=896)
    assert info["latent_tile"] == 16
    assert vae.tiling_kwargs["tile_sample_min_height"] == 1024
    assert vae.tiling_kwargs["tile_sample_stride_width"] == 896

    with pytest.raises(ValueError, match="divisible"):
        vi.enable_vae_tiling(vae, tile_min=1024, tile_stride=897)

    te = torch.nn.Linear(1, 1)
    dit = vi.Int8Linear(1, 1, has_bias=False)
    offload_cfg = vi.configure_offload(
        device=torch.device("cpu"),
        text_encoder=te,
        vae=vae,
        transformer=dit,
        offload=True,
        is_int8=True,
        is_quantized_te=True,
        vae_tiling=True,
    )
    assert offload_cfg["offload"] is True
    assert offload_cfg["te_seq_offload"] is True
    assert offload_cfg["transformer_resident"] is True
    assert offload_cfg["vae_tiling"] is True


def test_parse_args_defaults_and_dual_mode_flags():
    args = vi.parse_args(["--model-dir", "/m", "--jsonl", "/j", "--out-dir", "/o"])
    assert args.int8_compute_dtype == "bf16"
    assert args.transformer_dtype == "auto"
    assert args.offload is False
    assert args.vae_tiling is False

    low = vi.parse_args([
        "--model-dir", "/m-int8",
        "--base-model-dir", "/m-fp32",
        "--text-encoder-path", "/qwen_fp8.safetensors",
        "--vae-tiling",
        "--offload",
        "--jsonl", "/j",
        "--out-dir", "/o",
    ])
    assert low.text_encoder_path == "/qwen_fp8.safetensors"
    assert low.vae_tiling is True
    assert low.offload is True


@pytest.mark.skipif(
    not (torch.cuda.is_available() and vi.triton_w8a16_available()),
    reason="CUDA + Triton W8A16 kernel test",
)
def test_triton_w8a16_matches_dequantized_bf16_reference():
    torch.manual_seed(0)
    layer = vi.Int8Linear(256, 512, has_bias=True)
    layer.weight.copy_(torch.randint(-127, 128, (512, 256), dtype=torch.int8))
    layer.weight_scale.copy_(torch.rand(512, dtype=torch.float32) * 0.05 + 0.001)
    layer.bias.data.copy_(torch.randn(512, dtype=torch.bfloat16) * 0.1)
    layer = layer.cuda()
    layer.bias.data = layer.bias.data.to(torch.bfloat16)

    x = torch.randn(1, 137, 256, device="cuda", dtype=torch.bfloat16)
    actual = vi.w8a16_linear_triton(x, layer.weight, layer.weight_scale, layer.bias)
    expected = (
        torch.nn.functional.linear(x, layer.weight.to(torch.bfloat16)).float()
        * layer.weight_scale.float()
        + layer.bias.float()
    ).to(torch.bfloat16)
    assert torch.allclose(actual, expected, rtol=2e-2, atol=2e-2)
    assert torch.allclose(layer(x), actual)
