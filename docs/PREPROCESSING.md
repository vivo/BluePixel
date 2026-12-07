# Image Preprocessing, Resolution Alignment, and Training–Inference Differences

This document describes the image preprocessing and post-processing pipeline used by the production service and open-source inference script ([`vins_infer.py`](../vins_infer.py)), and explicitly documents the **current differences between training and inference preprocessing**.

---

## 1. Training vs. Inference Summary

While latent encoding, text conditioning, and noise scheduling match training, **spatial resolution selection and image resizing intentionally differ** between training and inference:

| Stage | Training Convention | Current Inference (`vins_infer.py` / Production) | Status |
|---|---|---|---|
| **Target Resolution Selection (4K)** | Always maps input to one of 14 fixed aspect-ratio buckets (`1:1`, `1:4`, `1:8`, `2:3`, `3:2`, `3:4`, `4:1`, `4:3`, `4:5`, `5:4`, `8:1`, `9:16`, `16:9`, `21:9`) at `target_area = 4096×4096`. | If pixel area is within `[3000×3000, 4096×4096]`, independently rounds `width` and `height` to multiples of `64` (`resolve_edit_target_size`) while preserving the native aspect ratio as closely as possible. Outside that range, falls back to the closest 4K bucket. | **Different** |
| **Spatial Transform** | Cover-scale + center-crop (`resize_mode="crop"`): scales with `max(target_w / src_w, target_h / src_h)` via `Image.BICUBIC`, then center-crops to `(target_w, target_h)`. | **Crop-free full-frame resize** (`resize_mode="resize"`): directly resizes the entire frame to `(target_w, target_h)` with `Image.BICUBIC`, never center-cropping. Skips resampling completely when `(src_w, src_h) == (target_w, target_h)`. | **Different** |
| **Post-Inference Resize** | N/A (trained directly on target `(target_w, target_h)` pairs). | Outputs the decoded image at `(target_w, target_h)` directly without resizing back to `(src_w, src_h)`. | **Inference-specific** |
| **RGB Normalization** | `RGB` `[0, 255]` → `float32` `[-1, 1]`. | Identical (`RGB` `[0, 255]` → `float32` `[-1, 1]`). | **Consistent** |
| **VAE & Reference Conditioning** | DCAE-F64 (`64×` spatial downsampling), multiplied by `vae.config.scaling_factor`, reference tokens tagged with `t_scale=10, t_index=0`. | Identical. | **Consistent** |
| **Text Preprocessing** | Qwen3 `apply_chat_template(..., enable_thinking=False)`, `max_length=512`, hidden states from layers `(9, 18, 27)`. | Identical. | **Consistent** |
| **Sigma Shift** | `mu_mode="training"` based on `image_seq_len`. | Identical (`--mu-mode training` by default). | **Consistent** |

---

## 2. Current Inference Preprocessing & Post-Processing Pipeline

### Step 1: Target Resolution Resolution

Target sizing is handled by `ResolutionBucketSet` and `resolve_edit_target_size` in [`vins_infer.py`](../vins_infer.py):

1. **Bucket table construction** (`ResolutionBucketSet`):
   - For each ratio $r = w_r / h_r$ in `DEFAULT_BUCKET_RATIOS` and `--bucket-area` $A$ (default `16777216` = `4096×4096`):
     - Compute $\text{raw\_w} = \sqrt{A \cdot r}$, $\text{raw\_h} = \sqrt{A / r}$.
     - Floor both dimensions to multiples of `--bucket-multiple` (default `64`, minimum `64`), and decrement by `64` if `width * height > A`.
   - Select the bucket minimizing $|\log(\text{src\_w} / \text{src\_h}) - \log(\text{bucket\_w} / \text{bucket\_h})|$.

2. **4K Native-Range vs. Bucket Fallback** (`resolve_edit_target_size`):
   - **When `--bucket-area >= 3000×3000` (`9,000,000`, i.e., default 4K mode)**:
     - If `3000×3000 <= src_w * src_h <= min(4096×4096, bucket_area)`:
       - Round each side independently to the nearest multiple of `64`:
         `target_side = max(64, ((src_side + 32) // 64) * 64)`
       - If `target_w * target_h > max_native_area`, decrement by `64` along whichever dimension has the larger `target_side - src_side` until `target_w * target_h <= max_native_area`.
     - Otherwise (`src_w * src_h < 3000×3000` or `> 4096×4096`):
       - Use the closest bucket `(bucket["width"], bucket["height"])` directly.
   - **When `--bucket-area < 3000×3000` (e.g., 1K `1024×1024` or 2K `1440×1440`)**:
     - Always use the closest bucket `(bucket["width"], bucket["height"])` directly.

### Step 2: Reference Image Spatial Transform & Normalization

Handled by `preprocess_ref_image_pil(..., resize_mode="resize")` in [`vins_infer.py`](../vins_infer.py):

1. Open the image and convert to `RGB` (`image.convert("RGB")`).
2. If `(src_w, src_h) != (target_w, target_h)`, perform a full-frame `Image.BICUBIC` resize directly to `(target_w, target_h)` — **no cropping**.
3. If `(src_w, src_h) == (target_w, target_h)`, skip resampling completely.
4. Convert `uint8` pixels to `float32` tensor `[3, target_h, target_w]` scaled to `[-1, 1]`.

### Step 3: Post-Processing

Handled by `BluePixelPipeline._decode` in [`vins_infer.py`](../vins_infer.py):

1. Divide denoised latents `x0` by `vae.config.scaling_factor` and decode with DCAE-F64 (`64×` upsampling).
2. Map `(image / 2 + 0.5).clamp(0, 1)`, scale by `255`, round, clamp to `[0, 255]`, and convert to `uint8` RGB `PIL.Image`.
3. Save directly at `(target_w, target_h)` — **no post-inference resize back to the original input dimensions**.

---

## 3. Why Training and Inference Differ (and Practical Implications)

### Why Inference Avoids Center-Cropping and Fixed-Only Buckets

1. **Preserving full user composition**: Real-world inputs frequently have arbitrary dimensions or slight deviations from the 14 training aspect ratios (for example, a 4K `3:4` photo at `3520×4672` has aspect ratio `0.7534` rather than exact `0.75`). Training-style `cover + center-crop` silently cuts off edges (from ~10 px on near-bucket inputs up to significant edge loss on non-standard ratios), which is unacceptable for production image editing.
2. **Reducing unnecessary distortion near 4K**: Inside `[3000², 4096²]`, rounding width and height independently to multiples of `64` keeps `(target_w, target_h)` within at most ±32 px of the original image while avoiding snapping non-standard ratios onto a coarser bucket.

### Known Trade-offs & Caveats

- **Slight aspect-ratio stretch under `resize_mode="resize"`**:
  - During training, inputs were scaled isotropically and center-cropped (`resize_mode="crop"`), so the model saw zero aspect-ratio distortion.
  - During inference, full-frame resizing introduces minor aspect-ratio stretching when `target_w / target_h != src_w / src_h` (up to half a 64-px step inside `[3000², 4096²]`, or the gap to the nearest bucket outside that range). For typical photos this is imperceptible, though extreme non-standard aspect ratios outside the 14 bucket ratios (e.g., ultra-wide panoramas) will be stretched toward the closest bucket ratio.
- **Exact training-convention reproduction**:
  - If you need strict alignment with training-time preprocessing (for benchmark ablation or fine-tuning validation), `preprocess_ref_image_pil` explicitly retains `resize_mode="crop"` as an option.

---

## 4. Code & CLI Reference

- Target size decision: [`resolve_edit_target_size`](../vins_infer.py#L155-L194)
- Reference preprocessing (`"resize"` vs. `"crop"`): [`preprocess_ref_image_pil`](../vins_infer.py#L197-L241)
- Relevant CLI flags in [`vins_infer.py`](../vins_infer.py):
  - `--bucket-area` (default `16777216` = `4096×4096`)
  - `--bucket-multiple` (default `64`)
  - `--bucket-ratios` (default: 14 ratios listed above)
