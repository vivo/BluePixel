# 图像预处理、分辨率对齐与训推差异说明

本文档说明当前线上部署与开源推理脚本（[`vins_infer.py`](../vins_infer.py)）实际采用的图像预处理与后处理流程，并明确说明**当前训练阶段与推理阶段预处理不一致的现状与原因**。

---

## 1. 训推不一致现状总览

当前模型在 Latent 编码、文本条件编码与噪声调度上保持训推一致，但**空间分辨率判定与图像缩放/裁剪策略存在明确差异**：

| 环节 | 训练阶段（Training） | 当前推理阶段（`vins_infer.py` / 线上服务） | 是否一致 |
|---|---|---|---|
| **目标分辨率判定（4K）** | 固定按 14 种宽高比 bucket（`1:1`、`1:4`、`1:8`、`2:3`、`3:2`、`3:4`、`4:1`、`4:3`、`4:5`、`5:4`、`8:1`、`9:16`、`16:9`、`21:9`）映射到 `target_area = 4096×4096` 对应的 bucket 宽高。 | 当输入像素面积处于 `[3000×3000, 4096×4096]` 区间内时，保持原图比例并将宽高**各自四舍五入对齐到 64 倍数**（`resolve_edit_target_size`）；区间外才回落到最接近宽高比的 4K bucket。 | **不一致** |
| **空间缩放与裁剪** | `cover + center-crop`（`resize_mode="crop"`）：按 `max(target_w / src_w, target_h / src_h)` 用 `Image.BICUBIC` 等比放大覆盖目标框，再**居中裁剪**至 `(target_w, target_h)`。 | **整图无裁剪缩放**（`resize_mode="resize"`）：直接对整张图执行 `Image.BICUBIC` 缩放到 `(target_w, target_h)`，**严禁中心裁剪**；若 `(src_w, src_h) == (target_w, target_h)` 则完全跳过重采样。 | **不一致** |
| **后处理缩放** | 无（训练直接在目标对齐尺寸 `(target_w, target_h)` 上监督）。 | DCAE 解码后直接输出 `(target_w, target_h)`，**不做二次 resize 回原图尺寸**。 | **推理特有** |
| **像素归一化** | `RGB` `[0, 255]` → `float32` `[-1, 1]`。 | 完全一致（`RGB` `[0, 255]` → `float32` `[-1, 1]`）。 | **一致** |
| **VAE 与参考图条件** | DCAE-F64（`64×` 下采样），乘以 `vae.config.scaling_factor`，参考图 token 标记 `t_scale=10, t_index=0`。 | 完全一致。 | **一致** |
| **文本预处理** | Qwen3 `apply_chat_template(..., enable_thinking=False)`，`max_length=512`，提取第 `(9, 18, 27)` 层特征。 | 完全一致。 | **一致** |
| **Sigma Shift** | 按 `image_seq_len` 计算 `mu_mode="training"`。 | 完全一致（默认 `--mu-mode training`）。 | **一致** |

---

## 2. 当前推理完整预处理与后处理流程

### 第一步：目标分辨率判定

由 [`vins_infer.py`](../vins_infer.py) 中的 `ResolutionBucketSet` 与 `resolve_edit_target_size` 完成：

1. **Bucket 集合构建**（`ResolutionBucketSet`）：
   - 针对 `DEFAULT_BUCKET_RATIOS` 中的每个宽高比 $r = w_r / h_r$ 和目标面积 `--bucket-area` $A$（默认 `16777216`，即 `4096×4096`）：
     - 计算 $\text{raw\_w} = \sqrt{A \cdot r}$，$\text{raw\_h} = \sqrt{A / r}$。
     - 向下取整对齐到 `--bucket-multiple`（默认 `64`，最小边 `64`）；若 `width * height > A`，则按 `64` 递减调整至不超过目标面积。
   - 匹配时选择使 $|\log(\text{src\_w} / \text{src\_h}) - \log(\text{bucket\_w} / \text{bucket\_h})|$ 最小的 bucket。

2. **4K 区间原生 64 倍数对齐与回落策略**（`resolve_edit_target_size`）：
   - **当 `--bucket-area >= 3000×3000`（`9,000,000`，即默认 4K 模式）**：
     - 若 `3000×3000 <= src_w * src_h <= min(4096×4096, bucket_area)`：
       - 宽高各自独立四舍五入对齐到 `64` 的倍数：
         `target_side = max(64, ((src_side + 32) // 64) * 64)`
       - 若对齐后 `target_w * target_h > max_native_area`，按 `target_side - src_side` 较大的一边每次减 `64`，直至面积回到上限以内。
     - 否则（面积小于 `3000×3000` 或大于 `4096×4096`）：
       - 直接采用最接近宽高比的 4K bucket 尺寸 `(bucket["width"], bucket["height"])`。
   - **当 `--bucket-area < 3000×3000`（例如 1K `1024×1024` 或 2K `1440×1440`）**：
     - 直接采用对应面积下最接近宽高比的 bucket 尺寸。

### 第二步：参考图空间变换与归一化

由 [`vins_infer.py`](../vins_infer.py) 中的 `preprocess_ref_image_pil(..., resize_mode="resize")` 完成：

1. 打开输入图像并统一转为 `RGB`（`image.convert("RGB")`）。
2. 若 `(src_w, src_h) != (target_w, target_h)`，执行整图 `Image.BICUBIC` 缩放到 `(target_w, target_h)`，**不裁剪任何边缘像素**。
3. 若 `(src_w, src_h) == (target_w, target_h)`，**跳过重采样**。
4. 将 `uint8` 像素转为 `float32` 张量 `[3, target_h, target_w]`，并线性归一化到 `[-1, 1]`。

### 第三步：解码与后处理

由 [`vins_infer.py`](../vins_infer.py) 中的 `BluePixelPipeline._decode` 完成：

1. 将去噪后的 `x0` 除以 `vae.config.scaling_factor`，经 DCAE-F64 解码（`64×` 上采样）。
2. 执行 `(image / 2 + 0.5).clamp(0, 1)`，乘以 `255` 后四舍五入并截断到 `[0, 255]`，转为 `uint8` RGB `PIL.Image`。
3. 直接以 `(target_w, target_h)` 保存输出，**不做后处理 resize 回原图分辨率**。

---

## 3. 为什么存在训推不一致及注意事项

### 设计原因

1. **避免线上编辑丢掉边缘画面**：训练期 `cover + center-crop` 会在比例不完全一致时静默裁掉边缘。例如一张 `3520×4672`（比例 `0.7534`）的 4K `3:4` 图像，若套用 `3:4` bucket 的 `64` 倍数对齐尺寸，也会被中心裁剪掉十几个像素；对于非标准比例图片裁剪损失更大。推理期改为 `resize_mode="resize"` 可确保完整保留输入构图。
2. **高分辨率区间减少不必要的比例跳变**：在 `[3000², 4096²]` 区间内采用独立 64 倍数对齐，可将每条边的对齐误差控制在 ±32 px 以内，既满足 DCAE-F64（`f=64`）与 DiT 对 `64` 倍数的约束，又避免把接近 4K 的非标宽高比硬性拉到较粗糙的 14 个 bucket 上。

### 影响与边界说明

- **轻微长宽比拉伸**：训练时经由等比缩放 + 裁剪，模型看到的是无长宽比形变的图像；推理期整图直接缩放到 `(target_w, target_h)`，当 `target_w / target_h != src_w / src_h` 时会引入轻微的宽高比拉伸。对于区间内的常规图像这一差异通常极小；但对于超出 14 个默认比例范围的极端宽高比输入（如超宽全景图），会被拉伸至最接近的 bucket 比例（例如 `21:9` 或 `8:1`）。
- **如需严格复现训练预处理**：`preprocess_ref_image_pil` 仍保留了 `resize_mode="crop"` 显式分支，可在需要与训练管线严格对齐的实验或微调评估中手动切换。

---

## 4. 代码与命令行参数对照

- 目标尺寸决策：[`resolve_edit_target_size`](../vins_infer.py#L155-L194)
- 参考图预处理（`"resize"` / `"crop"`）：[`preprocess_ref_image_pil`](../vins_infer.py#L197-L241)
- 相关 CLI 参数（[`vins_infer.py`](../vins_infer.py)）：
  - `--bucket-area`（默认 `16777216`，即 `4096×4096`）
  - `--bucket-multiple`（默认 `64`）
  - `--bucket-ratios`（默认 14 种宽高比）
