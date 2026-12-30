# Sim2Rim-Omni & Baseline

**Sim2Rim-Omni** is a unified, real-time streaming multi-task basketball perception suite trained on synthetic [Sim2Rim](https://github.com/d-nyamkhuu/sim2rim) renders and deployed zero-shot to real broadcasts in Python, ONNX Runtime, and browser WebGPU.

In a single streaming pass (`640×384` high-resolution motion stem + DINOv3 ConvNeXt-Tiny backbone), Sim2Rim-Omni jointly predicts:
1. **57-Keypoint 3D Court & Hoops** (`72×128` spatial heatmaps, distilled from a `512×288` court specialist) for full 3D camera calibration, radial lens distortion estimation, and floor homography.
2. **NMS-Free 64-Query Box-DETR** (`player`, `referee`, `rim`, `ball`) + **Per-Query Ball-Holder Head** (`det_holder_scores`).
3. **Streaming Temporal Ball Tracker & Causal 3D Ball Lifter** combining 3-frame TrackNet-style motion features, a visibility-gated recurrent `ConvGRU` spatial memory (`BallStep` fast subgraph), and `Ball3DLifterNet` for causal 3D ball trajectory estimation.

---

## Live WebGPU Demo — Baseline Court Replay

Open **[Baseline on GitHub Pages](https://d-nyamkhuu.github.io/sim2rim-omni/)** in any WebGPU-capable browser.
Choose a local video, local image, or live browser tab — all inference runs locally on your GPU inside the browser with zero server uploads.

> **Model Weights License:** Hosted Sim2Rim-Omni ONNX model weights derive from DINOv3 and are distributed under the [DINOv3 License](https://d-nyamkhuu.github.io/sim2rim-omni/models/DINOv3-LICENSE.md). Source code in this repository is [MIT licensed](LICENSE).

### Run Baseline Locally

```sh
pip install -e .

# Download published WebGPU ONNX models from GitHub Releases (optional)
gh release download baseline-models-v1 -R d-nyamkhuu/sim2rim-omni --dir ./web_models

# Launch the local COOP/COEP WebGPU server on http://127.0.0.1:8765
baseline-serve --models-dir ./web_models
# or: python -m web.serve --models-dir ./web_models --port 8765
```

Append `?autoprofile=1` (`http://127.0.0.1:8765/?autoprofile=1`) to run the automated WebGPU frame-rate and stage-latency benchmark harness.

---

## Repository Layout

| Directory | Description |
| --- | --- |
| [`omni/`](omni) | Sim2Rim-Omni multi-task model (`omni/hf_model/`), triplet materializer, multi-task losses, Phase A/B ConvGRU training, real-broadcast domain-bridge fine-tuning, and Safe-FP16 / `BallStep` WebGPU ONNX builder |
| [`omni/ball3d/`](omni/ball3d) | Causal 3D ball trajectory lifter (`Ball3DLifterNet`) feature engineering, synthetic trajectory generator, and trainer |
| [`court_kp/`](court_kp) | 57-keypoint 3D court specialist (`court_kp/hf_model/`), rulebook court geometry across NBA/WNBA/NCAA/FIBA, RANSAC PnP + radial-distortion camera solver, and real-footage evaluators |
| [`web/`](web) | **Baseline · Court Replay** static WebGPU browser app, custom WGSL compute/preprocessing pipelines, Kalman player & team-color tracker, JS `Ball3DCausalEngine`, and local dev server |
| [`tests/`](tests) | Standalone Python unit tests (`test_omni.py`, `test_court_kp.py`) and Node.js WebGPU viewer tests (`test_web_court_viewer.mjs`) |

---

## Installation

```sh
# Core geometry, calibration, dataset indexing, and local web viewer server
pip install -e .

# PyTorch + Hugging Face Transformers training & Hub dataset tools
pip install -e ".[train,onnx,dev]"
```

---

## PyTorch / Hugging Face Inference

```python
import torch
from transformers import AutoModel

model = AutoModel.from_pretrained(
    "nyamkhuu/sim2rim-omni-edge", trust_remote_code=True
).cuda().eval()

prev_f1 = prev_f2 = prev_mem = None
for frame_idx, pixel_values in enumerate(stream_640x384_imagenet_norm):
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(
            pixel_values,
            prev_feat_1=prev_f1,
            prev_feat_2=prev_f2,
            prev_mem=prev_mem,
        )
    prev_f2 = prev_f1 if prev_f1 is not None else out.curr_ball_feat
    prev_f1 = out.curr_ball_feat
    if prev_mem is None or frame_idx % 10 == 0:
        prev_mem = out.curr_ball_mem

    # Outputs:
    # out.court_coords       [B, 57, 2]   normalized (x, y) court & 3D hoop landmarks
    # out.court_scores       [B, 57]      keypoint confidence
    # out.det_boxes          [B, 64, 4]   normalized (cx, cy, w, h)
    # out.det_scores         [B, 64, 4]   (player, referee, rim, ball)
    # out.det_holder_scores  [B, 64]      per-query ball-handler confidence
    # out.ball_xy            [B, 2]       temporal ball center
    # out.ball_vis_probs     [B, 4]       (out, clear, blur, occluded)
```

---

## Training & WebGPU ONNX Export Pipeline

### 1. 57-Keypoint Court Teacher (`court_kp`)

```sh
# Materialize stride-sampled frames + 57-kp master labels from Sim2Rim HF shards
python -m court_kp.prepare_data \
  --repo nyamkhuu/sim2rim-hoops-10h-720p \
  --out ./data/court_10h \
  --frame-stride 15 --workers 8

# Train DINOv3 57-kp court specialist
python -m court_kp.train \
  --data ./data/court_10h \
  --tier edge --epochs 25 --batch-size 48 --out ./runs/court_kp
```

### 2. Sim2Rim-Omni Multi-Task Model (`omni`)

```sh
# Extract 3-frame temporal triplets (t-2, t-1, t) from Sim2Rim dataset shards
python -m omni.prepare_triplets \
  --repo nyamkhuu/sim2rim-hoops-10h-720p \
  --out ./data/omni_10h_s10 \
  --frame-stride 10 --resize-width 640 --resize-height 360 --workers 8

# Phase A: Joint multi-task training (with optional 57-kp court teacher distillation)
python -m omni.train \
  --data ./data/omni_10h_s10 \
  --court-teacher ./runs/court_kp/best_hf \
  --epochs 24 --batch-size 32 --out ./runs/omni_phase_a

# Phase B: Long-horizon T=8 ConvGRU spatial ball memory BPTT with blackout augmentation
python -m omni.train_ball_memory \
  --data ./data/omni_10h_s10 \
  --init-checkpoint ./runs/omni_phase_a/best_hf \
  --out ./runs/omni_v2

# Causal 3D ball trajectory lifter (requires `sim2rim` installed for physics generation, or precomputed cache)
python -m omni.ball3d.generate_and_train --out ./runs/ball3d_lifter
```

### 3. Static ONNX & Safe-FP16 WebGPU Bundle Export

```sh
# Export static-shape streaming FP32 ONNX with PyTorch numerical parity verification
python -m omni.export_onnx \
  --checkpoint ./runs/omni_v2/best_hf \
  --out ./runs/omni_v2/raw_fp32.onnx --verify

# Fuse opset-20 GELU, extract ~0.8 MB BallStep fast subgraph, and build Safe-FP16 WebGPU models
# (keeps LayerNormalization eps=1e-6 & Softmax in FP32 for <0.4 px parity)
python -m omni.build_webgpu_models \
  --raw-onnx ./runs/omni_v2/raw_fp32.onnx \
  --out-dir ./web_models \
  --prefix omni_v2_640 \
  --verify-video ./sample_broadcast.mp4
```

---

## Testing

```sh
# Python unit tests (court geometry, PnP calibration, dataset canonicalization, Omni & Ball3D models)
python -m unittest discover -s tests -p 'test_*.py' -v

# WebGPU viewer JavaScript unit tests (Node 20+)
node --test tests/test_web_court_viewer.mjs

# Lint check
ruff check omni court_kp web tests
```
