# FLiTo_HIP

Native **C++20 / AMD HIP (ROCm)** single-image-to-3D Gaussian Splatting inference engine and local WebGL2 Studio for **[Apple FLiTo](https://huggingface.co/apple/FLiTo)**, optimized for **AMD RDNA 4 (`gfx1201` / Radeon RX 9070 XT, wave32)**.

All runtime inference—subject segmentation (Meta SAM 2.1 Hiera Base+ / BRIA RMBG-1.4), vision encoding (`SpatialDinov2`), latent diffusion (`flito_1step` MeanFlow & `flito_teacher_fm` 25-step Heun + CFG), voxel/TRELLIS decoding, `GaussianDecoderXv`, GPU thumbnail rasterization, and `.ply` / Niantic `.spz` v3 export—runs inside a single resident C++20/HIP binary (`.runtime/flito-worker`), built on **custom RDNA wave32 HIP kernels + LibTorch C++ (ATen/ROCm)** with no Python interpreter involved in inference.

---

## Features

- **Dual Quality Modes in One Engine**
  - **Fast Prototype (`fast` / `flito_1step.ckpt`)**: 30-block MeanFlow DiT (`1 / 2 / 4` steps), **~1.3 s** warm end-to-end on RX 9070 XT.
  - **High-Quality Sculpt (`quality` / `flito_teacher_fm.ckpt`)**: 28-block Teacher Flow Matching DiT (**25-step 2nd-order Heun ODE + CFG 3.0**), **~21.3 s** sampling (50 NFE) with precomputed cross-attention KV cache and exact unconditional CFG reduction.
- **Custom `gfx1201` (wave32) Fused HIP Kernels (`native/flito/kernels.hip`)**
  - Single-pass wave32 warp-shuffle `RMSNorm` (`rmsnorm_bf16_k`)
  - Fused QK-RMSNorm + split + head transpose for both single-batch and `B=2` CFG (`qkv_rmsnorm_split_bf16_k`, `batched_qkv_rmsnorm_split_bf16_k`)
  - Single-read register-resident wave32 AdaLN no-affine LayerNorm + PixArt modulate with in-place `norm2` writeback (`adaln_modulate_bf16_k`)
  - Offline `w1`+`w3` SwiGLU GEMM fusion (`w13`) + `swiglu_bf16_k`
  - Bucketed voxel-windowed attention packing/unpadding (`voxel_pack_qkv_bf16_k`, `voxel_unpad_bf16_k`)
  - GPU 62-float 3DGS PLY decoding + GPU depth-sorted preview rasterizer + native `zlib` SPZ v3 compression (~1/10 PLY size)
- **Interactive SAM 2.1 Subject Selection (`native/flito/sam2.h`)**
  - Click positive/negative points, drag a bounding box, or refine with keep/exclude brushes directly in the browser (~78 ms cached preview on RX 9070 XT).
- **Zero-CDN WebGL2 3D Gaussian Splatting Viewer (`web/src/components/GaussianViewer.tsx`)**
  - Loads compressed **SPZ v3** (with `.ply` fallback), evaluates full **SH degree 1–3** view-dependent spherical harmonics in GLSL, supports 360° orbit/pan/zoom and Darkroom / Pure Black / Studio White backdrops.

---

## RX 9070 XT Benchmarks

Measured on **AMD Radeon RX 9070 XT (16 GB VRAM, `gfx1201`)**, ROCm 10.1, Ubuntu Linux:

| Mode | Sampling | End-to-End | Active Voxels / Gaussians | Peak VRAM |
| --- | --- | --- | --- | --- |
| **Fast (`flito_1step`, 1 step)** | `0.33 s` | `1.27 s` (warm) / `5.12 s` (cold) | ~8.5k / 543k splats | `4.4 – 5.3 GiB` |
| **Quality (`flito_teacher_fm`, 25 Heun steps, CFG 3.0)** | `21.25 s` (50 NFE) | `25.79 s` (cold + SAM 2.1) | ~13.0k / 835k splats | `4.28 GiB` (`6.27 GiB` dual-resident) |
| **SAM 2.1 Interactive Cutout Preview** | — | `~0.08 s` (cached image embed) | — | `163 MB` weights |

---

## Requirements

- **OS**: Linux (tested on Ubuntu with ROCm)
- **GPU**: AMD ROCm GPU with ≥ 8 GB VRAM (wave32 RDNA2/3/4; tuned for `gfx1201` RX 9070 XT)
- **System build tools**: `hipcc`, `g++` (C++20), `zlib1g-dev`, `libwebp-dev`
- **Python**: 3.10+ with **PyTorch (ROCm/HIP)** installed — see [Why PyTorch is required](#why-pytorch-is-required) below
- **Node.js**: 20+ (to build the React/Vite WebGL2 frontend)
- **Hugging Face Token (optional)**: All required model repositories (`apple/FLiTo`, `facebook/sam2.1-hiera-base-plus`, `microsoft/TRELLIS-image-large`, `briaai/RMBG-1.4`) are public and support anonymous download; setting `HF_TOKEN` is optional for higher download rate limits.

### Why PyTorch is required

Although runtime inference executes entirely inside the standalone C++20/HIP binary (`.runtime/flito-worker`) and the web server (`run.py`) never imports `torch`, the ROCm PyTorch wheel is used for two things:

1. **LibTorch C++ backend (`libtorch_hip` / `libc10_hip`)**: `flito-worker` links against LibTorch's C++ ATen/ROCm libraries for GPU tensor memory management, `rocBLAS`/`hipBLASLt` GEMMs (`at::linear`), `MIOpen` 2D/3D convolutions (`at::conv2d`, `at::conv3d`), and `AOTriton` Flash Attention (`at::scaled_dot_product_attention`), paired with our custom wave32 HIP kernels in `native/flito/kernels.hip`. Installing the ROCm PyTorch wheel is the most reliable way to get matching `torch/include` headers and ROCm shared libraries on Linux (especially for RDNA 4 / `gfx1201`).
2. **One-time offline weight packing (`backend/flito_pack.py`)**: Upstream `flito_1step.ckpt`, `flito_teacher_fm.ckpt`, and `dinov2_vitl14_reg4_pretrain.pth` are distributed as PyTorch checkpoints; `python install.py` loads them once on CPU to fuse weights and export pure `.safetensors` files.

---

## Quick Start

### 1. Install Python dependencies (into a venv with ROCm PyTorch)

```bash
pip install -r requirements.txt
```

### 2. Compile C++/HIP engine & download / pack weights

```bash
# Auto-detects GPU arch (or pass --arch gfx1201 / --arch gfx1100)
# Optionally set HF_TOKEN for higher Hugging Face download rate limits
python install.py
```

Weights are stored by default in `~/.local/share/models/flito` (override via `FLITO_MODELS_DIR`), verified by SHA-256, and packed into BF16/FP16 `.safetensors` files (~3.8 GB total).

### 3. Build the Web UI

```bash
cd web
npm install
npm run build
cd ..
```

### 4. Launch FLiTo_HIP Studio

```bash
python run.py --host 127.0.0.1 --port 8790
```

Open `http://127.0.0.1:8790` in your browser.

---

## Tests

```bash
# Build & run native CPU + HIP GPU kernel unit tests
python install.py --build-tests
python -c "import os, subprocess; from backend.flito import discover_lib_paths; env = dict(os.environ, LD_LIBRARY_PATH=discover_lib_paths()); subprocess.run(['.runtime/test-flito', '--gpu'], env=env, check=True)"

# Run Python backend unit tests
python -m unittest backend.test_flito -v
```

---

## Architecture

```
native/
  thirdparty/       # Single-header json.hpp, stb_image.h, stb_image_write.h
  flito/
    kernels.hip     # RDNA wave32 HIP kernels (RMSNorm, batched QKV split, AdaLN, SwiGLU, 3DGS decode, rasterizer)
    sam2.h          # Native C++/HIP Meta SAM 2.1 Hiera Base+
    rmbg.h          # Fused FP16 BRIA RMBG-1.4
    dino.h          # SpatialDinov2 with shared backbone cache
    dit.h           # 30-block MeanFlow 1-step DiT
    teacher_dit.h   # 28-block Teacher FM DiT (Heun ODE + CFG + precomputed cross-attn KV)
    decoder.h       # VoxelDecoder + TRELLIS 3D Conv + GaussianDecoderXv
    image.cpp       # Preprocessing, mask compositing, PLY & Niantic SPZ v3 exporter
    worker.cpp      # Resident JSONL inference worker
backend/
  flito.py          # Asset manifest, validation, resident worker supervisor
  flito_pack.py     # Offline weight fusion & BF16/FP16 safetensors packer
  store.py          # Lightweight SQLite + media storage
  server.py         # HTTP API + single-GPU FIFO worker
web/                # React + TypeScript + zero-CDN WebGL2 SH3 3DGS Studio
```

---

## Licenses & Acknowledgements

- Source code in this repository (`native/flito/`, `backend/`, `web/`, `install.py`, `run.py`) is licensed under the **MIT License** (see [LICENSE](LICENSE)).
- Bundled single-header third-party libraries in `native/thirdparty/` (`nlohmann/json`, `stb_image`, `stb_image_write`) retain their respective MIT / Public Domain licenses.
- Pretrained model weights downloaded at install time are governed by their original licenses:
  - **[apple/FLiTo](https://huggingface.co/apple/FLiTo)** — Apple Machine Learning Research Model License
  - **[facebook/sam2.1-hiera-base-plus](https://huggingface.co/facebook/sam2.1-hiera-base-plus)** — Apache 2.0
  - **[facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)** — Apache 2.0
  - **[microsoft/TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large)** — MIT
  - **[briaai/RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4)** — BRIA RMBG-1.4 License (non-commercial)
