# Installation

The reference environment used Linux, Python 3.10, an NVIDIA RTX 5090 D and Blender 5.2.2. The Python process runs vision inference. Blender uses its own bundled Python for scene construction and rendering.

## System and Python

Install Git, a CUDA-enabled PyTorch/torchvision pair compatible with your driver, Blender with headless Workbench rendering, and FFmpeg with libx264. The GPU must support the bfloat16 inference used by the pipeline. Model calls use an authenticated Codex CLI with vision and coding-model access. Check that `codex exec --help`, `blender --version`, and `ffmpeg -version` work in your shell.

```bash
git clone https://github.com/EnterUniverse/Video2White.git
cd Video2White
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install CUDA-enabled torch and matching torchvision before the next command.
python -m pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()"
```

Use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) for the CUDA packages. Original runs used a CUDA 13 nightly build of PyTorch and OpenCV 5.0. The public requirements use headless OpenCV 4.11 with NumPy 1.26 for standard pip dependency resolution. Numeric results can vary across environments.

## Geometry backend and weights

Run these commands from the repository root. The MonST3R backend requires its CroCo submodule. The two model downloads total roughly 2.4 GB.

```bash
mkdir -p third_party models
git clone https://github.com/Junyi42/monst3r.git third_party/monst3r
git -C third_party/monst3r checkout 574cc77ad278bad582f470e5382624e01f8769a7
git -C third_party/monst3r submodule update --init croco

hf download Junyi42/MonST3R_PO-TA-S-W_ViTLarge_BaseDecoder_512_dpt \
  config.json model.safetensors \
  --revision 1ea2a9eade23a10898ec73be3fd44b5aa4ea0255 \
  --local-dir models/monst3r-pota
hf download facebook/sam2.1-hiera-tiny \
  --include "*.json" "model.safetensors" \
  --revision de431c4043854a71d8101e17995dfe596bf101a5 \
  --local-dir models/sam2.1-hiera-tiny
```

To use a Hugging Face mirror, set `HF_ENDPOINT` before downloading and keep the same revisions.

| Variable | Default | Purpose |
|---|---|---|
| `V2W_MODELS` | `models/` in the checkout | Parent directory of the two downloaded model directories. |
| `V2W_AGENT_MODEL` | `gpt-6.1-sol` | Vision-capable coding model available to your Codex CLI account. |
| `BLENDER_BIN` | `blender` on PATH | Blender executable. |
| `FFMPEG_BIN` | `ffmpeg` on PATH | FFmpeg executable. |

```bash
python video2white.py /path/to/clip.mp4 --out runs/my-shot
```

Stage logs and intermediates live under `runs/my-shot/cases/clip/`. Open the corresponding stage log for the underlying error if a stage fails. Both the output volume and the system temporary directory need writable space.
