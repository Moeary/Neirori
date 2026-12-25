# Training & Export on NVIDIA CUDA (Pixi)

Use Pixi's dedicated `train-cuda` environment (`torch==2.8.0+cu128` + `torchaudio==2.8.0+cu128`) for NVIDIA GPUs on Linux and Windows.

Prerequisite: complete [DATA_PIPELINE.md](DATA_PIPELINE.md) so `data/corpus/pairs.jsonl`, `*.npz` and `*.vectors.npz` are ready.

---

## 1. Environment Setup

```sh
pixi install
pixi install -e train-cuda

# Verify GPU & BF16 support
pixi run -e train-cuda python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), 'bf16=', torch.cuda.is_bf16_supported())"
```

Expose your local [3D-Speaker](https://github.com/modelscope/3D-Speaker) checkout (`speakerlab`) on `PYTHONPATH`:

```sh
# Linux
export PYTHONPATH=/path/to/3D-Speaker:$PYTHONPATH

# Windows PowerShell 7
$env:PYTHONPATH = "D:\path\to\3D-Speaker"
```

### Runtime & Hardware Notes
- **Precision**: use `--device cuda --bf16` on Ampere / Ada / Hopper+ GPUs (`sm_80+`). The acoustic model uses `torch.amp.autocast("cuda", dtype=torch.bfloat16)` and native scaled dot-product attention.
- **Distributed training**: on Linux multi-GPU hosts, launch with `torchrun --standalone --nproc-per-node=<N>` (uses `nccl`). Single-GPU runs work on both Linux and Windows without `torchrun`.
- **Per-process batch size**: `--batch` is per GPU process. Adjust to fit VRAM.
- **Verified RTX 4070 Laptop GPU (8 GB) smoke-test peak VRAM** (`batch=2`, 256 frames, `--device cuda --bf16`):

| Stage | Peak VRAM (`batch=2`) | Notes |
|---|---:|---|
| Base Stage A (`49.4M`) | `1.53 GiB` | Warm-start or scratch |
| Small Stage A (`15.2M` + Base mentor) | `1.14 GiB` | Structured pruning + distillation |
| Small Stage B Reflow (`15.2M`, 2/4-step rollout) | `1.20 GiB` | With 16-step teacher trajectory cache |
| Tiny Stage A (`7.0M` + mentor) | `0.99 GiB` | Supports Small `--assistant` |
| Tiny Stage B Reflow (`7.0M`, 2/4-step rollout) | `0.95 GiB` | With trajectory cache |

*(Longer utterances up to 1,536 frames use proportionally more activation memory; `Rollout` automatically applies gradient checkpointing when frames `≥ 1,024` and `batch > 8`.)*

---

## 2. Training Schedule & Checkpoint Flags

- **`--init <ckpt>`**: warm-start weights from a `.safetensors` or `.pt` file with a fresh optimizer, LR schedule and EMA.
- **`--resume <ckpt>`**: exact continuation restoring weights, EMA, optimizer and step (requires identical config, stage, world size and per-process `--batch`).
- **Published V1 recipe summary**:
  1. `MelERes2Net` perceptual teacher: 15,000 steps.
  2. `Base` (`base_bilingual.yaml`): 28,000 bilingual steps (`zh=0.55`).
  3. `Small` (`distill_small.yaml`): pruned from Base → Stage A 15,000 steps → Stage B Reflow 5,000 steps.
  4. `Tiny` (`pretrain_tiny.yaml` → `distill_tiny.yaml`): pruned from Base → initial Stage A 15,000 steps → extended Stage A 40,000 steps with Small Stage A as `--assistant` (`zh=0.65`) → Stage B Reflow 8,000 steps (`zh=0.60`).
  5. `Vocos-Tiny` GAN (`vocoder_gan.py`): adversarial fine-tune; released checkpoint selected at step 2,000.

---

## 3. Step-by-Step CUDA Training Commands

*(Examples below use 4 GPUs on Linux via `torchrun`. On a single GPU — Linux or Windows — replace `torchrun --standalone --nproc-per-node=4` with `python` and scale `--batch` to fit VRAM.)*

### Stage 0 · Mel-Domain Perceptual Speaker Teacher

```sh
pixi run -e train-cuda python -m neirori.training.perceptual \
  data/corpus runs/mel \
  --speaker metrics/pretrained_eres2net.ckpt \
  --steps 15000 --batch 16 --device cuda
```

### Stage 1 · Neirori-V1-Base (49.39M Acoustic Model)

```sh
pixi run -e train-cuda torchrun --standalone --nproc-per-node=4 \
  -m neirori.training.trainer \
  --config neirori/configs/train/base_bilingual.yaml \
  --data data/corpus --out runs/base \
  --perceptual runs/mel/mel-015000.pt \
  --device cuda --bf16 --batch 24
```

*(Pass `--init hf_release/base/neirori-v1-base.safetensors` to fine-tune from the published Base weights instead of training from scratch.)*

### Stage 2 · Neirori-V1-Small (Structured Pruning + Distillation + Reflow)

```sh
# Stage A: structured prune from Base + teacher distillation (15,000 steps)
pixi run -e train-cuda torchrun --standalone --nproc-per-node=4 \
  -m neirori.training.trainer \
  --config neirori/configs/train/distill_small.yaml \
  --data data/corpus --out runs/small-a \
  --perceptual runs/mel/mel-015000.pt \
  --base hf_release/base/neirori-v1-base.safetensors \
  --stage A --device cuda --bf16 --batch 24

# Stage B: 2/4-step Reflow with 16-step Base trajectory cache (5,000 steps)
pixi run -e train-cuda torchrun --standalone --nproc-per-node=4 \
  -m neirori.training.trainer \
  --config neirori/configs/train/distill_small.yaml \
  --data data/corpus --out runs/small-b \
  --perceptual runs/mel/mel-015000.pt \
  --base hf_release/base/neirori-v1-base.safetensors \
  --stage B --init runs/small-a/small-A-00015000.pt \
  --cache runs/trajectories-small \
  --device cuda --bf16 --batch 24
```

### Stage 3 · Neirori-V1-Tiny (Pruning + Small-Assistant Distillation + Reflow)

```sh
# Stage A0: initial recovery from pruned Base (15,000 steps)
pixi run -e train-cuda torchrun --standalone --nproc-per-node=4 \
  -m neirori.training.trainer \
  --config neirori/configs/train/pretrain_tiny.yaml \
  --data data/corpus --out runs/tiny-a0 \
  --perceptual runs/mel/mel-015000.pt \
  --base hf_release/base/neirori-v1-base.safetensors \
  --stage A --device cuda --bf16 --batch 24

# Stage A1: extended bilingual recovery with Small Stage A as --assistant (40,000 steps, 65% ZH)
pixi run -e train-cuda torchrun --standalone --nproc-per-node=4 \
  -m neirori.training.trainer \
  --config neirori/configs/train/distill_tiny.yaml \
  --data data/corpus --out runs/tiny-a \
  --perceptual runs/mel/mel-015000.pt \
  --base hf_release/base/neirori-v1-base.safetensors \
  --init runs/tiny-a0/tiny-A-00015000.pt \
  --assistant runs/small-a/small-A-00015000.pt \
  --stage A --device cuda --bf16 --batch 24

# Stage B: 2/4-step Reflow (8,000 steps, 60% ZH)
pixi run -e train-cuda torchrun --standalone --nproc-per-node=4 \
  -m neirori.training.trainer \
  --config neirori/configs/train/distill_tiny.yaml \
  --data data/corpus --out runs/tiny-b \
  --perceptual runs/mel/mel-015000.pt \
  --base hf_release/base/neirori-v1-base.safetensors \
  --stage B --init runs/tiny-a/tiny-A-00040000.pt \
  --cache runs/trajectories-tiny \
  --device cuda --bf16 --batch 24
```

### Stage 4 · Neirori-Vocos-Tiny GAN Fine-Tuning

```sh
pixi run -e train-cuda torchrun --standalone --nproc-per-node=2 \
  -m neirori.training.vocoder_gan \
  --device cuda --data data/corpus \
  --vocoder hf_release/vocos-tiny/neirori-v1-vocos-tiny.safetensors \
  --speaker metrics/pretrained_eres2net.ckpt \
  --out runs/voc --batch 4
```

---

## 4. Convert Checkpoints & Export Browser ONNX

Convert EMA checkpoints into strict FP32 `.safetensors` matching the `Moear/Neirori-V1` layout, then export mixed-precision browser ONNX graphs:

```sh
pixi run python -m neirori.export.weights runs/base/base-A-00028000.pt runs/stage/base/neirori-v1-base.safetensors base
pixi run python -m neirori.export.weights runs/small-b/small-B-00005000.pt runs/stage/small/neirori-v1-small.safetensors small
pixi run python -m neirori.export.weights runs/tiny-b/tiny-B-00008000.pt runs/stage/tiny/neirori-v1-tiny.safetensors tiny
pixi run python -m neirori.export.weights runs/voc/vocoder-002000.pt runs/stage/vocos-tiny/neirori-v1-vocos-tiny.safetensors voc

pixi run export-onnx --root runs/stage --out runs/graphs
```

Copy `runs/graphs/vocos_tiny.onnx` to `runs/stage/vocos-tiny/neirori-v1-vocos-tiny.onnx` and `runs/graphs/{small,tiny}` to `runs/stage/{small,tiny}/onnx`. Before publishing, verify durations on an independent development list with `verify_duration` (never on benchmark data), then run `pixi run release`.
