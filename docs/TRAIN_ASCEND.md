# Training on Huawei Ascend NPU / CANN (Docker Container)

All released Neirori V1 models (`Base`, `Small`, `Tiny` and `Vocos-Tiny`) were trained on Huawei Ascend NPUs.

> **Important:** On Huawei Ascend servers, **run training inside an official Huawei Ascend PyTorch + CANN Docker container rather than Pixi.** `torch_npu`, HCCL and CANN operator libraries are tightly coupled to the host Ascend driver and firmware ABI; installing `torch_npu` via Pixi frequently breaks binary compatibility or misses host CANN environment paths.

Prerequisite: complete [DATA_PIPELINE.md](DATA_PIPELINE.md) so `/work/data/corpus/pairs.jsonl`, `*.npz` and `*.vectors.npz` are stored on fast local disk.

---

## 1. Launch an Official Ascend CANN Container

Choose an official Huawei Ascend PyTorch + CANN image matching your host driver/firmware (recommended: **PyTorch 2.8 + `torch_npu 2.8` + CANN 8.x/9.x**).

Map only the NPU devices allocated to you (example below maps 8 logical NPU devices `davinci0..7`; adjust to your cluster allocation):

```sh
docker run -it --rm \
  --name neirori-ascend \
  --ipc=host \
  --shm-size=64g \
  --device=/dev/davinci0 \
  --device=/dev/davinci1 \
  --device=/dev/davinci2 \
  --device=/dev/davinci3 \
  --device=/dev/davinci4 \
  --device=/dev/davinci5 \
  --device=/dev/davinci6 \
  --device=/dev/davinci7 \
  --device=/dev/davinci_manager \
  --device=/dev/devmm_svm \
  --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v /path/to/Neirori:/work/Neirori \
  -v /path/to/data:/work/data \
  -v /path/to/metrics:/work/metrics:ro \
  -v /path/to/3D-Speaker:/work/3D-Speaker:ro \
  -v /path/to/runs:/work/runs \
  -w /work/Neirori \
  <your-ascend-pytorch-cann-image> bash
```

---

## 2. In-Container Setup (Preserve Container `torch` & `torch_npu`)

Inside the container, load CANN environment variables and install `neirori` with `--no-deps` so `pip` **never overwrites** the container's preinstalled `torch` / `torch_npu`:

```sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/work/3D-Speaker:$PYTHONPATH
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# Editable install without touching container torch / torch_npu
pip install --no-build-isolation --no-deps -e .

# Lightweight runtime & training dependencies (skip torch / torchaudio if already present)
pip install pyyaml safetensors soundfile soxr pypinyin onnx onnxruntime

# Optional: packages required if running data cleaning or evaluation inside this container
pip install pyloudnorm funasr==1.2.7 transformers==4.57.3 jiwer==3.0.5 zhconv==1.4.3 \
  opencc-python-reimplemented zhon rapidfuzz

# Verify NPU visibility
python -c "import torch, torch_npu; print('torch:', torch.__version__, 'torch_npu:', torch_npu.__version__, 'npus:', torch.npu.device_count())"
```

---

## 3. Automatic Ascend CANN Optimizations in Neirori

When `--device npu --bf16` is passed, `neirori/training/backends.py` and `neirori/models/acoustic.py` automatically configure:
- **Device & DDP**: `torch.npu.set_device(LOCAL_RANK)` + `hccl` process group under `torchrun`.
- **Numerical stability**: disables HF32 (`torch.npu.conv.allow_hf32 = False`, `torch.npu.matmul.allow_hf32 = False`) to prevent precision drift in flow-matching and Reflow rollouts.
- **Fused BF16 attention**: switches DiT training attention to `torch_npu.npu_fusion_attention` (`BNSD`, BF16, `inner_precise=0`).
- **Operational guidance**:
  - Keep `.npz` shards and Reflow `--cache` directories on local NVMe storage rather than slow shared NFS.
  - Size `--batch` per process to fit per-die HBM (`batch=24` works comfortably on 64 GB HBM Ascend dies with BF16).
  - Reference clean single-pass full-suite compute budget (`Base + Small + Tiny + Vocos-Tiny`): **~161 NPU die-hours** (~80.5 dual-die card-hours).

---

## 4. Step-by-Step Ascend CANN Training Commands

Run all commands inside the container under `/work/Neirori` after sourcing CANN `set_env.sh`:

### Stage 0 · Mel-Domain Perceptual Speaker Teacher

```sh
torchrun --standalone --nproc-per-node=4 \
  -m neirori.training.perceptual \
  /work/data/corpus /work/runs/mel \
  --speaker /work/metrics/pretrained_eres2net.ckpt \
  --steps 15000 --batch 16 --device npu
```

### Stage 1 · Neirori-V1-Base (28,000 Bilingual Steps)

```sh
torchrun --standalone --nproc-per-node=8 \
  -m neirori.training.trainer \
  --config neirori/configs/train/base_bilingual.yaml \
  --data /work/data/corpus --out /work/runs/base \
  --perceptual /work/runs/mel/mel-015000.pt \
  --device npu --bf16 --batch 24
```

*(Pass `--init hf_release/base/neirori-v1-base.safetensors` to warm-start from released weights, or `--resume <ckpt.pt>` to continue an interrupted run with matching config/world/batch.)*

### Stage 2 · Neirori-V1-Small (Pruning + Distillation + Reflow)

```sh
# Stage A: structured pruning from Base + distillation (15,000 steps)
torchrun --standalone --nproc-per-node=8 \
  -m neirori.training.trainer \
  --config neirori/configs/train/distill_small.yaml \
  --data /work/data/corpus --out /work/runs/small-a \
  --perceptual /work/runs/mel/mel-015000.pt \
  --base hf_release/base/neirori-v1-base.safetensors \
  --stage A --device npu --bf16 --batch 24

# Stage B: 2/4-step Reflow + trajectory cache (5,000 steps)
torchrun --standalone --nproc-per-node=8 \
  -m neirori.training.trainer \
  --config neirori/configs/train/distill_small.yaml \
  --data /work/data/corpus --out /work/runs/small-b \
  --perceptual /work/runs/mel/mel-015000.pt \
  --base hf_release/base/neirori-v1-base.safetensors \
  --stage B --init /work/runs/small-a/small-A-00015000.pt \
  --cache /work/runs/trajectories-small \
  --device npu --bf16 --batch 24
```

### Stage 3 · Neirori-V1-Tiny (Initial A0 → Small-Assistant A1 → Reflow B)

```sh
# Stage A0: initial recovery (15,000 steps)
torchrun --standalone --nproc-per-node=8 \
  -m neirori.training.trainer \
  --config neirori/configs/train/pretrain_tiny.yaml \
  --data /work/data/corpus --out /work/runs/tiny-a0 \
  --perceptual /work/runs/mel/mel-015000.pt \
  --base hf_release/base/neirori-v1-base.safetensors \
  --stage A --device npu --bf16 --batch 24

# Stage A1: extended bilingual recovery with Small Stage A assistant (40,000 steps, 65% ZH)
torchrun --standalone --nproc-per-node=8 \
  -m neirori.training.trainer \
  --config neirori/configs/train/distill_tiny.yaml \
  --data /work/data/corpus --out /work/runs/tiny-a \
  --perceptual /work/runs/mel/mel-015000.pt \
  --base hf_release/base/neirori-v1-base.safetensors \
  --init /work/runs/tiny-a0/tiny-A-00015000.pt \
  --assistant /work/runs/small-a/small-A-00015000.pt \
  --stage A --device npu --bf16 --batch 24

# Stage B: 2/4-step Reflow (8,000 steps, 60% ZH)
torchrun --standalone --nproc-per-node=8 \
  -m neirori.training.trainer \
  --config neirori/configs/train/distill_tiny.yaml \
  --data /work/data/corpus --out /work/runs/tiny-b \
  --perceptual /work/runs/mel/mel-015000.pt \
  --base hf_release/base/neirori-v1-base.safetensors \
  --stage B --init /work/runs/tiny-a/tiny-A-00040000.pt \
  --cache /work/runs/trajectories-tiny \
  --device npu --bf16 --batch 24
```

### Stage 4 · Neirori-Vocos-Tiny GAN Fine-Tuning

```sh
torchrun --standalone --nproc-per-node=4 \
  -m neirori.training.vocoder_gan \
  --device npu --data /work/data/corpus \
  --vocoder hf_release/vocos-tiny/neirori-v1-vocos-tiny.safetensors \
  --speaker /work/metrics/pretrained_eres2net.ckpt \
  --out /work/runs/voc --batch 4
```

For weight conversion (`.pt` → `.safetensors`) and mixed-precision browser ONNX export, run the CPU export commands in [TRAIN_CUDA.md §4](TRAIN_CUDA.md#4-convert-checkpoints--export-browser-onnx) (works identically on CPU inside the container or on any workstation with Pixi).
