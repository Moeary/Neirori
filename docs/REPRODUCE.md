# Reproduce Data Cleaning, Training, Export and Evaluation

Run commands from the repository root (`https://github.com/Moeary/Neirori`). Use a fresh output directory for every independent run.

- **NVIDIA CUDA (Linux & Windows)**: managed via [Pixi](https://pixi.sh/) (`train-cuda` and `eval` environments).
- **Huawei Ascend NPU / CANN (Linux)**: run inside an **official Ascend PyTorch + CANN Docker container**, **not Pixi**. `torch_npu`, HCCL and CANN libraries must match the host Ascend driver and firmware ABI.
- **CPU**: supported for unit tests, local ONNX/PyTorch inference, `prepare clean`, and `prepare pair`.

---

## 1. Published Weights Layout (`Moear/Neirori-V1`)

The Hugging Face model repository [`Moear/Neirori-V1`](https://huggingface.co/Moear/Neirori-V1) distributes inference-only weights. It omits optimizer state, training-only speaker heads, raw/private recordings, feature shards and teacher trajectories. Retraining from the public recipes exercises the same computations in portable modules, without claiming bit-identical replay of the original training run.

Download the full repository directly into `hf_release/`:

```sh
hf download Moear/Neirori-V1 --local-dir hf_release
```

Expected layout under `hf_release/`:

```text
hf_release/
├── base/
│   └── neirori-v1-base.safetensors          # 49.39M FP32 PyTorch acoustic base
├── small/
│   ├── neirori-v1-small.safetensors         # 15.24M FP32 PyTorch acoustic student
│   └── onnx/                                # voice_encoder.onnx, text_duration.onnx, dit_step.onnx, weights.bin, model.json
├── tiny/
│   ├── neirori-v1-tiny.safetensors          # 6.96M FP32 PyTorch acoustic student
│   └── onnx/                                # voice_encoder.onnx, text_duration.onnx, dit_step.onnx, weights.bin, model.json
├── vocos-tiny/
│   ├── neirori-v1-vocos-tiny.safetensors    # 2.48M FP32 PyTorch GAN vocoder
│   └── neirori-v1-vocos-tiny.onnx           # FP16-storage ONNX GAN vocoder
├── frontend/
│   ├── neirori-v1-lexicon-bi.json           # 279-symbol bilingual lexicon
│   └── neirori-v1-mel.f32                   # 100-band Mel filter bank
└── SHA256SUMS.txt
```

Verify the local build, tests and audit:

```sh
pixi run build-web
pixi run test
pixi run -e web test-web
pixi run audit
```

Without `hf_release/`, Python skips waveform integration tests. `test-web` requires installed Google Chrome.

---

## 2. Environment Setup (CUDA vs Huawei Ascend CANN)

### Track A · NVIDIA CUDA (Recommended via Pixi)

Install the CUDA training environment (PyTorch `2.8.0+cu128` + `torchaudio==2.8.0+cu128`) and the data/eval environment:

```sh
pixi install
pixi install -e train-cuda
pixi install -e eval
```

Quick GPU sanity check:

```sh
pixi run -e train-cuda python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Notes for NVIDIA CUDA:
- **Precision & attention**: pass `--device cuda --bf16` on Ampere/Ada/Hopper+ GPUs (`sm_80+`). The acoustic model uses `torch.amp.autocast("cuda", dtype=torch.bfloat16)` and standard scaled dot-product attention.
- **Distributed training**: Linux multi-GPU uses `torchrun --standalone --nproc-per-node=<N>` with `nccl`. Single-GPU `--device cuda --bf16` works on both Linux and Windows.
- **External `speakerlab`**: clone [3D-Speaker](https://github.com/modelscope/3D-Speaker) (revision matching the 80-band, 192-dim `pretrained_eres2net.ckpt`) to a local directory outside this repo and add it to `PYTHONPATH` during annotation, perceptual-teacher training, acoustic training, GAN vocoder training and evaluation:
  ```sh
  # Linux / macOS
  export PYTHONPATH=/path/to/3D-Speaker:$PYTHONPATH
  # Windows PowerShell 7
  $env:PYTHONPATH = "D:\path\to\3D-Speaker"
  ```
- **GPU annotation (`annotate`)**: on Linux, PyPI `torch==2.8.0` inside `pixi -e eval` includes CUDA support (`--device cuda`). On Windows, run `annotate` on CPU or on a Linux CUDA host.

### Track B · Huawei Ascend NPU / CANN (Recommended via Official Container, NOT Pixi)

Do **not** install `torch_npu` through Pixi on Huawei Ascend hosts. Use an official Huawei Ascend PyTorch + CANN Docker container whose CANN toolkit and `torch_npu` match the host Ascend driver/firmware (recommended: **PyTorch 2.8 + `torch_npu 2.8` + CANN 8.x/9.x**).

1. Launch the Ascend container with only your allocated NPU devices mapped (adjust `/dev/davinci*` and host paths to match your cluster):

```sh
docker run -it --rm \
  --name neirori-ascend \
  --ipc=host \
  --shm-size=64g \
  --device=/dev/davinci0 \
  --device=/dev/davinci1 \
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

2. Inside the container, load CANN environment variables and install `neirori` **without replacing the container's `torch` / `torch_npu`**:

```sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/work/3D-Speaker:$PYTHONPATH
export ASCEND_RT_VISIBLE_DEVICES=0,1

# Install neirori editable without overwriting container PyTorch / torch_npu
pip install --no-build-isolation --no-deps -e .
pip install pyyaml safetensors soundfile soxr pypinyin onnx onnxruntime

# Additional packages needed for data cleaning, annotation and evaluation
pip install pyloudnorm funasr==1.2.7 transformers==4.57.3 jiwer==3.0.5 zhconv==1.4.3 \
  opencc-python-reimplemented zhon rapidfuzz

# Sanity check
python -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.device_count())"
```

What `neirori` automatically configures when `--device npu --bf16` is passed:
- Calls `torch.npu.set_device(LOCAL_RANK)` and initializes `hccl` under `torchrun`.
- Disables HF32 (`torch.npu.conv.allow_hf32 = False`, `torch.npu.matmul.allow_hf32 = False`) for numerical stability in flow matching and Reflow rollouts.
- Enables `torch_npu.npu_fusion_attention` (`BNSD`, BF16) inside DiT attention blocks during training.
- Keep precomputed `.npz` shards on fast local storage (not slow network filesystems) and size `--batch` per process to fit available HBM per die.

---

## 3. Data Cleaning, Alignment and Pairing

Use only licensed speech corpora with globally unique speaker IDs. Keep each speaker strictly in one split (`train`, `valid`, `dev` or `test`) across all corpora and languages. Benchmark corpora (`Seed-TTS-Eval`, `CV3-Eval`), prompts and test texts must stay completely outside the training tree.

### Input manifest (`data/source.jsonl`)

UTF-8 JSON Lines. Required fields per row:
- `audio`: path relative to `source.jsonl`
- `id`: stable utterance ID within its corpus
- `speaker`: globally disambiguated speaker ID
- `lang`: `"zh"` or `"en"`
- `split`: `"train"`, `"valid"`, `"dev"` or `"test"`
- `corpus`: one of `aishell3`, `libritts-r`, `emilia-zh`, `emilia-yodas-zh`, `emilia-en`
- `text`: transcript
- Optional: `mos` (quality filter), `words` (list of `{start, end, text}` in seconds for windowing long recordings)

Required external models under `metrics/` for annotation:
- `metrics/seaco` (SeACo-Paraformer for Mandarin CIF timestamps)
- `metrics/wav2vec2` ([wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h) for English CTC alignment)
- `metrics/wavlm-base-plus-sv` (WavLM speaker embeddings for within-speaker outlier clustering)
- `metrics/pretrained_eres2net.ckpt` (80-band, 192-dim 3D-Speaker ERes2Net checkpoint; `3D-Speaker` on `PYTHONPATH`)

### Pipeline stages

1. **`prepare clean`** (CPU): decodes mono audio, trims silence edges, rejects clipping / excessive silence / poor noise floor, normalizes to −23 LUFS, and writes 24 kHz PCM + 100-band log-Mel + F0 + energy `.npz` shards plus `clean.jsonl`.
2. **`annotate`** (CUDA / Ascend NPU / CPU, multi-card shardable via `torchrun`): runs on `train` rows only; extracts SeACo CIF (ZH), wav2vec2 CTC log-probs (EN), WavLM-SV (512-d) and ERes2Net (192-d) vectors into `data/labels/`.
3. **`prepare pair`** (CPU): verifies canonical transcript match, computes phone durations (CIF initial/final split for ZH, character-to-phone CTC alignment for EN), clusters WavLM vectors per speaker (`0.78` centroid threshold for AISHELL-3, `0.86` otherwise; up to 64 nearest candidates with cosine ≥ `0.80`), enforces cross-split speaker & audio-hash leakage checks, and writes `pairs.jsonl` + `*.vectors.npz`.

#### Commands · NVIDIA CUDA (Pixi)

```sh
# Pass 1: audio cleaning & feature extraction (CPU)
pixi run -e eval prepare clean data/source.jsonl data/corpus

# Pass 2: ASR alignment & speaker embedding extraction
# Linux single-GPU CUDA:
PYTHONPATH=/path/to/3D-Speaker pixi run -e eval annotate data/corpus metrics data/labels --device cuda
# Linux multi-GPU CUDA (shards clean.jsonl across GPUs automatically):
PYTHONPATH=/path/to/3D-Speaker pixi run -e eval torchrun --standalone --nproc-per-node=4 \
  -m neirori.pipelines.data_prep.annotate data/corpus metrics data/labels --device cuda
# CPU fallback (e.g., Windows without CUDA eval env):
PYTHONPATH=/path/to/3D-Speaker pixi run -e eval annotate data/corpus metrics data/labels --device cpu

# Pass 3: transcript/timing validation, speaker clustering & cross-utterance pairing (CPU)
pixi run -e eval prepare pair data/labels data/corpus
```

#### Commands · Huawei Ascend CANN (Inside Container)

```sh
# Pass 1: audio cleaning & feature extraction (CPU)
python -m neirori.pipelines.data_prep.prepare clean /work/data/source.jsonl /work/data/corpus

# Pass 2: multi-die NPU alignment & speaker extraction (HCCL sharding)
torchrun --standalone --nproc-per-node=8 \
  -m neirori.pipelines.data_prep.annotate /work/data/corpus /work/metrics /work/data/labels --device npu

# Pass 3: validation, speaker clustering & pairing (CPU)
python -m neirori.pipelines.data_prep.prepare pair /work/data/labels /work/data/corpus
```

---

## 4. Training Pipeline (CUDA vs Ascend CANN)

### Checkpoint flags & training schedule summary

- `--init <ckpt>`: warm-start model weights from a `.pt` or `.safetensors` checkpoint with a fresh optimizer, LR schedule and EMA.
- `--resume <ckpt>`: exact continuation restoring weights, EMA, optimizer and step (requires matching config, stage, world size and per-process `--batch`).
- `--batch` is always **per process**.
- Released V1 schedule:
  1. **MelERes2Net perceptual teacher**: 15,000 steps (`runs/mel/mel-015000.pt`).
  2. **Base** (`base_bilingual.yaml`): 28,000 bilingual steps (`zh=0.55`).
  3. **Small** (`distill_small.yaml`): structured pruning from Base → Stage A 15,000 steps → Stage B Reflow 5,000 steps.
  4. **Tiny** (`pretrain_tiny.yaml` → `distill_tiny.yaml`): structured pruning from Base → initial Stage A 15,000 steps → extended Stage A 40,000 steps with Small Stage A as `--assistant` (`zh=0.65`) → Stage B Reflow 8,000 steps (`zh=0.60`).
  5. **Vocos-Tiny GAN** (`vocoder_gan.py`): adversarially fine-tuned compact vocoder; released checkpoint selected at step 2,000.

### Track A · NVIDIA CUDA Commands (Pixi `train-cuda`)

Set `PYTHONPATH` to your local `3D-Speaker` checkout before running training. For single-GPU runs (Linux or Windows), invoke `pixi run -e train-cuda python -m ...` directly; for Linux multi-GPU runs, prefix with `torchrun --standalone --nproc-per-node=<N>`.

```sh
# 1) Mel-domain perceptual speaker teacher
pixi run -e train-cuda python -m neirori.training.perceptual \
  data/corpus runs/mel --speaker metrics/pretrained_eres2net.ckpt --device cuda --batch 16

# 2) Base acoustic model (multi-GPU example; omit torchrun for 1 GPU)
pixi run -e train-cuda torchrun --standalone --nproc-per-node=4 \
  -m neirori.training.trainer \
  --config neirori/configs/train/base_bilingual.yaml \
  --data data/corpus --out runs/base \
  --perceptual runs/mel/mel-015000.pt \
  --device cuda --bf16 --batch 24

# 3) Small: structured pruning + Stage A distillation -> Stage B Reflow
pixi run -e train-cuda torchrun --standalone --nproc-per-node=4 \
  -m neirori.training.trainer \
  --config neirori/configs/train/distill_small.yaml \
  --data data/corpus --out runs/small-a \
  --perceptual runs/mel/mel-015000.pt \
  --base hf_release/base/neirori-v1-base.safetensors \
  --stage A --device cuda --bf16 --batch 24

pixi run -e train-cuda torchrun --standalone --nproc-per-node=4 \
  -m neirori.training.trainer \
  --config neirori/configs/train/distill_small.yaml \
  --data data/corpus --out runs/small-b \
  --perceptual runs/mel/mel-015000.pt \
  --base hf_release/base/neirori-v1-base.safetensors \
  --stage B --init runs/small-a/small-A-00015000.pt \
  --cache runs/trajectories-small --device cuda --bf16 --batch 24

# 4) Tiny: initial Stage A -> extended Stage A (Small assistant) -> Stage B Reflow
pixi run -e train-cuda torchrun --standalone --nproc-per-node=4 \
  -m neirori.training.trainer \
  --config neirori/configs/train/pretrain_tiny.yaml \
  --data data/corpus --out runs/tiny-a0 \
  --perceptual runs/mel/mel-015000.pt \
  --base hf_release/base/neirori-v1-base.safetensors \
  --stage A --device cuda --bf16 --batch 24

pixi run -e train-cuda torchrun --standalone --nproc-per-node=4 \
  -m neirori.training.trainer \
  --config neirori/configs/train/distill_tiny.yaml \
  --data data/corpus --out runs/tiny-a \
  --perceptual runs/mel/mel-015000.pt \
  --base hf_release/base/neirori-v1-base.safetensors \
  --init runs/tiny-a0/tiny-A-00015000.pt \
  --assistant runs/small-a/small-A-00015000.pt \
  --stage A --device cuda --bf16 --batch 24

pixi run -e train-cuda torchrun --standalone --nproc-per-node=4 \
  -m neirori.training.trainer \
  --config neirori/configs/train/distill_tiny.yaml \
  --data data/corpus --out runs/tiny-b \
  --perceptual runs/mel/mel-015000.pt \
  --base hf_release/base/neirori-v1-base.safetensors \
  --stage B --init runs/tiny-a/tiny-A-00040000.pt \
  --cache runs/trajectories-tiny --device cuda --bf16 --batch 24

# 5) Vocos-Tiny GAN fine-tuning
pixi run -e train-cuda torchrun --standalone --nproc-per-node=2 \
  -m neirori.training.vocoder_gan \
  --device cuda --data data/corpus \
  --vocoder hf_release/vocos-tiny/neirori-v1-vocos-tiny.safetensors \
  --speaker metrics/pretrained_eres2net.ckpt \
  --out runs/voc --batch 4
```

### Track B · Huawei Ascend CANN Commands (Inside Ascend Container)

Ensure `source /usr/local/Ascend/ascend-toolkit/set_env.sh`, `ASCEND_RT_VISIBLE_DEVICES`, and `PYTHONPATH=/work/3D-Speaker` are exported in the container shell.

```sh
# 1) Mel-domain perceptual speaker teacher
torchrun --standalone --nproc-per-node=4 \
  -m neirori.training.perceptual \
  /work/data/corpus /work/runs/mel \
  --speaker /work/metrics/pretrained_eres2net.ckpt \
  --device npu --batch 16

# 2) Base acoustic model (HCCL + BF16 + npu_fusion_attention, HF32 off)
torchrun --standalone --nproc-per-node=8 \
  -m neirori.training.trainer \
  --config neirori/configs/train/base_bilingual.yaml \
  --data /work/data/corpus --out /work/runs/base \
  --perceptual /work/runs/mel/mel-015000.pt \
  --device npu --bf16 --batch 24

# 3) Small: Stage A distillation -> Stage B Reflow
torchrun --standalone --nproc-per-node=8 \
  -m neirori.training.trainer \
  --config neirori/configs/train/distill_small.yaml \
  --data /work/data/corpus --out /work/runs/small-a \
  --perceptual /work/runs/mel/mel-015000.pt \
  --base hf_release/base/neirori-v1-base.safetensors \
  --stage A --device npu --bf16 --batch 24

torchrun --standalone --nproc-per-node=8 \
  -m neirori.training.trainer \
  --config neirori/configs/train/distill_small.yaml \
  --data /work/data/corpus --out /work/runs/small-b \
  --perceptual /work/runs/mel/mel-015000.pt \
  --base hf_release/base/neirori-v1-base.safetensors \
  --stage B --init /work/runs/small-a/small-A-00015000.pt \
  --cache /work/runs/trajectories-small --device npu --bf16 --batch 24

# 4) Tiny: initial Stage A -> extended Stage A (Small assistant) -> Stage B Reflow
torchrun --standalone --nproc-per-node=8 \
  -m neirori.training.trainer \
  --config neirori/configs/train/pretrain_tiny.yaml \
  --data /work/data/corpus --out /work/runs/tiny-a0 \
  --perceptual /work/runs/mel/mel-015000.pt \
  --base hf_release/base/neirori-v1-base.safetensors \
  --stage A --device npu --bf16 --batch 24

torchrun --standalone --nproc-per-node=8 \
  -m neirori.training.trainer \
  --config neirori/configs/train/distill_tiny.yaml \
  --data /work/data/corpus --out /work/runs/tiny-a \
  --perceptual /work/runs/mel/mel-015000.pt \
  --base hf_release/base/neirori-v1-base.safetensors \
  --init /work/runs/tiny-a0/tiny-A-00015000.pt \
  --assistant /work/runs/small-a/small-A-00015000.pt \
  --stage A --device npu --bf16 --batch 24

torchrun --standalone --nproc-per-node=8 \
  -m neirori.training.trainer \
  --config neirori/configs/train/distill_tiny.yaml \
  --data /work/data/corpus --out /work/runs/tiny-b \
  --perceptual /work/runs/mel/mel-015000.pt \
  --base hf_release/base/neirori-v1-base.safetensors \
  --stage B --init /work/runs/tiny-a/tiny-A-00040000.pt \
  --cache /work/runs/trajectories-tiny --device npu --bf16 --batch 24

# 5) Vocos-Tiny GAN fine-tuning
torchrun --standalone --nproc-per-node=4 \
  -m neirori.training.vocoder_gan \
  --device npu --data /work/data/corpus \
  --vocoder hf_release/vocos-tiny/neirori-v1-vocos-tiny.safetensors \
  --speaker /work/metrics/pretrained_eres2net.ckpt \
  --out /work/runs/voc --batch 4
```

The optional Reflow `--cache` stores up to ~99,840 endpoint pairs keyed to dataset, worker and teacher; regenerate it after changing features or teacher checkpoints. Every fourth Reflow batch is real speech; the others alternate 2- and 4-step differentiable rollouts.

---

## 5. Weight Conversion & Browser ONNX Export

Convert trained EMA `.pt` checkpoints to clean FP32 `.safetensors` matching the `Moear/Neirori-V1` layout, then export the mixed-precision browser ONNX graphs:

```sh
pixi run python -m neirori.export.weights runs/base/base-A-00028000.pt runs/stage/base/neirori-v1-base.safetensors base
pixi run python -m neirori.export.weights runs/small-b/small-B-00005000.pt runs/stage/small/neirori-v1-small.safetensors small
pixi run python -m neirori.export.weights runs/tiny-b/tiny-B-00008000.pt runs/stage/tiny/neirori-v1-tiny.safetensors tiny
pixi run python -m neirori.export.weights runs/voc/vocoder-002000.pt runs/stage/vocos-tiny/neirori-v1-vocos-tiny.safetensors voc

pixi run export-onnx --root runs/stage --out runs/graphs
```

`runs/graphs/` emits `vocos_tiny.onnx` (copy to `vocos-tiny/neirori-v1-vocos-tiny.onnx`) and `small/` + `tiny/` (copy to `small/onnx/` and `tiny/onnx/`). Before publishing, verify durations on an independent development set via `verify_duration` (never calibrate on benchmark corpora), then run `pixi run release`.

---

## 6. Frozen Evaluation (`Seed-TTS-Eval` & `CV3-Eval`)

Acquire and verify the evaluation corpora independently under their licenses and keep test inputs read-only:
- **Seed-TTS-Eval**: `zh/meta.lst`, `en/meta.lst`, relative prompt audio and `wavs/` from [seedtts_testset](https://huggingface.co/datasets/hhqx/seedtts_testset/tree/9537716e9ed3f144f40d7e29075e2bdfe894ade3) plus [official scoring code](https://github.com/BytedanceSpeech/seed-tts-eval/tree/752f4297f090c46bb1a55a1f7439e5944ddefe8d).
- **CV3-Eval**: [FunAudioLLM/CV3-Eval](https://github.com/FunAudioLLM/CV3-Eval) `data/` and `utils/` preserving the original prompt paths.

Required local `metrics/` directory:

| Path under `metrics/` | Required resource |
|---|---|
| `seedcode/` | Pinned Seed checkout including `run_wer.py` and `thirdparty/UniSpeech` |
| `para/` | [Plain Paraformer](https://modelscope.cn/models/iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch), rev `6059253cbfda9ea43d6c6f198d38854f09adb298` |
| `seaco/` | [SeACo-Paraformer](https://modelscope.cn/models/iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch) |
| `wavlm_large_finetune.pth` | [WavLM-Large SV](https://huggingface.co/bezzam/wavlm_large_finetune_seed_tts_eval/tree/f127f699a44abb1c6e05f03522bd1b8c48be3184) + [S3PRL](https://github.com/s3prl/s3prl/tree/ec8064b5889f81ca460fbe2c094ce576a6f120b7/s3prl/upstream/wavlm) |
| `utmos22_strong_step7459_v1.pt` | [UTMOS22 Strong](https://huggingface.co/k2-fsa/TTS_eval_models/commit/64e06a06a69b4d05cd744e5f8f9ea4faf7e8ee1a) + [SpeechMOS](https://github.com/tarepan/SpeechMOS/tree/ed25eacbfa42b99156c36ebec67a733b5dbb9b79) |
| `DNSMOS/` | Upstream `dnsmos_local_wavscp.py` beside `DNSMOS/{sig_bak_ovr.onnx,model_v8.onnx}` |
| `pretrained_eres2net.ckpt` | 3D-Speaker ERes2Net (80-band, 192-dim) |
| `whisper-large-v3/` | Full 32-layer Whisper for Seed English |
| `whisper-large-v3-turbo/` & `wavlm-base-plus-sv/` | CV3 evaluation |

Add pinned S3PRL, SpeechMOS and 3D-Speaker (`speakerlab`) to `PYTHONPATH`. The Seed runner checks full SHA-256 digests on WavLM-Large and UTMOS22 Strong.

```sh
pixi run -e eval benchmark seed-zh gt --data data/seed --metrics metrics --out runs/verify --verify-only
pixi run -e eval benchmark seed-zh gt --data data/seed --metrics metrics --out runs/gt-zh
pixi run -e eval benchmark seed-en gt --data data/seed --metrics metrics --out runs/gt-en
pixi run -e eval benchmark seed-zh small --root hf_release --data data/seed --metrics metrics --out runs/zh-small
pixi run -e eval benchmark seed-zh tiny --root hf_release --data data/seed --metrics metrics --out runs/zh-tiny
pixi run -e eval benchmark cv3 tiny --root hf_release --data data/cv3 --metrics metrics --out runs/cv3-tiny
pixi run python -m neirori.pipelines.benchmarks.bootstrap runs/zh-tiny/scores.jsonl runs/zh-small/scores.jsonl
```

Repeat Seed for `base`, `small` and `tiny` in both languages, and CV3 for `small`. Error rates are emitted as fractions (multiply by 100 for percentages). Keep generated evaluation audio private.
