# Data Collection, Cleaning, Alignment and Pairing

Neirori V1 is trained on a **4,366.78-hour** bilingual speech pool (**2,331,227** cross-utterance pairs across **98,720** speaker identities: Mandarin `2,844.99 h / 73,141` speakers and English `1,521.80 h / 25,579` speakers).

This guide explains how the training corpora are collected, validated, cleaned, aligned and paired before training.

---

## 1. Corpus Sources & Split Hygiene

Approved training corpus labels (enforced in `neirori/pipelines/data_prep/prepare.py` and `neirori/training/data.py`):

| Corpus label | Language | Role | Notes |
|---|---|---|---|
| `emilia-zh` | Mandarin (`zh`) | Large-scale conversational / wild speech | Primary Mandarin diversity |
| `emilia-yodas-zh` | Mandarin (`zh`) | Long-form web speech | Windowed via word timestamps (`words`) |
| `aishell3` | Mandarin (`zh`) | Studio multi-speaker speech (`studio=True`) | High acoustic clarity, cleaner prosody |
| `emilia-en` | English (`en`) | Large-scale wild English speech | Primary English diversity |
| `libritts-r` | English (`en`) | Studio multi-speaker English (`studio=True`) | Clean pronunciation & timbre anchor |

Mandatory data-hygiene rules:
1. **License & consent**: Acquire each upstream dataset directly under its own license (see [NOTICE](../NOTICE)).
2. **Global speaker disambiguation**: Speaker IDs must be globally unique across corpora and languages. Each identity must belong to **exactly one split** (`train`, `valid`, `dev` or `test`).
3. **Zero benchmark leakage**: `Seed-TTS-Eval`, `CV3-Eval`, prompt audio, generated audio and evaluation transcripts must never enter the training tree. Both `prepare.py` and `data.py` reject paths containing benchmark directory names and enforce cross-split speaker + audio-hash checks.

---

## 2. Input Manifest Schema (`data/source.jsonl`)

Prepare a UTF-8 JSON Lines manifest where each line describes one audio file (or long recording with word-level timestamps):

```json
{"audio": "wavs/spk001_0001.flac", "id": "spk001_0001", "speaker": "aishell3/SSB0005", "lang": "zh", "split": "train", "corpus": "aishell3", "text": "清晨微风吹过河岸。"}
```

| Field | Required | Description |
|---|:---:|---|
| `audio` | Yes | Audio file path relative to `source.jsonl` |
| `id` | Yes | Stable utterance ID unique within `corpus` |
| `speaker` | Yes | Globally unique speaker ID |
| `lang` | Yes | `"zh"` or `"en"` |
| `split` | Yes | `"train"`, `"valid"`, `"dev"` or `"test"` |
| `corpus` | Yes | One of `aishell3`, `libritts-r`, `emilia-zh`, `emilia-yodas-zh`, `emilia-en` |
| `text` | Yes | Utterance transcript |
| `mos` | Optional | Quality score for upstream filtering |
| `words` | Optional | Time-ordered list of `{"start": s, "end": e, "text": "..."}` in seconds; `prepare clean` automatically slices long recordings into ≤15 s windows |

---

## 3. External Models Required for Pass 2 (`metrics/`)

Annotation (`neirori.pipelines.data_prep.annotate`) runs only on `split == "train"` rows and requires four local pretrained models under `metrics/` (not vendored):

| Path under `metrics/` | Model | Purpose |
|---|---|---|
| `seaco/` | [SeACo-Paraformer](https://modelscope.cn/models/iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch) | Mandarin ASR verification & CIF character timestamps |
| `wav2vec2/` | [wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h) | English ASR verification & CTC frame emissions |
| `wavlm-base-plus-sv/` | WavLM-Base-Plus-SV | 512-d speaker embedding for outlier clustering & distillation |
| `pretrained_eres2net.ckpt` | 3D-Speaker ERes2Net (80-band, 192-d) | 192-d speaker embedding for timbre supervision & contrast |

Clone [3D-Speaker](https://github.com/modelscope/3D-Speaker) outside this repository and expose it on `PYTHONPATH` so `speakerlab` can be imported during annotation and training.

---

## 4. Three-Pass Cleaning & Alignment Pipeline

```mermaid
flowchart LR
  S[source.jsonl + raw audio] --> P1["Pass 1: prepare clean (CPU)"]
  P1 --> C["data/corpus/*.npz + clean.jsonl"]
  C --> P2["Pass 2: annotate (CUDA / Ascend NPU)"]
  P2 --> L["data/labels/*.npz (ASR + CIF/CTC + SV/ERes)"]
  C --> P3["Pass 3: prepare pair (CPU)"]
  L --> P3
  P3 --> O["data/corpus/pairs.jsonl + *.vectors.npz"]
```

### Pass 1 · Audio Cleaning & Acoustic Feature Extraction (`prepare clean`, CPU)

- Decodes audio to mono and resamples to **24 kHz** via `soxr`.
- Trims leading/trailing silence edges, rejects clipping, excessive internal silence, bad duration bounds and poor noise floors.
- Normalizes loudness to **−23 LUFS** with peak-safe limiting.
- Extracts 100-band log-Mel spectrograms (1,024-point periodic Hann STFT, hop 256), continuous F0 and frame energy (`[T, 102]`).
- Writes `data/corpus/<sha256>.npz` (`features`, `pcm`) and `data/corpus/clean.jsonl`.

### Pass 2 · ASR Alignment & Speaker Vector Extraction (`annotate`, CUDA / Ascend NPU)

- Processes `train` rows only and automatically shards across devices (`i % world == rank`) when launched with `torchrun`.
- Resamples cleaned 24 kHz PCM to 16 kHz, computes unit-normalized **WavLM-SV (512-d)** and **ERes2Net (192-d)** embeddings.
- Runs **SeACo-Paraformer CIF** for Mandarin (`hyp`, `alpha`, `edges`) and **wav2vec2 CTC** for English (`hyp`, `log_probs`, `vocabulary`).
- Writes atomic `data/labels/<key>.npz` files (resumable: existing outputs are skipped).

### Pass 3 · Timing Conversion, Outlier Clustering & Pairing (`prepare pair`, CPU)

- Enforces zero cross-split leakage on both `speaker` and audio content `hash`, and deduplicates identical audio hashes.
- Requires **exact canonical transcript match** between manifest `text` and ASR `hyp`.
- Converts timestamps to exact integer frame durations summing to `frames` (`≤ 1,536` frames, `≤ 192` tokens):
  - Mandarin: splits CIF character intervals into initial/final phone durations (`cif.py`).
  - English: aligns CTC character emissions to ARPAbet phone durations (`alignment.py`).
- Clusters WavLM vectors within each supplied speaker ID to remove mislabeled outliers (centroid threshold **`0.78`** for `aishell3`, **`0.86`** otherwise).
- Pairs each utterance with a **different utterance of the same speaker** (up to 64 nearest candidates, cosine ≥ **`0.80`**, never self-paired) and writes `data/corpus/pairs.jsonl` + `<key>.vectors.npz`.

---

## 5. Exact Commands (NVIDIA CUDA vs Huawei Ascend CANN)

### Track A · NVIDIA CUDA (Pixi `eval` environment)

```sh
export PYTHONPATH=/path/to/3D-Speaker:$PYTHONPATH

# Pass 1 (CPU): clean audio & extract 24 kHz PCM + 100-band Mel + F0 + energy
pixi run -e eval prepare clean data/source.jsonl data/corpus

# Pass 2 (GPU-accelerated; Linux PyPI torch includes CUDA)
# Single GPU:
pixi run -e eval annotate data/corpus metrics data/labels --device cuda
# Multi-GPU (shards clean.jsonl across 4 GPUs):
pixi run -e eval torchrun --standalone --nproc-per-node=4 \
  -m neirori.pipelines.data_prep.annotate data/corpus metrics data/labels --device cuda
# CPU fallback (e.g., Windows without CUDA eval env):
pixi run -e eval annotate data/corpus metrics data/labels --device cpu

# Pass 3 (CPU): verify transcripts, align durations, cluster speakers & build pairs.jsonl
pixi run -e eval prepare pair data/labels data/corpus
```

### Track B · Huawei Ascend NPU / CANN (Inside Official Ascend Container)

Prepare the container first as described in [TRAIN_ASCEND.md](TRAIN_ASCEND.md), then run inside `/work/Neirori`:

```sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/work/3D-Speaker:$PYTHONPATH
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# Pass 1 (CPU)
python -m neirori.pipelines.data_prep.prepare clean /work/data/source.jsonl /work/data/corpus

# Pass 2 (8-die Ascend NPU via HCCL sharding)
torchrun --standalone --nproc-per-node=8 \
  -m neirori.pipelines.data_prep.annotate /work/data/corpus /work/metrics /work/data/labels --device npu

# Pass 3 (CPU)
python -m neirori.pipelines.data_prep.prepare pair /work/data/labels /work/data/corpus
```

Once `data/corpus/pairs.jsonl` is generated, proceed to [TRAIN_CUDA.md](TRAIN_CUDA.md) or [TRAIN_ASCEND.md](TRAIN_ASCEND.md).
