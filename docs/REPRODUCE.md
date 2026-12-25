# End-to-End Reproduction & Frozen Evaluation

This page indexes the full Neirori V1 workflow and documents the frozen evaluation protocol (`Seed-TTS-Eval` and `CV3-Eval`).

## Workflow Guides

| Stage | Guide | Runtime |
|---|---|---|
| 1. Data collection, cleaning, CIF/CTC alignment & pairing | [DATA_PIPELINE.md](DATA_PIPELINE.md) | CPU + CUDA or Ascend CANN |
| 2A. Training, distillation, Reflow & ONNX export on NVIDIA GPUs | [TRAIN_CUDA.md](TRAIN_CUDA.md) | Pixi `train-cuda` (`torch 2.8.0+cu128`, NCCL) |
| 2B. Training, distillation & Reflow on Huawei Ascend NPUs | [TRAIN_ASCEND.md](TRAIN_ASCEND.md) | Official Ascend CANN Docker container (**not Pixi**, HCCL) |
| 3. Browser Studio build & Hugging Face Static Space deployment | [HUGGINGFACE_DEPLOY.md](HUGGINGFACE_DEPLOY.md) | Pixi `web` (Vite + ONNX Runtime Web) |
| 4. Model architecture & ONNX quantization contract | [ARCHITECTURE.md](ARCHITECTURE.md) | — |
| 5. Complete benchmark tables & bootstrap confidence intervals | [BENCHMARKS.md](BENCHMARKS.md) | — |

---

## 1. Local Verification with Published Weights (`Moear/Neirori-V1`)

The Hugging Face repository [`Moear/Neirori-V1`](https://huggingface.co/Moear/Neirori-V1) distributes inference-only weights (omitting optimizer state, training-only speaker heads, raw recordings and teacher caches):

```sh
hf download Moear/Neirori-V1 --local-dir hf_release
pixi install
pixi run build-web
pixi run test
pixi run -e web test-web
pixi run audit
```

Without `hf_release/`, Python skips waveform integration tests. `test-web` requires installed Google Chrome.

---

## 2. Frozen Evaluation (`Seed-TTS-Eval` & `CV3-Eval`)

Acquire and verify the evaluation corpora independently under their own licenses and keep test inputs strictly read-only:
- **Seed-TTS-Eval** (ZH 2,020 + EN 1,088): `zh/meta.lst`, `en/meta.lst`, relative prompt audio and `wavs/` from [seedtts_testset](https://huggingface.co/datasets/hhqx/seedtts_testset/tree/9537716e9ed3f144f40d7e29075e2bdfe894ade3) plus [official scoring code](https://github.com/BytedanceSpeech/seed-tts-eval/tree/752f4297f090c46bb1a55a1f7439e5944ddefe8d).
- **CV3-Eval** (2,624): [FunAudioLLM/CV3-Eval](https://github.com/FunAudioLLM/CV3-Eval) `data/` and `utils/` preserving the original prompt path structure.

Place pinned external evaluation models under a local `metrics/` directory (add pinned `3D-Speaker`, `S3PRL` and `SpeechMOS` checkouts to `PYTHONPATH`):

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

The Seed runner verifies full SHA-256 digests on both `wavlm_large_finetune.pth` and `utmos22_strong_step7459_v1.pt` before scoring.

```sh
# 1) Verify benchmark cardinality & paths without synthesizing
pixi run -e eval benchmark seed-zh gt --data data/seed --metrics metrics --out runs/verify --verify-only

# 2) Ground-truth calibration
pixi run -e eval benchmark seed-zh gt --data data/seed --metrics metrics --out runs/gt-zh
pixi run -e eval benchmark seed-en gt --data data/seed --metrics metrics --out runs/gt-en

# 3) Model evaluation (repeat for base / small / tiny across seed-zh, seed-en, cv3)
pixi run -e eval benchmark seed-zh small --root hf_release --data data/seed --metrics metrics --out runs/zh-small
pixi run -e eval benchmark seed-zh tiny  --root hf_release --data data/seed --metrics metrics --out runs/zh-tiny
pixi run -e eval benchmark cv3     tiny  --root hf_release --data data/cv3  --metrics metrics --out runs/cv3-tiny

# 4) Paired bootstrap 95% confidence intervals (3,000 reference-group replicates)
pixi run python -m neirori.pipelines.benchmarks.bootstrap runs/zh-tiny/scores.jsonl runs/zh-small/scores.jsonl
```

Error rates are written as fractions (multiply by 100 for percentages). Keep generated evaluation audio and per-utterance logs private.
