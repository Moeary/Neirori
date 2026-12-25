<p align="center"><img src="docs/assets/neirori-logo.png" width="420" alt="Neirori"></p>
<p align="center"><strong>Bilingual (Mandarin + English) zero-shot voice-cloning TTS — from 21 MB pure-browser WebGPU/WASM to full-stack training.</strong></p>
<p align="center"><a href="README_zh.md">简体中文</a> · <a href="https://huggingface.co/Moear/Neirori-V1">Weights (HF)</a> · <a href="https://huggingface.co/spaces/Moear/Neirori">Live Space</a> · <a href="docs/BENCHMARKS.md">Benchmarks</a> · <a href="docs/DATA_PIPELINE.md">Data</a> · <a href="docs/TRAIN_CUDA.md">CUDA</a> · <a href="docs/TRAIN_ASCEND.md">Ascend CANN</a></p>

## Highlights

- **No reference transcript (`0 ref_text`)**: drop a few seconds of Mandarin or English audio to clone the voice across Mandarin, English and code-switched text.
- **Pure-browser streaming Studio**: `21.4 MB` (`Tiny`) or `33.2 MB` (`Small`) ONNX core running locally via WebGPU / WASM + `AudioWorklet` (`RTF 0.025–0.028` on WebGPU), zero backend server required.
- **Open-source sub-55M Pareto frontier**: trained on `4,367 h` — `Small` (`17.7M` total) beats closed-weights `LeanTTS-13M-MF` (`18.9M`) on both ZH & EN UTMOS; `Tiny` (`9.4M` total) beats `120M` `MOSS-TTS-Nano` on both ZH CER & EN WER.
- **Complete reproducible stack**: includes data cleaning, CIF/CTC alignment, speaker clustering, NVIDIA CUDA (`Pixi`) & Huawei Ascend CANN (`Docker`) training, structured pruning, Reflow distillation, GAN vocoder fine-tuning, ONNX export and frozen evaluation.

## Models ([`Moear/Neirori-V1`](https://huggingface.co/Moear/Neirori-V1))

| Model | Path in `Moear/Neirori-V1` | Params (M) | Browser MB | NFE · τ | WebGPU RTF | WASM ×4 RTF |
|---|---|---:|---:|---:|---:|---:|
| **Neirori-V1-Base** | `base/neirori-v1-base.safetensors` | 49.39 + 2.48 | — | 16 · .64 | — | — |
| **Neirori-V1-Small** *(default)* | `small/neirori-v1-small.safetensors` + `small/onnx/` | 15.24 + 2.48 | 33.22 | 4 · .50 | .0280 | .1059 |
| **Neirori-V1-Tiny** | `tiny/neirori-v1-tiny.safetensors` + `tiny/onnx/` | 6.96 + 2.48 | 21.44 | 4 · .40 | .0253 | .0559 |
| **Neirori-Vocos-Tiny-V1** | `vocos-tiny/neirori-v1-vocos-tiny.{safetensors,onnx}` | 2.48 | 4.99 | — | — | — |

## Benchmark & Pareto Frontier (`Seed-TTS-Eval`)

![Neirori V1 Parameter-Quality Pareto Frontier](docs/assets/pareto-frontier.png)

| System | Open | Params (M) | Ref. text | Train h | NFE | ZH CER % ↓ | ZH SIM-o ↑ | ZH UTMOS ↑ | EN WER % ↓ | EN SIM-o ↑ | EN UTMOS ↑ |
|---|:---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ground truth · local | — | — | — | — | — | 1.42 / 1.25 | .755 | 2.78 | 2.14 | .734 | 3.53 |
| **Neirori-V1-Base** | Yes | 49.4 + 2.5 | No | 4,367 | 16 | 2.18 / **1.90** | .629 | **2.76** | **2.20** | .436 | **3.57** |
| **Neirori-V1-Small** | Yes | 15.2 + 2.5 | No | 4,367 | 4 | 2.55 / **2.39** | .602 | **2.51** | **2.37** | .425 | **3.44** |
| **Neirori-V1-Tiny** | Yes | 7.0 + 2.5 | No | 4,367 | 4 | 3.14 / **3.01** | .561 | 2.27 | **2.42** | .374 | 3.27 |
| [LeanTTS-13M-MF](https://arxiv.org/pdf/2610.34408#page=3) | No | 18.9 total | — | — | 4 | 2.02 | .623 | 2.41 | 2.32 | .483 | 3.12 |
| [MOSS-TTS-Nano](https://aslp-lab.github.io/M5-TTS-Demo-Page/m5-tts-v3.pdf#page=9) | Yes | ~120 total | No | — | AR | 3.62 | .64 | — | 4.50 | .50 | — |
| [M5-TTS GRPO](https://aslp-lab.github.io/M5-TTS-Demo-Page/m5-tts-v3.pdf#page=9) | Yes | 50 + codec | Yes | ~400k | AR | 1.37 | .65 | — | 2.91 | .53 | — |
| [ZipVoice-Distill](https://arxiv.org/pdf/2506.13053#page=5) | Yes | 123 + Vocos | Yes | 100k | 4 | 1.39 | .748 | 3.16 | 1.64 | .679 | 3.91 |

*Neirori ZH CER shows plain Paraformer / SeACo (SeACo matches LeanTTS & ZipVoice GT `1.25%`). External rows are from authors' papers. Full tables, 95% bootstrap CIs and `CV3-Eval` (2,624 utt) are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).*

## Quick Start

```sh
git clone https://github.com/Moeary/Neirori.git && cd Neirori
hf download Moear/Neirori-V1 --local-dir hf_release
pixi install
pixi run build-web
pixi run serve          # Studio at http://127.0.0.1:4174/
```

```python
from neirori import Synthesizer
import soundfile as sf

voice = Synthesizer(root="hf_release", tier="small", backend="onnx")  # or backend="torch" for base/small/tiny
voice.set_voice("neirori/studio/public/presets/lan.wav")
sf.write("speech.wav", voice.speak("晨雾散了。Let's take the ferry."), 24000, subtype="PCM_16")
```

CLI synthesis: `pixi run infer "晚安。See you tomorrow." --reference neirori/studio/public/presets/lan.wav --tier tiny --out night.wav`

## Documentation

| Topic | Document | Summary |
|---|---|---|
| **Data collection & cleaning** | [docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md) | 4,367 h corpus sources, `source.jsonl` schema, −23 LUFS cleaning, CIF/CTC alignment, WavLM clustering & pairing |
| **NVIDIA CUDA training** | [docs/TRAIN_CUDA.md](docs/TRAIN_CUDA.md) | Pixi `train-cuda` (`cu128`), RTX 4070 VRAM profile, single/multi-GPU `torchrun` (NCCL), Stages 0–4 & ONNX export |
| **Huawei Ascend CANN training** | [docs/TRAIN_ASCEND.md](docs/TRAIN_ASCEND.md) | Official Ascend PyTorch+CANN Docker container (**not Pixi**), `torch_npu` + HCCL + `npu_fusion_attention`, Stages 0–4 |
| **Architecture & export** | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Prefix-cached DiT, stochastic duration flow, structured pruning, Reflow & INT8/FP16 ONNX graph contract |
| **Full benchmarks** | [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Complete Seed-TTS-Eval, CV3-Eval (hard/emotion/cross-lingual), paired bootstrap CIs & browser RTF breakdown |
| **Evaluation & roadmap** | [docs/REPRODUCE.md](docs/REPRODUCE.md) | End-to-end index & frozen Seed/CV3 evaluator setup |
| **Static Space deployment** | [docs/HUGGINGFACE_DEPLOY.md](docs/HUGGINGFACE_DEPLOY.md) | `pixi run pack-hf`, COOP/COEP headers, `coi-serviceworker.js` & HF publishing |
| **Model card & ethics** | [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | Intended use, known limitations & consent requirements |

**Repository layout:** [neirori/](neirori/) (models, training, pipelines, export, infer, Studio source) · [docs/](docs/) (guides & figures) · [scripts/](scripts/) (tests & release tools). `web/`, `hf_release/` and `hf_space/` are gitignored build/staging folders.

## License & Responsible Use

Copyright 2026 Moeary. Code is [Apache-2.0](LICENSE); V1 weights are [CC BY-NC 4.0](LICENSE-WEIGHTS) (noncommercial research & demo). Third-party notices live in [NOTICE](NOTICE). Only clone voices with explicit permission, disclose synthetic audio, and never impersonate or deceive.
