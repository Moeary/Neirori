<p align="center"><img src="docs/assets/neirori-logo.png" width="440" alt="Neirori"></p>
<p align="center"><strong>Give a Mandarin or English script a voice, directly in the browser.</strong></p>
<p align="center"><a href="README_zh.md">简体中文</a> · <a href="https://huggingface.co/Moear/Neirori-V1">Weights (HF)</a> · <a href="https://huggingface.co/spaces/Moear/Neirori">Live Space</a> · <a href="docs/ARCHITECTURE.md">Architecture</a> · <a href="docs/BENCHMARKS.md">Benchmarks</a> · <a href="docs/REPRODUCE.md">Training (CUDA / CANN)</a></p>

A short recording is enough. Neirori reads Mandarin, English and mixed scripts in the same voice without needing the words spoken in the reference. The Studio runs on your device and exports a single 24 kHz WAV. The repository ([Moeary/Neirori](https://github.com/Moeary/Neirori)) includes data cleaning, training (NVIDIA CUDA & Huawei Ascend CANN), pruning, distillation, inference, export and evaluation.

**Choose Small for everyday listening.** Tiny cuts the core download by 11.78 MB and nearly halves four-thread CPU time. Base is the 16-step PyTorch model for server inference and fine-tuning. The two browser models also offer two-step playback.

| Model | Path in [`Moear/Neirori-V1`](https://huggingface.co/Moear/Neirori-V1) | M | MB | NFE · τ | WebGPU | WASM ×4 | WASM ×1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Neirori-V1-Base | `base/neirori-v1-base.safetensors` | 49.39 + 2.48 | — | 16 · .64 | — | — | — |
| Neirori-V1-Small | `small/neirori-v1-small.safetensors` + `small/onnx/` | 15.24 + 2.48 | 33.218 | 4 · .50 | .0280 | .1059 | .2152 |
| Neirori-V1-Tiny | `tiny/neirori-v1-tiny.safetensors` + `tiny/onnx/` | 6.96 + 2.48 | 21.441 | 4 · .40 | .0253 | .0559 | .1081 |
| Neirori-Vocos-Tiny-V1 | `vocos-tiny/neirori-v1-vocos-tiny.{safetensors,onnx}` | 2.48 | 4.992 | — | — | — | — |

M counts acoustic and vocoder parameters in millions. MB includes each student, one shared GAN vocoder and the bilingual dictionary, excluding the UI, runtime and presets. The last three columns show warm Chrome real-time factor on an RTX 4070 Laptop GPU and i9-13900HX. Lower is faster. Cold startup and speech quality are reported [separately](docs/BENCHMARKS.md).

## Try the Studio

Install [Pixi](https://pixi.sh/) and download the unified weights repository [`Moear/Neirori-V1`](https://huggingface.co/Moear/Neirori-V1) into `hf_release/`. Git includes the code and eight attributed demo recordings; weights ship separately.

```sh
hf download Moear/Neirori-V1 --local-dir hf_release
pixi install
pixi run build-web
pixi run serve
```

Open [the local Studio](http://127.0.0.1:4174/). Choose a preset, paste a script and press **Generate speech**. Try **Long read** to follow each phrase as playback reaches it. You can pause, resume, stop, replay and download the complete recording. **Full audio** waits until all phrases are ready.

You can also drop a file or record an authorized voice. Save a name to keep it in this browser's IndexedDB. The reference cache is reused within one model and backend session. Changing the interface language preserves text and cache. WebGPU is optional. WASM falls back to a single thread without origin isolation. The static package includes all resources required to run on a local server without internet access.

### Repository layout

- [neirori/](neirori/) contains the models, training, export and inference code, plus [configurations](neirori/configs/), [data/evaluation pipelines](neirori/pipelines/) and [Studio source](neirori/studio/).
- [docs/](docs/) covers architecture, benchmarks, [CUDA / Ascend CANN reproduction](docs/REPRODUCE.md) and [Static Space deployment](docs/HUGGINGFACE_DEPLOY.md).
- [scripts/](scripts/) holds [tests](scripts/tests/) and [release/packaging tools](scripts/tools/).
- Each `pixi run build-web` rebuilds the gitignored `web/` output with verified ONNX models, lexicon and Mel filters. `pixi run pack-hf` stages the standalone Static Space under gitignored `hf_space/`.

`neirori-cli serve` and `pixi run serve` share the loopback server. It listens on `127.0.0.1:4174` by default and sets the isolation headers for multithreaded WASM. Override the port or static directory with `--port` or `--directory`.

### Python and CLI

```python
from neirori import Synthesizer
import soundfile as sf

voice = Synthesizer(root="hf_release", tier="small", backend="onnx")
voice.set_voice("neirori/studio/public/presets/lan.wav")
wave = voice.speak("晨雾散了。Let's take the ferry.", steps=4, speed=1.0)
sf.write("speech.wav", wave, voice.sample_rate, subtype="PCM_16")
```

```sh
pixi run infer "晚安。See you tomorrow." --reference neirori/studio/public/presets/lan.wav --tier tiny --backend onnx --out night.wav
pixi run test
pixi run -e web test-web
pixi run pack-hf
```

For long scripts or apostrophes in shell arguments, replace the positional text with `--input script.txt` (UTF-8). Use `backend="torch"` for `base`, `small` or `tiny`, and `backend="onnx"` for `small` or `tiny`.

### Training & data cleaning (CUDA vs Huawei Ascend CANN)

- **NVIDIA CUDA**: use Pixi's `train-cuda` environment (`pixi install -e train-cuda`, PyTorch `2.8.0+cu128`, `--device cuda --bf16`, NCCL under `torchrun`).
- **Huawei Ascend NPU (CANN)**: run inside an **official Ascend PyTorch + CANN Docker container** (do **not** use Pixi), install the package with `pip install --no-build-isolation --no-deps -e .`, and train with `--device npu --bf16` (HCCL + `npu_fusion_attention`, HF32 disabled).

See [docs/REPRODUCE.md](docs/REPRODUCE.md) for the complete cleaning (`prepare clean` → `annotate` → `prepare pair`), Base / Small / Tiny / Vocos-Tiny training, ONNX export and benchmark commands for both backends.

## How it works

```mermaid
flowchart LR
  R[Reference audio] --> V[Voice encoder]
  V --> KV[Per-layer prefix KV]
  V --> P[Style & duration flow]
  T[Mandarin + English] --> F[279-token frontend] --> P
  P --> X[Soft expansion]
  X --> D[Conditional DiT]
  KV --> D
  D --> M[Log Mel]
  M --> G[Vocos Tiny]
  G --> H[Hann iSTFT]
  H --> W[24 kHz mono]
```

We implemented and trained the original acoustic model from scratch. Bilingual Base continues that work. Small and Tiny inherit weights by structured pruning and learn from the larger models. The compact vocoder was distilled from Vocos and fine-tuned adversarially. Alignment, speaker supervision and evaluation use separately trained third-party models.

Conditional flow matching, DiT, explicit duration modeling, Vocos and Reflow are established methods. Our design choices connect a transcript-free audio prefix, stochastic rhythm, short Euler sampling and a browser runtime that computes the reference prefix once. A Worker produces phrases ahead of playback. AudioWorklet consumes a bounded audio queue, with a Web Audio fallback.

[Training and reproduction](docs/REPRODUCE.md) covers the source manifest, CIF and CTC alignment, train-only speaker pairing, NVIDIA CUDA and Huawei Ascend CANN workflows, intermediate checkpoints and export. [Architecture](docs/ARCHITECTURE.md) details the tensor contracts and duration checks.

## What we measured

The frozen release was evaluated on **Seed-TTS-Eval** (ZH 2,020 and EN 1,088) and **CV3-Eval** (2,624). Local Chinese cells show plain Paraformer / SeACo. English uses Whisper large-v3 for Seed. External rows reproduce the linked papers' own ASR and similarity figures. Only the zero-shot LeanTTS result is included. Dashes indicate unknown or inapplicable fields. Different scoring stacks and training data limit direct comparisons.

| System | M parameters | Ref. text | Training h | NFE | ZH CER % ↓ | ZH SIM-o ↑ | ZH UTMOS ↑ | EN WER % ↓ | EN SIM-o ↑ | EN UTMOS ↑ |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ground truth · local | — | — | — | — | 1.420 / 1.254 | .7550 | 2.782 | 2.143 | .7338 | 3.527 |
| **Neirori Base** | 49.39 + 2.48 | No | 4,367 | 16 | 2.177 / 1.901 | .6286 | 2.756 | 2.204 | .4358 | 3.565 |
| **Neirori Small** | 15.24 + 2.48 | No | 4,367 | 4 | 2.548 / 2.394 | .6018 | 2.513 | 2.371 | .4250 | 3.438 |
| **Neirori Tiny** | 6.96 + 2.48 | No | 4,367 | 4 | 3.140 / 3.014 | .5606 | 2.273 | 2.420 | .3739 | 3.271 |
| Tiny · early | 6.96 + 2.48 | No | 4,367 | 4 | 12.528 / 12.451 | .4683 | 1.925 | 4.045 | .2874 | 2.818 |
| [GT · ZipVoice](https://arxiv.org/pdf/2506.13053#page=5) | — | — | — | — | 1.25 | .755 | 2.78 | — | — | — |
| [LeanTTS-13M-MF](https://arxiv.org/pdf/2610.34408#page=3) | 18.898 total | — | — | 4 | 2.02 | .623 | 2.41 | 2.32 | .483 | 3.12 |
| [ZipVoice-Distill](https://arxiv.org/pdf/2506.13053#page=5) | 123 + voc. | Yes | 100,000 | 4 | 1.39 | .748 | 3.16 | 1.64 | .679 | 3.91 |
| [ZipVoice-Distill](https://arxiv.org/pdf/2506.13053#page=5) | 123 + voc. | Yes | 100,000 | 8 | 1.34 | .740 | 3.18 | 1.62 | .670 | 3.91 |
| [M5-TTS CPT](https://aslp-lab.github.io/M5-TTS-Demo-Page/m5-tts-v3.pdf#page=9) | 50 LM + codec | Yes | ~400,000 | AR | 1.70 | .64 | — | 3.60 | .53 | — |
| [M5-TTS GRPO](https://aslp-lab.github.io/M5-TTS-Demo-Page/m5-tts-v3.pdf#page=9) | 50 LM + codec | Yes | ~400,000 | AR | 1.37 | .65 | — | 2.91 | .53 | — |
| [MOSS-TTS-Nano](https://aslp-lab.github.io/M5-TTS-Demo-Page/m5-tts-v3.pdf#page=9) | 100 LM + ~20 | No | — | AR | 3.62 | .64 | — | 4.50 | .50 | — |

For V1, SIM-o uses fine-tuned WavLM-Large. UTMOS uses UTMOS22 Strong. Even Base trails the reported four-step ZipVoice-Distill similarity. Small retains much of Base's intelligibility, with a measurable drop in predicted naturalness. Tiny's earlier bilingual training schedule failed particularly on Mandarin. Its extension reduced CER by 9.388 points while keeping the network size fixed.

### Paired 95% confidence intervals

Left minus right. Error uses plain Mandarin CER or English WER in percentage points. The intervals resample complete reference groups 3,000 times. They describe sampling uncertainty within the test set.

| Lang | Contrast | Δ error (pp) | Δ SIM-o | Δ UTMOS | Lower / same / higher error |
|---|---|---:|---:|---:|---:|
| ZH | Small − Base | +0.371 [+0.167, +0.562] | -0.027 [-0.029, -0.024] | -0.244 [-0.256, -0.231] | 218 / 1479 / 323 |
| ZH | Tiny − Small | +0.592 [+0.392, +0.789] | -0.041 [-0.044, -0.039] | -0.239 [-0.250, -0.228] | 217 / 1422 / 381 |
| ZH | Tiny − early Tiny | -9.388 [-9.883, -8.908] | +0.092 [+0.089, +0.095] | +0.348 [+0.337, +0.358] | 1360 / 580 / 80 |
| EN | Small − Base | +0.167 [-0.083, +0.459] | -0.011 [-0.015, -0.006] | -0.127 [-0.145, -0.110] | 50 / 986 / 52 |
| EN | Tiny − Small | +0.049 [-0.232, +0.306] | -0.051 [-0.056, -0.047] | -0.167 [-0.185, -0.150] | 46 / 985 / 57 |
| EN | Tiny − early Tiny | -1.625 [-2.044, -1.225] | +0.086 [+0.081, +0.091] | +0.453 [+0.435, +0.470] | 152 / 903 / 33 |

### CV3-Eval

| CV3-Eval | n | Small error % ↓ | Tiny error % ↓ | Small / Tiny ERes ↑ | Small / Tiny OVRL ↑ |
|---|---:|---:|---:|---:|---:|
| ZH · CER | 710 | 6.48 | 6.88 | .5547 / .5351 | 3.076 / 3.021 |
| EN · WER | 714 | 3.77 | 4.06 | .3866 / .3588 | 3.075 / 3.041 |
| → ZH · CER | 600 | 6.36 | 6.59 | .4254 / .4091 | 3.114 / 3.077 |
| → EN · WER | 600 | 5.43 | 5.54 | .3987 / .3732 | 3.092 / 3.064 |

Cross-language rows count the target language. CV3 uses SeACo CER and weighted Whisper large-v3-turbo WER. ERes and DNSMOS OVRL measure different properties from SIM-o and UTMOS. The [full tables](docs/BENCHMARKS.md) include the hard and emotion subsets, ground-truth calibration and original short-schedule results. There is no matching Base measurement for CV3.

## Next experiments

- **V1.5** · Improve English speaker retention and the clarity of four-step output. Measure reference leakage and long-form prosody on an independent development set.
- **V2** · Explore better multilingual rhythm and more efficient mobile decoding. Recheck latency on low-memory devices and evaluate listening quality with people.

## Rights and consent

Copyright 2026 Moeary. Original code is [Apache-2.0](LICENSE). Pretrained V1 weights are [CC BY-NC 4.0](LICENSE-WEIGHTS) for noncommercial research and demonstrations. The 4,366.78-hour pool includes Emilia, Emilia-YODAS, AISHELL-3 and LibriTTS-R. Third-party materials retain their terms. See [NOTICE](NOTICE) and the [model card](docs/MODEL_CARD.md).

Only use recordings you own or have permission to use. Disclose synthetic speech. Never impersonate someone, deceive listeners or use synthetic audio as proof of identity.
