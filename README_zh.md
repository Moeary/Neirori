<p align="center"><img src="docs/assets/neirori-logo.png" width="420" alt="Neirori"></p>
<p align="center"><strong>中英双语零样本语音克隆 TTS —— 最小 21 MB 纯浏览器 WebGPU/WASM 流式朗读，开源数据清洗到多卡训练全链路。</strong></p>
<p align="center"><a href="README.md">English</a> · <a href="https://huggingface.co/Moear/Neirori-V1">模型权重 (HF)</a> · <a href="https://huggingface.co/spaces/Moear/Neirori">在线体验 Space</a> · <a href="docs/BENCHMARKS.md">完整评测</a> · <a href="docs/DATA_PIPELINE.md">数据清洗</a> · <a href="docs/TRAIN_CUDA.md">CUDA 训练</a> · <a href="docs/TRAIN_ASCEND.md">昇腾 CANN 训练</a></p>

## 核心特点

- **免参考文本（`0 ref_text`）**：仅需几秒参考录音，无需输入参考音频转写，即可用同一音色朗读中文、英文或中英混排长文。
- **纯浏览器端流式合成**：`Tiny` 核心仅 `21.4 MB`、`Small` 仅 `33.2 MB`，基于 WebGPU / WASM + `AudioWorklet` 在本地设备实时边生成边播放（WebGPU `RTF 0.025–0.028`），无需任何后端服务器。
- **55M 以下开源帕累托前沿**：仅用 `4,367 h` 双语数据，`Small`（`17.7M` 全链路）在 Seed-ZH / EN **UTMOS 自然度双双反超闭源 `LeanTTS-13M-MF`（`18.9M`）**；`Tiny`（`9.4M` 全链路）以 **1/12.7 参数量**在双语字错率上全面超越 `120M` 的 `MOSS-TTS-Nano`。
- **全链路透明可复现**：完整开源数据清洗、CIF/CTC 对齐、说话人聚类、**NVIDIA CUDA（Pixi）** 与 **华为昇腾 CANN（官方容器）** 训练、结构化剪枝、Reflow 蒸馏、GAN 声码器微调、ONNX 导出及冻结评测脚本。

## 模型规格（[`Moear/Neirori-V1`](https://huggingface.co/Moear/Neirori-V1)）

| 模型 | `Moear/Neirori-V1` 内路径 | 参数量 (M) | 浏览器核心 | 步数 · τ | WebGPU RTF | WASM ×4 RTF |
|---|---|---:|---:|---:|---:|---:|
| **Neirori-V1-Base** | `base/neirori-v1-base.safetensors` | 49.39 + 2.48 | — | 16 · .64 | — | — |
| **Neirori-V1-Small** *(默认推荐)* | `small/neirori-v1-small.safetensors` + `small/onnx/` | 15.24 + 2.48 | 33.22 MB | 4 · .50 | .0280 | .1059 |
| **Neirori-V1-Tiny** | `tiny/neirori-v1-tiny.safetensors` + `tiny/onnx/` | 6.96 + 2.48 | 21.44 MB | 4 · .40 | .0253 | .0559 |
| **Neirori-Vocos-Tiny-V1** | `vocos-tiny/neirori-v1-vocos-tiny.{safetensors,onnx}` | 2.48 | 4.99 MB | — | — | — |

## 帕累托前沿与小模型对比（`Seed-TTS-Eval`）

![Neirori V1 参数量-质量帕累托前沿](docs/assets/pareto-frontier.png)

| 系统 | 开源 | 总参数 (M) | 需参考转写 | 训练时长 | 步数 | ZH CER % ↓ | ZH SIM-o ↑ | ZH UTMOS ↑ | EN WER % ↓ | EN SIM-o ↑ | EN UTMOS ↑ |
|---|:---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 真值录音 · 本地校准 | — | — | — | — | — | 1.42 / 1.25 | .755 | 2.78 | 2.14 | .734 | 3.53 |
| **Neirori-V1-Base** | 是 | 49.4 + 2.5 | 否 | 4,367 h | 16 | 2.18 / **1.90** | .629 | **2.76** | **2.20** | .436 | **3.57** |
| **Neirori-V1-Small** | 是 | 15.2 + 2.5 | 否 | 4,367 h | 4 | 2.55 / **2.39** | .602 | **2.51** | **2.37** | .425 | **3.44** |
| **Neirori-V1-Tiny** | 是 | 7.0 + 2.5 | 否 | 4,367 h | 4 | 3.14 / **3.01** | .561 | 2.27 | **2.42** | .374 | 3.27 |
| [LeanTTS-13M-MF](https://arxiv.org/pdf/2610.34408#page=3) | 否 | 18.9 全链路 | — | — | 4 | 2.02 | .623 | 2.41 | 2.32 | .483 | 3.12 |
| [MOSS-TTS-Nano](https://aslp-lab.github.io/M5-TTS-Demo-Page/m5-tts-v3.pdf#page=9) | 是 | ~120 全链路 | 否 | — | 自回归 | 3.62 | .64 | — | 4.50 | .50 | — |
| [M5-TTS GRPO](https://aslp-lab.github.io/M5-TTS-Demo-Page/m5-tts-v3.pdf#page=9) | 是 | 50 + codec | 是 | ~400k h | 自回归 | 1.37 | .65 | — | 2.91 | .53 | — |
| [ZipVoice-Distill](https://arxiv.org/pdf/2506.13053#page=5) | 是 | 123 + Vocos | 是 | 100k h | 4 | 1.39 | .748 | 3.16 | 1.64 | .679 | 3.91 |

*Neirori 中文栏依次为普通 Paraformer / SeACo 口径（SeACo 与 LeanTTS、ZipVoice GT `1.25%` 同口径）；外部行沿用原论文报告值。完整评测表、95% Bootstrap 置信区间与 `CV3-Eval`（2,624 句）详见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。*

## 快速开始

```sh
git clone https://github.com/Moeary/Neirori.git && cd Neirori
hf download Moear/Neirori-V1 --local-dir hf_release
pixi install
pixi run build-web
pixi run serve          # 浏览器打开 http://127.0.0.1:4174/
```

```python
from neirori import Synthesizer
import soundfile as sf

voice = Synthesizer(root="hf_release", tier="small", backend="onnx")  # base/small/tiny 均支持 backend="torch"
voice.set_voice("neirori/studio/public/presets/lan.wav")
sf.write("speech.wav", voice.speak("晨雾散了。Let's take the ferry."), 24000, subtype="PCM_16")
```

命令行合成：`pixi run infer "晚安。See you tomorrow." --reference neirori/studio/public/presets/lan.wav --tier tiny --out night.wav`

## 分模块详细文档

| 主题 | 文档 | 内容说明 |
|---|---|---|
| **数据收集与清洗** | [docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md) | 4,367 小时语料来源、`source.jsonl` 格式、−23 LUFS 清洗、CIF/CTC 对齐、WavLM 说话人聚类与防泄漏配对 |
| **NVIDIA CUDA 训练** | [docs/TRAIN_CUDA.md](docs/TRAIN_CUDA.md) | Pixi `train-cuda`（`cu128`）、RTX 4070 实测显存表、单卡/多卡 `torchrun`（NCCL）、全 5 阶段训练与 ONNX 导出 |
| **华为昇腾 CANN 训练** | [docs/TRAIN_ASCEND.md](docs/TRAIN_ASCEND.md) | 官方 Ascend PyTorch+CANN Docker 容器部署（**不走 Pixi**）、`torch_npu` + HCCL + 融合注意力、全阶段训练命令 |
| **网络架构与量化** | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 前缀缓存 DiT、随机时长流、结构化剪枝、Reflow 蒸馏与 INT8/FP16 浏览器 ONNX 契约 |
| **完整评测数据** | [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Seed-TTS-Eval、CV3-Eval（困难/情感/跨语种）、配对 Bootstrap 置信区间与浏览器实测延迟 |
| **复现与冻结评测** | [docs/REPRODUCE.md](docs/REPRODUCE.md) | 端到端总览索引与 Seed / CV3 客观评测环境配置 |
| **Static Space 部署** | [docs/HUGGINGFACE_DEPLOY.md](docs/HUGGINGFACE_DEPLOY.md) | `pixi run pack-hf`、COOP/COEP 响应头、`coi-serviceworker.js` 与 HF 发布命令 |
| **模型卡与伦理声明** | [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | 适用范围、已知局限与合规授权要求 |

**仓库结构**：[neirori/](neirori/)（模型、训练、数据/评测流水线、导出、推理、Studio 前端源码） · [docs/](docs/)（分模块文档与图表） · [scripts/](scripts/)（测试与发布脚本）。`web/`、`hf_release/`、`hf_space/` 为本地构建/发布产物目录，不入 Git。

## 许可与合规

Copyright 2026 Moeary。代码按 [Apache-2.0](LICENSE) 开源，V1 权重按 [CC BY-NC 4.0](LICENSE-WEIGHTS) 发布（仅限非商业研究与演示），第三方声明见 [NOTICE](NOTICE)。仅使用已获授权的声音，公开分发须标明合成语音，严禁冒充或欺骗。
