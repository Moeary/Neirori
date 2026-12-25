<p align="center"><img src="docs/assets/neirori-logo.png" width="440" alt="Neirori"></p>
<p align="center"><strong>一段声音，一篇中英双语文稿，在浏览器里直接朗读。</strong></p>
<p align="center"><a href="README.md">English</a> · <a href="https://huggingface.co/Moear/Neirori-V1">模型权重 (HF)</a> · <a href="https://huggingface.co/spaces/Moear/Neirori">在线体验 Space</a> · <a href="docs/ARCHITECTURE.md">架构</a> · <a href="docs/BENCHMARKS.md">评测</a> · <a href="docs/REPRODUCE.md">训练与清洗 (CUDA / CANN)</a></p>

Neirori 可以用同一个音色朗读普通话、英文或中英混排文章。提供几秒参考录音即可，无需填写参考录音的转写。声音工作室在设备上完成合成，支持一边生成一边播放，最后导出完整的 24 kHz 单声道 WAV。仓库（[Moeary/Neirori](https://github.com/Moeary/Neirori)）包含完整的数据清洗、NVIDIA CUDA 与华为昇腾 CANN 训练、剪枝、蒸馏、推理、导出和评测代码。

**日常朗读建议先用 Small。** Tiny 的核心下载量少约 11.78 MB，在实测设备上用四线程 CPU 合成时，耗时约为 Small 的一半。两档都能切换为两步采样。Base 为 16 步 PyTorch 底座，适合服务端推理与微调。

| 模型 | [`Moear/Neirori-V1`](https://huggingface.co/Moear/Neirori-V1) 内路径 | 参数量（百万） | 核心 MB | 步数 · τ | WebGPU | WASM ×4 | WASM ×1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Neirori-V1-Base | `base/neirori-v1-base.safetensors` | 49.39 + 2.48 | — | 16 · .64 | — | — | — |
| Neirori-V1-Small | `small/neirori-v1-small.safetensors` + `small/onnx/` | 15.24 + 2.48 | 33.218 | 4 · .50 | .0280 | .1059 | .2152 |
| Neirori-V1-Tiny | `tiny/neirori-v1-tiny.safetensors` + `tiny/onnx/` | 6.96 + 2.48 | 21.441 | 4 · .40 | .0253 | .0559 | .1081 |
| Neirori-Vocos-Tiny-V1 | `vocos-tiny/neirori-v1-vocos-tiny.{safetensors,onnx}` | 2.48 | 4.992 | — | — | — | — |

声学模型与声码器的参数量分开列出。浏览器核心体积按十进制计算，包含单档声学模型、共享 GAN 声码器和双语词典，不含网页、推理运行时与预置音频。最后三列为 Chrome 预热后的实时率 RTF，越低越快。实测设备为 RTX 4070 Laptop GPU 与 i9-13900HX。首次加载、参考编码和首包延迟见[完整评测](docs/BENCHMARKS.md)。

## 试用声音工作室

安装 [Pixi](https://pixi.sh/)，直接把统一权重仓库 [`Moear/Neirori-V1`](https://huggingface.co/Moear/Neirori-V1) 下载到 `hf_release/`。Git 仓库仅含源码与八段已署名的预置音频，权重单独分发。

```sh
hf download Moear/Neirori-V1 --local-dir hf_release
pixi install
pixi run build-web
pixi run serve
```

打开[本机工作室](http://127.0.0.1:4174/)，选一个音色，填入文本，点**合成语音**。可先试试**长文朗读**，观察高亮如何跟随实际播放位置。途中可以暂停、继续或立即停止。播完后能回放波形、下载整篇 WAV。选择**完整合成**会等全部分句生成后再播放。

也可拖入音频或用麦克风录制已获授权的声音。命名后保存到浏览器本机的 IndexedDB，随时试听、切换或删除。同一模型与后端会复用算过的音色前缀，切换界面语言保留文本和缓存。没有 WebGPU 时可以使用 WASM。托管环境缺少跨源隔离时，WASM 自动回退到单线程。完整静态包可以在无外网的本地服务器上使用。

### 目录与构建

- [neirori/](neirori/) 包含模型、训练、导出和推理代码，以及 [configs/](neirori/configs/)、[pipelines/](neirori/pipelines/) 和 [Studio 前端源码](neirori/studio/)。
- [docs/](docs/) 收录架构、实测、[CUDA / 昇腾 CANN 复现指南](docs/REPRODUCE.md)与 [Static Space 部署说明](docs/HUGGINGFACE_DEPLOY.md)。
- [scripts/](scripts/) 收录[测试](scripts/tests/)和[发布/打包工具](scripts/tools/)。
- 每次 `pixi run build-web` 会重建被 Git 忽略的根目录 `web/`，并校验安装 ONNX 模型、词典和 Mel 滤波器。`pixi run pack-hf` 会把独立 Static Space 打包到同样被忽略的 `hf_space/`。

`neirori-cli serve` 与 `pixi run serve` 共用本地服务，默认监听 `127.0.0.1:4174`，已配置多线程 WASM 所需的隔离响应头。可用 `--port` 和 `--directory` 指定端口和静态目录。

### Python 与命令行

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

遇到长文或含英文单引号的句子，可将命令行里的文本参数换成 `--input script.txt`（UTF-8）。`backend="torch"` 支持 `base` / `small` / `tiny`，`backend="onnx"` 支持 `small` / `tiny`。

### 训练与数据清洗（区分 CUDA 与华为昇腾 CANN）

- **NVIDIA CUDA**：通过 Pixi 的 `train-cuda` 环境运行（`pixi install -e train-cuda`，PyTorch `2.8.0+cu128`，使用 `--device cuda --bf16`，多卡走 `torchrun` + NCCL）。
- **华为昇腾 NPU（CANN）**：**建议直接走官方 Ascend PyTorch + CANN Docker 容器，不要走 Pixi**，避免 `torch_npu` 与宿主机驱动/CANN ABI 错配。在容器内执行 `pip install --no-build-isolation --no-deps -e .` 后用 `--device npu --bf16` 训练（自动启用 HCCL、`npu_fusion_attention` 并关闭 HF32）。

完整的数据清洗（`prepare clean` → `annotate` → `prepare pair`）、Base / Small / Tiny / Vocos-Tiny 训练、ONNX 导出及评测命令请见 [docs/REPRODUCE.md](docs/REPRODUCE.md)。

## 工作原理

```mermaid
flowchart LR
  R[参考录音] --> V[音色编码器]
  V --> KV[逐层前缀 KV]
  V --> P[风格与随机时长]
  T[中文与英文] --> F[279 个符号的双语前端] --> P
  P --> X[时长展开与边界平滑]
  X --> D[条件 DiT]
  KV --> D
  D --> M[Log Mel]
  M --> G[Vocos Tiny]
  G --> H[Hann iSTFT]
  H --> W[24 kHz 单声道]
```

项目最初的中文声学模型由作者从零实现并训练，双语 Base 在这条模型线上继续训练。Small 和 Tiny 通过结构化剪枝与教师蒸馏继承参数。共享声码器由 Vocos 蒸馏后再做对抗微调。对齐、声纹监督与客观评测使用外部预训练模型。

条件流匹配、DiT、显式时长、Vocos 和 Reflow 均为已有方法。本项目把无需参考转写的音频前缀、随机韵律预测、少步采样和端侧缓存放在一起设计。Web Worker 提前生成有限数量的分句，AudioWorklet 从环形缓冲中取样播放。缺少 AudioWorklet 时改用 Web Audio 定时队列。

[复现指南](docs/REPRODUCE.md)说明清洗清单、CIF 与 CTC 对齐、说话人隔离、NVIDIA CUDA 与华为昇腾 CANN 训练、断点恢复和导出流程。[架构文档](docs/ARCHITECTURE.md)列出张量接口与量化核验范围。

## 评测结果

冻结模型在 **Seed-TTS-Eval** 中文 2,020 句、英文 1,088 句以及 **CV3-Eval** 2,624 句上完成了评测。下表本项目中文栏依次给出普通 Paraformer 和 SeACo 的 CER。Seed 英文使用 Whisper large-v3。外部论文各列沿用作者报告口径，LeanTTS 只取零样本结果。横线表示缺失或不适用。识别器、训练数据与编解码器不同，横表只能作为参考。

| 系统 | 参数量（百万） | 参考转写 | 训练小时 | 步数 | ZH CER % ↓ | ZH SIM-o ↑ | ZH UTMOS ↑ | EN WER % ↓ | EN SIM-o ↑ | EN UTMOS ↑ |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 真值录音 · 本地校准 | — | — | — | — | 1.420 / 1.254 | .7550 | 2.782 | 2.143 | .7338 | 3.527 |
| **Neirori Base** | 49.39 + 2.48 | 否 | 4,367 | 16 | 2.177 / 1.901 | .6286 | 2.756 | 2.204 | .4358 | 3.565 |
| **Neirori Small** | 15.24 + 2.48 | 否 | 4,367 | 4 | 2.548 / 2.394 | .6018 | 2.513 | 2.371 | .4250 | 3.438 |
| **Neirori Tiny** | 6.96 + 2.48 | 否 | 4,367 | 4 | 3.140 / 3.014 | .5606 | 2.273 | 2.420 | .3739 | 3.271 |
| Tiny · 早期 | 6.96 + 2.48 | 否 | 4,367 | 4 | 12.528 / 12.451 | .4683 | 1.925 | 4.045 | .2874 | 2.818 |
| [GT · ZipVoice](https://arxiv.org/pdf/2506.13053#page=5) | — | — | — | — | 1.25 | .755 | 2.78 | — | — | — |
| [LeanTTS-13M-MF](https://arxiv.org/pdf/2610.34408#page=3) | 18.898 全链路 | — | — | 4 | 2.02 | .623 | 2.41 | 2.32 | .483 | 3.12 |
| [ZipVoice-Distill](https://arxiv.org/pdf/2506.13053#page=5) | 123 另加声码器 | 是 | 100,000 | 4 | 1.39 | .748 | 3.16 | 1.64 | .679 | 3.91 |
| [ZipVoice-Distill](https://arxiv.org/pdf/2506.13053#page=5) | 123 另加声码器 | 是 | 100,000 | 8 | 1.34 | .740 | 3.18 | 1.62 | .670 | 3.91 |
| [M5-TTS CPT](https://aslp-lab.github.io/M5-TTS-Demo-Page/m5-tts-v3.pdf#page=9) | 50 LM 另加编解码器 | 是 | ~400,000 | 自回归 | 1.70 | .64 | — | 3.60 | .53 | — |
| [M5-TTS GRPO](https://aslp-lab.github.io/M5-TTS-Demo-Page/m5-tts-v3.pdf#page=9) | 50 LM 另加编解码器 | 是 | ~400,000 | 自回归 | 1.37 | .65 | — | 2.91 | .53 | — |
| [MOSS-TTS-Nano](https://aslp-lab.github.io/M5-TTS-Demo-Page/m5-tts-v3.pdf#page=9) | 100 LM + ~20 | 否 | — | 自回归 | 3.62 | .64 | — | 4.50 | .50 | — |

本项目 SIM-o 使用 WavLM-Large 说话人验证微调版，自然度预测使用 UTMOS22 Strong。Base 的音色相似度仍低于论文中的四步 ZipVoice-Distill。Small 保留了较好的可懂度，少步合成的自然度仍有差距。早期 Tiny 在中文上明显欠训，延长蒸馏后，普通 Paraformer CER 降低了 9.388 个百分点，网络参数量保持不变。

### 配对 Bootstrap 95% 置信区间

下表为前者减后者。中文使用普通 Paraformer CER，英文使用 WER，单位为百分点。以参考录音为单位做 3,000 次有放回重采样，保留每组全部目标句。区间只反映当前测试集的抽样波动。

| 语言 | 对比 | 错误率差（百分点） | Δ SIM-o | Δ UTMOS | 错误更少 / 相同 / 更多 |
|---|---|---:|---:|---:|---:|
| ZH | Small − Base | +0.371 [+0.167, +0.562] | -0.027 [-0.029, -0.024] | -0.244 [-0.256, -0.231] | 218 / 1479 / 323 |
| ZH | Tiny − Small | +0.592 [+0.392, +0.789] | -0.041 [-0.044, -0.039] | -0.239 [-0.250, -0.228] | 217 / 1422 / 381 |
| ZH | Tiny − 早期 Tiny | -9.388 [-9.883, -8.908] | +0.092 [+0.089, +0.095] | +0.348 [+0.337, +0.358] | 1360 / 580 / 80 |
| EN | Small − Base | +0.167 [-0.083, +0.459] | -0.011 [-0.015, -0.006] | -0.127 [-0.145, -0.110] | 50 / 986 / 52 |
| EN | Tiny − Small | +0.049 [-0.232, +0.306] | -0.051 [-0.056, -0.047] | -0.167 [-0.185, -0.150] | 46 / 985 / 57 |
| EN | Tiny − 早期 Tiny | -1.625 [-2.044, -1.225] | +0.086 [+0.081, +0.091] | +0.453 [+0.435, +0.470] | 152 / 903 / 33 |

### CV3-Eval

| CV3-Eval | 句数 | Small 错误率 % ↓ | Tiny 错误率 % ↓ | Small / Tiny ERes ↑ | Small / Tiny OVRL ↑ |
|---|---:|---:|---:|---:|---:|
| ZH · CER | 710 | 6.48 | 6.88 | .5547 / .5351 | 3.076 / 3.021 |
| EN · WER | 714 | 3.77 | 4.06 | .3866 / .3588 | 3.075 / 3.041 |
| → ZH · CER | 600 | 6.36 | 6.59 | .4254 / .4091 | 3.114 / 3.077 |
| → EN · WER | 600 | 5.43 | 5.54 | .3987 / .3732 | 3.092 / 3.064 |

箭头指向目标语种。中文使用 SeACo CER，英文使用 Whisper large-v3-turbo 按词数加权的 WER。ERes 和 DNSMOS OVRL 与 Seed 表中的 SIM-o 和 UTMOS 口径不同。[完整结果](docs/BENCHMARKS.md)包含困难集、情感集、真值校准、早期版本及各子集的详细数据。没有相同口径的 Base 版 CV3 成绩，故未补填。

## 后续计划

- **V1.5**　改善英文音色保真和四步采样清晰度，在独立开发集测量参考串词与长文韵律。
- **V2**　探索跨语种韵律迁移和低内存移动端解码，补充真机延迟与人工听感评测。

## 许可与授权

Copyright 2026 Moeary。原创代码按 [Apache-2.0](LICENSE) 发布，V1 预训练权重按 [CC BY-NC 4.0](LICENSE-WEIGHTS) 提供，仅限非商业研究与演示。4,366.78 小时训练池来自 Emilia、Emilia-YODAS、AISHELL-3 和 LibriTTS-R。第三方资源保留原许可，详见 [NOTICE](NOTICE) 与[模型卡](docs/MODEL_CARD.md)。

只使用本人或已取得授权的录音。公开分享时请标明合成语音。严禁冒充、欺骗或将合成语音用作身份凭证。
