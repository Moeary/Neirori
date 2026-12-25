# Measurements and limits

![Neirori V1 Parameter-Quality Pareto Frontier](assets/pareto-frontier.png)

V1 ships a 16-step Base and two four-step browser models. The numbers below come from the frozen evaluation of the release checkpoints. This publication pass verified their conversion, reran local speech synthesis and exercised the Studio. It did not repeat the full corpus benchmarks. The early Tiny checkpoint is shown to document the original failure. It is not a selectable release.

## Seed-TTS-Eval · 2,020 Mandarin and 1,088 English utterances

Each Neirori row uses a single reference recording without its transcript, CFG 1.0, and the shared GAN-tuned compact vocoder. Base uses the 28,000-step EMA. Students use the deployed mixed-precision ONNX graphs. Temperatures are .64, .50 and .40 for Base, Small and Tiny. The final Tiny received additional bilingual distillation. Model selection used separate development speakers. Evaluation audio and text are excluded from this distribution.

**Read the two Chinese figures separately.** Local results show plain Paraformer / SeACo, in that order. Paper rows have a single published figure. Local EN uses full Whisper large-v3 with greedy English decoding. Error rates are the unweighted mean of utterance error rates. SIM-o is cosine similarity from the fine-tuned WavLM-Large speaker model. UTMOS is UTMOS22 Strong. A dash means unavailable or inapplicable. For outside systems, similarity is the authors' reported SIM. NFE counts acoustic evaluations. AR indicates autoregressive generation.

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

Ground truth is scored against the prompt. The local SeACo score is within 0.004 percentage points of the published Chinese calibration. Plain Paraformer differs by 0.170 points. The ASR alias in FunASR 1.2.7 resolves to SeACo. We ran both explicitly and applied no offsets. Close agreement on ground truth does not establish that every external result used the same recognizer.

LeanTTS uses SeACo and reports the full learned path. We include only its zero-shot four-evaluation mean-flow variant. ZipVoice lists the acoustic network separately from Vocos and uses [reference text](https://github.com/k2-fsa/ZipVoice#inference). M5 reports its LM separately from the codec. Its [cloning interface](https://github.com/ASLP-lab/M5-TTS) uses a transcript. The M5 CPT Seed-ZH result is 1.70%. The 2.54% figure in a different table belongs to another test. MOSS values come from the M5 comparison. [OpenMOSS](https://github.com/OpenMOSS/MOSS-TTS-Nano) describes its audio prompting and tokenizer. Training hours, decoders, sampling rates and scoring implementations differ. No browser measurements were made for the external systems.

### Additional diagnostics

| Tier | ZH exact / 2,020 | ZH ERes | ZH OVRL | EN exact / 1,088 | EN ERes | EN OVRL | ZH / EN single-worker CPU RTF |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ground truth | 1,537 | .7751 | 3.214 | 885 | .7422 | 3.073 | — |
| Base | 1,410 | .6888 | 3.214 | 888 | .5825 | 3.261 | 1.491 / 1.647 |
| Small | 1,353 | .6607 | 3.152 | 890 | .5666 | 3.221 | .093 / .104 |
| Tiny (early) | 493 | .5495 | 2.945 | 784 | .4228 | 3.094 | .058 / .065 |
| Tiny | 1,253 | .6201 | 3.093 | 886 | .5137 | 3.161 | .056 / .061 |

Exact counts use plain Paraformer or Whisper. ERes is 3D-Speaker ERes2Net cosine. OVRL is DNSMOS overall quality. Seed generation completed without dropped items. The timings are from the original evaluation host and are distinct from browser timings.

### Paired uncertainty

The left system minus the right system. Errors use plain Mandarin CER or English WER in percentage points. A negative difference favors the first system on error. Positive differences favor it on similarity and quality. We sampled 1,010 Mandarin or 666 English reference groups with replacement, retained all their utterances and averaged over utterances. Brackets give the 2.5th and 97.5th percentiles across 3,000 replicates with seed 160005. Sampling intervals omit retraining and recognizer uncertainty.

| Lang | Contrast | Δ error (pp) | Δ SIM-o | Δ UTMOS | Lower / same / higher error |
|---|---|---:|---:|---:|---:|
| ZH | Small − Base | +0.371 [+0.167, +0.562] | -0.027 [-0.029, -0.024] | -0.244 [-0.256, -0.231] | 218 / 1479 / 323 |
| ZH | Tiny − Small | +0.592 [+0.392, +0.789] | -0.041 [-0.044, -0.039] | -0.239 [-0.250, -0.228] | 217 / 1422 / 381 |
| ZH | Tiny − early Tiny | -9.388 [-9.883, -8.908] | +0.092 [+0.089, +0.095] | +0.348 [+0.337, +0.358] | 1360 / 580 / 80 |
| EN | Small − Base | +0.167 [-0.083, +0.459] | -0.011 [-0.015, -0.006] | -0.127 [-0.145, -0.110] | 50 / 986 / 52 |
| EN | Tiny − Small | +0.049 [-0.232, +0.306] | -0.051 [-0.056, -0.047] | -0.167 [-0.185, -0.150] | 46 / 985 / 57 |
| EN | Tiny − early Tiny | -1.625 [-2.044, -1.225] | +0.086 [+0.081, +0.091] | +0.453 [+0.435, +0.470] | 152 / 903 / 33 |

Tiny reduced Mandarin error by 9.388 points versus its early version. Its remaining gap to Small is measurable on Mandarin. On English the error interval crosses zero, but both similarity and predicted quality still favor Small. Compared with the reported four-step ZipVoice result, Small trails by .146 in Mandarin SIM and .647 in UTMOS. Compression affected speaker detail more than English intelligibility. Listening tests remain necessary. Scores above ground truth on a quality predictor do not prove higher perceived quality.

## CV3-Eval · 2,624 utterances

The aggregates exclude cross-language speech. There are 710 Mandarin, 714 English and 600 prompts in each transfer direction. The two students share a frontend and vocoder. A matching Base run was not archived. The middle Tiny row is the original short schedule. No CV3 prompt was used for calibration or step selection. Split counts are utterances that required segmentation. Fallback counts refer to frontend substitution. WavLM is base-plus-SV, a different estimator from Seed SIM-o. OVRL, SIG and BAK are DNSMOS outputs. CV3 uses SeACo and Whisper large-v3-turbo. For English, weighted WER divides all word edits by all reference words.

### Mandarin targets

| Group | Tier | n | SeACo CER | Whisper CER | ERes | WavLM | OVRL | SIG | BAK | Fallback | Split |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All ZH | Small | 710 | 6.48% | 9.46% | 0.5547 | 0.8945 | 3.076 | 3.515 | 3.779 | 0 | 105 |
| All ZH | Tiny (early) | 710 | 16.07% | 23.60% | 0.4877 | 0.8711 | 2.882 | 3.329 | 3.710 | 0 | 105 |
| All ZH | Tiny | 710 | 6.88% | 10.87% | 0.5351 | 0.8951 | 3.021 | 3.444 | 3.784 | 0 | 105 |
| zero_shot/zh | Small | 500 | 6.00% | 8.05% | 0.5584 | 0.9055 | 3.090 | 3.528 | 3.785 | 0 | 68 |
| zero_shot/zh | Tiny (early) | 500 | 15.75% | 21.66% | 0.4793 | 0.8806 | 2.909 | 3.358 | 3.721 | 0 | 68 |
| zero_shot/zh | Tiny | 500 | 6.31% | 9.06% | 0.5369 | 0.9047 | 3.069 | 3.479 | 3.825 | 0 | 68 |
| zero_shot/hard_zh | Small | 60 | 9.44% | 23.24% | 0.5546 | 0.8910 | 3.131 | 3.536 | 3.850 | 0 | 35 |
| zero_shot/hard_zh | Tiny (early) | 60 | 18.84% | 42.36% | 0.4827 | 0.8597 | 2.937 | 3.349 | 3.777 | 0 | 35 |
| zero_shot/hard_zh | Tiny | 60 | 9.08% | 28.34% | 0.5328 | 0.8875 | 3.072 | 3.483 | 3.817 | 0 | 35 |
| emotion_zeroshot/zh | Small | 150 | 6.90% | 8.66% | 0.5425 | 0.8594 | 3.010 | 3.465 | 3.732 | 0 | 2 |
| emotion_zeroshot/zh | Tiny (early) | 150 | 16.00% | 22.57% | 0.5177 | 0.8440 | 2.770 | 3.223 | 3.646 | 0 | 2 |
| emotion_zeroshot/zh | Tiny | 150 | 7.92% | 9.93% | 0.5304 | 0.8665 | 2.843 | 3.312 | 3.635 | 0 | 2 |
| cross_lingual_zeroshot/to_zh | Small | 600 | 6.36% | 8.94% | 0.4254 | 0.8542 | 3.114 | 3.535 | 3.819 | 0 | 73 |
| cross_lingual_zeroshot/to_zh | Tiny (early) | 600 | 15.76% | 22.82% | 0.3643 | 0.8409 | 2.908 | 3.344 | 3.743 | 0 | 73 |
| cross_lingual_zeroshot/to_zh | Tiny | 600 | 6.59% | 9.18% | 0.4091 | 0.8611 | 3.077 | 3.482 | 3.836 | 0 | 73 |

### English targets

| Group | Tier | n | WER (weighted) | WER (mean) | ERes | WavLM | OVRL | SIG | BAK | Fallback | Split |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All EN | Small | 714 | 3.77% | 4.35% | 0.3866 | 0.8341 | 3.075 | 3.460 | 3.856 | 0 | 114 |
| All EN | Tiny (early) | 714 | 5.71% | 6.87% | 0.2989 | 0.8147 | 2.845 | 3.227 | 3.783 | 0 | 114 |
| All EN | Tiny | 714 | 4.06% | 4.80% | 0.3588 | 0.8254 | 3.041 | 3.401 | 3.890 | 0 | 114 |
| zero_shot/en | Small | 500 | 4.65% | 5.06% | 0.4039 | 0.8368 | 3.092 | 3.464 | 3.882 | 0 | 64 |
| zero_shot/en | Tiny (early) | 500 | 6.58% | 7.49% | 0.3085 | 0.8173 | 2.861 | 3.234 | 3.811 | 0 | 64 |
| zero_shot/en | Tiny | 500 | 4.83% | 5.51% | 0.3710 | 0.8258 | 3.059 | 3.407 | 3.922 | 0 | 64 |
| zero_shot/hard_en | Small | 64 | 2.62% | 3.34% | 0.4274 | 0.8490 | 3.130 | 3.484 | 3.918 | 0 | 47 |
| zero_shot/hard_en | Tiny (early) | 64 | 4.37% | 6.09% | 0.3378 | 0.8328 | 2.917 | 3.262 | 3.877 | 0 | 47 |
| zero_shot/hard_en | Tiny | 64 | 3.38% | 4.35% | 0.3943 | 0.8394 | 3.115 | 3.448 | 3.956 | 0 | 47 |
| emotion_zeroshot/en | Small | 150 | 2.18% | 2.39% | 0.3116 | 0.8188 | 2.994 | 3.436 | 3.744 | 0 | 3 |
| emotion_zeroshot/en | Tiny (early) | 150 | 4.37% | 5.15% | 0.2501 | 0.7983 | 2.762 | 3.190 | 3.650 | 0 | 3 |
| emotion_zeroshot/en | Tiny | 150 | 2.27% | 2.62% | 0.3029 | 0.8184 | 2.951 | 3.362 | 3.756 | 0 | 3 |
| cross_lingual_zeroshot/to_en | Small | 600 | 5.43% | 5.14% | 0.3987 | 0.8246 | 3.092 | 3.480 | 3.861 | 0 | 69 |
| cross_lingual_zeroshot/to_en | Tiny (early) | 600 | 7.48% | 7.75% | 0.3231 | 0.7869 | 2.907 | 3.291 | 3.812 | 0 | 69 |
| cross_lingual_zeroshot/to_en | Tiny | 600 | 5.54% | 5.53% | 0.3732 | 0.8030 | 3.064 | 3.427 | 3.892 | 0 | 69 |

The most pronounced remaining problems include Mandarin hard-set disagreement between recognizers and speaker transfer into Mandarin. Small's ERes drops from .5547 to .4254 for cross-language Mandarin. The reference language and speaker population also change.

## Browser cost

| Path | Acoustic MB | Core MB | Chrome WebGPU | WASM ×4 | WASM ×1 |
|---|---:|---:|---:|---:|---:|
| Small · 4 | 24.006 | 33.218 | .0280 | .1059 | .2152 |
| Tiny · 4 | 12.228 | 21.441 | .0253 | .0559 | .1081 |

Core sizes are decimal MB including one shared 4.992 MB vocoder and one 4.220 MB lexicon. The two-tier union is approximately 45.45 MB before browser runtime, filter bank, UI and presets. Warm RTF is synthesis time divided by audio duration. The medians across three rounds of eight utterances above are from the locked browser kernel on a laptop with an RTX 4070 Laptop GPU and i9-13900HX, excluding initialization and reference setup. Host load, shader compilation and threading can change timings.

A separate Chrome 159 Studio regression with four steps and a fresh voice cache measured Small / Tiny RTF .428 / .322 on WebGPU, .275 / .117 on WASM ×4 and .320 / .289 on WASM ×1. The long English example streamed 17 chunks on WASM ×4, with 836 ms to the first rendered audio block and a complete 1,434,432-sample export at 24 kHz. The full-audio path rendered 1,399,552 samples for the same article. The two paths use different phrase boundaries and seeds. Time to first audio measures software scheduling, not acoustic latency at the speaker. The microphone test used a deterministic browser input fixture. The browser may place individual operations on the CPU when the WebGPU execution provider is active.

See [the reproduction guide](REPRODUCE.md) for evaluator files and commands. All measurements have a specific protocol. Published numbers are useful context, not a common-hardware ranking.
