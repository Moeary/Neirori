# Neirori V1 architecture

Neirori's acoustic network, conditioning, supervision, training recipe and browser inference stack were built in this project. The original Mandarin acoustic line was trained from scratch. Bilingual Base continued from that line. Small and Tiny inherit weights by structured pruning, distillation and Reflow. The production vocoder was compressed from a Vocos teacher and adversarially tuned. Off-the-shelf alignment and speaker models provide supervision. Calling every component randomly initialized would be inaccurate.

The design combines established [conditional flow matching](https://arxiv.org/abs/2210.02747), [DiT](https://arxiv.org/abs/2212.09748), explicit durations, [rectified flow](https://arxiv.org/abs/2209.03003) and [Vocos](https://arxiv.org/abs/2306.00814). The engineering focus is joint optimization for small bilingual models, transcript-free reference audio, and execution entirely inside a browser.

## Acoustic contract

| Tier | Text blocks | Flow blocks | Width | Attention heads | Acoustic parameters |
|---|---:|---:|---:|---:|---:|
| Base | 6 | 16 | 384 | 6 | 49,391,093 |
| Small | 4 | 8 | 256 | 4 | 15,235,061 |
| Tiny | 3 | 6 | 192 | 3 | 6,955,061 |

Training-only WavLM and ERes2Net projection heads are excluded. The shared decoder adds 2,478,050 parameters. Counts are learned scalar values, independent of storage precision.

1. The browser and Python frontends apply matching segmentation, number normalization, Mandarin tone changes, stress-marked ARPAbet and lexical fallbacks. The 279-symbol alphabet includes weak word, short break and long break tokens. The contract digest covers 201,089 probes and dictionary entries, with a little-endian uint16 terminator of 65535 per utterance.
2. The reference is mono at 24 kHz. A 1,024-point centered transform with a periodic Hann window, a 256-sample hop and a 100-band magnitude filter bank produces log Mel. The encoder uses up to 512 frames, a 256-coordinate global timbre representation, pooled style slots and log-pitch statistics. Reference transcripts are never required.
3. A 384-frame center prefix uses negative rotary positions and constant conditioning. Reference states can see only the reference. Flow states attend to the reference and the current target. Each layer's prefix keys and values can be computed once. The browser keeps up to ten per-model references and releases the worker on backend or model change.
4. A four-block rhythm module attends to style. A small four-update flow predicts a log-duration residual. The predictor permits a single frame for phones and zero for weak boundaries. A frame-phase basis, parallel depthwise convolutions of widths 5 and 7, and a continuous pitch auxiliary head smooth the expanded features.
5. In normalized Mel space the start is the text-aligned prior plus scaled Gaussian noise. Training regresses the straight-line velocity. Euler updates use a single conditioned evaluation each, with guidance fixed to one. The lightweight decoder emits magnitude, cosine and sine. A double-precision radix-2 inverse FFT and normalized overlap-add reconstruct audio in JavaScript.
6. The browser schedules bounded inference in a Worker. AudioWorklet consumes a ring buffer and reports render boundaries. Two phrases can be in flight. At most three six-second audio blocks are queued in the worklet. End-of-phrase notifications are independent of these block boundaries. Pause suspends audio while prefilling remains bounded. Stop closes the audio context and replaces the worker. Final WAV export retains the generated audio, so total export memory grows with reading length. Full mode waits for the complete result. Streaming uses a short opening phrase and complementary 14 ms Hann tapers or punctuation gaps.

## Compression and export

Structured pruning selects blocks, complete attention heads and shared hidden coordinates. The assistant compares only coordinates inherited from the same Base dimensions. The training objective includes velocity, prior, prosody, duration flow, pitch, spectral differences, hidden features, speaker cosine losses and speaker contrast at temperature 0.07. A frozen Mel speaker model evaluates one-step clean estimates. The long Tiny extension used a Small assistant, reset schedule and 65% Mandarin sampling. One of four Reflow batches uses real speech. Other batches alternate 2- and 4-step rollouts and penalize endpoint, temporal, spectral, variance and identity drift.

The export uses ONNX opset 17 with one external weights.bin per student. The three graph files must remain adjacent. Repeated prefix and decoder matrices share offsets. Large DiT linears use symmetric per-output-channel INT8 dequantization. Remaining weights are primarily FP16 with FP32 arithmetic. Small keeps text tensors with at most 2,048 elements in FP32. Tiny normalizes large non-DiT matrices by input-channel peaks before FP16 storage and restores their scales in FP32. The fourth graph is the shared FP16-storage vocoder.

| Graph | Inputs | Outputs |
|---|---|---|
| voice_encoder | ref, rm, stats, prefix, pm | c, style, kv, valid |
| text_duration | ids, c, style, dnoise, speed | duration, anchor, expanded |
| dit_step | z, t, expanded, c, style, kv, valid | velocity |
| vocos_tiny | mel | mag, cos, sin |

The first two graphs have fixed capacities of 512 reference frames, 384 prefix frames, 192 tokens and 1,536 acoustic frames. The last two operate at the realized length. Re-export with the pinned toolchain reproduced all nine graph and blob files byte for byte. A 48-utterance bilingual development replay per tier found zero duration differences. Quantization remains lossy. A synthetic random-Mel stress probe moved a Small duration by one frame, so the development result is a sample-specific measurement.
