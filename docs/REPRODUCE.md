# Reproduce the release workflow

Run commands at the repository root. [Pixi](https://pixi.sh/) manages Python, PyTorch, ONNX Runtime, Node and pnpm. The default and web environments are independent. The training environments assume a compatible CUDA or Ascend runtime and drivers supplied by the host. The NPU feature is Linux-only. CPU works for correctness tests. Use a new output directory for each independent run.

## What is distributed

The public checkpoints contain inference weights. They omit optimizer state, loss heads, private recordings, precomputed feature shards and teacher trajectories. Replaying a published model and retraining from the public recipes are different operations. Training uses a new order if the manifest, number of workers or generated trajectories change. These scripts expose the original computations in portable modules. They do not promise to reconstruct the original training run bit for bit.

Place the unpacked Hub snapshots under `hf_release/` without renaming them. Base needs `Neirori-V1-Base/model.safetensors`. The students need `Neirori-V1-Small/` and `Neirori-V1-Tiny/` with `model.safetensors` and `onnx/` under each. Supply both `model.safetensors` and `vocos_tiny.onnx` under `Neirori-Vocos-Tiny-V1/`. The browser-only release is a separate `browser/` tree. Verify each manifest before use.

```sh
pixi run build-web
pixi run test
pixi run -e web test-web
pixi run audit
```

The release integration tests require these files. Without the release tree, Python skips the waveform cases. The web tests require installed Google Chrome. The Python and JS suites independently encode 201,089 dictionary entries and probes, with an identical digest of the complete sequence of token IDs. DSP tests use two authorized voice presets and deterministic noise. The browser test uses Chrome's simulated capture device. It exercises the real MediaRecorder and IndexedDB APIs.

## Data preparation

Use only licensed training sources and globally unique speaker IDs. For a corpus without IDs, first cluster speaker embeddings and audit the resulting groups. Keep each identity in exactly one split across corpora and languages. Check source permissions and duplicates before generating the manifest. Benchmark directories, prompt audio, generated benchmark audio and test text must stay outside the training tree.

The manifest is UTF-8 JSON Lines. Each row has `audio` relative to the manifest, a stable `id` within its corpus, `speaker`, `lang` (zh or en), `split` (train, valid, dev or test), `corpus` and `text`. Approved corpus labels are `aishell3`, `libritts-r`, `emilia-zh`, `emilia-yodas-zh` and `emilia-en`. An optional `mos` field enables quality filtering. Long recordings can include a time-ordered `words` list of objects with `start` and `end` times in seconds and `text`.

```sh
pixi run -e eval prepare clean data/source.jsonl data/corpus
pixi run -e eval annotate data/corpus metrics data/labels --device cpu
pixi run -e eval prepare pair data/labels data/corpus
```

The first pass decodes mono audio, trims edges, rejects clipping, long silence and poor noise floors, normalizes to −23 LUFS, and stores 24 kHz audio, 100 Mel bands, F0 and energy. The second pass annotates only training rows. It uses SeACo CIF for Mandarin and CTC emissions from [wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h) for English. Within each supplied speaker ID, cosine clustering of WavLM vectors separates likely outliers. Centroid thresholds are .78 for AISHELL-3 and .86 otherwise. The search considers up to 64 nearest candidates and requires a cosine of at least .80. The pairing pass requires canonical transcript agreement, valid frame coverage, finite speaker vectors and a different utterance of the same speaker. English phone durations are derived from character alignment. Chinese initials split within character windows. These are estimated boundaries. Speaker and audio hashes are checked across splits. Global identities must already be disambiguated by the manifest author.

Annotation needs `metrics/seaco`, `metrics/wav2vec2`, `metrics/wavlm-base-plus-sv` and `metrics/pretrained_eres2net.ckpt`. Make the [3D-Speaker](https://github.com/modelscope/3D-Speaker) checkout importable as `speakerlab` in annotation, training and evaluation environments. Use a reviewed version matching the 80-band, 192-dimensional ERes2Net checkpoint. Third-party source trees and scoring networks are intentionally not vendored. Keep them in a separate local tools directory on PYTHONPATH with their upstream dependencies installed.

## Training

```sh
pixi run python -m neirori.training.perceptual data/corpus runs/mel --speaker metrics/pretrained_eres2net.ckpt --device cpu
pixi run train --config neirori/configs/train/base_bilingual.yaml --data data/corpus --out runs/base --perceptual runs/mel/mel-015000.pt --device cpu --batch 1
```

Use `--init` with a compatible acoustic checkpoint to warm-start. A new optimizer and EMA are created. Omit it for random initialization or teacher-guided student pruning. To restore optimizer, EMA and schedule, use `--resume` with the same configuration, teacher inputs, batch size, stage and worker count. For distributed training substitute `pixi run -e train-cuda torchrun --standalone --nproc-per-node=2 -m neirori.training.trainer` for `pixi run train` and pass `--device cuda --bf16` in place of the CPU device. Use `train-npu` and `--device npu` on a compatible Ascend host. Batch size is per process. Only use devices allocated to you.

The released Base continued the original Mandarin model for 28,000 bilingual steps. Small used 15,000 recovery steps and 5,000 Reflow steps. The final Tiny started from the 15,000-step recovery checkpoint, received another 40,000 recovery steps with Small as assistant and 65% Mandarin sampling, then 8,000 Reflow steps. Its original 5,000-step Reflow branch is the early result in the benchmark table.

```sh
pixi run train --config neirori/configs/train/distill_small.yaml --data data/corpus --out runs/small-a --perceptual runs/mel/mel-015000.pt --base hf_release/Neirori-V1-Base/model.safetensors --stage A --batch 1
pixi run train --config neirori/configs/train/distill_small.yaml --data data/corpus --out runs/small-b --perceptual runs/mel/mel-015000.pt --base hf_release/Neirori-V1-Base/model.safetensors --stage B --init runs/small-a/small-A-00015000.pt --cache runs/trajectories --batch 1
```

For Tiny change the first recipe to `pretrain_tiny.yaml`. Then use `distill_tiny.yaml` stage A with `--init` pointing to the initial Tiny A checkpoint and `--assistant` pointing to the Small A checkpoint. Use the extended Tiny A checkpoint for stage B. Keep Base as the 16-step trajectory teacher. The optional cache stores up to about 99,840 endpoint pairs keyed to the dataset, worker and teacher. Regenerate after changing any input features. Every fourth batch is real speech. The others alternate two and four differentiable steps. The portable sampler matches the mixture in expectation, without a minimum number of unique clusters per replay pool.

```sh
pixi run -e train-cuda python -m neirori.training.vocoder_gan --device cuda --data data/corpus --vocoder hf_release/Neirori-Vocos-Tiny-V1/model.safetensors --speaker metrics/pretrained_eres2net.ckpt --out runs/voc
pixi run python -m neirori.export.weights runs/small-b/small-B-00005000.pt runs/model.safetensors small
pixi run export-onnx --root hf_release --out runs/graphs
```

The GAN entry point fine-tunes a compact decoder. Its discriminators are used only during training. The released vocoder was selected at step 2,000. The checkpoint converter accepts `base`, `small`, `tiny` or `voc`. For a new export assemble all model folders under a fresh root first. The browser exporter checks a reference utterance. Call `verify_duration` with a larger independent development list before a release. The benchmark corpora are never calibration inputs.

## Frozen evaluation

Acquire and verify the corpora independently under their own licenses. Keep test inputs read-only. The Seed tree should contain `zh/meta.lst` and `en/meta.lst`, prompt paths relative to the language and target files under `wavs/`. Obtain the [target recording archive](https://huggingface.co/datasets/hhqx/seedtts_testset/tree/9537716e9ed3f144f40d7e29075e2bdfe894ade3) and [official scoring code](https://github.com/BytedanceSpeech/seed-tts-eval/tree/752f4297f090c46bb1a55a1f7439e5944ddefe8d). For [CV3-Eval](https://github.com/FunAudioLLM/CV3-Eval), keep the upstream data and utils directories with the original prompt path structure.

Supply a local `metrics/` directory. Review the external Python code before scoring. The runner imports the upstream ECAPA head and DNSMOS implementation and evaluates the official text normalization function.

| Path under metrics | Required resource |
|---|---|
| seedcode/ | Pinned Seed checkout including run_wer.py and thirdparty/UniSpeech |
| para/ | [Plain Paraformer](https://modelscope.cn/models/iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch), revision 6059253cbfda9ea43d6c6f198d38854f09adb298 |
| seaco/ | [SeACo-Paraformer](https://modelscope.cn/models/iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch) |
| wavlm_large_finetune.pth | [WavLM-Large SV checkpoint](https://huggingface.co/bezzam/wavlm_large_finetune_seed_tts_eval/tree/f127f699a44abb1c6e05f03522bd1b8c48be3184) with the [S3PRL backbone](https://github.com/s3prl/s3prl/tree/ec8064b5889f81ca460fbe2c094ce576a6f120b7/s3prl/upstream/wavlm) |
| utmos22_strong_step7459_v1.pt | [UTMOS22 Strong](https://huggingface.co/k2-fsa/TTS_eval_models/commit/64e06a06a69b4d05cd744e5f8f9ea4faf7e8ee1a) with [SpeechMOS](https://github.com/tarepan/SpeechMOS/tree/ed25eacbfa42b99156c36ebec67a733b5dbb9b79) |
| DNSMOS/ | Upstream dnsmos_local_wavscp.py beside a DNSMOS subfolder containing sig_bak_ovr.onnx and model_v8.onnx |
| pretrained_eres2net.ckpt | 3D-Speaker ERes2Net, 192 features |
| whisper-large-v3/ | Full 32-layer Whisper for Seed English |
| whisper-large-v3-turbo/ and wavlm-base-plus-sv/ | CV3 only for evaluation |

Make the pinned S3PRL and SpeechMOS source trees importable alongside speakerlab. The Seed runner checks the full SHA-256 of both SV and UTMOS files and loads the SV network strictly, excluding the training-only classification projection. Do not substitute WavLM Base for Seed SIM-o.

```sh
pixi run -e eval benchmark seed-zh gt --data data/seed --metrics metrics --out runs/verify --verify-only
pixi run -e eval benchmark seed-zh gt --data data/seed --metrics metrics --out runs/gt-zh
pixi run -e eval benchmark seed-en gt --data data/seed --metrics metrics --out runs/gt-en
pixi run -e eval benchmark seed-zh small --data data/seed --metrics metrics --out runs/zh-small
pixi run -e eval benchmark seed-zh tiny --data data/seed --metrics metrics --out runs/zh-tiny
pixi run -e eval benchmark cv3 tiny --data data/cv3 --metrics metrics --out runs/cv3-tiny
pixi run python -m neirori.pipelines.benchmarks.bootstrap runs/zh-tiny/scores.jsonl runs/zh-small/scores.jsonl
```

Repeat the Seed command with `base`, `small` and `tiny` for both languages, then repeat CV3 for Small. Each run writes a new directory. The verification pass enforces expected row counts, unique keys and in-tree audio paths. Record the exact evaluator and model revisions with the results. Compare the ground-truth rows before interpreting model scores. The runner emits rates as fractions. Multiply by 100 for percentages. Keep generated evaluation audio and per-item records private.
