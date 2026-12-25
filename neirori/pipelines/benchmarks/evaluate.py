"""Evaluate only locked weights. All data and metric inputs are local read-only paths."""

import argparse
import hashlib
import json
import re
import statistics
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from neirori.frontend.vocabulary import lex
from neirori.infer.runtime import session
from neirori.infer.synthesis import Synthesizer
from neirori.models.perceptual import network

GROUPS = {
    "zero_shot/zh": 500,
    "zero_shot/hard_zh": 60,
    "emotion_zeroshot/zh": 150,
    "zero_shot/en": 500,
    "zero_shot/hard_en": 64,
    "emotion_zeroshot/en": 150,
    "cross_lingual_zeroshot/to_en": 600,
    "cross_lingual_zeroshot/to_zh": 600,
}


def inside(root, rel):
    p = (root / rel).resolve(strict=True)
    if not p.is_relative_to(root.resolve()):
        raise ValueError("outside benchmark")
    return p


def records(root, suite):
    rows = []
    if suite.startswith("seed"):
        lang = suite[-2:]
        base = root / lang
        for line in (base / "meta.lst").read_text(encoding="utf8").splitlines():
            key, _, ref, text = line.strip().split("|")
            rows.append(
                (
                    key,
                    lang,
                    suite,
                    inside(base, ref),
                    text,
                    inside(base, "wavs/" + key + ".wav"),
                )
            )
        expected = {"zh": 2020, "en": 1088}[lang]
    else:
        for group, count in GROUPS.items():

            def table(name):
                seq = (
                    (root / "data" / group / name)
                    .read_text(encoding="utf8")
                    .splitlines()
                )
                items = dict(x.split(maxsplit=1) for x in seq)
                if len(items) != len(seq):
                    raise ValueError("duplicate utterance")
                return items

            refs = table("prompt_wav.scp")
            texts = table("text")
            if refs.keys() != texts.keys() or (count and len(refs) != count):
                raise ValueError(group)
            for k in refs:
                rows.append(
                    (
                        group + "/" + k,
                        group[-2:],
                        group,
                        inside(root, refs[k]),
                        texts[k],
                        None,
                    )
                )
        expected = 2624
    if len(rows) != expected or len({r[0] for r in rows}) != expected:
        raise ValueError("wrong benchmark cardinality")
    return rows


def reference(path):
    import soxr

    from neirori.audio.features import BANK, pitch_stats
    from neirori.pipelines.data_prep.clean import METER, pitch

    y, sr = sf.read(path, dtype="float32", always_2d=True)
    x = y.mean(1)
    if sr != 24000:
        x = soxr.resample(x, sr, 24000)
    x = x - x.mean()
    level = METER.integrated_loudness(x)
    x = x * min(10 ** ((-23 - level) / 20), 0.999 / max(1.0e-6, float(abs(x).max())))
    spec = torch.stft(
        torch.from_numpy(x.astype("f")),
        1024,
        256,
        window=torch.from_numpy(BANK[-1024:]),
        return_complex=True,
    )
    mel = (
        (spec.abs().T @ torch.from_numpy(BANK[:-1024]).reshape(513, 100))
        .clamp_min(1e-7)
        .log()
        .numpy()
    )
    n = min(len(mel), 512)
    j = (len(mel) - n) // 2
    f = pitch(x, len(mel))[j : j + n, 0]
    ref = np.zeros((512, 100), "f")
    ref[:n] = mel[j : j + n]
    return ref, np.arange(512)[:, None] < n, pitch_stats(f)


class Vocoder:
    def __init__(self, p):
        self.session = session(p)

    def __call__(self, mel):
        return tuple(
            map(
                torch.from_numpy,
                self.session.run(None, {"mel": mel.contiguous().cpu().numpy()}),
            )
        )


class Metrics:
    def __init__(self, root, suite, data):
        from funasr import AutoModel
        from transformers import (
            WavLMForXVector,
            WhisperForConditionalGeneration,
            WhisperProcessor,
        )

        from .protocol import dns_model, get_sim, official_cer, sha

        self.seed = suite != "cv3"
        self.asr = {}
        if suite != "seed-en":
            for name in ["seaco", "para"] if self.seed else ["seaco"]:
                self.asr[name] = AutoModel(
                    model=str(root / name),
                    device="cpu",
                    ncpu=4,
                    disable_update=True,
                    disable_pbar=True,
                    trust_remote_code=False,
                )
        self.dns = dns_model(root / "DNSMOS")
        self.eres = network()
        self.eres.load_state_dict(
            torch.load(
                root / "pretrained_eres2net.ckpt", map_location="cpu", weights_only=True
            )
        )
        self.eres.eval()
        src = root / "seedcode/run_wer.py" if self.seed else data / "utils/run_wer.py"
        self.errors = {l: official_cer(src, l) for l in ["zh", "en"]}
        if self.seed:
            from speechmos.utmos22.strong.model import UTMOS22Strong

            p = root / "utmos22_strong_step7459_v1.pt"
            if (
                sha(p)
                != "38aa51ab79e2a4e09a1449758a4b37e9cbb2e8235a49662a732d33a9ba1e9bff"
                or sha(root / "wavlm_large_finetune.pth")
                != "51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b"
            ):
                raise ValueError("unexpected evaluator weights")
            self.sim = get_sim(root)
            self.mos = UTMOS22Strong()
            self.mos.load_state_dict(
                torch.load(p, map_location="cpu", weights_only=True)
            )
            self.mos.eval()
        else:
            self.base = WavLMForXVector.from_pretrained(
                root / "wavlm-base-plus-sv", local_files_only=True
            ).eval()
        if suite != "seed-zh":
            w = root / ("whisper-large-v3" if self.seed else "whisper-large-v3-turbo")
            self.processor = WhisperProcessor.from_pretrained(w, local_files_only=True)
            self.whisper = WhisperForConditionalGeneration.from_pretrained(
                w, local_files_only=True, dtype=torch.float32
            ).eval()
            if self.seed and self.whisper.config.decoder_layers != 32:
                raise ValueError("Seed requires full Whisper large-v3")

    @lru_cache(1600)
    def embed(self, p):
        import torchaudio

        from .protocol import rec, wav

        x = torch.from_numpy(wav(p))[None]
        f = torchaudio.compliance.kaldi.fbank(
            x, num_mel_bins=80, sample_frequency=16000, dither=0
        )
        eres = self.eres((f - f.mean(0))[None])
        if self.seed:
            return eres, self.sim(rec(p))
        n = (x.size(-1) + 15999) // 16000 * 16000
        return eres, self.base(
            F.pad(x, (0, n - x.size(-1))),
            attention_mask=(torch.arange(n)[None] < x.size(-1)).long(),
        ).embeddings

    @torch.inference_mode()
    def score(self, p, ref, lang, text):
        import scipy.signal
        from rapidfuzz.distance import Levenshtein
        from transformers.models.whisper.english_normalizer import BasicTextNormalizer
        from zhconv import convert

        from .protocol import rec, wav

        e, v = self.embed(p)
        er, vr = self.embed(ref)
        out = dict(eres=float(F.cosine_similarity(e, er)))
        out["sim" if self.seed else "wavlm"] = float(F.cosine_similarity(v, vr))
        mos = self.dns(str(p), 16000, False)
        out.update({k: float(mos[k]) for k in ("OVRL", "SIG", "BAK")})
        if self.seed:
            out["utmos"] = float(self.mos(rec(p), 16000))
        if lang == "zh":
            x = rec(p)[0].numpy() if self.seed else wav(p)
            for k, m in self.asr.items():
                hyp = convert(
                    m.generate(input=x.copy(), batch_size_s=300)[0]["text"], "zh-cn"
                )
                out[k] = float(self.errors["zh"](hyp, text)[2])
        if not self.seed or lang == "en":
            x = wav(p)
            if self.seed:
                x, s = sf.read(p)
                if s != 16000:
                    x = scipy.signal.resample(x, int(len(x) * 16000 / s))
            f = self.processor(
                [x],
                sampling_rate=16000,
                return_tensors="pt",
                return_attention_mask=True,
            )
            kwargs = (
                {} if self.seed else dict(max_new_tokens=120 if lang == "zh" else 192)
            )
            hyp = self.processor.batch_decode(
                self.whisper.generate(
                    input_features=f.input_features,
                    attention_mask=f.attention_mask,
                    language=lang,
                    task="transcribe",
                    num_beams=1,
                    do_sample=False,
                    **kwargs,
                ),
                skip_special_tokens=True,
            )[0]
            if lang == "zh":
                out["whisper"] = float(
                    self.errors[lang](convert(hyp, "zh-cn"), text)[2]
                )
            elif self.seed:
                out["wer"] = float(self.errors[lang](hyp, text)[2])
            else:
                normalize = BasicTextNormalizer()
                a, b = normalize(text).split(), normalize(hyp).split()
                out.update(edits=Levenshtein.distance(a, b), words=max(1, len(a)))
                out["wer"] = out["edits"] / out["words"]
        if not np.isfinite(list(out.values())).all():
            raise ValueError("non-finite score")
        return out


def summary(rows):
    keys = set.intersection(*(set(r["scores"]) for r in rows))
    stats = {k: statistics.mean(x["scores"][k] for x in rows) for k in keys}
    if "edits" in stats:
        stats["weighted_wer"] = stats["edits"] / stats["words"]
    return dict(count=len(rows), fallback=sum(x["fallback"] for x in rows), **stats)


def main(a):
    if a.out.resolve().is_relative_to(a.data.resolve()):
        raise ValueError("read-only benchmark")
    rows = records(a.data, a.suite)
    if a.verify_only:
        print(len(rows))
        return
    if a.tier == "gt" and a.suite == "cv3":
        raise ValueError("GT calibration requires Seed")
    a.out.mkdir(parents=True, exist_ok=False)
    metrics = Metrics(a.metrics, a.suite, a.data)
    if a.tier != "gt":
        synth = Synthesizer(a.root, a.tier, "torch" if a.tier == "base" else "onnx")
        if a.tier == "base":
            voc = a.root / "vocos-tiny/neirori-v1-vocos-tiny.onnx"
            if not voc.is_file():
                voc = a.root / "models/vocos_tiny.onnx"
            synth.engine.voc = Vocoder(voc)
    results = []
    with (a.out / "scores.jsonl").open("x", encoding="utf8") as f:
        for key, lang, group, ref, text, gt in rows:
            h = hashlib.sha256(key.encode()).hexdigest()
            fallback = False
            elapsed = 0.0
            p = gt
            if a.tier != "gt":
                p = a.out / (h + ".wav")
                start = time.monotonic()
                synth.engine.prepare(*reference(ref))
                try:
                    y = synth.speak(text, seed=int(h[:8], 16) or 91027)
                except ValueError as error:
                    if "Chinese OOV" not in str(error):
                        raise
                    fallback = True
                    y = synth.speak(
                        re.sub(
                            r"[\u3400-\u4dbf\u4e00-\u9fff]",
                            lambda m: m[0] if m[0] in lex["words"] else ",",
                            text,
                        ),
                        seed=int(h[:8], 16) or 91027,
                    )
                sf.write(
                    p,
                    np.clip(
                        np.floor(y.astype("f8") * 32768 + 0.5), -32768, 32767
                    ).astype("int16"),
                    24000,
                )
                elapsed = time.monotonic() - start
            result = dict(
                id=h,
                group=group,
                prompt=hashlib.sha256(ref.read_bytes()).hexdigest(),
                fallback=fallback,
                seconds=elapsed,
                scores=metrics.score(p, ref, lang, text),
            )
            results.append(result)
            f.write(json.dumps(result) + "\n")
            f.flush()
    sets = {
        g: [x for x in results if x["group"] == g]
        for g in {x["group"] for x in results}
    }
    if a.suite == "cv3":
        for lang in ("en", "zh"):
            sets[lang] = [
                x
                for x in results
                if not x["group"].startswith("cross") and x["group"].endswith(lang)
            ]
    (a.out / "summary.json").write_text(
        json.dumps({g: summary(v) for g, v in sets.items()}, indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=["seed-zh", "seed-en", "cv3"])
    parser.add_argument("tier", choices=["gt", "base", "small", "tiny"])
    for k in ["data", "metrics", "out"]:
        parser.add_argument("--" + k, required=True, type=Path)
    parser.add_argument("--root", default=Path("hf_release"), type=Path)
    parser.add_argument("--verify-only", action="store_true")
    main(parser.parse_args())
