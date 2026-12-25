import json
from pathlib import Path

import numpy as np
import soxr
import torch
from funasr import AutoModel
from funasr.utils.load_utils import extract_fbank
from torch.nn.functional import normalize

from neirori.models.perceptual import network
from neirori.training.backends import initialize

from .prepare import canonical, lines


class Recognizer:
    def __init__(self, root, dev):
        self.dev = dev
        self.rec = AutoModel(
            model=str(root / "seaco"),
            device="cpu",
            ncpu=5,
            disable_update=True,
            disable_pbar=True,
            trust_remote_code=False,
        )
        self.net = self.rec.model.eval()
        self.net.encoder.to(self.dev)
        self.net.decoder.to(self.dev)
        self.reader = self.rec.kwargs["frontend"]
        self.tok = self.rec.kwargs["tokenizer"]

    @torch.inference_mode()
    def infer(self, aud, counts):
        x, n = extract_fbank(
            [torch.from_numpy(a) for a in aud], data_type="sound", frontend=self.reader
        )
        enc = self.net
        h, l = enc.encode(x.to(self.dev), n.to(self.dev))
        if isinstance(h, tuple):
            h = h[0]
        hc = h.cpu()
        lc = l.cpu()
        pre, num = enc.calc_predictor(hc, lc)[:2]
        num = num.round().long().reshape(-1).clamp_min(1)
        seq = (
            enc._seaco_decode_with_ASF(
                h, l, pre.to(self.dev), num.to(self.dev), hw_list=None
            )
            .argmax(-1)
            .cpu()
        )
        _, _, alpha, peak = enc.calc_predictor_timestamp(
            hc, lc, torch.tensor(counts) + 1
        )
        result = []
        for i, k in enumerate(counts):
            toks = [
                a
                for a in seq[i, : num[i]].tolist()
                if a not in (enc.sos, enc.eos, enc.blank_id)
            ]
            hyp = "".join(self.tok.ids2tokens(toks)).replace("@@", "")
            v = alpha[i, : lc[i] * 3]
            w = peak[i, : lc[i] * 3]
            edges = (torch.where(w >= 1.0 - 1e-4)[0].numpy() - 1.5) * 20
            if len(edges) != k + 1:
                edges = (
                    np.searchsorted(v.cumsum(0).numpy(), np.arange(1, k + 2) * 0.9999)
                    - 1.5
                ) * 20
            result.append(
                dict(
                    hyp=hyp,
                    alpha=v.cpu().numpy(),
                    edges=edges.astype(int).tolist(),
                    count=len(toks),
                    pred=int(num[i]),
                )
            )
        return result


@torch.inference_mode()
def main(data, models, out, device):
    import torchaudio
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor, WavLMForXVector

    dev, rank, world = initialize(device)

    def pretrained(cls, name):
        return cls.from_pretrained(models / name, local_files_only=True).eval().to(dev)

    sv = pretrained(WavLMForXVector, "wavlm-base-plus-sv")
    eres = network()
    eres.load_state_dict(
        torch.load(
            models / "pretrained_eres2net.ckpt", weights_only=True, map_location="cpu"
        )
    )
    eres.eval().to(dev)
    rec = Recognizer(models, dev)
    w2v = pretrained(Wav2Vec2ForCTC, "wav2vec2")
    proc = Wav2Vec2Processor.from_pretrained(models / "wav2vec2", local_files_only=True)
    out.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(lines(data / "clean.jsonl")):
        if i % world != rank or r["split"] != "train":
            continue
        p = out / (r["key"] + ".npz")
        if p.exists():
            continue
        with np.load(data / (r["key"] + ".npz")) as z:
            x = soxr.resample(z["pcm"], 24000, 16000)
        x = np.clip(np.rint(x * 32768), -32768, 32767).astype("f") / 32768
        t = torch.from_numpy(x).view(1, -1)
        f = torchaudio.compliance.kaldi.fbank(
            t, num_mel_bins=80, sample_frequency=16000, dither=0
        )
        emb = normalize(eres((f - f.mean(0))[None].to(dev))).cpu().numpy()[0]
        vec = normalize(sv(t.to(dev)).embeddings).cpu().numpy()[0]
        if r["lang"] == "zh":
            meta = rec.infer([x], [len(canonical(r["text"]))])[0]
        else:
            data_in = proc(x, sampling_rate=16000, return_tensors="pt")
            scores = w2v(data_in.input_values.to(dev)).logits[0].log_softmax(-1).cpu()
            meta = dict(
                hyp=proc.decode(scores.argmax(-1)),
                log_probs=scores.numpy(),
                vocabulary=json.dumps(proc.tokenizer.get_vocab()),
            )
        tmp = p.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez(f, sv=vec, eres=emb, **meta)
        tmp.replace(p)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    for k in ("data", "models", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cpu")
    main(**vars(p.parse_args()))
