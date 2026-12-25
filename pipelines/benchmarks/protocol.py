import ast
import hashlib
import importlib.util
import string
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
import torchaudio
from torch import nn
from torch.nn import functional as F


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def official_cer(src, language):
    from jiwer import compute_measures
    from zhon.hanzi import punctuation

    # Only point this at a reviewed checkout of the official evaluation code.
    fn = next(
        n
        for n in ast.parse(src.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "process_one"
    )
    ns = dict(
        lang=language,
        compute_measures=compute_measures,
        punctuation_all=punctuation + string.punctuation,
    )
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(src), "exec"), ns)
    return ns["process_one"]


def rec(p):
    a, s = sf.read(p, dtype="float32")
    assert (
        s in (16000, 24000, 32000, 44100, 48000)
        and a.ndim == 1
        and len(a) > 1000
        and np.isfinite(a).all()
    )
    return torchaudio.transforms.Resample(s, 16000)(torch.from_numpy(a)[None])


class Upstream(nn.Module):
    """S3PRL expert.forward and layer hooks with the configuration from wavlm_large.pt.
    No remote hub call: all backbone parameters come from the verified fine-tuned SV checkpoint."""

    def __init__(self):
        super().__init__()
        from s3prl.upstream.wavlm.WavLM import WavLM, WavLMConfig

        self.cfg = WavLMConfig(
            dict(
                extractor_mode="layer_norm",
                encoder_layers=24,
                encoder_embed_dim=1024,
                encoder_ffn_embed_dim=4096,
                encoder_attention_heads=16,
                activation_fn="gelu",
                layer_norm_first=True,
                conv_bias=False,
                conv_pos=128,
                conv_pos_groups=16,
                relative_position_embedding=True,
                num_buckets=320,
                max_distance=800,
                gru_rel_pos=True,
                normalize=True,
                conv_feature_layers="[(512,10,5)] + [(512,3,2)] * 4 + [(512,2,2)] * 2",
            )
        )
        self.model = WavLM(self.cfg)
        self.model.feature_grad_mult = 0.0
        self.model.encoder.layerdrop = 0.0
        self.hidden = []
        for layer in self.model.encoder.layers:
            layer.register_forward_hook(
                lambda m, x, o: self.hidden.append(x[0].transpose(0, 1))
            )
        self.model.encoder.register_forward_hook(
            lambda m, x, o: self.hidden.append(o[0])
        )

    def forward(self, wavs):
        assert len(wavs) == 1
        padded = F.layer_norm(wavs[0], wavs[0].shape)[None]
        self.hidden.clear()
        self.model.extract_features(
            padded, padding_mask=torch.zeros_like(padded, dtype=torch.bool), mask=False
        )
        assert len(self.hidden) == 25
        return dict(hidden_states=tuple(self.hidden))


def get_sim(root):
    p = (
        root
        / "seedcode/thirdparty/UniSpeech/downstreams/speaker_verification/models/ecapa_tdnn.py"
    )
    spec = importlib.util.spec_from_file_location("ecapa_official", p)
    head = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(head)
    head.UpstreamExpert = lambda _: Upstream()
    sv = head.ECAPA_TDNN_SMALL(
        feat_dim=1024, feat_type="wavlm_large", config_path="offline"
    )
    state = torch.load(
        root / "wavlm_large_finetune.pth",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )["model"]
    assert len(state) == 711
    state.pop("loss_calculator.projection.weight")
    sv.load_state_dict(state, strict=True)
    print(
        "SV strict load 710/710 plus unused AM classifier, layers",
        len(sv.feature_weight),
    )
    return sv.eval().requires_grad_(False)


def dns_model(root):
    # Identical official ComputeScore, with bounded ONNX CPU thread pools.
    import onnxruntime as ort

    spec = importlib.util.spec_from_file_location(
        "dns_official", root / "dnsmos_local_wavscp.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    session = ort.SessionOptions()
    session.intra_op_num_threads = 2
    session.inter_op_num_threads = 1
    from types import SimpleNamespace

    m.ort = SimpleNamespace(
        InferenceSession=lambda f: ort.InferenceSession(
            str(f), sess_options=session, providers=["CPUExecutionProvider"]
        )
    )
    return m.ComputeScore(
        root / "DNSMOS/sig_bak_ovr.onnx", root / "DNSMOS/model_v8.onnx"
    )


def wav(p):
    x, sr = sf.read(p, dtype="float32", always_2d=True)
    x = x[:, 0]
    if sr != 16000:
        x = soxr.resample(x, sr, 16000, quality="HQ")
    assert len(x) > 800 and np.isfinite(x).all()
    return x
