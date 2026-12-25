import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
import torch
from onnx import TensorProto as T
from onnx import external_data_helper as ext
from onnx import helper as h
from onnx import numpy_helper as nh
from safetensors.torch import load_file

from ..frontend import encode
from ..infer.runtime import digest as sha
from ..infer.runtime import session
from ..infer.synthesis import load_acoustic
from ..models.vocos_tiny import Tiny
from .graphs import graph_set


def probe():
    g = torch.Generator().manual_seed(681)
    ids = encode("在海边散步。A quiet morning.")
    return dict(
        ref=torch.randn(1, 512, 100, generator=g) - 5,
        rm=(torch.arange(512) < 430)[None, :, None],
        stats=torch.tensor([[0.1, 0.2]]),
        ids=torch.tensor([ids + [0] * (192 - len(ids))]),
        dnoise=torch.randn(1, 192, generator=g),
        speed=torch.ones(1, 1),
        noise=torch.randn(1, 1536, 100, generator=g),
        time=torch.zeros(1, 1, 1),
    )


original_chunk = torch.Tensor.chunk


def fixed_heads(x, chunks, dim=0):
    # All channel widths are fixed by the pruning plan. Keep time dynamic.
    if dim in (-1, x.ndim - 1) and int(x.size(-1)) % chunks == 0:
        return torch.split(x, [int(x.size(-1)) // chunks] * chunks, dim=dim)
    return original_chunk(x, chunks, dim)


def pack(src, dst, mode, fp, seen, allowed, scale_inputs):
    model = onnx.load(str(src))
    added = []
    initial = []

    def emit(name, value):
        init = nh.from_array(np.ascontiguousarray(value), name)
        if value.nbytes >= 128:
            raw = init.raw_data
            tag = hashlib.sha256(raw).digest()
            if tag not in seen:
                fp.write(bytes((-fp.tell()) % 16))
                seen[tag] = fp.tell()
                fp.write(raw)
            ext.set_external_data(
                init, "weights.bin", offset=seen[tag], length=len(raw)
            )
            init.ClearField("raw_data")
        initial.append(init)

    for ini in model.graph.initializer:
        k = ini.name
        w = nh.to_array(ini)
        if (
            ini.data_type != T.FLOAT
            or w.size < 128
            or mode == "fp32"
            or (not scale_inputs and src.stem == "text_duration" and w.size <= 2048)
        ):
            if w.ndim > 0:
                emit(k, w)
            else:
                initial.append(ini)
            continue
        if w.ndim == 2 and hashlib.sha256(w.tobytes()).digest() in allowed:
            axis = 1 if w.ndim == 2 and "emb.weight" not in k else 0
            red = tuple(i for i in range(w.ndim) if i != axis)
            scale = np.maximum(np.max(np.abs(w), axis=red, keepdims=True) / 127, 1.0e-9)
            q = np.rint(w / scale).clip(-127, 127).astype(np.int8)
            emit(k + ".q", q)
            emit(k + ".scale", scale.ravel().astype("f"))
            emit(k + ".zero", np.zeros(scale.size, dtype="i1"))
            added.append(
                h.make_node(
                    "DequantizeLinear",
                    [k + ".q", k + ".scale", k + ".zero"],
                    [k],
                    axis=axis,
                )
            )
        else:
            if scale_inputs and w.ndim in (2, 3) and w.size >= 4096 and k != "tri":
                axis = 1 if w.ndim == 3 or k.endswith(".weight") else 0
                scale = np.maximum(
                    np.abs(w).max(
                        axis=tuple(j for j in range(w.ndim) if j != axis), keepdims=True
                    ),
                    np.float32(1e-9),
                )
                emit(k + ".fp16", (w / scale).astype("<f2"))
                emit(k + ".r", scale.astype("f"))
                added.append(
                    h.make_node("Cast", [k + ".fp16"], [k + ".expanded"], to=T.FLOAT)
                )
                added.append(h.make_node("Mul", [k + ".expanded", k + ".r"], [k]))
                continue
            emit(k + ".fp16", w.astype("<f2"))
            added.append(h.make_node("Cast", [k + ".fp16"], [k], to=T.FLOAT))
    nodes = added
    for node in model.graph.node:
        if (
            node.op_type == "Constant"
            and len(node.attribute) == 1
            and len(node.attribute[0].t.raw_data) > 8192
        ):
            emit(node.output[0], nh.to_array(node.attribute[0].t))
        else:
            nodes.append(node)
    model.graph.ClearField("node")
    model.graph.node.extend(nodes)
    model.graph.ClearField("initializer")
    model.graph.initializer.extend(initial)
    dst.write_bytes(model.SerializeToString())


def precision(path, target):
    # FP16 storage and no reduced precision in phase/exp/oscillator math.
    model = onnx.load(str(path))
    pre = []
    for init in model.graph.initializer:
        if init.data_type != T.FLOAT:
            continue
        name = init.name
        v = nh.to_array(init).astype(np.float16)
        init.CopyFrom(nh.from_array(v, name + "_packed"))
        pre.append(h.make_node("Cast", [init.name], [name], to=T.FLOAT))
    nodes = pre + list(model.graph.node)
    model.graph.ClearField("node")
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(target))


def weightids(p):
    m = onnx.load(str(p))
    linear = {v.input[1] for v in m.graph.node if v.op_type in ("MatMul", "Gemm")}
    return {
        hashlib.sha256(i.raw_data).digest(): nh.to_array(i).size
        for i in m.graph.initializer
        if i.name in linear and len(i.dims) == 2 and nh.to_array(i).size >= 4096
    }


def size(p):
    return sum(x.stat().st_size for x in p.iterdir() if x.suffix in (".onnx", ".bin"))


def compact_symbols(path):
    """Rename private SSA symbols, preserving every public tensor and payload byte."""
    model = onnx.load(str(path), load_external_data=False)
    g = model.graph
    if (
        model.functions
        or g.sparse_initializer
        or any(a.type in (5, 10) for n in g.node for a in n.attribute)
    ):
        return
    public = {v.name for v in [*g.input, *g.output]} | {""}
    mapping = {s: s for s in public}

    def key(name):
        if name not in mapping:
            new = "v%x" % len(mapping)
            assert new not in public
            mapping[name] = new
        return mapping[name]

    for t in [*g.initializer, *g.value_info]:
        t.name = key(t.name)
    for n in g.node:
        n.ClearField("name")
        for fields in [n.input, n.output]:
            for i in range(len(fields)):
                fields[i] = key(fields[i])
    path.write_bytes(model.SerializeToString())


@torch.inference_mode()
def bundle(net, dest):
    dest.mkdir(exist_ok=True, parents=True)
    b = probe()
    graphs = graph_set(net, b)
    fp = dest / "fp32"
    fp.mkdir(exist_ok=True)
    for name, m, args, ins, outs, axes in graphs:
        path = fp / (name + ".onnx")
        with patch.object(torch.Tensor, "chunk", fixed_heads):
            torch.onnx.export(
                m.eval(),
                args,
                str(path),
                input_names=ins,
                output_names=outs,
                dynamic_axes=axes,
                opset_version=17,
                dynamo=False,
            )
        onnx.checker.check_model(str(path))
    dit = weightids(fp / "dit_step.onnx")
    voice = weightids(fp / "voice_encoder.onnx")
    common = voice.keys() & dit.keys()
    p = dest / "shared"
    p.mkdir(exist_ok=True)
    seen = {}
    breakdown = {}
    with (p / "weights.bin").open("wb") as w:
        for graph, allowed in [
            ("voice_encoder", common),
            ("text_duration", set()),
            ("dit_step", set(dit)),
        ]:
            path = graph + ".onnx"
            pre = w.tell()
            pack(fp / path, p / path, "mixed", w, seen, allowed, net.tier == "tiny")
            compact_symbols(p / path)
            breakdown[graph] = w.tell() - pre
    stats = dict(
        fp32=size(fp),
        acoustic_bytes=size(p),
        shared_int8=sum(dit[k] for k in common),
        breakdown=breakdown,
    )
    stats["isolated"] = {}
    for name, m, args, ins, outs, axes in graphs:
        path = p / (name + ".onnx")
        onnx.checker.check_model(str(path))
        feed = {k: t.detach().cpu().numpy() for k, t in zip(ins, args)}
        output = session(path).run(None, feed)
        ref = m(*args)
        if not isinstance(ref, tuple):
            ref = (ref,)
        for k, pred, tensor in zip(outs, output, ref):
            t = tensor.numpy().astype("f")
            e = pred.astype("f") - t
            assert np.isfinite(e).all()
            stats["isolated"][k] = dict(
                rel=float(np.linalg.norm(e) / max(np.linalg.norm(t), 1e-8)),
                max=float(np.max(np.abs(e))),
            )
    print(net.tier, stats, flush=True)
    stats["files"] = {
        x.name: dict(bytes=x.stat().st_size, sha256=sha(x))
        for x in p.iterdir()
        if x.suffix in (".onnx", ".bin")
    }
    return stats


@torch.inference_mode()
def voc_export(ckpt, dest):
    dest.mkdir(exist_ok=True, parents=True)
    m = Tiny().eval()
    m.load_state_dict(load_file(str(ckpt)))
    x = torch.randn(1, 100, 160) - 5.0
    fp = dest / "voc_fp32.onnx"
    half = dest / "vocos_tiny.onnx"
    torch.onnx.export(
        m,
        (x,),
        str(fp),
        input_names=["mel"],
        output_names=["mag", "cos", "sin"],
        dynamic_axes={
            "mel": {2: "frames"},
            **{k: {1: "frames"} for k in ["mag", "cos", "sin"]},
        },
        opset_version=17,
        dynamo=False,
    )
    precision(fp, half)
    o = session(half).run(None, {"mel": x.numpy()})
    assert len(o) == 3 and all(np.isfinite(a).all() for a in o)
    return dict(sha=sha(half), bytes=half.stat().st_size)


def verify_duration(net, directory, voices, texts):
    from ..audio.features import read_audio, reference
    from ..infer.runtime import Runtime, noise
    from ..infer.synthesis import TorchRuntime

    runtime = Runtime(directory, net.tier, dict(steps=4, tau=0.5))
    original = TorchRuntime.__new__(TorchRuntime)
    original.device = "cpu"
    original.net = net
    original.voc = Tiny().eval()
    differences = 0
    count = 0
    for i, (path, text) in enumerate(zip(voices, texts, strict=True)):
        ids = encode(text)
        ref = reference(read_audio(path))

        def duration(engine):
            engine.prepare(*ref)
            return engine.run(ids, noise(192, 31000 + i, 1.0), 45, 4, 0.5)[1]

        differences += int(np.count_nonzero(duration(original) != duration(runtime)))
        count += len(ids)
    if not count or differences:
        raise ValueError(f"{differences} duration differences over {count} tokens")
    return count


if __name__ == "__main__":
    import shutil
    from argparse import ArgumentParser

    cli = ArgumentParser()
    cli.add_argument("--root", type=Path, default=Path("hf_release"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    dest = args.out
    dest.mkdir(parents=True, exist_ok=False)
    voc_export(args.root / "Neirori-Vocos-Tiny-V1/model.safetensors", dest)
    for tier in ["small", "tiny"]:
        net = load_acoustic(args.root / f"Neirori-V1-{tier.title()}/model.safetensors")
        stats = bundle(net, dest / (tier + "-export"))
        p = dest / tier
        shutil.copytree(dest / (tier + "-export") / "shared", p)
        meta = dict(
            tier=tier,
            width=net.d,
            steps=4,
            temperature=0.4 if tier == "tiny" else 0.5,
            files=stats["files"],
        )
        (p / "model.json").write_text(json.dumps(meta, indent=2))
        print(
            "Matched phones",
            verify_duration(
                net,
                dest,
                [Path(__file__).resolve().parents[1] / "studio/public/presets/lan.wav"],
                ["今天天气很好，我们一起去公园散步吧。"],
            ),
        )
