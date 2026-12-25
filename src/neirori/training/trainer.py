"""Single-process or torchrun training. All external model pointers are explicit."""

import argparse
from pathlib import Path

import torch
import yaml

from ..infer.synthesis import load_acoustic
from ..models.acoustic import Compact, Teacher
from ..models.perceptual import MelERes2Net
from .backends import initialize, schedule, wrap
from .cache import Cache, identity
from .data import Batches
from .distiller import heads, mentor, prune
from .reflow import Rollout, trajectory


def restore(path, training=True):
    if path.suffix == ".safetensors":
        model = load_acoustic(path)
        return heads(model) if training else model
    state = torch.load(path, map_location="cpu", weights_only=True)
    m = (
        Teacher()
        if state["tier"] == "base"
        else heads(Compact(state["tier"], state["plan"]))
    )
    m.load_state_dict(state["ema"])
    return m


def run(args):
    cfg = yaml.safe_load(args.config.read_text())
    device, rank, world = initialize(args.device)
    settings = cfg[args.stage]
    torch.manual_seed(cfg["seed"])
    tier = cfg["tier"]
    distill = tier != "base"
    roll = args.stage == "B"
    if roll and not args.init:
        raise ValueError("Reflow requires the stage A checkpoint")
    if distill and not args.base:
        raise ValueError("Provide a Base checkpoint")
    teacher = restore(args.base, False) if distill else None
    if args.init:
        net = restore(args.init)
    elif distill:
        net = prune(teacher, tier)
    else:
        net = Teacher()
    if getattr(net, "tier", "base") != tier:
        raise ValueError("tier mismatch")
    if roll:
        net.__class__ = Rollout
    amp = args.bf16
    net.train().to(device).configure(amp)
    if distill:
        guide = (
            restore(args.assistant, False) if args.assistant and not roll else teacher
        )
        guide.to(device).configure(amp)
        mentor(net, guide)
    net.per_stride = min(args.batch, cfg.get("perceptual_stride", 1))
    loss_net = MelERes2Net()
    ck = torch.load(args.perceptual, weights_only=True, map_location="cpu")
    loss_net.load_state_dict(ck.get("ema", ck))
    net.set_teacher(loss_net.soften().eval().requires_grad_(False).to(device))
    model = wrap(net, device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=settings["lr"], betas=(0.9, 0.98), weight_decay=0.01
    )
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    start = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (
            ck["config"] != cfg
            or ck["stage"] != args.stage
            or ck["world"] != world
            or ck["batch"] != args.batch
        ):
            raise ValueError("resume configuration changed")
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
        ema = {k: w.to(device) for k, w in ck["ema"].items()}
    sampler = Batches(args.data, args.batch, cfg["seed"], rank, world, settings["zh"])
    args.out.mkdir(parents=True, exist_ok=True)
    cache = None
    if roll and args.cache:
        cache = Cache(
            args.cache,
            identity(args.data, args.base, [cfg, args.batch, world]),
            max(1, 99840 // (args.batch * world)),
            rank,
        )
    for step in range(start + 1, settings["steps"] + 1):
        seed = cfg["seed"] + step * world + rank
        torch.manual_seed(seed)
        index = cache.step(step) if cache and step % 4 else step
        b = {k: x.to(device) for k, x in sampler(index).items()}
        if roll and step % 4:
            if cache:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(cfg["seed"] + index * world + rank)
                    b = cache.batch(step, teacher, b)
                torch.manual_seed(seed)
                b["time"] = torch.rand_like(b["time"])
            else:
                b = trajectory(teacher, b)
        lr = schedule(
            step,
            settings["steps"],
            settings["lr"],
            settings["tail"],
            settings["warmup"],
            settings["hold"],
        )
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss = model(b, step)["loss"]
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 2.0, error_if_nonfinite=True
        )
        opt.step()
        with torch.no_grad():
            for key, x in net.state_dict().items():
                ema[key].lerp_(x, max(0.001, 9 / (step + 10)))
        if rank == 0 and (step % 50 == 0 or step == 1):
            print(step, float(loss.detach()), lr, float(grad), flush=True)
        if rank == 0 and (step % cfg["save_every"] == 0 or step == settings["steps"]):
            p = args.out / f"{tier}-{args.stage}-{step:08d}.pt"
            if p.exists():
                raise FileExistsError(p)
            tmp = p.with_suffix(".part")
            torch.save(
                dict(
                    net=net.state_dict(),
                    ema=ema,
                    opt=opt.state_dict(),
                    step=step,
                    tier=tier,
                    stage=args.stage,
                    config=cfg,
                    world=world,
                    batch=args.batch,
                    plan=getattr(net, "plan", None),
                ),
                tmp,
            )
            tmp.replace(p)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in (
        "config",
        "data",
        "out",
        "perceptual",
        "base",
        "assistant",
        "init",
        "resume",
    ):
        p.add_argument(
            "--" + k, type=Path, required=k in ("config", "data", "out", "perceptual")
        )
    p.add_argument("--stage", choices=["A", "B"], default="A")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--device", choices=["cpu", "npu", "cuda"], default="cpu")
    p.add_argument("--cache", type=Path)
    p.add_argument("--bf16", action="store_true")
    run(p.parse_args())
