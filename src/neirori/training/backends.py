"""One process per device under torchrun. Single-process CPU is supported."""

import os

import torch
import torch.distributed as dist


def initialize(kind="cpu"):
    rank = int(os.getenv("LOCAL_RANK", "0"))
    if kind == "npu":
        import torch_npu  # noqa: F401

        torch.npu.set_device(rank)
        torch.npu.conv.allow_hf32 = False
        torch.npu.matmul.allow_hf32 = False
    elif kind == "cuda":
        torch.cuda.set_device(rank)
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        dist.init_process_group({"cuda": "nccl", "npu": "hccl", "cpu": "gloo"}[kind])
    device = torch.device(kind, rank) if kind != "cpu" else torch.device("cpu")
    return (
        device,
        dist.get_rank() if dist.is_initialized() else 0,
        dist.get_world_size() if dist.is_initialized() else 1,
    )


def wrap(net, device):
    if not dist.is_initialized():
        return net
    return torch.nn.parallel.DistributedDataParallel(
        net,
        device_ids=None if device.type == "cpu" else [device.index],
        broadcast_buffers=False,
        find_unused_parameters=True,
    )


def schedule(step, total, peak, tail, warmup=500, hold=500):
    import math

    if step < warmup:
        return peak * step / max(1, warmup)
    if step <= hold:
        return peak
    return tail + (peak - tail) * 0.5 * (
        1 + math.cos(math.pi * (step - hold) / max(1, total - hold))
    )
