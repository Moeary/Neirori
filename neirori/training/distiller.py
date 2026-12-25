import torch
from torch import nn

from ..models.acoustic import Compact


def heads(net):
    dev = net.emb.weight.device
    net.voice.distill = nn.Linear(256, 512, device=dev)
    net.voice.distill_eres = nn.Linear(256, 192, device=dev)
    return net


def prune(base, tier):
    # Training checkpoints already contain these heads. A public release omits them.
    if isinstance(base.voice.distill, nn.Identity):
        heads(base)
    return Compact.prune(base, tier).init_new(base)


def mentor(net, assistant):
    assistant.eval().requires_grad_(False)
    object.__setattr__(net, "mentor", assistant)
    channels = getattr(assistant, "plan", {}).get("index", range(assistant.d))
    mapping = {v: i for i, v in enumerate(channels)}
    pairs = [(i, mapping[k]) for i, k in enumerate(net.plan["index"]) if k in mapping]
    if len(pairs) < 24:
        raise ValueError("no shared feature basis")
    for k, values in zip(["s_ix", "m_ix"], zip(*pairs)):
        net.register_buffer(
            k,
            torch.tensor(values, dtype=torch.long, device=net.emb.weight.device),
            persistent=False,
        )
    return net


@torch.no_grad()
def calibrate(layer, features, target, ridge=1e-3):
    x = features.flatten(0, -2).double().cpu()
    y = target.flatten(0, -2).double().cpu()
    x = torch.cat([x, torch.ones_like(x[:, :1])], 1)
    w = torch.linalg.solve(
        x.T @ x + ridge * torch.eye(x.shape[1], dtype=x.dtype), x.T @ y
    )
    layer.weight.copy_(w[:-1].T)
    layer.bias.copy_(w[-1])
