"""Mel-only speaker perception. No speaker labels or evaluation waveforms at inference."""

import torch
from torch import nn
from torch.nn import functional as F


def network():
    from speakerlab.models.eres2net.ERes2Net import ERes2Net

    return ERes2Net(feat_dim=80, embedding_size=192)


class FrequencyReadout(nn.Module):
    # Retain a learned low-dimensional frequency basis for each pooling statistic.
    def __init__(self, src, initialize):
        super().__init__()
        self.basis = nn.Parameter(torch.zeros(2, 10, 6))
        self.output = nn.Linear(2 * 512 * 6, 192)
        if initialize:
            with torch.no_grad():
                w = (
                    src.weight.reshape(192, 2, 512, 10)
                    .permute(1, 0, 2, 3)
                    .reshape(2, -1, 10)
                )
                q = torch.linalg.eigh(w.transpose(1, 2) @ w).eigenvectors[:, :, -6:]
                self.basis.copy_(q)
                self.output.weight.copy_(
                    (w @ q).reshape(2, 192, -1).transpose(0, 1).reshape(192, -1)
                )
                self.output.bias.copy_(src.bias)

    def forward(self, x):
        z = x.reshape(-1, 2, 512, 10).permute(1, 0, 2, 3)
        return self.output(
            (z.reshape(2, -1, 10) @ self.basis)
            .reshape(2, -1, 512, 6)
            .transpose(0, 1)
            .flatten(1)
        )


def reduce_conv(conv, ri, ro, initialize):
    cin, cout = conv.in_channels, conv.out_channels
    module = nn.Sequential(
        nn.Conv2d(cin, ri, 1, bias=False),
        nn.Conv2d(ri, ro, 3, 2, 1, bias=False),
        nn.Conv2d(ro, cout, 1, bias=False),
    )
    if initialize:
        with torch.no_grad():
            w = conv.weight

            def basis(x, r):
                y = x.flatten(1)
                return torch.linalg.eigh(y @ y.T).eigenvectors[:, -r:]

            pi = basis(w.transpose(0, 1), ri)
            po = basis(w, ro)
            module[0].weight.copy_(pi.T[:, :, None, None])
            module[2].weight.copy_(po[:, :, None, None])
            module[1].weight.copy_(torch.einsum("oiwh,oa,ib->abwh", w, po, pi))
    return module


class SoftClip(nn.Module):
    """Smooth [0,20] transition in the gradient path, including teacher inference."""

    def forward(self, x):
        return F.softplus(x, beta=24.0) - F.softplus(x - 20.0, beta=24.0)


class MelERes2Net(nn.Module):
    def __init__(self, initialize=False, compact=True, speaker=None):
        super().__init__()
        self.net = network()
        if speaker is not None:
            self.net.load_state_dict(
                torch.load(speaker, map_location="cpu", weights_only=True), strict=True
            )
        reduce = bool(initialize) or speaker is not None
        self.compact = compact
        self.smooth = False
        self.proj = nn.Linear(100, 80, bias=False)
        self.adapt = nn.Sequential(
            nn.Conv1d(100, 96, 3, padding=1), nn.SiLU(), nn.Conv1d(96, 80, 3, padding=1)
        )
        nn.init.zeros_(self.adapt[-1].weight)
        nn.init.zeros_(self.adapt[-1].bias)
        if initialize:
            w = torch.load(initialize, map_location="cpu", weights_only=True)
            self.proj.weight.data.copy_(1.27 * w.T)
        if compact:
            self.net.layer2_downsample = reduce_conv(
                self.net.layer2_downsample, 80, 96, reduce
            )
            self.net.layer3_downsample = reduce_conv(
                self.net.layer3_downsample, 160, 192, reduce
            )
            self.net.seg_1 = FrequencyReadout(self.net.seg_1, reduce)
        self.requires_grad_(True)
        # Fixed population statistics, learn affine parameters.
        self.eval()

    def soften(self):
        self.smooth = True
        for layer in (
            self.net.layer1,
            self.net.layer2,
            self.net.layer3,
            self.net.layer4,
        ):
            for block in layer:
                block.relu = SoftClip()
        return self

    def fbank(self, mel, mask):
        n = mel.size(1)
        # Resample centers at t*10 ms+12.47 ms with the Vocos hop 256/24000 s.
        l = (n - 1) * 16 // 15 - 1
        p = (
            torch.arange(l, device=mel.device, dtype=torch.float32) * 0.9375
            + 1.1689453125
        ).clamp(max=n - 1)
        lo = p.long()
        r = (p - lo).reshape(1, -1, 1)
        z = (
            mel.index_select(1, lo) * (1 - r)
            + mel.index_select(1, (lo + 1).clamp(max=n - 1)) * r
        )
        length = (((mask.float().sum(1) - 1) * 16.0 / 15.0).ceil() - 2).clamp(1, l)
        valid = (torch.arange(l, device=z.device)[None, :] < length).unsqueeze(2)
        z = (z - (z * valid).sum(1, True) / length[:, :, None]) * valid
        u = self.proj(z) + self.adapt(z.transpose(1, 2)).transpose(1, 2)
        u = (u - (u * valid).sum(1, True) / length[:, :, None]) * valid
        return u, length

    def forward(self, mel, mask):
        x, length = self.fbank(mel.float(), mask)
        # Isolate short utterances from padding after every residual block.
        net = self.net

        def valid(y, n):
            return (torch.arange(y.size(-1), device=y.device)[None, :] < n)[
                :, None, None, :
            ]

        x = net.bn1(net.conv1(x.transpose(1, 2).unsqueeze(1)))
        x = F.softplus(x, beta=24.0) if self.smooth else F.relu(x)
        x = x * valid(x, length)
        for i, layer in enumerate((net.layer1, net.layer2, net.layer3, net.layer4)):
            if i:
                length = (length * 0.5).ceil()
            m = None
            for block in layer:
                x = block(x)
                if m is None:
                    m = valid(x, length)
                x = x * m
            if i == 0:
                f = x
            else:
                down = getattr(net, f"layer{i}_downsample")
                fusion = getattr(
                    net, ("fuse_mode12", "fuse_mode123", "fuse_mode1234")[i - 1]
                )
                f = fusion(x, down(f)) * m
        f = f.float()
        den = length[:, :, None]
        mean = f.sum(-1) / den
        var = ((f - mean.unsqueeze(-1)).square() * m).sum(-1) / (den - 1).clamp_min(1)
        stats = torch.cat([mean.flatten(1), (var + 1e-8).sqrt().flatten(1)], 1)
        return F.normalize(net.seg_1(stats).float(), dim=-1)
