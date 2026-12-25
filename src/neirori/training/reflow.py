import math

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..models.acoustic import Compact, alignment, avg


class Rollout(Compact):
    def forward(self, b, step=1):
        if step % 4 == 0:
            return super().forward(b, step)
        fm = b["fm"]
        d = b["dur"].float().unsqueeze(-1)
        start, y = b["trajectory"].float().unbind(1)
        a = alignment(b["dur"], y.size(1))
        x, p, c, st, sv, tm, anchor, h, cache, u, ctx, f0 = self.context(b, a, d, fm)
        akd = avg((anchor - (start - b["noise"])).square(), fm)
        dur = avg((p[:, :, :1] - d.log1p()).square(), tm)
        delta = self.duration_flow.sample(ctx, b["dnoise"]).clamp(-0.95, 0.95)
        duration_kd = avg(
            (p[:, :, 0] + 0.43 * delta - d.squeeze(-1).log1p()).square(), tm.squeeze(-1)
        )
        length = (p[:, :, 0].clamp(0.0, 4.5).expm1() * tm.squeeze(-1)).sum(1)
        pkd = (length / b["fl"].float() - 1.0).square().mean()
        svloss = 1 - (sv * b["sv"]).sum(-1).mean()
        e = F.normalize(self.voice.distill_eres(u), dim=-1)
        eres = 1 - (e * b["eres_ref"]).sum(-1).mean()
        pos = b["positive"].float()
        contrast = (
            -(((e @ b["eres"].T) / 0.07).log_softmax(1) * pos / pos.sum(1, True))
            .sum(1)
            .mean()
        )
        t = b["time"]
        z0 = (anchor + b["noise"]) * fm
        xt = (1.0 - t) * z0 + t * y

        def vel(z, at):
            with self.amp():
                return self.decode_cached(z, at, h, fm, c, st, cache).float()

        def euler(z, at):
            if z.size(1) >= 1024 and len(z) > 8:
                return checkpoint(
                    vel, z, at, use_reentrant=False, preserve_rng_state=False
                )
            return vel(z, at)

        kd = avg((euler(xt, t) - (y - z0.detach())).square(), fm)
        count = 4 if (step - step // 4) % 2 == 0 else 2
        z = z0
        for j in range(count):
            z = (z + euler(z, torch.full_like(t, j / count)) / count) * fm
        err = z - y
        l1 = avg(err.abs(), fm)
        l2 = avg(err.square(), fm)
        dif = avg((err[:, :, 1:] - err[:, :, :-1]).abs(), fm)
        temp = avg((err[:, 1:] - err[:, :-1]).abs(), fm[:, 1:])

        def std(q):
            n = fm.float().sum(1).clamp_min(1)
            return (
                (
                    (q.square() * fm).sum(1) / n - ((q * fm).sum(1) / n).square()
                ).clamp_min(0)
                + 1e-5
            ).sqrt()

        var = (std(z) - std(y)).abs().mean()
        sl = slice(step % self.per_stride, None, self.per_stride)
        sm = fm[sl].contiguous()
        per = self.timbre(z[sl].contiguous(), sm)
        with torch.no_grad():
            target = self.timbre(y[sl].contiguous(), sm)
        spk = 1 - (per * (0.6 * target + 0.4 * b["eres"][sl])).sum(-1).mean()
        # Only penalize excess weak-gap duration on short Mandarin when the teacher was continuous.
        wt = (
            (b["ids"] == 207)
            & (b["dur"] <= 1)
            & (b["tl"][:, None] <= 64)
            & (b["ids"].amax(1, keepdim=True) < 210)
        )
        excess = (
            (p[:, :, 0] + 0.43 * delta - d.squeeze(-1).log1p() - 0.10).relu().square()
        )
        pause = (excess * wt).sum() / wt.float().sum().clamp_min(1)
        weight = min(1.0, 0.2 + step / 1200)
        loss = (
            kd
            + 0.015 * pause
            + 0.6 * akd
            + 0.085 * dur
            + 0.08 * pkd
            + 0.07 * duration_kd
            + 0.07 * svloss
            + 0.06 * eres
            + 0.01 * contrast
            + weight
            * (0.55 * l1 + 0.5 * l2 + 0.16 * dif + 0.12 * temp + 0.3 * var + 0.15 * spk)
        )
        return dict(
            loss=loss,
            flow=l2,
            kd=kd,
            prior=l1,
            prosody=dur,
            duration=duration_kd,
            pitch=var,
            sharp=dif + temp,
            sv=svloss,
            eres=eres,
            contrast=contrast,
            spk_mel=spk,
        )


@torch.no_grad()
def trajectory(m, b, steps=16, tau=0.62):
    from ..models.acoustic import mask, norm

    ids = b["ids"]
    x, p, c, st, _, _, hidden = m.encode_bilingual(
        ids, b["stats"], m.voice(norm(b["ref"]), b["rm"])
    )
    d = m.durations(ids, p, hidden, b["dnoise"], 1.0).long()
    lens = d.sum(1)
    if lens.min() < 2 or lens.max() > 1536:
        raise ValueError("reflow duration out of bounds")
    n = max(256, math.ceil(int(lens.max()) / 256) * 256)
    fm = mask(lens, n).unsqueeze(-1)
    anchor, h = m.features(alignment(d, n), x, p, c, d.float().unsqueeze(-1), fm)
    noise = torch.randn_like(anchor) * tau
    start = (noise + anchor) * fm
    z = start
    with m.amp():
        cache = m.prefix_cache(b["prefix"], b["pm"], c, st)
        for i in range(steps):
            v = m.decode_cached(
                z, torch.full_like(b["time"], i / steps), h, fm, c, st, cache
            )
            z = (z + v.float() / steps) * fm
    return dict(
        b, dur=d, fl=lens, fm=fm, noise=noise, trajectory=torch.stack([start, z], 1)
    )
