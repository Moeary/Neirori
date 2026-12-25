import copy
import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn

from ..frontend.vocabulary import LP, SP, VOC, W
from ..training.pruning import block, choose, ff, linear, select_layers, subset
from .duration import DurationFlow, Rhythm
from .voice_encoder import CONFIG, Block, ConvFF, Voice, avg, mask, norm, rotary, unnorm


def alignment(d, n):
    end = d.cumsum(1)
    u = torch.arange(n, device=d.device)[None, :, None]
    return ((u >= (end - d)[:, None]) & (u < end[:, None])).float()


def heads(x):
    return x.reshape(x.size(0), x.size(1), -1, 64).transpose(1, 2)


def attend(q, k, v, m, flash):
    if flash:
        import torch_npu

        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        invalid = (~m[:, None, None, :]).expand(-1, 1, q.size(2), -1).contiguous()
        z = torch_npu.npu_fusion_attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            q.size(1),
            "BNSD",
            atten_mask=invalid,
            keep_prob=1.0,
            scale=0.125,
            inner_precise=0,
        )[0]
    else:
        p = (q @ k.transpose(-1, -2)) * 0.125
        z = p.masked_fill(~m[:, None, None, :], -1e4).softmax(-1) @ v
    return z.transpose(1, 2).reshape(z.size(0), z.size(2), -1)


def qkv(block, h, cond, rot):
    a, b, g = block.ada(cond).chunk(3, -1)
    z = block.ln(h) * (1 + a) + b
    att = block.att
    q = heads(att.q(z))
    k, v = map(heads, att.kv(z).chunk(2, -1))
    return rotary(q, *rot).to(v.dtype), rotary(k, *rot).to(v.dtype), v, g


def finish(block, h, m, st, g, z):
    h = h + g * block.att.out(z)
    if block.cross is not None:
        h = h + block.cross(block.ln(h), st)
    return block.ff(h, m)


class FinalText(Block):
    # Return normalized contextual features directly from the last encoder block.
    # Move the original post-norm (including its trained affine), never apply it twice.
    def forward(self, x, m, rot):
        return self.post(super().forward(x, m, rot))


class AcousticCore(nn.Module):
    def __init__(self, size="50m"):
        super().__init__()
        d, layers = CONFIG[size]
        self.d = d
        self.size = size
        self.emb = nn.Embedding(len(VOC), d, padding_idx=0)
        self.text = nn.ModuleList(Block(d) for _ in range(6))
        self.tnorm = nn.LayerNorm(d)
        self.voice = Voice(d)
        self.cond = nn.Linear(258, d)
        self.prior = nn.Linear(d, 100)
        self.pros = nn.ModuleList(ConvFF(d) for _ in range(2))
        self.pred = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3))
        self.position = nn.Linear(3, d)
        self.pre = nn.Linear(100, d)
        self.temb = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.dit = nn.ModuleList(Block(d, True, i % 4 == 3) for i in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 100))
        angles = torch.outer(
            torch.arange(1536).float(), 10000.0 ** (-torch.arange(32).float() / 32)
        )
        self.register_buffer(
            "ro",
            torch.stack([angles.cos(), angles.sin()]).repeat(1, 1, 2),
            persistent=False,
        )
        self.register_buffer(
            "freq", torch.exp(torch.linspace(0, math.log(1000), 64)), persistent=False
        )
        self.phase = nn.Linear(4, self.d, bias=False)
        self.modulate = nn.Linear(self.d, 200)
        self.fuse = nn.Linear(100, self.d, bias=False)
        self.configure(False)
        self.text[-1].__class__ = FinalText
        self.text[-1].post = self.tnorm
        self.tnorm = nn.Identity()
        self.voice.proj[1].p = 0.1
        self.voice.distill_eres = nn.Linear(256, 192)
        nn.init.zeros_(self.voice.distill_eres.bias)
        self.ref_pre = nn.Sequential(nn.Linear(100, self.d), nn.LayerNorm(self.d))
        self.ref_type = nn.Parameter(torch.randn(1, 1, self.d) * 0.02)
        self.prefix_gain = nn.Parameter(torch.ones(len(self.dit), self.d))
        assert (
            len(self.dit) == 16
            and sum(p.numel() for p in self.parameters()) <= 49900000
        )

    def set_teacher(self, teacher):
        assert not teacher.training and not any(
            p.requires_grad for p in teacher.parameters()
        )
        # Keep frozen loss-only weights out of model.parameters(), EMA and exports.
        object.__setattr__(self, "perceptual", teacher)
        return self

    def acoustic(self, x, c, strength=1.0):
        scale, shift = self.modulate(c * 8.0).chunk(2, -1)
        return (
            self.prior(x) * (1.0 + (0.15 + 0.30 * strength) * scale.tanh())
            + (0.3 + 0.5 * strength) * shift.tanh()
        )

    def features(self, a, x, p, c, d, m, strength=1.0):
        anchor = a @ self.acoustic(x, c, strength)
        return anchor, self.expand(a, x, p, d, m) + self.fuse(anchor)

    def prefix_cache(self, ref, rm, c, st, strength=1.0):
        h = (self.ref_pre(norm(ref)) + self.ref_type) * rm
        # Negative positions preserve the original absolute target phase origin.
        rc, rs = self.rot(ref.size(1))
        rot = rc.flip(0), -rs.flip(0)
        valid = rm.squeeze(-1)
        full = valid
        if strength < 1.0:
            # Ramp visible keys from zero; reference self-attention is always independent of target.
            full = valid & (
                torch.arange(ref.size(1), device=h.device)[None, :]
                < (valid.float().sum(1, True) * strength).floor()
            )
        cache = []
        flash = self.training and self.flash
        for i, layer in enumerate(self.dit):
            q, k, v, g = qkv(layer, h, c, rot)
            cache.append(
                (k, v * heads(self.prefix_gain[i].reshape(1, 1, -1)).to(v.dtype))
            )
            if i + 1 < len(self.dit):
                h = finish(layer, h, rm, st, g, attend(q, k, v, valid, flash))
        return cache, full

    def decode_cached(self, z, t, expanded, m, c, st, cache):
        h = t * self.freq
        cond = self.temb(torch.cat([h.cos(), h.sin()], -1)) + c
        h = (self.pre(z) + expanded) * m
        rot = self.rot(h.shape[1])
        pairs, valid = cache
        keys = torch.cat([valid, m.squeeze(-1)], 1)
        flash = self.training and self.flash
        for layer, (rk, rv) in zip(self.dit, pairs):
            q, k, v, g = qkv(layer, h, cond, rot)
            o = attend(q, torch.cat([rk, k], 2), torch.cat([rv, v], 2), keys, flash)
            h = finish(layer, h, m, st, g, o)
        return self.out(h) * m

    def rot(self, n):
        return self.ro[0, :n], self.ro[1, :n]

    def expand(self, a, x, p, dur, m):
        # Local phase is derived from the selected path, predicted at inference.
        start = dur.cumsum(1) - dur
        u = torch.arange(a.size(1), device=x.device).float()[None, :, None] + 0.5
        phase = ((u - a @ start) / (a @ dur).clamp_min(1.0)).clamp(0.0, 1.0)
        basis = torch.cat(
            [phase, phase.square(), (phase * math.pi).sin(), (phase * math.pi).cos()],
            -1,
        )
        return (a @ (x + 0.3 * self.position(p)) + self.phase(basis)) * m

    def configure(self, bf16=False, flash=True):
        self.bf16 = bf16
        self.flash = flash and bf16 and self.emb.weight.device.type == "npu"
        return self


TIERS = {"small": (256, 4, 8, 1024), "tiny": (192, 3, 6, 512)}


class Student(AcousticCore):
    def __init__(self, tier, plan):
        nn.Module.__init__(self)
        d, nt, nd, vh = TIERS[tier]
        self.d = d
        self.tier = tier
        self.plan = plan
        self.flash = False
        self.bf16 = False
        self.emb = nn.Embedding(len(VOC), d, padding_idx=0)
        self.text = nn.ModuleList(Block(d) for i in range(nt))
        self.text[-1].__class__ = FinalText
        self.text[-1].post = nn.LayerNorm(d)
        self.tnorm = nn.Identity()
        self.voice = Voice(d)
        self.voice.proj[1].p = 0.1
        self.voice.distill = nn.Identity()
        if vh != 1024:
            self.voice.blocks = nn.ModuleList(ConvFF(256, vh // 256) for i in range(4))
        self.cond = nn.Linear(258, d)
        self.prior = nn.Linear(d, 100)
        self.pros = nn.ModuleList(ConvFF(d) for i in range(2))
        self.pred = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3))
        self.position = nn.Linear(3, d)
        self.pre = nn.Linear(100, d)
        self.temb = nn.Sequential(nn.Linear(128, d), nn.SiLU(), nn.Linear(d, d))
        self.dit = nn.ModuleList(Block(d, True, i % 4 == 3) for i in plan["dit"])
        if tier == "tiny":
            for layer in self.dit:
                layer.ff = ConvFF(d, 2)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 100))
        angles = torch.outer(
            torch.arange(1536).float(), 10000.0 ** (-torch.arange(32).float() / 32)
        )
        self.register_buffer(
            "ro",
            torch.stack([angles.cos(), angles.sin()]).repeat(1, 1, 2),
            persistent=False,
        )
        self.register_buffer(
            "freq", torch.exp(torch.linspace(0, math.log(1000), 64)), persistent=False
        )
        self.phase = nn.Linear(4, d, bias=False)
        self.modulate = nn.Linear(d, 200)
        self.fuse = nn.Linear(100, d, bias=False)
        self.ref_pre = nn.Sequential(nn.Linear(100, d), nn.LayerNorm(d))
        self.ref_type = nn.Parameter(torch.zeros(1, 1, d))
        self.prefix_gain = nn.Parameter(torch.ones(nd, d))

    @classmethod
    @torch.no_grad()
    def prune(cls, t, tier):
        d, nt, nd, vh = TIERS[tier]
        ti = select_layers(t.text, nt)
        di = select_layers(t.dit, nd, True)
        energy = (
            t.prior.weight.square().sum(0)
            + t.out[1].weight.square().sum(0)
            + t.pre.weight.square().sum(1)
        )
        for b in [t.text[j] for j in ti] + [t.dit[j] for j in di]:
            energy += b.att.out.weight.square().mean(1) + b.ff.ff[
                3
            ].weight.square().mean(1)
        ix = choose(energy, d)
        s = cls(tier, dict(text=ti, dit=di, index=ix.tolist())).to(ix.device)
        s.emb.weight.copy_(t.emb.weight[:, ix])
        for a, b in zip(s.text, ti):
            block(a, t.text[b], ix)
        subset(s.text[-1].post, t.text[-1].post, ix)
        for a, b in zip(s.dit, di):
            block(a, t.dit[b], ix)
        for a, b in zip(s.pros, t.pros):
            ff(a, b, ix)
        for name in ("stem", "ln", "timbre", "pool"):
            getattr(s.voice, name).load_state_dict(getattr(t.voice, name).state_dict())
        s.voice.slots.copy_(t.voice.slots)
        s.voice.proj[0].load_state_dict(t.voice.proj[0].state_dict())
        linear(s.voice.proj[2], t.voice.proj[2], None, ix)
        for a, b in zip(s.voice.blocks, t.voice.blocks):
            ff(a, b, torch.arange(256, device=ix.device))
        for name in ("cond", "position", "pre", "phase", "fuse"):
            linear(getattr(s, name), getattr(t, name), None, ix)
        for name in ("prior", "modulate"):
            linear(getattr(s, name), getattr(t, name), ix)
        for name in ("out", "pred"):
            a, b = getattr(s, name), getattr(t, name)
            subset(a[0], b[0], ix)
            linear(a[1], b[1], ix)
        linear(s.temb[0], t.temb[0], None, ix)
        linear(s.temb[2], t.temb[2], ix, ix)
        linear(s.ref_pre[0], t.ref_pre[0], None, ix)
        subset(s.ref_pre[1], t.ref_pre[1], ix)
        s.ref_type.copy_(t.ref_type[:, :, ix])
        s.prefix_gain.copy_(t.prefix_gain[di][:, ix])
        return s


class Bi:
    def install(self):
        d = self.d
        self.rhythm = nn.ModuleList([Rhythm(d) for _ in range(4)])
        self.duration_flow = DurationFlow(d)
        self.smooth = nn.ModuleList(
            [nn.Conv1d(d, d, k, padding=k // 2, groups=d) for k in (5, 7)]
        )
        for m in self.smooth:
            nn.init.zeros_(m.bias)
            nn.init.zeros_(m.weight)
        self.f0 = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        self.contour = nn.Linear(1, d, bias=False)
        nn.init.zeros_(self.contour.weight)

    def encode_bilingual(self, ids, stats, voice):
        m = (ids != 0).unsqueeze(-1)
        e, slots, sv = voice
        c = self.cond(torch.cat([e, stats], -1))[:, None]
        st = 0.2 * torch.tanh(slots.reshape(ids.size(0), 4, 4, self.d).mean(2))
        phone = self.emb(ids)
        x = phone
        for layer in self.text:
            x = layer(x, m, self.rot(x.shape[1]))
        x = (self.tnorm(x) + 0.35 * phone) * m
        z = (x + c) * m
        for i, layer in enumerate(self.rhythm):
            if i < 2:
                z = self.pros[i](z, m)
            z = layer(z, st, m)
        p = self.pred(z).float()
        bias = (
            -0.5 * ((ids >= 4) & (ids < 27)).float()
            + 0.35 * ((ids >= 27) & (ids < W)).float()
            - 0.5 * ((ids == 1) | (ids == 3)).float()
        )
        bias = (
            bias
            - 2.35 * ((ids == 2) | (ids == W)).float()
            - 0.65 * (ids == SP).float()
            + 0.1 * (ids == LP).float()
        )
        p = torch.cat([(p[:, :, 0] + bias).unsqueeze(-1), p[:, :, 1:]], -1) * m
        return x, p, c, st, sv, m, z

    def encode(self, b, cache=None):
        voice = self.voice(norm(b["ref"]), b["rm"]) if cache is None else cache
        return self.encode_bilingual(b["ids"], b["stats"], voice)[:6]

    def durations(self, ids, p, z, eps, speed):
        delta = self.duration_flow.sample(z.float(), eps.float()).clamp(-0.95, 0.95)
        log = p[:, :, 0].float() + 0.43 * delta
        raw = ((log.clamp(0.0, 4.55).exp() - 1.0) / speed).round().clamp(0.0, 96.0)
        boundary = (ids == W) | (ids == 2) | (ids == 1) | (ids == 3)
        return torch.where(boundary, raw, raw.clamp_min(1.0)) * (ids != 0).float()

    def smooth_features(self, h, m):
        x = (h * m).transpose(1, 2)
        y = h + 0.25 * (self.smooth[0](x) + self.smooth[1](x)).transpose(1, 2)
        f0 = self.f0(y)
        return (y + 0.18 * self.contour(f0)) * m, f0

    def acoustic_features(self, a, x, p, c, d, m):
        mu = a @ self.acoustic(x, c)
        h = self.expand(a, x, p, d, m) + self.fuse(mu)
        h, f = self.smooth_features(h, m)
        return mu, h, f

    def features(self, a, x, p, c, d, m, strength=1.0):
        return self.acoustic_features(a, x, p, c, d, m)[:2]

    def amp(self):
        return (
            torch.amp.autocast(self.emb.weight.device.type, dtype=torch.bfloat16)
            if self.bf16
            else nullcontext()
        )

    def context(self, b, a, d, fm):
        with self.amp():
            voice = self.voice(norm(b["ref"]), b["rm"])
            x, p, c, st, sv, tm, ctx = self.encode_bilingual(
                b["ids"], b["stats"], voice
            )
        x, p, c, st, sv, ctx = [v.float() for v in (x, p, c, st, sv, ctx)]
        mu, h, f0 = self.acoustic_features(a, x, p, c, d, fm)
        with self.amp():
            cache = self.prefix_cache(b["prefix"], b["pm"], c, st)
        return x, p, c, st, sv, tm, mu, h, cache, voice[0].float(), ctx, f0

    def timbre(self, y, m):
        with self.amp():
            if self.training and self.bf16 and y.size(1) >= 1280:
                from torch.utils.checkpoint import checkpoint

                return torch.cat(
                    [
                        checkpoint(
                            self.perceptual,
                            unnorm(z),
                            q,
                            use_reentrant=True,
                            preserve_rng_state=False,
                        )
                        for z, q in zip(y.split(10), m.split(10))
                    ]
                )
            return self.perceptual(unnorm(y), m)

    def forward(self, b, step=1):
        t = b["time"].float().pow(1.35)
        fm = b["fm"]
        y = norm(b["mel"])
        d = b["dur"].float().unsqueeze(-1)
        a = alignment(b["dur"], y.size(1))
        x, p, c, st, sv, tm, anchor, h, cache, u, ctx, f0 = self.context(b, a, d, fm)
        z = (anchor + b["noise"]) * fm
        xt = ((1 - t) * z + t * y) * fm
        with self.amp():
            v = self.decode_cached(xt, t, h, fm, c, st, cache).float()
        flow = avg((v - (y - z).detach()).square(), fm)
        prior = avg((anchor - y).square(), fm)
        pooled = a.transpose(1, 2) @ b["pros"] / d.clamp_min(1.0)
        lp = avg((p[:, :, :1] - d.log1p()).square(), tm) + 0.5 * avg(
            (p[:, :, 1:] - pooled).square(), d > 0
        )
        length = (p[:, :, 0].clamp(0.0, 4.5).expm1() * tm.squeeze(-1)).sum(1)
        lp = lp + 0.35 * (length / b["fl"].float() - 1.0).square().mean()
        eps = b["dnoise"]
        dt = b["dt"]
        residual = (d.squeeze(-1).log1p() - p[:, :, 0].detach()).clamp(-2.0, 2.0)
        df = self.duration_flow.velocity(
            self.duration_flow.ctx(ctx), (1 - dt) * eps + dt * residual, dt
        )
        dl = avg((df - (residual - eps)).square(), tm.squeeze(-1))
        pitch = avg(
            (f0 - b["pros"][:, :, :1]).square(), fm & (b["pros"][:, :, :1] > -1.9)
        )
        svloss = 1 - (sv * b["sv"]).sum(-1).mean()
        e = F.normalize(self.voice.distill_eres(u), dim=-1)
        eres = 1 - (e * b["eres_ref"]).sum(-1).mean()
        pos = b["positive"].float()
        contrast = (
            -(((e @ b["eres"].T) / 0.07).log_softmax(1) * pos / pos.sum(1, True))
            .sum(1)
            .mean()
        )
        clean = (xt + (1 - t) * v) * fm
        # Uniform rotating sub-batch for the frozen 2-D recognizer. Full target/reference
        # x-vector losses, frame losses and contrast keep every row.
        stride = getattr(self, "per_stride", 1) if self.training else 1
        sample = slice(step % stride, None, stride)
        per = self.timbre(clean[sample].contiguous(), fm[sample].contiguous())
        spk = (
            (1 - (per * b["eres"][sample]).sum(-1)) * t[sample].flatten().square()
        ).mean()
        diff = clean - y
        sharp = avg((diff[:, 1:] - diff[:, :-1]).abs(), fm[:, 1:]) + 0.5 * avg(
            (diff[:, :, 1:] - diff[:, :, :-1]).abs(), fm
        )
        kd = flow.detach() * 0.0
        if hasattr(self, "mentor"):
            with torch.no_grad():
                tx, tp, tc, ts, _, _, ta, th, tcach, tu, tctx, tf0 = (
                    self.mentor.context(b, a, d, fm)
                )
                with self.amp():
                    tv = self.mentor.decode_cached(
                        xt.detach(), t, th, fm, tc, ts, tcach
                    ).float()
                td = self.mentor.duration_flow.velocity(
                    self.mentor.duration_flow.ctx(tctx),
                    (1 - dt) * eps + dt * residual,
                    dt,
                )
            kd = avg((v - tv).square(), fm)
            akd = avg((anchor - ta).square(), fm)
            feat = avg(
                (x.index_select(2, self.s_ix) - tx.index_select(2, self.m_ix)).square(),
                tm,
            ) + 0.25 * avg(
                (h.index_select(2, self.s_ix) - th.index_select(2, self.m_ix)).square(),
                fm,
            )
            pkd = (
                avg((p - tp).square(), tm)
                + 0.2 * avg((td - df).square(), tm.squeeze(-1))
                + 0.1 * avg((f0 - tf0).square(), fm)
            )
            color = 0.5 * (u - tu).square().sum(-1).mean()
            acoustic = (
                0.60 * flow
                + 0.72 * kd
                + 0.75 * prior
                + 0.65 * akd
                + 0.055 * feat
                + 0.30 * lp
                + 0.42 * pkd
                + 0.10 * color
            )
            if self.tier == "small":
                acoustic = (
                    0.55 * flow
                    + 0.60 * kd
                    + 0.58 * prior
                    + 0.85 * akd
                    + 0.12 * feat
                    + 0.30 * lp
                    + 0.42 * pkd
                    + 0.10 * color
                )
        else:
            acoustic = flow + prior + 0.4 * lp
        loss = (
            acoustic
            + 0.13 * dl
            + 0.08 * pitch
            + 0.15 * svloss
            + 0.12 * eres
            + 0.018 * contrast
            + 0.12 * spk
            + 0.08 * sharp
        )
        return dict(
            loss=loss,
            flow=flow,
            kd=kd,
            prior=prior,
            prosody=lp,
            duration=dl,
            pitch=pitch,
            sharp=sharp,
            sv=svloss,
            eres=eres,
            contrast=contrast,
            spk_mel=spk,
            velocity=v,
            pred=p,
            anchor=anchor,
            clean=clean,
            perceived=per,
        )

    @torch.no_grad()
    def generate(self, b, steps=16, tau=0.64, speed=1.0, trace=False):
        ids = b["ids"]
        rm = b["rm"]
        ref = b["ref"]
        voice = self.voice(norm(ref), rm)
        x, p, c, st, sv, tm, z = self.encode_bilingual(ids, b["stats"], voice)
        dur = self.durations(ids, p, z, b["dnoise"], speed)
        length = rm.squeeze(-1).long().sum(1)
        span = min(384, ref.size(1))
        idx = ((length - span).clamp_min(0) // 2)[:, None] + torch.arange(
            span, device=c.device
        )[None, :]
        prefix = ref.gather(1, idx.unsqueeze(-1).expand(-1, -1, 100))
        memory = self.prefix_cache(prefix, (idx < length[:, None]).unsqueeze(-1), c, st)
        n = b["noise"].size(1)
        lens = dur.long().sum(1)
        m = mask(lens, n).unsqueeze(-1)
        a = alignment(dur.long(), n)
        anchor, expanded = self.features(a, x, p, c, dur.unsqueeze(-1), m)
        y = (b["noise"] * tau + anchor) * m
        states = []
        for i in range(steps):
            t = torch.full_like(b["time"], i / steps)
            y = (y + self.decode_cached(y, t, expanded, m, c, st, memory) / steps) * m
            if trace:
                states.append(y)
        return unnorm(y), lens, states, dur


class Teacher(Bi, AcousticCore):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(VOC), self.d, padding_idx=0)
        self.install()


class Compact(Bi, Student):
    def __init__(self, tier, plan):
        super().__init__(tier, plan)
        self.install()

    @torch.no_grad()
    def init_new(self, t):
        ix = torch.tensor(self.plan["index"], device=t.emb.weight.device)
        for key, v in self.state_dict().items():
            if not key.startswith(
                ("rhythm.", "duration_flow.", "smooth.", "f0.", "contour.")
            ):
                continue
            src = t.state_dict()[key]
            for dim, (s, n) in enumerate(zip(src.shape, v.shape)):
                if s != n:
                    assert s == t.d and n == self.d
                    src = src.index_select(dim, ix)
            v.copy_(src)
        self.voice.distill = copy.deepcopy(t.voice.distill).requires_grad_(True)
        self.voice.distill_eres = copy.deepcopy(t.voice.distill_eres).requires_grad_(
            True
        )
        self.register_buffer("coords", ix, persistent=False)
        return self
