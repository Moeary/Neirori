import torch

from neirori.models.acoustic import Teacher, alignment, mask, norm
from neirori.training.distiller import prune


def batch():
    ids = torch.tensor([[1, 4, 28, 207, 5, 29, 3], [1, 29, 208, 40, 207, 50, 3]])
    dur = torch.tensor([[4, 5, 9, 0, 5, 14, 11], [4, 10, 5, 12, 0, 13, 4]])
    m = mask(dur.sum(1), 48).unsqueeze(-1)
    return dict(
        ids=ids,
        dur=dur,
        fl=dur.sum(1),
        tl=(ids != 0).sum(1),
        ref=torch.randn(2, 64, 100) - 5,
        rm=torch.ones(2, 64, 1, dtype=torch.bool),
        stats=torch.rand(2, 2),
        mel=torch.randn(2, 48, 100) - 5,
        fm=m,
        pros=torch.randn(2, 48, 2),
        prefix=torch.randn(2, 32, 100) - 5,
        pm=torch.ones(2, 32, 1, dtype=torch.bool),
        time=torch.rand(2, 1, 1),
        noise=torch.randn(2, 48, 100),
        dt=torch.rand(2, 1),
        dnoise=torch.randn(2, 7),
        positive=torch.eye(2),
        sv=torch.nn.functional.normalize(torch.randn(2, 512)),
        eres_ref=torch.nn.functional.normalize(torch.randn(2, 192)),
        eres=torch.nn.functional.normalize(torch.randn(2, 192)),
    )


def test_gradient():
    torch.manual_seed(18)
    b = batch()
    teacher = Teacher().eval()
    for net in (teacher, prune(teacher, "small"), prune(teacher, "tiny")):
        net.train()
        d = b["dur"].float().unsqueeze(-1)
        x, p, c, st, sv, tm, anchor, h, cache, u, ctx, f0 = net.context(
            b, alignment(b["dur"], 48), d, b["fm"]
        )
        v = net.decode_cached(anchor + b["noise"], b["time"], h, b["fm"], c, st, cache)
        loss = (v + anchor - norm(b["mel"])).square().mean() + net.duration_flow.sample(
            ctx, b["dnoise"]
        ).square().mean()
        loss.backward()
        for par in [net.emb.weight, net.ref_pre[0].weight, net.out[1].weight]:
            assert torch.isfinite(par.grad).all() and par.grad.norm() > 0
        net.zero_grad(set_to_none=True)
