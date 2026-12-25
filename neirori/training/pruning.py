import torch


def choose(score, k):
    return score.topk(k).indices.sort().values


def repeated(idx, n, stride):
    return torch.cat([idx + i * stride for i in range(n)])


@torch.no_grad()
def linear(dst, src, inputs=None, outputs=None):
    w = src.weight
    if outputs is not None:
        w = w.index_select(0, outputs)
    if inputs is not None:
        w = w.index_select(1, inputs)
    dst.weight.copy_(w)
    if src.bias is not None:
        dst.bias.copy_(src.bias if outputs is None else src.bias[outputs])


def subset(dst, src, idx):
    dst.weight.copy_(src.weight[idx])
    dst.bias.copy_(src.bias[idx])


def ff(dst, src, ix):
    subset(dst.dw, src.dw, ix)
    subset(dst.ff[0], src.ff[0], ix)
    w1 = src.ff[1].weight[:, ix]
    w2 = src.ff[3].weight[ix]
    hidden = choose(w1.norm(dim=1) * w2.norm(dim=0), dst.ff[1].out_features)
    linear(dst.ff[1], src.ff[1], ix, hidden)
    linear(dst.ff[3], src.ff[3], hidden, ix)


def attention(dst, src, ix):
    # Select whole attention heads, so rotary frequency pairs are never split.
    score = src.out.weight[ix].square().sum(0) * src.kv.weight.chunk(2)[1][
        :, ix
    ].square().sum(1)
    heads = choose(score.reshape(-1, 64).sum(1), len(ix) // 64)
    hd = (heads[:, None] * 64 + torch.arange(64, device=ix.device)).flatten()
    linear(dst.q, src.q, ix, hd)
    linear(dst.kv, src.kv, ix, repeated(hd, 2, 384))
    linear(dst.out, src.out, hd, ix)


def block(dst, src, ix):
    subset(dst.ln, src.ln, ix)
    attention(dst.att, src.att, ix)
    ff(dst.ff, src.ff, ix)
    if dst.ada is not None:
        linear(dst.ada, src.ada, ix, repeated(ix, 3, 384))
    if dst.cross is not None:
        attention(dst.cross, src.cross, ix)


def salience(m):
    # Residual and adaptive-gate magnitude proxy, independent of verification or test sets.
    scale = m.ff.ff[3].weight.norm() * m.ff.ff[1].weight.norm()
    att = m.att.out.weight.norm() * m.att.kv.weight.norm()
    return float(
        scale
        + att * (1.0 if m.ada is None else m.ada.weight.chunk(3)[2].norm(dim=1).mean())
    )


def select_layers(layers, count, dit=False):
    # Fixed end points and evenly covered depth strata. Require style blocks for DiT.
    scores = [salience(m) for m in layers]
    ids = []
    for j in range(count):
        a, b = j * len(layers) // count, (j + 1) * len(layers) // count
        ids.append(
            0
            if j == 0
            else len(layers) - 1
            if j == count - 1
            else max(
                range(a, b),
                key=lambda i: (
                    scores[i] * (1.4 if dit and layers[i].cross is not None else 1)
                ),
            )
        )
    return ids
