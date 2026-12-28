import numpy as np
import torch
from torch.nn import functional as F


SOURCES = ("geneformer", "tf_exemplar", "scprint", "scgpt", "scfoundation")
SPECTRAL = {"base_rank": 6, "repeats": 4, "chunk": 32768, "steps": 8}


def load_embeddings(c):
    for name in SOURCES:
        with np.load(c.prep / "embeddings" / (name + ".npz"), allow_pickle=False) as pack:
            z, count, cos = [torch.from_numpy(pack[key]).to(c.device)
                             for key in ("embedding", "counts", "cosine")]
        if z.shape[0] != c.n or count.shape != cos.shape or count.shape != (c.n,):
            raise ValueError(f"Unexpected embedding dimensions for {name}")
        yield name, (z, count, cos)


def topcoords(z, r):
    z = z.double() - z.double().mean(0)
    u, s, v = torch.linalg.svd(z, full_matrices=False)
    keep = min(r, int((s > s[0] * 1e-9).sum()))
    if keep == 0:
        raise ValueError("rank-zero source")
    return u[:, :keep], v[:keep].T, s[:keep]


def embed(x, mask):
    full = x.new_zeros(len(mask), x.size(1))
    full[mask] = x
    return full


def form(x, y, bs, bt):
    return [(1.0, x, y), (-1.0, bs @ (bs.T @ x), bt @ (bt.T @ y))]


def build(h, models, r, base_rank):
    dictionaries = []
    specs = []
    for name, (z, c, cos) in models.items():
        mask = c > 0
        b, _, _ = topcoords(h[mask], base_rank)
        b = embed(b, mask)
        u, axes, sv = topcoords(z[mask], r)
        u = embed(u, mask)
        dictionaries.append(form(u, u, b, b))
        co = cos[mask].double()
        counts = c[mask].double()
        var = 1 / (1 + counts) + torch.where(
            torch.isfinite(co), (1 - co.nan_to_num().clamp(-1, 1)) / 2, torch.zeros_like(co)
        )
        specs.append((mask, u, b, var.sqrt(), axes, sv))
    return dictionaries, specs


def rows(ds, pairs):
    i, j = pairs.T
    return torch.cat(
        [
            sum(sign * (u[i, :, None] * v[j, None, :]) for sign, u, v in terms).flatten(1)
            for terms in ds
        ],
        1,
    )


def gram(left, right):
    return torch.cat(
        [
            torch.cat(
                [
                    sum(
                        sa
                        * sb
                        * torch.einsum("ik,jl->ijkl", x.T @ u, y.T @ v).reshape(
                            x.size(1) * y.size(1), u.size(1) * v.size(1)
                        )
                        for sa, x, y in a
                        for sb, u, v in b
                    )
                    for b in right
                ],
                1,
            )
            for a in left
        ],
        0,
    )


def sym(a):
    return (a + a.T) * 0.5


def whiten(ds):
    s, v = torch.linalg.eigh(sym(gram(ds, ds)))
    keep = s > s[-1].clamp_min(1e-15) * 1e-8
    return v[:, keep] / s[keep].sqrt()


def aligned(c, packs):
    profiles = torch.cat([c.d, c.d.T], 1).double()
    profiles = profiles / (profiles.sum(0) + 4).sqrt()
    out = {}
    for name, (z, count, cos) in packs:
        ok = count > 0
        u, s, v = torch.linalg.svd(z[ok].double() - z[ok].double().mean(0), full_matrices=False)
        r = min(96, int((s > s[0] * 1e-8).sum()))
        u = u[:, :r]
        target = profiles[ok]
        op = u.T @ (target - target.mean(0))
        val, vec = torch.linalg.eigh(op @ op.T)
        features = (u @ vec[:, -4:]) * val[-4:].clamp_min(1e-10).sqrt()
        out[name] = embed(features, ok), count, cos
    return out


def disturbance(ds, specs, mix, repeats, seed=2222):
    if repeats < 1:
        raise ValueError("empty perturbation bank")
    gen = torch.Generator(device=mix.device).manual_seed(seed)
    R = mix.new_zeros(mix.size(1), mix.size(1))
    for _ in range(repeats):
        diff = []
        for old, (mask, u, b, sigma, axes, sv) in zip(ds, specs):
            e = (
                torch.randn(
                    (int(mask.sum()), u.size(1)), generator=gen, device=u.device, dtype=u.dtype
                )
                / mask.sum().sqrt()
            )
            new = u + embed(sigma[:, None] * e, mask)
            diff.append(form(new, new, b, b) + [(-sg, x, y) for sg, x, y in old])
        R += mix.T @ gram(diff, diff) @ mix / repeats
    return sym(R)


def directions(A, G, fraction):
    l = torch.linalg.cholesky(G)
    t = torch.linalg.solve_triangular(l, A, upper=False)
    a = torch.linalg.solve_triangular(l, t.T, upper=False)
    mu, v = torch.linalg.eigh(sym(a))
    active = (mu > 0) & (mu >= mu[-1] * fraction)
    return mu, torch.linalg.solve_triangular(l.T, v[:, active], upper=True)


def solve_reduced(x, y, logits, G, v, steps):
    penalty = sym(v.T @ G @ v)
    b = x.new_zeros(v.size(1))

    def objective(a):
        return (
            F.binary_cross_entropy_with_logits(logits + x @ a, y, reduction="sum")
            + 0.5 * a @ penalty @ a
        )

    losses = [float(objective(b))]
    for _ in range(steps):
        if b.numel() == 0:
            break
        prob = (logits + x @ b).sigmoid()
        grad = x.T @ (prob - y) + penalty @ b
        Hess = sym(x.T @ ((prob * (1 - prob))[:, None] * x)) + penalty
        step = torch.linalg.solve(Hess, grad)
        rate = 1.0
        while rate >= 1 / 1024:
            trial = b - rate * step
            loss = float(objective(trial))
            if loss <= losses[-1]:
                break
            rate /= 2
        if rate < 1 / 1024:
            break
        b = trial
        losses.append(loss)
        if losses[-2] - loss < 1e-9:
            break
    return v @ b


def spectral_correction(ds, coef, pairs, chunk=32768):
    return torch.cat([rows(ds, p) @ coef for p in pairs.split(chunk)])


@torch.no_grad()
def fit_transfer(c, h, logits, config):
    cfg = dict(SPECTRAL, **config)
    bank = aligned(c, load_embeddings(c))
    ds, spec = build(h, bank, cfg["rank"], cfg["base_rank"])
    mix = whiten(ds)
    if not mix.shape[1]:
        raise ValueError("Empty complementary subspace")
    R = disturbance(ds, spec, mix, cfg["repeats"])
    offset = logits[c.t[:, 0].long(), c.t[:, 1].long()].double()
    A = torch.zeros_like(R)

    def blocks():
        for start in range(0, len(c.t), cfg["chunk"]):
            block = slice(start, start + cfg["chunk"])
            yield block, rows(ds, c.t[block, :2].long()) @ mix

    for block, q in blocks():
        p = offset[block].sigmoid()
        A.add_(q.T @ ((p * (1 - p))[:, None] * q))
    eye = torch.eye(len(A), dtype=A.dtype, device=A.device)
    G = cfg["gamma"] * R + cfg["ridge"] * eye
    _, v = directions(A, G, cfg["cut"])
    if not v.size(1):
        raise ValueError("No spectral directions retained")
    x = offset.new_empty(len(offset), v.size(1))
    for block, q in blocks():
        x[block] = q @ v
    theta = solve_reduced(x, c.t[:, 2].double(), offset, G, v, cfg["steps"])
    if not torch.isfinite(theta).all():
        raise FloatingPointError("Non-finite spectral fit")
    print(f"Retained directions: {v.size(1)}/{len(A)}", flush=True)
    return ds, mix @ theta


def correction(c, v, raw, hp):
    p = hp["params"]
    prior = (c.d.sum().double() / len(c.t)).logit()
    score = v - prior - p["threshold"]
    support = torch.tanh(raw.abs() / 0.04)
    prob = v.sigmoid()
    conf = (2 * prob - 1).abs()
    sign = torch.tanh(score)
    factor = torch.where(sign >= 0, p["ratio"] * (0.06 + 0.94 * prob), torch.ones_like(v))
    d = p["scale"] * (
        0.12 * raw.clamp(-0.5, 0.5) + support * sign * factor * (0.15 + 0.85 * conf)
    )
    gate = torch.tanh(raw / p["sigma"]) * d.sign()
    d = d * (1.0 + p["agreement"] * gate)
    scale, slope, strength, offset = hp["agreement_rule"]
    u = 4.0 * prob * (1.0 - prob)
    agreement = d.sign() * raw.clamp(-0.6, 0.6)
    g = (slope * ((agreement / scale).tanh() - offset)).clamp(-3.0, 2.0).exp()
    return d * ((1.0 - strength * u) + strength * u * g)


@torch.no_grad()
def predict(c, logits, fit, edges, readout):
    pairs = edges[:, :2].long()
    z = logits[pairs[:, 0], pairs[:, 1]]
    raw = spectral_correction(*fit, pairs)
    delta = correction(c, z, raw, readout)
    if not torch.isfinite(delta).all():
        raise FloatingPointError("Non-finite calibrated correction")
    return (z + delta).sigmoid().cpu().numpy()
