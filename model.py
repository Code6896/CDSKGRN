import math
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def seed():
    random.seed(2222)
    np.random.seed(2222)
    torch.manual_seed(2222)
    torch.cuda.manual_seed_all(2222)
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high")


class ModalityEncoder(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float,) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


class MultiHeadGraphAttention(nn.Module):

    def __init__(
        self, model_dim: int, heads: int, attention_dropout: float, negative_slope: float,
    ) -> None:
        super().__init__()
        if model_dim % heads != 0:
            raise ValueError("model_dim must be divisible by heads")
        self.model_dim = model_dim
        self.heads = heads
        self.head_dim = model_dim // heads
        self.attention_dropout = attention_dropout
        self.negative_slope = negative_slope

        self.value_projection = nn.Linear(model_dim, model_dim, bias=False)
        self.attention_source = nn.Parameter(torch.empty(heads, self.head_dim))
        self.attention_target = nn.Parameter(torch.empty(heads, self.head_dim))
        self.output_projection = nn.Linear(model_dim, model_dim, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.value_projection.weight, gain=math.sqrt(2.0))
        nn.init.xavier_uniform_(self.output_projection.weight)
        nn.init.xavier_uniform_(self.attention_source)
        nn.init.xavier_uniform_(self.attention_target)


class ResidualGATBlock(nn.Module):
    def __init__(
        self,
        model_dim: int,
        heads: int,
        dropout: float,
        attention_dropout: float,
        negative_slope: float,
    ) -> None:
        super().__init__()
        self.pre_norm = nn.LayerNorm(model_dim)
        self.attention = MultiHeadGraphAttention(
            model_dim=model_dim,
            heads=heads,
            attention_dropout=attention_dropout,
            negative_slope=negative_slope,
        )
        self.dropout = nn.Dropout(dropout)
        self.post_norm = nn.LayerNorm(model_dim)


def cell_pairs(r, k, rank, chunk=256):
    _, _, v = torch.pca_lowrank(r.T, q=min(rank + 4, min(r.shape)), center=True, niter=4)
    scores = (r.T - r.T.mean(0)) @ v[:, :rank]
    ids = torch.arange(r.shape[1], device=r.device)
    edges = []
    for st in range(0, len(ids), chunk):
        batch = ids[st : st + chunk]
        dist = torch.cdist(scores[batch], scores)
        dist[torch.arange(len(batch), device=r.device), batch] = float("inf")
        nnid = dist.topk(min(k, len(ids) - 1), largest=False).indices
        i = batch[:, None].expand_as(nnid)
        edges.append(torch.minimum(i, nnid) * len(ids) + torch.maximum(i, nnid))
    keys = torch.cat([e.flatten() for e in edges]).unique()
    return keys // len(ids), keys % len(ids)


def response(r, a, edges, temp=1.0, block=256):
    if temp <= 0:
        raise ValueError("temperature must be positive")
    i, j = edges
    chunks = []
    for rr, aa in zip(r.split(block), a.split(block)):
        m = aa.size(1)
        scaled = aa * m
        cond = (scaled - scaled.mean(1, keepdim=True)) / (
            scaled.std(1, keepdim=True, unbiased=False) + 0.25
        )
        x = (cond[:, i] + cond[:, j]) / (2 * temp)
        w = (x.softmax(1) - (-x).softmax(1)) * (rr[:, i] - rr[:, j])
        z = torch.zeros_like(rr)
        z.index_add_(1, i, w)
        z.index_add_(1, j, -w)
        chunks.append(z)
    return torch.cat(chunks)


@torch.no_grad()
def ac_features(r, a, k=8, temp=1.0, rank=32):
    edges = cell_pairs(r, k, min(16, min(r.shape) - 1))
    z = response(r, a, edges, temp)
    scale = lambda x: x.square().mean().sqrt().clamp_min(1e-12)
    joined = torch.cat([r / scale(r), z / scale(z)])
    _, _, u = torch.pca_lowrank(joined, q=min(rank + 8, min(joined.shape)), center=False, niter=5)
    u = u[:, :rank]
    hs = r @ u
    ht = z @ u
    reli = z.norm(dim=1, keepdim=True) / (
        z.norm(dim=1, keepdim=True) + scale(z) * z.size(1) ** 0.5 * 0.1
    )
    return torch.cat([hs / scale(hs), ht / scale(ht)], 1), reli


def interaction(ds, dt, s):
    return torch.sparse.mm(dt, torch.sparse.mm(ds, s).T.contiguous()).T


def propagation(block, h, mask, correction=None, attention=False):
    a = block.attention
    x = a.value_projection(block.pre_norm(h)).reshape(len(h), a.heads, a.head_dim).transpose(0, 1)
    l = (x * a.attention_source[:, None, :]).sum(-1)
    r = (x * a.attention_target[:, None, :]).sum(-1)
    logits = F.leaky_relu(l[:, :, None] + r[:, None, :], negative_slope=a.negative_slope)
    if correction is not None:
        logits = logits + correction.T[None, :, :]
    weights = logits.masked_fill(~mask, float("-inf")).softmax(-1)
    out = (
        (F.dropout(weights, p=a.attention_dropout, training=block.training) @ x)
        .transpose(0, 1)
        .reshape(len(h), -1)
    )
    out = block.post_norm(h + block.dropout(F.elu(a.output_projection(out))))
    return out, (weights.mean(0) if attention else None)


class Network(nn.Module):
    def __init__(self, cells, ac, opt):
        super().__init__()
        dim = 128
        self.rna_encoder = ModalityEncoder(cells, 256, dim, opt["dr"])
        self.atac_encoder = ModalityEncoder(cells, 256, dim, opt["dr"])
        self.fusion_gate = nn.Linear(dim * 2, dim)
        self.gat_blocks = nn.ModuleList([
            ResidualGATBlock(dim, 4, opt["dr"], opt["adr"], 0.2) for _ in range(3)
        ])
        self.final_norm = nn.LayerNorm(dim)
        self.edge_decoder = nn.Sequential(
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(opt["dr"]),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(opt["dr"]), nn.Linear(128, 1)
        )
        self.kmax = opt["kmax"]
        feats, reli = ac
        self.register_buffer("features", feats, persistent=False)
        self.register_buffer("reliability", reli, persistent=False)
        self.ac_branch = nn.Sequential(
            nn.Linear(feats.size(1), dim), nn.GELU(), nn.Linear(dim, dim, bias=False)
        )
        self.send = nn.ModuleList([nn.Linear(dim, opt["dcrank"], bias=False) for _ in range(2)])
        self.recv = nn.ModuleList([nn.Linear(dim, opt["dcrank"], bias=False) for _ in range(2)])
        self.kappa = nn.Parameter(torch.full((2,), 0.01))


class Model(nn.Module):
    def __init__(self, c, opt, ac):
        super().__init__()
        self.o = opt
        seed()
        self.net = n = Network(c.rna.shape[1], ac, opt)
        self.checkpoint = c.device.type == "cpu" or torch.cuda.get_device_properties(c.device).total_memory < 12 * 2**30
        del n.edge_decoder
        seed()
        self.head = nn.Sequential(nn.Dropout(opt["dr"] / 2), nn.Linear(128, 2 * opt["latent"] + 2))
        self.mask = (c.d | c.d.T).clone()
        self.mask.fill_diagonal_(True)
        i, j = c.d.nonzero().T
        self.ij = i[i != j], j[i != j]
        self.ramp = 1.0
        self.directed = c.d.clone()
        self.directed.fill_diagonal_(False)
        self.ps_indices = self.directed.nonzero().T.contiguous()
        self.pt_indices = self.directed.T.contiguous().nonzero().T.contiguous()
        self.degrees = [
            g.sum(1).clamp_min(1).float().reciprocal() for g in (self.directed, self.directed.T)
        ]

    def centers(self, a):
        w = a.detach().T.masked_fill(~self.directed, 0.0)

        def mat(x, idx, inv):
            i, j = idx
            vals = x[i, j] / x.sum(1).clamp_min(torch.finfo(x.dtype).tiny)[i] - inv[i]
            return torch.sparse_coo_tensor(idx, vals, x.shape).coalesce()

        return mat(w, self.ps_indices, self.degrees[0]), mat(w.T, self.pt_indices, self.degrees[1])

    def fused(self, c):
        n = self.net
        x, y = n.rna_encoder(c.rna), n.atac_encoder(c.atac)
        g = n.fusion_gate(torch.cat([x, y], 1)).sigmoid()
        return g * x + (1 - g) * y

    def layer(self, block, h, correction=None, attention=False):
        if self.checkpoint and torch.is_grad_enabled():
            return checkpoint(propagation, block, h, self.mask, correction, attention, use_reentrant=False)
        return propagation(block, h, self.mask, correction, attention)

    def propagate(self, fused, training):
        n = self.net
        h = fused + n.reliability * n.ac_branch(n.features)
        h, a = self.layer(n.gat_blocks[0], h, attention=True)
        ps, pt = self.centers(a)
        i, j = self.ij
        mid = []
        for layer in range(2):
            s = (n.send[layer](h) @ n.recv[layer](h).T).tanh()
            mid.append(s)
            if training:
                inter = interaction(ps, pt, s)
            else:
                inter = interaction(ps.double(), pt.double(), s.double()).float()
            temp = self.o["t"] * inter.detach()[i, j].square().mean().sqrt().clamp_min(0.00001)
            corr = self.ramp * n.kmax * n.kappa[layer].tanh() * (inter / temp).tanh()
            h, _ = self.layer(n.gat_blocks[layer + 1], h, corr)
        h = n.final_norm(h)
        m = self.o["latent"]
        a, b, u, v = self.head(h).split([m, m, 1, 1], dim=-1)
        return h, (a @ b.T) / math.sqrt(m) + u + v.T, mid

    def forward(self, c):
        h, logits, _ = self.propagate(self.fused(c), self.training)
        return h, logits


class Joint(nn.Module):
    def __init__(self, c, model, prior, context, chosen):
        super().__init__()
        self.m = model.eval().requires_grad_(False)
        n = self.m.net
        n.reliability = n.reliability * chosen["ac_gain"]
        n.kappa.mul_(chosen["dc_gain"])
        deg = torch.log1p(c.d.sum(1).double())
        self.mult = chosen["res"] * (
            1 + chosen["beta"] * (deg - deg[c.tf].median()).clamp(-3, 3).tanh()
        )[:, None]
        self.bias = prior.double() + chosen["ctx"] * (context.double() - prior.double())
        self.gain = nn.Parameter(torch.zeros((), device=c.device))
        with torch.no_grad():
            self.fused = self.m.fused(c)
            self.refh, res, _ = self.m.propagate(self.fused, False)
            self.s = (self.bias + self.mult * res.double()).float()
            hs, ht = n.features.chunk(2, dim=1)
            e = hs @ ht.T * n.reliability.T
            self.evidence = (e / e.square().mean().sqrt().clamp_min(1e-9)).asinh()
        for block in n.gat_blocks[1:]:
            block.attention.requires_grad_(True)
        n.send.requires_grad_(True)
        n.recv.requires_grad_(True)
        n.kappa.requires_grad_(True)
        n.ac_branch.requires_grad_(True)

    def forward(self):
        h, res, mid = self.m.propagate(self.fused, self.training)
        bridge = 0.25 * self.gain.tanh() * self.evidence
        return self.bias + self.mult * res.double() + bridge, h, mid
