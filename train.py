import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from model import Joint, Model, ac_features, seed
from transfer import fit_transfer, predict


DATA = Path(__file__).resolve().parent / "data" / "K562"
PLAIN = {
    "epochs": 1600,
    "min_epochs": 1500,
    "patience": 200,
    "check": 10,
    "neighbors": 6,
    "rank": 32,
    "ac_temp": 1.6,
    "dcrank": 24,
    "dr": 0.32,
    "adr": 0.16,
    "lr": 0.00055,
    "decay": 0.001,
    "dc_mult": 2.0,
    "start": 100,
    "kmax": 4.0,
    "t": 0.5,
    "boost": 0.0,
    "rankloss": 0.3,
    "latent": 96,
}

K562 = {
    "ctx_id": "r1_m0",
    "ctx": 0.5,
    "res": 0.85,
    "beta": 0.45,
    "ac_gain": 0.7,
    "dc_gain": 0.35,
    "spectrum": {
        "rank": 4,
        "gamma": 0.1,
        "ridge": 0.01,
        "cut": 0.5
    },
    "readout": {
        "params": {
            "threshold": -0.248661,
            "ratio": 0.22,
            "scale": 0.6,
            "sigma": 0.015,
            "agreement": 0.85
        },
        "agreement_rule": [0.3, 2.0, 1.0, 0.95]
    }
}


def at(x, e):
    return x[e[:, 0].long(), e[:, 1].long()]


def gpu_ap(y, s):
    order = s.argsort(descending=True)
    yy = y[order].double()
    z = s[order]
    cnt = yy.cumsum(0)
    end = torch.cat([z[:-1] != z[1:], torch.ones_like(z[:1], dtype=torch.bool)])
    prec = cnt / torch.arange(1, len(y) + 1, device=y.device)
    cc = cnt[end]
    return float((prec[end] * torch.diff(cc, prepend=cc.new_zeros(1))).sum() / cnt[-1])


def threshold(y, p):
    pr, re, t = precision_recall_curve(y, p)
    return float(t[np.argmax(2 * pr[:-1] * re[:-1] / np.maximum(pr[:-1] + re[:-1], 1e-30))])


def metrics(y, p, t):
    b = p >= t
    return dict(
        AUPRC=float(average_precision_score(y, p)),
        AUROC=float(roc_auc_score(y, p)),
        Accuracy=float(accuracy_score(y, b)),
        Precision=float(precision_score(y, b, zero_division=0)),
        Recall=float(recall_score(y, b, zero_division=0)),
        F1=float(f1_score(y, b, zero_division=0)),
        rows=len(y),
        positives=int(y.sum()),
        threshold=float(t),
    )


def loadarr(path, name):
    return torch.from_numpy(np.load(path / (name + ".npy")))


def graph_from_train(train, n):
    d = torch.zeros((n, n), device=train.device, dtype=torch.bool)
    pos = train[train[:, 2] == 1, :2].long()
    d[pos[:, 0], pos[:, 1]] = True
    assert int(d.sum()) == len(pos)
    assert torch.equal(d[train[:, 0].long(), train[:, 1].long()], train[:, 2].bool())
    return d


def load_data(device):
    genes = json.loads((DATA / "genes.json").read_text(encoding="utf-8"))
    if len(set(genes)) != len(genes) or len(genes) != 2574:
        raise ValueError("Invalid K562 gene order")
    c = SimpleNamespace(n=len(genes), device=device, prep=DATA)
    c.t = loadarr(DATA, "train").to(device)
    c.v = loadarr(DATA, "validation").to(device)
    c.y = c.v[:, 2].long()
    c.d = graph_from_train(c.t, c.n)
    c.obs = torch.zeros_like(c.d)
    c.obs[c.t[:, 0].long(), c.t[:, 1].long()] = True
    assert int(c.obs.sum()) == len(c.t) and not at(c.obs, c.v).any()
    c.tf = c.d.any(1).nonzero().flatten()
    c.rna, c.atac = [loadarr(DATA, key).to(device) for key in ("rna", "atac")]
    assert c.rna.shape == c.atac.shape == (c.n, 4846)
    return c


def conditional(d, obs, tf, ridge, missing, steps=320):
    y = d[tf].double()
    known = obs[tf].double()
    z = known - known.mean(1, keepdim=True)
    eye = torch.eye(len(tf), device=y.device, dtype=y.dtype)
    x = torch.cat([y, missing * z], 0)
    mask = (1 - eye).repeat(1, 2)
    w = torch.zeros_like(mask, requires_grad=True)
    b = torch.log(
        (0.5 + y.sum(1, keepdim=True)) / (0.5 + (known - y).sum(1, keepdim=True))
    ).requires_grad_()
    opt = torch.optim.LBFGS(
        [w, b], lr=1.0, max_iter=steps, line_search_fn="strong_wolfe", tolerance_grad=1e-7
    )

    def step():
        opt.zero_grad()
        logits = (w * mask) @ x + b
        loss = (
            known * F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        ).sum() + ridge * w.square().sum() / 2
        loss.backward()
        return loss

    initial = float(opt.step(step))
    last = float(step())
    assert last <= initial + 1e-6 and torch.isfinite(w).all()
    assert (
        not (w.detach()[:, : len(tf)].diag() != 0).any()
        and not w.detach()[:, len(tf) : 2 * len(tf)].diag().any()
    )
    return dict(
        w=w.detach() * mask,
        b=b.detach(),
        logit=((w * mask) @ x + b).detach(),
        initial=initial,
        last=last,
    )


def fit_context(c, opt, steps):
    rid, mis = opt["ctx"].split("_m")
    fit = conditional(c.d, c.obs, c.tf, float(rid[1:]), float(mis), steps)
    t = len(c.tf)
    w = fit["w"]
    assert w.shape == (t, t * 2) and not w[:, :t].diag().any() and not w[:, t:].diag().any()
    seen = c.obs[c.tf].double()
    x = torch.cat(
        [
            c.d[c.tf].double(),
            float(opt["ctx"].split("_m")[-1]) * (seen - seen.mean(1, keepdim=True)),
        ]
    )
    torch.testing.assert_close(w @ x + fit["b"], fit["logit"])
    prior = ((c.d.sum(1, keepdim=True) + 0.15) / (c.obs.sum(1, keepdim=True) + 0.3)).logit()
    z = prior.expand_as(c.d).clone()
    z[c.tf] = fit["logit"].float()
    return prior, z


def fit_plain(c, opt, ac, prior, z):
    m = Model(c, opt, ac).to(c.device)
    params = [[], [], []]
    for name, w in m.named_parameters():
        params[
            2
            if name.startswith(("net.send", "net.recv", "net.kappa"))
            else 1
            if name.startswith(("head", "net.ac_branch"))
            else 0
        ].append(w)
    mult = [1.0, 1.4, opt["dc_mult"]]
    optim = torch.optim.AdamW(
        [dict(params=ws, lr=opt["lr"] * f) for ws, f in zip(params, mult) if ws],
        weight_decay=opt["decay"],
        fused=c.device.type == "cuda",
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=opt["epochs"], eta_min=opt["lr"] * 0.04
    )
    y = c.d.float()
    weight = c.obs.float()
    bias = prior + opt["boost"] * (z - prior)
    assert torch.equal(at(y, c.t), c.t[:, 2].float())
    valid = lambda a: at(a, c.v).double()
    best = -1
    for ep in range(1, opt["epochs"] + 1):
        torch.set_float32_matmul_precision("high")
        m.train()
        m.ramp = 1.0 if not opt["start"] else max(0.0, min(1.0, (ep - opt["start"]) / 150.0))
        optim.zero_grad(set_to_none=True)
        _, res = m(c)
        logits = bias + res
        loss = F.binary_cross_entropy_with_logits(logits, y, weight=weight, reduction="sum") / len(
            c.t
        )
        if opt["rankloss"]:
            loss = loss + opt["rankloss"] * ((logits.sigmoid() - y).square() * weight).sum() / len(
                c.t
            )
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 5.0, error_if_nonfinite=True)
        if ep == 1:
            if m.ramp:
                assert all(float(q.grad.norm()) > 0 for q in m.net.send.parameters())
            assert m.net.ac_branch[0].weight.grad.norm() > 0
            assert torch.isfinite(loss)
        optim.step()
        scheduler.step()
        if ep in (1, 5) or ep % opt["check"] == 0:
            with torch.no_grad():
                torch.set_float32_matmul_precision("highest")
                m.eval()
                _, res = m(c)
                v = valid(bias + res)
                val_ap = gpu_ap(c.y, v.sigmoid())
                if val_ap > best and m.ramp > 0:
                    best = val_ap
                    best_epoch = ep
                    ramp = m.ramp
                    weights = {k: t.clone() for k, t in m.state_dict().items()}
                if ep == 1 or ep % 50 == 0:
                    print(f"Backbone {ep}: validation AUPRC {val_ap:.6f}", flush=True)
                if ep >= opt["min_epochs"] and ep - best_epoch >= opt["patience"]:
                    break
    m.load_state_dict(weights)
    m.ramp = ramp
    print(f"Selected backbone epoch: {best_epoch}", flush=True)
    return m.eval()


def refine(c, backbone, prior, context, epochs):
    model = Joint(c, backbone, prior, context, K562)
    active = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(
        [dict(params=[model.gain], lr=0.012), dict(params=active[1:], lr=0.000035)],
        weight_decay=0.003,
        fused=c.device.type == "cuda",
    )
    assert active[0] is model.gain
    mask, y = c.obs.float(), c.d.float()

    def loss(z):
        return F.binary_cross_entropy_with_logits(z.float(), y, weight=mask, reduction="sum") / len(c.t)

    best = -1.0
    for ep in range(1, epochs + 1):
        model.train()
        model.m.eval()
        opt.zero_grad(set_to_none=True)
        z, h, mid = model()
        extra = sum(loss(model.s + 2 * s) for s in mid) / len(mid)
        risk = loss(z) + 0.045 * extra + 0.08 * (h - model.refh).square().mean()
        risk.backward()
        nn.utils.clip_grad_norm_(active, 1.0, error_if_nonfinite=True)
        if ep == 1:
            assert model.m.net.send[0].weight.grad.norm() > 0
            assert model.m.net.ac_branch[0].weight.grad.norm() > 0
        opt.step()
        del z, h, mid, extra, risk
        if ep == 1 or ep % 10 == 0:
            model.eval()
            with torch.no_grad():
                logits, features, _ = model()
                score = gpu_ap(c.y, at(logits, c.v).sigmoid())
                print(f"Refinement {ep}: validation AUPRC {score:.6f}", flush=True)
                if score > best:
                    best, best_epoch = score, ep
                    selected = features, logits
    print(f"Selected refinement epoch: {best_epoch}", flush=True)
    return selected


def train(c, smoke):
    opt = dict(PLAIN, ctx=K562["ctx_id"])
    if smoke:
        opt.update(epochs=1, start=0, min_epochs=1, check=1)
    print("Fitting training graph context", flush=True)
    prior, context = fit_context(c, opt, 1 if smoke else 320)
    seed()
    ac = ac_features(c.rna, c.atac, opt["neighbors"], opt["ac_temp"], opt["rank"])
    print("Training backbone", flush=True)
    model = fit_plain(c, opt, ac, prior, context)
    torch.set_float32_matmul_precision("highest")
    return refine(c, model, prior, context, 1 if smoke else 120)


def main():
    parser = argparse.ArgumentParser(description="CDSKGRN on K562")
    parser.add_argument("--device", help="Override automatic device selection, e.g. cpu or cuda:0")
    parser.add_argument("--smoke", action="store_true", help="Short end-to-end execution check")
    parser.add_argument("--out", type=Path, help="New directory for predictions and metrics")
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("Choose a new output directory")
    if args.device is None:
        available = torch.cuda.is_available() and torch.cuda.mem_get_info(0)[0] >= 4 * 2**30
        args.device = "cuda" if available else "cpu"
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    if args.smoke:
        print("Smoke test only. Scores do not represent a trained model.", flush=True)
    seed()
    c = load_data(device)
    print(f"K562 on {device}: {c.n} genes, {c.rna.size(1)} cells", flush=True)
    h, logits = train(c, args.smoke)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("Fitting spectral transfer", flush=True)
    fit = fit_transfer(c, h, logits, K562["spectrum"])
    val = predict(c, logits, fit, c.v, K562["readout"])
    cutoff = threshold(c.y.cpu().numpy(), val)
    test = loadarr(DATA, "test").to(device)
    assert not at(c.obs, test).any()
    prob = predict(c, logits, fit, test, K562["readout"])
    labels = test[:, 2].cpu().numpy()
    report = metrics(labels, prob, cutoff)
    report["smoke"] = args.smoke
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        np.savez_compressed(
            args.out / "predictions.npz",
            pairs=test[:, :2].cpu().numpy(), labels=labels, probability=prob,
        )


if __name__ == "__main__":
    main()
