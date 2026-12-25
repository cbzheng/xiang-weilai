"""The small model behind the conversation: a few answers in, a chance or a range for each outcome out.

It is fitted on the same people as the large model but only on what a person can type into a short form, with answers left
out at random, so a blank is allowed. It is exported as plain numbers that the page runs by itself (talk/futures.js).
"""
from __future__ import annotations
import json
import numpy as np
import torch
import torch.nn.functional as fn

LEVELS = [.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95]
MID = 5


def scaled(v, s):
    """log: hourly money; shift: yearly money, which can be zero."""
    if s.get("f") == "log":
        return np.log(np.maximum(v, s.get("floor", 1)))
    return np.log(np.maximum(v, 0) + 2000) if s.get("f") == "shift" else v


class Inputs:
    """spec: [{id, f: raw|log, floor?, flag: bool}]. Missing answers become 0 with their flag set."""
    def __init__(self, spec, X):
        self.spec = []
        for j, s in enumerate(spec):
            v = X[:, j]
            v = scaled(v, s)
            if np.isnan(v).all():                               # never asked before this year
                self.spec.append({**s, "m": 0., "s": 1., "lo": 0., "hi": 1.})
                continue
            lo, hi = np.nanpercentile(v, [.2, 99.8])
            v = np.clip(v, lo, hi)
            self.spec.append({**s, "m": float(np.nanmean(v)), "s": float(np.nanstd(v) + 1e-6), "lo": float(lo), "hi": float(hi)})

    def __call__(self, X, drop=0., rng=None):
        """drop: how often answers are hidden while fitting. Most rows lose none, some a few, a few nearly all,
        because that is how people fill in forms."""
        n, hide = len(X), {}
        if drop:
            rate = rng.choice([0, .2, .6, 1.], n, p=[1 - 4 * drop, 2 * drop, drop, drop])
            hide = {s["id"]: rng.random(n) < rate for s in self.spec if s["flag"]}
        at = {s["id"]: j for j, s in enumerate(self.spec)}
        out = []
        for j, s in enumerate(self.spec):
            v = scaled(X[:, j].astype(float), s)
            v = np.clip(v, s["lo"], s["hi"])
            gone = np.isnan(v)
            if s["id"] in hide:
                gone = gone | hide[s["id"]]
            if "needs" in s:      # pay does not apply to someone known not to have worked: that is an answer, not a blank
                other = X[:, at[s["needs"]]]
                never = (other == 0) & ~hide.get(s["needs"], np.zeros(n, bool))
                out.append(np.where(gone | never, 0, (v - s["m"]) / s["s"]))
                out.append((gone & ~never).astype(float))
                continue
            out.append(np.where(gone, 0, (v - s["m"]) / s["s"]))
            if s["flag"]:
                out.append(gone.astype(float))
        return np.stack(out, 1).astype(np.float32)


def quantiles(raw):
    """raw: rows x 11 -> increasing quantiles."""
    up, down = fn.softplus(raw[:, MID + 1:]).cumsum(1), fn.softplus(raw[:, :MID]).flip(1).cumsum(1).flip(1)
    m = raw[:, MID:MID + 1]
    return torch.cat([m - down, m, m + up], 1)


def loss_of(out, ys, T, M, W=None):
    tau = torch.tensor(LEVELS)
    total = 0.
    for k, y in enumerate(ys):
        m = M[:, k]
        if not m.any():
            continue
        t = T[m, k]
        if y["kind"] == "odds":
            l = fn.binary_cross_entropy_with_logits(out[m, y["at"]], t, reduction="none")
        else:
            d = t[:, None] - quantiles(out[m, y["at"]:y["at"] + 11])
            l = 2 * torch.maximum(tau * d, (tau - 1) * d).mean(1)
        total = total + (l.mean() if W is None else (l * W[m]).sum() / W[m].sum())
    return total


def fit(X, Y, spec, ys, fold, k=5, width=(96, 64), epochs=14, batch=2048, lr=3e-3, drop=.08, weight=None, threads=2):
    """Y: rows x outcomes on the scale of the outcome (logs taken for f == 'log'), NaN where unknown.
    Returns the exportable model and out-of-fold raw outputs per row (standardised scale)."""
    torch.set_num_threads(threads)
    ys = [dict(y) for y in ys]
    at = 0
    for j, y in enumerate(ys):
        y["at"] = at
        at += 1 if y["kind"] == "odds" else 11
        if y["kind"] == "span":
            y["m"], y["s"] = float(np.nanmean(Y[:, j])), float(np.nanstd(Y[:, j]))
    S = np.stack([Y[:, j] if y["kind"] == "odds" else (Y[:, j] - y["m"]) / y["s"] for j, y in enumerate(ys)], 1)
    ins = Inputs(spec, X)
    oof, nets = np.full((len(X), at), np.nan), []
    for f in range(k):
        torch.manual_seed(f)
        g = np.random.default_rng(f)
        tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
        sizes = [ins(X[:2]).shape[1], *width, at]
        W = [torch.nn.Linear(a, b) for a, b in zip(sizes, sizes[1:])]
        run = lambda x: _forward(W, x)
        par = [p for l in W for p in l.parameters()]
        opt = torch.optim.AdamW(par, lr=lr, weight_decay=.01)
        steps = epochs * (len(tr) // batch + 1)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.2)
        T, M = torch.from_numpy(np.nan_to_num(S[tr]).astype(np.float32)), torch.from_numpy(~np.isnan(S[tr]))
        WT = None if weight is None else torch.from_numpy(weight[tr].astype(np.float32))
        for e in range(epochs):
            A = torch.from_numpy(ins(X[tr], drop, g))
            for i in np.array_split(g.permutation(len(tr)), len(tr) // batch + 1):
                i = torch.from_numpy(i)
                l = loss_of(run(A[i]), ys, T[i], M[i], None if WT is None else WT[i])
                opt.zero_grad(); l.backward(); opt.step(); sch.step()
        with torch.no_grad():
            if len(va):
                oof[va] = run(torch.from_numpy(ins(X[va]))).numpy()
        nets.append([(l.weight.detach().numpy().copy(), l.bias.detach().numpy().copy()) for l in W])
    return dict(spec=ins.spec, ys=ys, nets=nets, inputs=ins), oof


def _forward(W, x):
    for i, l in enumerate(W):
        x = l(x)
        if i < len(W) - 1:
            x = fn.silu(x)
    return x


def raw(model, X):
    """Mean raw output of the five networks (chances: mean logit; ranges: mean of the quantiles)."""
    x = torch.from_numpy(model["inputs"](X))
    outs = []
    with torch.no_grad():
        for n in model["nets"]:
            h = x
            for i, (w, b) in enumerate(n):
                h = h @ torch.from_numpy(w).T + torch.from_numpy(b)
                if i < len(n) - 1:
                    h = fn.silu(h)
            outs.append(h)
    return [o.numpy() for o in outs]


def read(model, outs, y, calibrated=True):
    """Chance per row, or quantiles per row on the outcome's own (log) scale."""
    if y["kind"] == "odds":
        z = np.mean([o[:, y["at"]] for o in outs], 0)
        a, b = (y.get("a", 1), y.get("b", 0)) if calibrated else (1, 0)
        return 1 / (1 + np.exp(-(a * z + b)))
    q = np.mean([quantiles(torch.from_numpy(np.asarray(o[:, y["at"]:y["at"] + 11], np.float32))).numpy() for o in outs], 0)
    if calibrated and "stretch" in y:
        m = q[:, MID:MID + 1]
        q = np.where(np.arange(11) < MID, m + (q - m) * y["stretch"][0], m + (q - m) * y["stretch"][1])
    return q * y["s"] + y["m"]


def line_up(z, t, sweeps=25):
    """Slope and shift that make the chances 1 / (1 + exp(-(a z + b))) agree with what happened (Newton steps)."""
    a, b = 1., 0.
    for _ in range(sweeps):
        p = 1 / (1 + np.exp(-np.clip(a * z + b, -30, 30)))
        w = np.maximum(p * (1 - p), 1e-6)
        g = np.array([((p - t) * z).sum(), (p - t).sum()])
        H = np.array([[(w * z * z).sum(), (w * z).sum()], [(w * z).sum(), w.sum()]]) + 1e-6 * np.eye(2)
        d = np.linalg.solve(H, g)
        a, b = a - d[0], b - d[1]
        if np.abs(d).max() < 1e-8:
            break
    return float(a), float(b)


def calibrate(model, oof, Y):
    """On left-out families: line up chances with what happened, and stretch each side of the range to hold 10% beyond it."""
    for j, y in enumerate(model["ys"]):
        ok = ~np.isnan(Y[:, j]) & ~np.isnan(oof[:, y["at"]])
        if y["kind"] == "odds":
            y["a"], y["b"] = line_up(oof[ok, y["at"]], Y[ok, j])
        else:
            q = quantiles(torch.from_numpy(oof[ok, y["at"]:y["at"] + 11].astype(np.float32))).numpy()
            t = (Y[ok, j] - y["m"]) / y["s"]
            lo, hi = (q[:, MID] - t) / (q[:, MID] - q[:, 1]), (t - q[:, MID]) / (q[:, 9] - q[:, MID])
            y["stretch"] = [float(np.quantile(lo, .9)), float(np.quantile(hi, .9))]


def export(model, path, meta, digits=4):
    r = lambda a: [round(float(v), digits) for v in np.asarray(a).ravel()]
    keep = lambda y: {k: v for k, v in y.items() if k not in ("inputs",)}
    d = {**meta, "levels": LEVELS, "x": model["spec"], "y": [keep(y) for y in model["ys"]],
         "nets": [{"layers": [{"w": r(w.T), "b": r(b)} for w, b in n]} for n in model["nets"]]}
    json.dump(d, open(path, "w"), separators=(",", ":"))
    return d
