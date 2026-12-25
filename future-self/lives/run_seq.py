"""A network that reads each life in order: one recurrent pass over the interviews, then a forecast from any interview to any gap.

    python -m lives.run_seq <T> [name]

All outcomes and gaps are learned together, so outcomes with few rows borrow from the rest. For amounts it gives eleven
quantiles as well as the mean. Fitted several times leaving out a quarter of the families; the answers are averaged.
"""
from __future__ import annotations
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as fn
from . import bench
from .model import folds

LEVELS = torch.tensor(bench.LEVELS, dtype=torch.float32)


class Reader(nn.Module):
    def __init__(self, wide, kinds, hidden=96, drop=.2):
        super().__init__()
        self.kinds = kinds
        self.inp = nn.Sequential(nn.Linear(wide, hidden), nn.SiLU(), nn.Dropout(drop))
        self.rnn = nn.GRU(hidden, hidden, batch_first=True)
        self.mid = nn.Sequential(nn.Linear(2 * hidden + 3, hidden), nn.SiLU(), nn.Dropout(drop), nn.Linear(hidden, hidden), nn.SiLU())
        self.sizes = [1 if k == "chance" else 12 for k in kinds]
        self.out = nn.Linear(hidden, sum(self.sizes))

    def forward(self, x, i, j, gap):
        """x: people x interviews x inputs. Forecast from interview j of person i over `gap` years."""
        e = self.inp(x)
        h, _ = self.rnn(e)
        g = gap[:, None]
        return self.out(self.mid(torch.cat([h[i, j], e[i, j], g / 5, (g / 5) ** 2, torch.log(g.clamp(min=.3))], 1)))


def split_out(o, sizes):
    return torch.split(o, sizes, 1)


def rising(q):
    m = q[:, 5:6]
    up, dn = fn.softplus(q[:, 6:]).cumsum(1), fn.softplus(q[:, :5]).flip(1).cumsum(1).flip(1)
    return torch.cat([m - dn, m, m + up], 1)


class Lives:
    """Interviews as padded sequences. Inputs are the plain states at each interview, not hand-made summaries."""
    def __init__(self, B, T):
        o = B.o
        keep = [n for n in B.names[:-1] if not any(n.endswith(s) for s in ("_ago1", "_ago2", "_ago4", "_ago6", "_mean", "_sd", "_max", "_last", "_old"))]
        self.cols = keep
        use = np.where(o.year.to_numpy() <= T)[0]
        pid = o.pid.to_numpy()[use]
        first = np.r_[True, pid[1:] != pid[:-1]]
        self.person = np.full(len(o), -1)
        self.place = np.full(len(o), -1)
        who = np.cumsum(first) - 1
        start = np.maximum.accumulate(np.where(first, np.arange(len(use)), 0))
        self.person[use], self.place[use] = who, np.arange(len(use)) - start
        self.fam = o.fam.to_numpy()[use][first]
        raw = np.stack([o[c].to_numpy(np.float32)[use] for c in keep], 1)
        self.len = np.bincount(who)
        self.raw, self.who, self.pos = raw, who, np.arange(len(use)) - start

    def tensor(self, m, s, gone):
        Z = np.clip((self.raw - m) / s, -5, 5)
        Z = np.hstack([np.nan_to_num(Z), np.isnan(self.raw[:, gone])]).astype(np.float32)
        X = np.zeros((len(self.len), self.len.max(), Z.shape[1]), np.float32)
        X[self.who, self.pos] = Z
        return torch.from_numpy(X)


def run(B, T, tr, te, k=4, epochs=14, people=192, lr=2.5e-3, hidden=96, threads=1, half=12., seed=0, say=print):
    torch.set_num_threads(threads)
    kinds = list(B.kinds.values())
    names = list(B.kinds)
    Y = np.stack([B.Y[n] for n in names], 1)
    mu = np.array([0. if kd == "chance" else np.nanmean(Y[tr, j]) for j, kd in enumerate(kinds)])
    sd = np.array([1. if kd == "chance" else np.nanstd(Y[tr, j]) for j, kd in enumerate(kinds)])
    S = ((Y - mu) / sd).astype(np.float32)
    L = Lives(B, T)
    fold = folds(L.fam, k, seed + 9)
    outs = []
    pi, pj = L.person[B.a], L.place[B.a]
    wt = (np.where(B.five, 1., .5) * .5 ** ((T - B.yb) / half)).astype(np.float32)
    for f in range(k):
        torch.manual_seed(seed * 10 + f)
        g = np.random.default_rng(seed * 10 + f)
        teach = fold != f
        t_rows = tr[teach[pi[tr]]]
        inside = teach[L.who]
        m, s = np.nanmean(L.raw[inside], 0), np.nanstd(L.raw[inside], 0) + 1e-6
        gone = np.where(np.isnan(L.raw).mean(0) > .01)[0]
        X = L.tensor(np.nan_to_num(m), np.nan_to_num(s, nan=1.), gone)
        net = Reader(X.shape[2], kinds, hidden)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.03)
        order = np.argsort(pi[t_rows], kind="stable")
        rows = t_rows[order]
        who, begin, count = np.unique(pi[rows], return_index=True, return_counts=True)
        steps = epochs * (len(who) // people + 1)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.2)
        v_rows = tr[~teach[pi[tr]] & B.five[tr] & (B.yb[tr] > T - 4)]
        best, keep = 1e9, None
        for e in range(epochs):
            net.train()
            for c in np.array_split(g.permutation(len(who)), len(who) // people + 1):
                r = np.concatenate([rows[begin[q]:begin[q] + count[q]] for q in c])
                if len(r) > 4000:
                    r = g.choice(r, 4000, replace=False)
                P, idx = np.unique(pi[r], return_inverse=True)
                o = net(X[P], torch.from_numpy(idx), torch.from_numpy(pj[r]), torch.from_numpy(B.gap[r].astype(np.float32)))
                loss = total(o, S[r], wt[r], kinds, net.sizes)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.)
                opt.step(); sch.step()
            if len(v_rows) > 300:
                with torch.no_grad():
                    net.eval()
                    v = float(total(ask(net, X, pi, pj, B.gap, v_rows), S[v_rows], np.ones(len(v_rows), np.float32), kinds, net.sizes))
                if v < best:
                    best, keep = v, {n: p.clone() for n, p in net.state_dict().items()}
        if keep:
            net.load_state_dict(keep)
        net.eval()
        with torch.no_grad():
            outs.append(ask(net, X, pi, pj, B.gap, te))
        say(f"fold {f} check {best:.4f}")
    M, Q = {}, {}
    cut = [split_out(o, net.sizes) for o in outs]
    for j, (n, kd) in enumerate(zip(names, kinds)):
        if np.isfinite(Y[tr, j]).sum() < 1000:
            continue
        if kd == "chance":
            M[n] = np.mean([torch.sigmoid(c[j][:, 0]).numpy() for c in cut], 0)
        else:
            M[n] = np.mean([c[j][:, 0].numpy() for c in cut], 0) * sd[j] + mu[j]
            Q[n] = np.mean([rising(c[j][:, 1:]).numpy() for c in cut], 0) * sd[j] + mu[j]
    return M, Q


def ask(net, X, pi, pj, gap, rows):
    out = []
    for c in np.array_split(rows, len(rows) // 6000 + 1):
        P, idx = np.unique(pi[c], return_inverse=True)
        out.append(net(X[P], torch.from_numpy(idx), torch.from_numpy(pj[c]), torch.from_numpy(gap[c].astype(np.float32))))
    return torch.cat(out)


def total(o, y, w, kinds, sizes):
    y, w, loss = torch.from_numpy(y), torch.from_numpy(w), 0.
    for j, (kd, c) in enumerate(zip(kinds, split_out(o, sizes))):
        ok = ~torch.isnan(y[:, j])
        if ok.sum() < 5:
            continue
        t, v = y[ok, j], w[ok]
        if kd == "chance":
            l = fn.binary_cross_entropy_with_logits(c[ok, 0], t, reduction="none") * 2
        else:
            d = t[:, None] - rising(c[ok, 1:])
            l = .5 * (c[ok, 0] - t) ** 2 + torch.maximum(LEVELS * d, (LEVELS - 1) * d).mean(1)
        loss = loss + (l * v).sum() / v.sum()
    return loss / len(kinds)


if __name__ == "__main__":
    B, T, name = bench.load(), int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "seq"
    tr, te = B.rows(T, extra=150000)
    t0 = time.time()
    M, Q = run(B, T, tr, te, say=lambda *a: print(f"[{T} {time.time() - t0:4.0f}s]", *a, flush=True))
    bench.save(name, T, B, te, M, Q)
