"""Networks that learn all outcomes and all gaps together from each person's life so far.

    python -m lives.run_seq <T> [name]

A net sees the answers at the interview, the last answers and what they add up to so far, and the gap. Outcomes with few rows
borrow from the rest. For amounts it gives eleven quantiles as well as the mean. Several nets are fitted from different starts
on everyone in the fit rows, and their answers are averaged.

What mattered, found on held-out families and later years inside the fit rows:
  pairs with short gaps count more than five-year pairs: only they show the newest years and the oldest ages
  mood and job satisfaction are measured against the average of their own survey, because the two surveys ask differently
  wider layers, a little noise on the inputs while learning, and averaging several nets
What did not: reading the interviews one by one with a recurrent pass, once these summaries are there; starting amounts from the last
answer; steps in age or in other numbers; more rows; heavier weights on recent years; further targets; one net for chances and one for
amounts.
"""
from __future__ import annotations
import mmap
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as fn
from . import bench

LEVELS = torch.tensor(bench.LEVELS, dtype=torch.float32)
MADE = ("_ago1", "_ago2", "_ago4", "_ago6", "_mean", "_sd", "_max", "_last", "_old")      # the hand-made summaries of pairs.py
OWN_SCALE = ("mood", "jobsat", "satisfaction")                                            # asked differently in the two surveys
SET = dict(nets=6, width=192, drop=.25, noise=.2, epochs=14, people=192, most=4000, lr=2.5e-3, decay=.03, short=1.5, half=12.)


# ---- inputs
def release(B):
    """Hand back the pages of the mapped bench file. They stay in the shared cache."""
    try:
        B.o._m._mmap.madvise(mmap.MADV_DONTNEED)
    except (AttributeError, ValueError, OSError):
        pass


def table(B, use, cols, fit, late):
    """Interviews x inputs in standard units: blanks at the average, plus a flag for every answer that is often missing.
    Scales come from `fit` interviews only. Half precision, so that a table stays near 0.2 GB."""
    plan, i = [], late.astype(int)
    read = lambda k: B.o[k].to_numpy(np.float32)[use]
    for n, k in enumerate(cols):
        v = read(k)
        g = np.isfinite(v)
        f = v[fit & g]
        if len(f) >= 50 and f.std() > 1e-6:
            lo, hi = np.percentile(f, [.2, 99.8])
            f = np.clip(f, lo, hi)
            m, s = np.full(3, f.mean(), np.float32), np.full(3, f.std() + 1e-6, np.float32)
            if k.startswith(OWN_SCALE) and not k.endswith(("_old", "_sd")):
                for j in (0, 1, 2):
                    h = np.clip(v[fit & g & (i == j)], lo, hi)
                    if len(h) > 300:
                        m[j], s[j] = h.mean(), h.std() + 1e-6
            plan.append((k, lo, hi, m, s, bool((~g).mean() > .01)))
        if n % 40 == 39:
            release(B)
    wide = [4 if k == "region" else 1 + flag for k, *_, flag in plan]
    Z, j = np.zeros((len(use), sum(wide)), np.float16), 0
    for n, (k, lo, hi, m, s, flag) in enumerate(plan):
        v = read(k)
        if k == "region":                                             # a name, not a quantity
            Z[:, j:j + 4] = v[:, None] == np.arange(1, 5)
        else:
            Z[:, j] = np.nan_to_num(np.clip((np.clip(v, lo, hi) - m[i]) / s[i], -4, 4))
            if flag:
                Z[:, j + 1] = np.isnan(v)
        j += wide[n]
        if n % 40 == 39:
            release(B)
    release(B)
    return torch.from_numpy(Z)


# ---- the network
class Chance:
    """Random masks and noise cut from long stretches drawn once: far cheaper than drawing them at every step."""
    def __init__(self, p, size=1 << 22):
        self.keep, self.bell = (torch.rand(size) >= p).float() / (1 - p), torch.randn(size)

    def cut(self, pool, like, n):
        k = n * like.shape[1]
        o = int(torch.randint(len(pool) - k, (1,)))
        return pool[o:o + k].view(n, like.shape[1])

    def drop(self, x, row=None, n=None):
        """Dropout; with `row`, all rows that belong together lose the same units."""
        m = self.cut(self.keep, x, n or len(x))
        return x * (m if row is None else m[row])

    def blur(self, x, s):
        return x + s * self.cut(self.bell, x, len(x))


class Net(nn.Module):
    def __init__(self, now, made, outs, width):
        super().__init__()
        self.now, self.made = nn.Linear(now, width), nn.Linear(made, width)
        self.join, self.gap = nn.Linear(2 * width, width), nn.Linear(3, width, bias=False)
        self.mid, self.out = nn.Linear(width, width), nn.Linear(width, outs)

    def forward(self, now, made, row, gap, luck=None, noise=0.):
        """now, made: one line per origin; row, gap: one entry per forecast, so that several gaps share the work on their origin."""
        drop = luck.drop if luck else lambda x, *_: x
        if luck and noise:
            now, made = luck.blur(now, noise), luck.blur(made, noise)
        z = self.join(torch.cat([drop(fn.silu(self.now(now))), drop(fn.silu(self.made(made)))], 1))
        z = drop(fn.silu(z[row] + self.gap(gap)), row, len(z))
        return self.out(fn.silu(self.mid(z)))


def rising(q):
    """Raw numbers to eleven quantiles in rising order, built outwards from the middle one."""
    m = q[..., 5:6]
    up, dn = fn.softplus(q[..., 6:]).cumsum(-1), fn.softplus(q[..., :5]).flip(-1).cumsum(-1).flip(-1)
    return torch.cat([m - dn, m, m + up], -1)


def miss(o, y, known, w, yes):
    """Every outcome counts the same. Yes/no: log loss. Amounts: squared error of the mean, and the quantile loss on every third row."""
    a = known * w[:, None]
    per = lambda l, a: ((l * a).sum(0) / (a.sum(0) + 1e-6)).sum()
    t, b = y[:, yes:], a[:, yes:]
    q = o[:, yes:].reshape(len(o), -1, 12)
    d = t[::3, :, None] - rising(q[::3, :, 1:])
    return (2 * per(fn.binary_cross_entropy_with_logits(o[:, :yes], y[:, :yes], reduction="none"), a[:, :yes])
            + .5 * per((q[..., 0] - t) ** 2, b) + per(torch.maximum(LEVELS * d, (LEVELS - 1) * d).mean(-1), b[::3])) / y.shape[1]


# ---- fitting and forecasting
def run(B, T, tr, te, threads=1, seed=0, say=print, **change):
    """tr: rows to fit on, all known by T. te: rows to forecast; they may come from several rounds, also after T, and may have no
    outcome. Returns {outcome: mean} and {amount: rows x 11 quantiles}."""
    torch.set_num_threads(threads)
    c = {**SET, **change}
    names = sorted(B.kinds, key=lambda k: B.kinds[k] != "chance")      # yes/no outcomes first
    yes = sum(B.kinds[k] == "chance" for k in names)

    # interviews that serve as origins
    fits = np.unique(B.a[tr])
    use = np.union1d(fits, B.a[te])
    fit, late = np.isin(use, fits), (B.o.late.to_numpy() + (B.o["child"].to_numpy() if "child" in B.o else 0))[use]
    made = {k for k in B.names[:-1] if k.endswith(MADE)}
    now, sums = (table(B, use, [k for k in B.names[:-1] if (k in made) == m], fit, late) for m in (False, True))

    # rows person by person, their weights, and outcomes in standard units
    tr = tr[np.argsort(B.pid[tr], kind="stable")]
    _, begin, count = np.unique(B.pid[tr], return_index=True, return_counts=True)
    w = np.where(B.five[tr], 1., c["short"]) * .5 ** ((T - B.yb[tr]) / c["half"])
    Y = np.stack([B.Y[k][tr] for k in names], 1).astype(np.float32)
    known, young, young_te = np.isfinite(Y), B.survey[tr].astype(int), B.survey[te].astype(int)
    mu, sd = np.zeros((3, len(names))), np.ones((3, len(names)))
    for j in range(yes, len(names)):
        for s in (0, 1, 2):
            v = Y[known[:, j] & (young == s), j] if names[j] in OWN_SCALE else []
            v = v if len(v) > 300 else Y[known[:, j], j]
            if len(v):
                mu[s, j], sd[s, j] = v.mean(dtype=float), v.std(dtype=float) + 1e-6
    enough = known.sum(0) >= 1000
    Y, known = torch.from_numpy(np.where(known, (Y - mu[young]) / sd[young], 0).astype(np.float32)), torch.from_numpy(known)

    def ask(net, rows, luck=None):
        """One net's forecasts for these rows. While learning, sizes are rounded up: half-precision kernels are built for each size."""
        o, row = np.unique(np.searchsorted(use, B.a[rows]), return_inverse=True)
        if luck:
            o = np.r_[o, np.repeat(o[:1], -len(o) % 512)]
        g = B.gap[rows].astype(np.float32)[:, None]
        g = torch.from_numpy(np.hstack([g / 5, (g / 5) ** 2, np.log(np.maximum(g, .3))]))
        o = torch.from_numpy(o)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=luck is not None):
            return net(now[o].float(), sums[o].float(), torch.from_numpy(row), g, luck, c["noise"]).float()

    out = []
    for f in range(c["nets"]):
        t0 = time.time()
        torch.manual_seed(100 * seed + f)
        r, luck = np.random.default_rng(100 * seed + f), Chance(c["drop"])
        net = Net(now.shape[1], sums.shape[1], yes + 12 * (len(names) - yes), c["width"])
        opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["decay"])
        per = len(begin) // c["people"] + 1
        rate = torch.optim.lr_scheduler.OneCycleLR(opt, c["lr"], total_steps=c["epochs"] * per, pct_start=.2, final_div_factor=1e3)
        for _ in range(c["epochs"]):
            for b in np.array_split(r.permutation(len(begin)), per):   # a batch is a few hundred people with all their rows
                q = np.concatenate([np.arange(begin[i], begin[i] + count[i]) for i in b])
                v = w[q]
                if len(q) > c["most"]:                                # too many rows: draw them in proportion to their weight
                    d = np.argpartition(-(np.log(v) + r.gumbel(size=len(q))), c["most"])[:c["most"]]
                    q, v = q[d], np.ones(c["most"])
                pad = -len(q) % 512
                q, v = np.r_[q, np.repeat(q[:1], pad)], np.r_[v / v.mean(), np.zeros(pad)]
                loss = miss(ask(net, tr[q], luck), Y[q], known[q], torch.from_numpy(v.astype(np.float32)), yes)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.)
                opt.step()
                rate.step()
        with torch.no_grad():
            out.append(torch.cat([ask(net, q) for q in np.array_split(te, len(te) // 5000 + 1)]))
        say(f"net {f + 1} of {c['nets']}: {time.time() - t0:.0f}s, loss {float(loss.detach()):.4f}")

    mean, quant = {}, {}
    for j, k in enumerate(names):
        if not enough[j]:
            continue
        if j < yes:
            mean[k] = np.mean([torch.sigmoid(o[:, j]).numpy() for o in out], 0)
        else:
            q = [o[:, yes + 12 * (j - yes):][:, :12] for o in out]
            m, s = mu[young_te, j], sd[young_te, j]
            mean[k] = np.mean([v[:, 0].numpy() for v in q], 0) * s + m
            quant[k] = np.mean([rising(v[:, 1:]).numpy() for v in q], 0) * s[:, None] + m[:, None]
    return mean, quant


if __name__ == "__main__":
    B, T, name = bench.load(), int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "seq"
    tr, te = B.rows(T)
    t0 = time.time()
    m, q = run(B, T, tr, te, say=lambda *a: print(f"[{T} {time.time() - t0:4.0f}s]", *a, flush=True))
    bench.save(name, T, B, te, m, q)
