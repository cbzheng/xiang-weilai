"""TabICL on the bench: a pretrained network that reads example lives next to the person's own and forecasts from them.

    python -m lives.run_icl <T> [outcomes,comma] [examples] [bags]

It is not fitted here; it is shown `examples` real pairs (origin -> outcome) of open people from before T, chosen near the
people to be forecast in age and near T in time, several times over with different examples, and the answers are averaged.
Model: TabICL v2, Soda team at Inria, BSD-3 licence. Weights are read from disk.
"""
from __future__ import annotations
import os
import sys
import time
import warnings
import numpy as np
from . import bench
from .pick import inputs

WEIGHTS = os.environ.get("ICL_WEIGHTS", "/home/user/lifework/weights")
FILES = {k: f"{WEIGHTS}/tabicl-{'classifier' if k == 'chance' else 'regressor'}-v2-20260212.ckpt" for k in ("chance", "amount")}


def chooser(B, tr, T, te, late, how="near", half=8.0):
    """Sampling weights for example rows: recent years count more, and ages the panel does not have count less."""
    w = np.where(B.five[tr], 1.0, 0.0)
    if how == "any":
        return w
    w = w * .5 ** ((T - B.yb[tr]) / half)
    ages = B.age[te]
    lo, hi = np.percentile(ages, [1, 99])
    away = np.maximum(np.maximum(lo - B.age[tr], B.age[tr] - hi), 0)
    w = w * np.exp(-away / 3)
    return w * np.where(B.late[tr] == late, 1.0, .35)       # the same survey first, the other as support


def forecast(B, T, tr, te, k, n=3000, bags=3, how="near", threads=2, cols=None, seed=0):
    import torch
    from tabicl import TabICLClassifier, TabICLRegressor
    warnings.filterwarnings("ignore")
    torch.set_num_threads(threads)
    kind, y = B.kinds[k], B.Y[k]
    mean, quant = np.full(len(te), np.nan), np.full((len(te), 11), np.nan)
    cols = inputs(B, T, tr, k, 40, threads=threads) if cols is None else cols
    for late in np.unique(B.late[te]):
        s = np.where(B.late[te] == late)[0]
        w = chooser(B, tr, T, te[s], late, how) * ~np.isnan(y[tr])
        if (w > 0).sum() < 200:
            continue
        Xt, ms, qs = B.X(te[s])[:, cols], [], []
        for b in range(bags):
            r = np.random.default_rng(seed + 100 * b)
            c = r.choice(tr, min(n, int((w > 0).sum())), replace=False, p=w / w.sum())
            m = (TabICLClassifier if kind == "chance" else TabICLRegressor)(n_estimators=1, device="cpu", allow_auto_download=False, model_path=FILES[kind], random_state=b)
            m.fit(B.X(c)[:, cols], y[c] if kind == "amount" else y[c].astype(int))
            if kind == "chance":
                ms.append(m.predict_proba(Xt)[:, 1])
            else:
                z = m.predict(Xt, output_type=["mean", "quantiles"], alphas=list(bench.LEVELS))
                ms.append(z["mean"]); qs.append(z["quantiles"])
        mean[s] = np.mean(ms, 0)
        if qs:
            quant[s] = np.sort(np.mean(qs, 0), 1)
    return mean, quant


def everything(B, T, tr, te, n=2000, bags=2, threads=1, only=None):
    M, Q = {}, {}
    for k in B.kinds:
        if (only is None or k in only) and np.isfinite(B.Y[k][tr]).sum() > 1000:
            M[k], q = forecast(B, T, tr, te, k, n, bags, threads=threads)
            if B.kinds[k] == "amount":
                Q[k] = q
    return M, Q


if __name__ == "__main__":
    B, T = bench.load(), int(sys.argv[1])
    ks = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] else list(B.kinds)
    n, bags = int(sys.argv[3]) if len(sys.argv) > 3 else 3000, int(sys.argv[4]) if len(sys.argv) > 4 else 3
    how = sys.argv[5] if len(sys.argv) > 5 else "near"
    tr, te = B.rows(T)
    t0, M, Q = time.time(), {}, {}
    for k in ks:
        M[k], q = forecast(B, T, tr, te, k, n, bags, how)
        if B.kinds[k] == "amount":
            Q[k] = q
        ok = ~np.isnan(B.Y[k][te])
        print(k, T, f"{n}x{bags} {how}", round(float(np.nanmean((M[k] - B.Y[k][te])[ok] ** 2)), 5), f"{time.time() - t0:.0f}s", flush=True)
    bench.save(sys.argv[6] if len(sys.argv) > 6 else "icl", T, B, te, M, Q)
