"""The life model: several different learners, each good at something else, averaged with weights found on held-out families.

  trees5    boosted trees on five-year pairs
  treesall  boosted trees on every gap up to seven years, with the gap as an input (far more rows, and recent years count)
  line      ridge / logistic regression on smooth terms (steady where data are thin, can follow a trend past the ages seen)
  net       one small neural network that learns all outcomes and gaps together (outcomes with few rows borrow from the rest)

Every learner is fitted five times, each time leaving out a fifth of the families. The left-out predictions set the weights
and the ranges, so nobody is ever scored by a model that saw them.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.optimize import nnls
from scipy.special import expit, logit

THREADS = 2
LEVELS = np.array([.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95])


def folds(fam, k: int = 5, seed: int = 0):
    f, i = np.unique(fam, return_inverse=True)
    return np.random.default_rng(seed).integers(0, k, len(f))[i]


def design(o: pd.DataFrame, cols: list[str], a, gap) -> np.ndarray:
    X = np.empty((len(a), len(cols) + 1), np.float32)
    for j, c in enumerate(cols):
        X[:, j] = o[c].to_numpy(np.float32)[a]
    X[:, -1] = gap
    return X


# ---- trees
TREE = dict(learning_rate=.05, num_leaves=31, min_data_in_leaf=80, feature_fraction=.5, bagging_fraction=.7, bagging_freq=1,
            lambda_l2=5., max_bin=127, verbosity=-1, num_threads=THREADS, seed=3)


def trees(X, y, fold, kind, k, weight=None, params=None, rounds=1500):
    """Out-of-fold predictions and the five fitted models."""
    pr = {**TREE, **(params or {}), "objective": "binary" if kind == "chance" else "regression", "metric": "binary_logloss" if kind == "chance" else "l2"}
    oof, models = np.full(len(y), np.nan), []
    for f in range(k):
        tr, va = fold != f, fold == f
        d = lgb.Dataset(X[tr], y[tr], weight=None if weight is None else weight[tr], params={"max_bin": pr["max_bin"], "verbosity": -1})
        m = lgb.train(pr, d, rounds, valid_sets=[lgb.Dataset(X[va], y[va], weight=None if weight is None else weight[va], reference=d)],
                      callbacks=[lgb.early_stopping(40, verbose=False)])
        oof[va] = m.predict(X[va], num_threads=THREADS)
        models.append(m)
    return oof, models


# ---- smooth linear terms
class Terms:
    """Standardised inputs, squares, a flag for each missing answer, bends in age, and today's value times age."""
    def fit(self, X, names):
        self.m, self.s = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6
        self.names, self.gone = names, np.where(np.isnan(X).mean(0) > .01)[0]
        self.age = names.index("age")
        self.knots = np.nanquantile(X[:, self.age], [.1, .3, .5, .7, .9])
        self.keep = np.where(np.nanstd(X, 0) > 1e-6)[0]
        return self

    def __call__(self, X):
        Z = np.clip((X - self.m) / self.s, -5, 5)
        g = np.isnan(Z)
        Z = np.nan_to_num(Z)[:, self.keep]
        age = X[:, self.age][:, None]
        bends = np.maximum(age - self.knots, 0) / 10
        az = ((age - self.m[self.age]) / self.s[self.age])
        return np.hstack([Z, Z ** 2 / 3, g[:, self.gone], bends, Z * az, np.ones((len(X), 1))]).astype(np.float64)


def ridge(A, y, lam, kind, sweeps=6):
    p = A.shape[1]
    R = np.eye(p) * lam
    R[-1, -1] = 1e-6
    if kind == "amount":
        return np.linalg.solve(A.T @ A + R, A.T @ y)
    b = np.zeros(p)
    b[-1] = logit(np.clip(y.mean(), 1e-4, 1 - 1e-4))
    for _ in range(sweeps):
        q = expit(A @ b)
        w = np.maximum(q * (1 - q), 1e-5)
        b = np.linalg.solve((A * w[:, None]).T @ A + R, A.T @ (w * (A @ b) + y - q))
    return b


def line(X, y, fold, kind, k, names, lams=(30., 300., 3000.)):
    oof, models = np.full((len(y), len(lams)), np.nan), []
    for f in range(k):
        tr, va = fold != f, fold == f
        t = Terms().fit(X[tr], names)
        A, B = t(X[tr]), t(X[va])
        bs = [ridge(A, y[tr], l, kind) for l in lams]
        models.append((t, bs))
        P = B @ np.array(bs).T
        oof[va] = expit(P) if kind == "chance" else P
    err = ((oof - y[:, None]) ** 2).mean(0)
    j = int(err.argmin())
    return oof[:, j], [(t, bs[j]) for t, bs in models]


def line_predict(models, X, kind):
    P = np.mean([t(X) @ b for t, b in models], 0)
    return expit(P) if kind == "chance" else P


# ---- one network for everything
def torch_net(width_in, outs, width=160, drop=.15):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(width_in, width), nn.SiLU(), nn.Dropout(drop), nn.Linear(width, width), nn.SiLU(), nn.Dropout(drop),
                         nn.Linear(width, width // 2), nn.SiLU(), nn.Linear(width // 2, outs))


class NetIn:
    def fit(self, X):
        self.m, self.s = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6
        self.gone = np.where(np.isnan(X).mean(0) > .01)[0]
        return self

    def __call__(self, X):
        Z = np.clip((X - self.m) / self.s, -5, 5)
        return np.hstack([np.nan_to_num(Z), np.isnan(X[:, self.gone])]).astype(np.float32)


def net(X, Y, kinds, fold, k, epochs=8, batch=4096, lr=2e-3, seed=0, weight=None):
    """Y: rows x outcomes with NaN where unknown. Returns out-of-fold predictions and models."""
    import torch
    torch.set_num_threads(THREADS)
    ch = torch.tensor([kd == "chance" for kd in kinds])
    mu = np.array([0. if kd == "chance" else np.nanmean(Y[:, j]) for j, kd in enumerate(kinds)])
    sd = np.array([1. if kd == "chance" else np.nanstd(Y[:, j]) for j, kd in enumerate(kinds)])
    Ys = ((Y - mu) / sd).astype(np.float32)
    oof, models = np.full(Y.shape, np.nan), []
    for f in range(k):
        torch.manual_seed(seed * 100 + f)
        tr = np.where(fold != f)[0]
        ni = NetIn().fit(X[tr])
        A = torch.from_numpy(ni(X[tr]))
        T = torch.from_numpy(np.nan_to_num(Ys[tr]))
        M = torch.from_numpy(~np.isnan(Ys[tr]))
        W = None if weight is None else torch.from_numpy(weight[tr].astype(np.float32))[:, None]
        m = torch_net(A.shape[1], Y.shape[1])
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=.02)
        steps = epochs * (len(tr) // batch + 1)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.15)
        g = np.random.default_rng(f)
        m.train()
        for _ in range(epochs):
            for i in np.array_split(g.permutation(len(tr)), len(tr) // batch + 1):
                i = torch.from_numpy(i)
                q = m(A[i])
                l = torch.where(ch, torch.nn.functional.binary_cross_entropy_with_logits(q, T[i], reduction="none"), .5 * (q - T[i]) ** 2)
                l = l * M[i] if W is None else l * M[i] * W[i]
                loss = (l.sum(0) / M[i].sum(0).clamp(min=1)).sum()
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        m.eval()
        models.append((ni, m))
        va = fold == f
        oof[va] = net_predict([(ni, m)], X[va], kinds, mu, sd)
    return oof, dict(models=models, kinds=kinds, mu=mu, sd=sd)


def net_predict(models, X, kinds, mu, sd):
    import torch
    with torch.no_grad():
        P = np.mean([np.concatenate([m(torch.from_numpy(c)).numpy() for c in np.array_split(ni(X), len(X) // 50000 + 1)]) for ni, m in models], 0)
    out = P * sd + mu
    for j, kd in enumerate(kinds):
        if kd == "chance":
            out[:, j] = expit(P[:, j])
    return out


def blend(P: np.ndarray, y: np.ndarray, pull: float = .02) -> np.ndarray:
    """Weights that are not negative and sum to one, leaning slightly to equal shares."""
    k = P.shape[1]
    lam = pull * len(y) * y.var()
    A = np.vstack([P, np.ones(k) * 1e3 * np.sqrt(len(y)), np.eye(k) * np.sqrt(lam)])
    b = np.r_[y, 1e3 * np.sqrt(len(y)), np.full(k, np.sqrt(lam) / k)]
    w, _ = nnls(A, b)
    return w / w.sum()
