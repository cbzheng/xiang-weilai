"""How outcomes move together once each one's own forecast is taken out: one number per pair, used to draw joint futures.

For two yes/no outcomes it is the correlation of a hidden normal scale that makes the forecast joint count equal the real one.
For an amount and a yes/no outcome, and for two amounts, it has a direct formula.
"""
from __future__ import annotations
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

NODES, W = np.polynomial.legendre.leggauss(24)


def both(h, k, r):
    """P(Z1 > h, Z2 > k) for correlation r, by integrating the bivariate density over the correlation."""
    x = (NODES + 1) / 2 * r
    s = 1 - x ** 2
    d = np.exp(-(h[:, None] ** 2 - 2 * x * h[:, None] * k[:, None] + k[:, None] ** 2) / (2 * s)) / (2 * np.pi * np.sqrt(s))
    return norm.sf(h) * norm.sf(k) + (d * W).sum(1) * r / 2


def rank_of(y, q, levels):
    """Where each true amount fell in its own forecast, as a chance between 0 and 1."""
    u = np.empty(len(y))
    for i in range(len(y)):
        u[i] = np.interp(y[i], q[i], levels, left=levels[0] / 2, right=1 - (1 - levels[-1]) / 2)
    return np.clip(u, .01, .99)


def link(items: list[dict]) -> np.ndarray:
    """items: [{kind: odds|span, y, p}] with p the chance, or for spans the rank from rank_of. NaN where unknown."""
    n = len(items)
    R = np.eye(n)
    for a in range(n):
        for b in range(a):
            A, B = items[a], items[b]
            ok = ~(np.isnan(A["y"]) | np.isnan(B["y"]) | np.isnan(A["p"]) | np.isnan(B["p"]))
            if ok.sum() < 200:
                continue
            ya, yb, pa, pb = A["y"][ok], B["y"][ok], np.clip(A["p"][ok], 1e-3, 1 - 1e-3), np.clip(B["p"][ok], 1e-3, 1 - 1e-3)
            if A["kind"] == "odds" and B["kind"] == "odds":
                h, k, real = norm.isf(pa), norm.isf(pb), (ya * yb).sum()
                f = lambda r: both(h, k, r).sum() - real
                lo, hi = f(-.95), f(.95)
                r = brentq(f, -.95, .95, xtol=1e-3) if lo * hi < 0 else (-.95 if abs(lo) < abs(hi) else .95)
            elif A["kind"] == "span" and B["kind"] == "span":
                r = float(np.mean(norm.ppf(pa) * norm.ppf(pb)))
            else:
                (z, y, p) = (norm.ppf(pa), yb, pb) if A["kind"] == "span" else (norm.ppf(pb), ya, pa)
                r = float((z * (y - p)).sum() / norm.pdf(norm.isf(p)).sum())
            R[a, b] = R[b, a] = np.clip(r, -.95, .95)
    v, U = np.linalg.eigh(R)                          # nearest usable matrix
    R = U @ np.diag(np.maximum(v, 1e-3)) @ U.T
    d = np.sqrt(np.diag(R))
    return R / np.outer(d, d)
