"""Both surveys as one: same columns, person numbers that cannot collide."""
from __future__ import annotations
import pandas as pd
from .panel import check


def both(folder: str = "/home/user/lifework/data/open"):
    from . import nlsy79, nlsy97
    P, W = [], []
    for k, m in enumerate((nlsy79, nlsy97)):
        p, w = m.load(folder)
        w = w[[c for c in w if not any(q in c for q in ("dead", "live_to"))]]      # nothing about death is used anywhere
        check(p, w)
        for t in (p, w):
            t["pid"] = t.pid.astype(int) + k * 1_000_000
        p["fam"] = p.fam.astype(int) + k * 1_000_000
        P.append(p); W.append(w)
    people, waves = pd.concat(P, ignore_index=True), pd.concat(W, ignore_index=True)
    extra = [c for c in waves if c.startswith(("x_", "own_"))]
    return people, waves, extra
