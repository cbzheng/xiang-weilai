"""The surveys as one: same columns, person numbers that cannot collide."""
from __future__ import annotations
import pandas as pd
from .panel import check


def both(folder: str = "/home/user/lifework/data/open", children=False):
    """children: with the children of the NLSY79 women as a third survey. They carry their mother's family number, so that mother and
    child are never on two sides of a split."""
    from . import nlsy79, nlsy97
    P, W, surveys = [], [], [nlsy79, nlsy97]
    if children:
        from . import nlsya
        surveys.append(nlsya)
    for k, m in enumerate(surveys):
        p, w = m.load(folder)
        w = w[[c for c in w if not any(q in c for q in ("dead", "live_to"))]]      # nothing about death is used anywhere
        check(p, w)
        for t in (p, w):
            t["pid"] = t.pid.astype(int) + k * 1_000_000
        p["fam"] = p.fam.astype(int) + k % 2 * 1_000_000
        P.append(p); W.append(w)
    people, waves = pd.concat(P, ignore_index=True), pd.concat(W, ignore_index=True)
    extra = [c for c in waves if c.startswith(("x_", "own_"))]
    return people, waves, extra
