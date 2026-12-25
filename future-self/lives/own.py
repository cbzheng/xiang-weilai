"""Test A: against people's own forecasts of their next five years.

Events and years are fixed in PROTOCOL.md, log items 16-20. Everyone is scored on the same event, exactly 60 months after
the interview. The error is the squared gap between the stated chance and what happened (0 or 1).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .score import compare, reliability

EVENTS = {                      # event: (our outcome, own answer, years asked)
    "newchild": ("newchild", "own_newchild", [2001, 2009, 2010, 2011, 2015]),
    "married": ("married", "own_married", [2001, 2009, 2010, 2011]),
    "firstwed": ("firstwed", "own_firstwed", [2000]),
    "student": ("student", "own_student", [2000, 2001]),
    "work20": ("work20", "own_work", [2000]),
}
YEARS = sorted({y for v in EVENTS.values() for y in v[2]})


def table(B, truth: pd.DataFrame, forecasts: dict, survey=1.) -> pd.DataFrame:
    """forecasts: {T: {forecaster: {outcome: chance per row of B.asked(T)}}}. One row per person, event and year asked."""
    t = truth.set_index(["pid", "year"])
    out, seen = [], set()
    for ev, (k, own, years) in EVENTS.items():
        for T in years:
            if T not in forecasts:
                continue
            te = B.asked(T, survey)
            said = B.o[own + "_now"].to_numpy(float)[B.a[te]]
            real = t[ev].reindex(pd.MultiIndex.from_arrays([B.pid[te], np.full(len(te), T)])).to_numpy(float) if ev in t else np.full(len(te), np.nan)
            d = dict(event=ev, year=T, pid=B.pid[te], fam=B.fam[te], age=B.age[te], said=said, real=real, today=B.today[k][te])
            for n, f in forecasts[T].items():
                d[n] = f.get(k, np.full(len(te), np.nan))
            out.append(pd.DataFrame(d))
    d = pd.concat(out, ignore_index=True)
    d = d[d.said.notna() & d.real.notna()].sort_values(["event", "pid", "year"])
    late = d.year.isin([2009, 2010, 2011])                       # the first answer of 2009-2011 is the one used
    d = pd.concat([d[~late], d[late].drop_duplicates(["event", "pid"])], ignore_index=True)
    d["leanless"] = np.clip(d.said - (d.said - d.real).groupby([d.event, d.year]).transform("mean"), 0, 1)
    return d


def results(d: pd.DataFrame, ours="ours", others=("said", "leanless", "today", "group", "xgb", "ours_without_own", "small"), drop50=False, draws=2000) -> dict:
    if drop50:
        d = d[(d.said - .5).abs() > 1e-6]
    out = {}
    for o in others:
        if o not in d or d[o].isna().all():
            continue
        q = d[d[o].notna() & d[ours].notna()]
        rows = [dict(name=e, fam=g.fam.to_numpy(), model=((g[ours] - g.real) ** 2).to_numpy(), base=((g[o] - g.real) ** 2).to_numpy()) for e, g in q.groupby("event")]
        out[o] = compare(rows, draws=draws)
    out["error"] = {c: {e: round(float(((g[c] - g.real) ** 2).mean()), 4) for e, g in d.groupby("event")} for c in [ours, *others] if c in d}
    out["people"] = {e: int(len(g)) for e, g in d.groupby("event")}
    out["said_against_happened"] = {e: [round(100 * float(g.said.mean()), 1), round(100 * float(g.real.mean()), 1), round(100 * float(g[ours].mean()), 1)] for e, g in d.groupby("event")}
    return out


def fared_by(B, d: pd.DataFrame) -> dict:
    """The same split by where the person stood when asked: already married, living with someone, in school."""
    key = pd.MultiIndex.from_arrays([B.o["pid"].to_numpy(), B.o["year"].to_numpy()])
    out = {}
    for e, col in (("married", "married"), ("newchild", "partner"), ("student", "student")):
        g = d[d.event == e]
        s = pd.Series(B.o[col + "_last"].to_numpy(float), key).reindex(pd.MultiIndex.from_arrays([g.pid, g.year])).to_numpy()
        out[e] = dict(by=col, bins={str(v): fared(g[s == v])[e] for v in (0, 1)})
    return out


def fared(d: pd.DataFrame, edges=(0, .001, .1, .25, .4999, .5001, .75, .9, .9999, 1.01)) -> dict:
    """How people who gave a certain number fared: for the page's 'your guess and theirs'."""
    out = {}
    for e, g in d.groupby("event"):
        b = np.digitize(g.said, edges)
        out[e] = [[int(round(100 * x.said.mean())), int(round(100 * x.real.mean())), int(len(x))] for _, x in g.groupby(b)]
    return out
