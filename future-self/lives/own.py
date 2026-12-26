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
# The second set, NLSY79: how many more children people expected and how soon, which is a plain yes or no to "a child within five years".
SECOND = {"newchild": ("newchild", "own_newchild", [1983, 1984, 1985, 1986, 1988, 1990, 1992, 1994])}
# The third set, the children of the NLSY79 women: the same question, asked in every round.
THIRD = {"newchild": ("newchild", "own_newchild", list(range(1994, 2016, 2)))}
# Answers given between two fits use the nearest fit that is at most one year later than the answer; its outcome is still years ahead.
FIT = {2010: 2009, 2011: 2009, 1983: 1984, 1985: 1984, 1986: 1984, 1988: 1989, 1990: 1989, 1992: 1989}


def survey_of(pid):
    """0 NLSY79, 1 NLSY97, 2 the children, whose own numbers run past a million."""
    return np.minimum(np.asarray(pid) // 1_000_000, 2)


def truth(folder=None, children=False) -> pd.DataFrame:
    """What was so exactly 60 months after each interview, all surveys, person numbers as in load.both()."""
    from . import nlsy79, nlsy97
    out, surveys = [], [nlsy79, nlsy97]
    if children:
        from . import nlsya
        surveys.append(nlsya)
    for k, m in enumerate(surveys):
        t = m.truth(folder) if folder else m.truth()
        t = t.drop(columns=[c for c in t if c in ("known", "fam")])
        t["pid"] = t.pid.astype(int) + k * 1_000_000
        out.append(t)
    return pd.concat(out, ignore_index=True)


def asked(B, T):
    """Every answer that the fit of year T forecasts: {(survey, year asked): rows}."""
    got = {(1., a): B.asked(a, 1.) for a in YEARS if FIT.get(a, a) == T} | {(0., a): B.asked(a, 0.) for a in SECOND["newchild"][2] if FIT.get(a, a) == T}
    return {k: v for k, v in got.items() if len(v)}


def table(B, truth: pd.DataFrame, forecasts: dict, survey=1., events=None) -> pd.DataFrame:
    """forecasts: {T: {forecaster: {outcome: chance per row of B.asked(T, survey)}}}. One row per person, event and year asked."""
    t = truth.set_index(["pid", "year"])
    out = []
    for ev, (k, own, years) in (events or EVENTS).items():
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


def fair(B, truth: pd.DataFrame, d: pd.DataFrame, survey=0.) -> np.ndarray:
    """For plain answers: a yes counts as the share of yes-sayers of that round who turned out right, a no likewise, learned from
    people who are not scored. That share could not be known at the time, so this is kinder to people than a real forecast."""
    t, out = truth.set_index(["pid", "year"]).newchild, np.full(len(d), np.nan)
    o, year = B.o, B.o["year"].to_numpy()
    mine = survey_of(o["pid"].to_numpy()) == survey
    pid, said = o["pid"].to_numpy(), o["own_newchild_now"].to_numpy(float)
    scored = np.isin(pid, np.unique(B.pid[B.panel]))
    for T in d.year.unique():
        q = np.where(mine & (year == T) & ~np.isnan(said) & ~scored)[0]
        r = t.reindex(pd.MultiIndex.from_arrays([pid[q], year[q]])).to_numpy(float)
        for v in (0., 1.):
            m = (d.year == T).to_numpy() & (d.said == v).to_numpy()
            out[m] = np.nanmean(r[said[q] == v])
    return out


EDGES = [.0001, .1, .2, .3, .4, .4999, .5001, .6, .7, .8, .9, .9999]


def meant(B, truth: pd.DataFrame, d: pd.DataFrame, earlier=None) -> np.ndarray:
    """What a stated chance turned out to mean: each answer becomes the share of people giving about that answer for whom it came true,
    learned from people who are not scored and were asked in the same round (2009 to 2011 count as one). Nobody could have known that
    share at the time, so this is kinder to people than a real forecast. What came of the answers of 2015 is sealed for everyone, so
    they are read by those of 2009 to 2011. earlier=2001: for the answers of 2009 to 2011 alone, learned from the answers of 2001,
    whose outcomes were known by then. Small groups lean to the average of all."""
    t, out = truth.set_index(["pid", "year"]), np.full(len(d), np.nan)
    year, pid = (B.o[c].to_numpy() for c in ("year", "pid"))
    scored, rounds = np.isin(pid, np.unique(B.pid[B.panel])), [2009, 2010, 2011]
    for (ev, T), i in d.reset_index(drop=True).groupby(["event", "year"]).groups.items():
        if earlier and (earlier not in EVENTS[ev][2] or T not in rounds):
            continue
        said = B.o[EVENTS[ev][1] + "_now"].to_numpy(float)
        q = np.where((survey_of(pid) == 1) & np.isin(year, [earlier] if earlier else rounds if T in rounds + [2015] else [T]) & ~np.isnan(said) & ~scored)[0]
        r = t[ev].reindex(pd.MultiIndex.from_arrays([pid[q], year[q]])).to_numpy(float)
        b, r = np.digitize(said[q], EDGES)[~np.isnan(r)], r[~np.isnan(r)]
        share = np.array([(r[b == v].sum() + 10 * r.mean()) / ((b == v).sum() + 10) for v in range(len(EDGES) + 1)])
        out[i] = share[np.digitize(d.said.to_numpy()[i], EDGES)]
    return out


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


def fared(d: pd.DataFrame, edges=(0, .001, .1, .25, .4999, .5001, .75, .9, .9999, 1.01), least=60) -> dict:
    """How people who gave a certain number fared: for the page's 'your guess and theirs'. Groups of fewer than `least` people are left blank: the page
    would not show them, so its file does not hold them either."""
    out = {}
    for e, g in d.groupby("event"):
        b = np.digitize(g.said, edges)
        out[e] = [[int(round(100 * x.said.mean())), int(round(100 * x.real.mean())), int(len(x))] if len(x) >= least else [int(round(100 * x.said.mean())), None, 0] for _, x in g.groupby(b)]
    return out
