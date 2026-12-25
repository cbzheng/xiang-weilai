"""From interviews to forecasting rows.

An origin is one interview of one person: everything known then, and nothing later.
A pair is an origin and a later interview of the same person. Five-year pairs are what is judged;
pairs with other gaps may be used for fitting, because they also show how lives move.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

STATE = ["work", "looking", "hours", "hoursyear", "pay", "weeks", "jobs", "tenure", "earnings", "income", "wealth", "jobsat",
         "school", "degree", "student", "married", "partner", "kids", "youngest", "owner", "athome", "household", "urban",
         "limits", "health", "mood", "happy", "satisfaction"]
LOGGED = {"pay": 1.0}                                            # log(max(value, floor))
SHIFTED = {"earnings": 2000.0, "income": 2000.0}                 # log(value + shift): zeros stay finite
AGO = (1, 2, 4, 6)                                                # years back


def scale(name: str, v):
    v = np.asarray(v, float)
    if name in LOGGED:
        return np.log(np.maximum(v, LOGGED[name]))
    if name in SHIFTED:
        return np.log(np.maximum(v, 0) + SHIFTED[name])
    if name == "wealth":
        return np.sign(v) * np.log1p(np.abs(v) / 1000)
    return v


def origins(people: pd.DataFrame, waves: pd.DataFrame, extra: list[str] = ()) -> pd.DataFrame:
    """One row per interview with what was known at that moment. Column names: <state>, <state>_ago2, <state>_mean ..."""
    w = waves.merge(people.drop(columns=["survey"]), on="pid", validate="m:1").sort_values(["pid", "when"], kind="stable").reset_index(drop=True)
    pid = w.pid.to_numpy()
    n = len(w)
    first = np.r_[True, pid[1:] != pid[:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(n), 0))
    when = w["when"].to_numpy(float)
    out = {"pid": pid, "fam": w.fam.to_numpy(), "year": w.year.to_numpy(), "when": when, "age": w.age.to_numpy(float),
           "woman": w.woman.to_numpy(float), "born": w.born.to_numpy(float)}
    for c in ("mother_school", "father_school", "both_parents", "siblings", "abroad"):
        if c in w:
            out[c] = w[c].to_numpy(float)
    if "ability" in w:      # only once the result was known
        out["ability"] = np.where(w.year.to_numpy() >= w.ability_year.to_numpy(float), w.ability.to_numpy(float), np.nan)
    if "region" in w:
        out["region"] = w.region.to_numpy(float)
    out["seen"] = (np.arange(n) - start).astype(float)           # interviews before this one
    out["since"] = np.where(first, np.nan, when - np.r_[np.nan, when[:-1]])

    # For every row, the row index of the latest interview at least (a - 0.3) years earlier.
    back = {}
    order = np.arange(n)
    for a in AGO:
        idx = np.full(n, -1)
        j = 0
        for i in range(n):
            if first[i]:
                j = i
            while j < i and when[j] <= when[i] - (a - 0.3):
                j += 1
            k = j - 1
            if k >= start[i] and when[k] > when[i] - (a + 2.6):   # not older than about two and a half years too much
                idx[i] = k
        back[a] = idx
    group = pd.Series(order).groupby(pid, sort=False)
    for c in [c for c in STATE if c in w and w[c].notna().any()]:
        v = scale(c, w[c])
        s = pd.Series(v)
        g = s.groupby(pid, sort=False)
        last = g.ffill().to_numpy()
        out[c] = v
        out[c + "_last"] = last
        known = pd.Series(np.where(np.isnan(v), np.nan, when)).groupby(pid, sort=False).ffill().to_numpy()
        out[c + "_old"] = when - known
        for a in AGO:
            i = back[a]
            out[f"{c}_ago{a}"] = np.where(i >= 0, last[np.maximum(i, 0)], np.nan)
        csum, cnt = g.cumsum().to_numpy(), pd.Series(~np.isnan(v)).groupby(pid, sort=False).cumsum().to_numpy().astype(float)
        csum = pd.Series(np.nan_to_num(v)).groupby(pid, sort=False).cumsum().to_numpy()
        csq = pd.Series(np.nan_to_num(v) ** 2).groupby(pid, sort=False).cumsum().to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = csum / cnt
            out[c + "_mean"] = np.where(cnt > 0, mean, np.nan)
            out[c + "_sd"] = np.where(cnt > 2, np.sqrt(np.maximum(csq / cnt - mean ** 2, 0)), np.nan)
        out[c + "_max"] = g.cummax().groupby(pid, sort=False).ffill().to_numpy()
    for c in extra:                                              # carried forward from the last time it was asked
        v = np.log(np.maximum(w[c].to_numpy(float), 0) + 2000) if c in ("x_spouse_earn", "x_parents_poor") else w[c].to_numpy(float)
        out[c] = pd.Series(v).groupby(pid, sort=False).ffill().to_numpy()
        if c.startswith("own_"):
            out[c + "_now"] = v                                  # said at this very interview
    for c in [c for c in w if c.startswith("event_")]:
        out[c] = w[c].to_numpy(float)
        out[c + "_known"] = pd.Series(out[c]).groupby(pid, sort=False).ffill().to_numpy()
    return pd.DataFrame(out)


def pairs(o: pd.DataFrame, longest: float = 7.0) -> pd.DataFrame:
    """All (origin row, later row) of the same person up to `longest` years apart. five = the judged pair of that origin."""
    pid, when, year = o.pid.to_numpy(), o["when"].to_numpy(), o.year.to_numpy()
    n = len(o)
    A, B = [], []
    k = 1
    while True:
        i = np.arange(n - k)
        ok = (pid[i] == pid[i + k]) & (year[i + k] - year[i] <= longest)
        if not ok.any():
            break
        A.append(i[ok]); B.append(i[ok] + k)
        k += 1
    a, b = np.concatenate(A), np.concatenate(B)
    p = pd.DataFrame({"a": a, "b": b, "gap": when[b] - when[a], "rounds": year[b] - year[a]})
    p = p.sort_values(["a", "b"], kind="stable").reset_index(drop=True)
    near = p[(p.rounds >= 4) & (p.rounds <= 6)].copy()
    near["off"] = (near.rounds - 5).abs() - 0.1 * (near.rounds > 5)      # 4 and 6 equally close: take 6
    best = near.sort_values(["a", "off"], kind="stable").drop_duplicates("a").index
    p["five"] = False
    p.loc[best, "five"] = True
    return p


# What is forecast. kind: chance (yes/no) or amount. today: what "same as today" says.
def outcomes(o: pd.DataFrame, p: pd.DataFrame, names: list[str]) -> dict[str, dict]:
    a, b = p.a.to_numpy(), p.b.to_numpy()
    col = lambda c, i: o[c].to_numpy(float)[i]
    out = {}
    for k in names:
        if k in ("work", "married", "partner", "owner", "student", "athome", "happy"):
            out[k] = dict(kind="chance", y=col(k, b), today=col(k + "_last", a))
        elif k == "moreschool":
            y0, y1 = col("school_last", a), col("school", b)      # asked, not carried forward
            out[k] = dict(kind="chance", y=np.where(np.isnan(y0 + y1), np.nan, (y1 - y0 >= 1).astype(float)), today=np.where(np.isnan(y0), np.nan, 0.0))
        elif k == "firstwed":                                    # never married so far -> married at any time by then
            y0, y1 = col("event_everwed_known", a), col("event_everwed", b)
            out[k] = dict(kind="chance", y=np.where((y0 == 0) & ~np.isnan(y1), y1, np.nan), today=np.where(y0 == 0, 0.0, np.nan))
        elif k == "poorhealth":
            y, y0 = col("health", b), col("health_last", a)
            out[k] = dict(kind="chance", y=np.where(np.isnan(y), np.nan, (y <= 2).astype(float)), today=np.where(np.isnan(y0), np.nan, (y0 <= 2).astype(float)))
        elif k == "pay":
            on = col("work", b)
            out[k] = dict(kind="amount", y=np.where(on == 1, col("pay", b), np.nan), today=col("pay_last", a))
        elif k == "newchild":
            y0, y1 = col("kids_last", a), col("kids", b)
            out[k] = dict(kind="chance", y=np.where(np.isnan(y0 + y1), np.nan, (y1 > y0).astype(float)), today=np.where(np.isnan(y0), np.nan, 0.0))
        elif k == "work20":                                      # more than 20 hours of paid work a week
            h, h0 = col("hours", b), col("hours_last", a)
            out[k] = dict(kind="chance", y=np.where(np.isnan(h), np.nan, (h > 20).astype(float)), today=np.where(np.isnan(h0), np.nan, (h0 > 20).astype(float)))
        elif k == "hours":
            out[k] = dict(kind="amount", y=np.where(col("work", b) == 1, col("hours", b), np.nan), today=col("hours_last", a))
        else:
            out[k] = dict(kind="amount", y=col(k, b), today=col(k + "_last", a))
    return out


def columns(o: pd.DataFrame) -> list[str]:
    """Input columns. The calendar year is left out: a model as of year T can never have seen the year it speaks about."""
    return [c for c in o if c not in ("pid", "fam", "year", "when") and not c.startswith("event_") and o[c].notna().any() and o[c].nunique() > 1]
