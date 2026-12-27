"""Weights for people whom SIPP met at the first and at the fourth interview, three years apart, to make up for those who moved out and were not found again
(PROTOCOL.md, item 83).

    weights(people, waves, field, marches)    pid -> weight, for everybody of 16 to 35 at the first interview who was met at the fourth as well
                                              people, waves = sipp.load(), field = sipp.fieldwork(), marches = {year: cps.march(year)} for the years of the
                                              fourth interviews

SIPP loses people who move. Where a parent is still interviewed three years later, 38% of the young have left home; of those who left 33% are met themselves,
of those still at home 84%. Where one of a couple is still met, 12.7% are no longer together, in the pairs 9%. The weights are made in two steps:

1. Pairs start with the weight of the first interview (`fair`) times FACTORS: 2.5 if someone has left their parents since, else 1.6 if the partner is gone,
   else 2 if there is a new one.
2. Then they are moved as little as possible until both ends are right (raking; Hirano, Imbens, Ridder and Rubin 2001). The first interviews are those of
   everybody met then: parents, partner, marriage, children, home, work, school and degree by age. The fourth have as many at home, with a partner, married,
   in a home of their own, at work and in school at each age as the CPS of that March, plus DISTANCE: how far SIPP is from the CPS where it meets people for
   the first time and has lost nobody. So the averages of these six at the fourth interview come from the CPS and prove nothing; what people went through
   between the interviews does.

Neither step will do alone. Held against what they are not made to fit (where the children of parents still met are, couples as seen by whoever is still met,
years of marriage told at fresh first interviews, partners found and kept in the older surveys), the weights miss on average, in standard errors: `fair` alone
3.4; the second step alone 2.0 (the shares are right, but too few leave, part or marry); the first step alone 1.1 (too many leave home); both .7. Other factors
to start from, 2 to 3, 1.25 to 2 and 2 to 2.5, give .8 to 1. In the end someone who left home counts 1.9 times as much as someone who did not, someone who lost
a partner 1.6 times and someone who found one 2.0 times (standard errors .1). The pairs of a panel are then worth 70% of their number.

For pairs one and two years apart there is no second step. There the factors 2, 1.4 and 2 fit best, whatever the distance; three years apart they miss by .9.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

FACTORS = (2.5, 1.6, 2.)                                                # left home, lost the partner, found a partner
FIRST, LAST = [(16, 17), (18, 19), (20, 24), (25, 29), (30, 35)], [(19, 21), (22, 24), (25, 29), (30, 34), (35, 39)]      # ages at the two interviews
# SIPP minus CPS at first interviews, points, for the ages of LAST: those of 2014, 2018 to 2021 and 2024 together, answers that were told. Standard errors .3 to 1
DISTANCE = {"athome": (-8.3, -.6, -.9, 0, .5), "partner": (0, .1, 2, .5, -.8), "married": (-.8, -.2, 1.3, -1.3, -2.4), "owner": (-2.7, -2.4, -2.3, -2.8, -3.4),
            "work": (-1.6, -4.3, -.6, -.1, -1.1), "student": (2.1, 2.8, 1.3, 1.1, .6)}
ENOUGH, SEEN, RIDGE = 2000, 20, .002                                    # pairs that a panel needs to be weighted alone, people a share needs to be kept to, how softly


def shares(d: pd.DataFrame, ages: list, items: list) -> tuple[np.ndarray, list]:
    """One column for each item and age, 1 for people of that age who have it; blanks are 0. items: (name, values, from which age, up to which, by sex)."""
    out, names = [], []
    for k, (lo, hi) in enumerate(ages):
        for name, v, least, most, by_sex in items:
            for s in ((0, 1) if by_sex else (None,)):
                if least <= lo <= most:
                    out.append((d.old.between(lo, hi) & (True if s is None else d.woman == s)).to_numpy(float) * np.nan_to_num(np.asarray(v, float)))
                    names.append((name, k, s))
    return np.column_stack(out), names


def at_first(d: pd.DataFrame, many: bool) -> np.ndarray:
    has = lambda c, v=1: np.where(d[c].isna(), np.nan, d[c] >= v)
    x, _ = shares(d, FIRST, [("age", np.ones(len(d)), 16, 30, many), ("athome", d.athome, 16, 30, many), ("partner", d.partner, 20, 30, many), ("married", d.married, 20, 30, many),
                             ("kids", has("kids"), 20, 30, False), ("owner", d.owner, 20, 30, False), ("degree", has("degree", 4), 25, 30, False), ("work", d.work, 18, 30, False),
                             ("student", d.student, 18, 25, False)] + [("woman", d.woman, 16, 30, False)] * (not many))
    return np.column_stack([x, np.nan_to_num(d.abroad.to_numpy(float)), (d.health <= 2).to_numpy(float)])


def at_last(d: pd.DataFrame, many: bool) -> tuple[np.ndarray, list]:
    return shares(d, LAST, [("athome", d.athome, 19, 35, many), ("partner", d.partner, 19, 35, many), ("married", d.married, 19, 35, many), ("owner", d.owner, 25, 35, False),
                            ("work", d.work, 19, 35, False), ("student", d.student, 19, 25, False)])


def wanted(d: pd.DataFrame, names: list, weight: np.ndarray, march: pd.DataFrame, distance: dict) -> np.ndarray:
    """What the averages of at_last should be: the CPS plus SIPP's distance, for the ages and blanks of these people."""
    out, old = [], march.age - .5
    for name, k, s in names:
        lo, hi = LAST[k]
        c = march[old.between(lo, hi) & march[name].notna() & (True if s is None else march.woman == s)]
        here = (d.old.between(lo, hi) & d[name].notna() & (True if s is None else d.woman == s)).to_numpy()
        out.append(weight[here].sum() / weight.sum() * np.clip(np.average(c[name], weights=c.weight) + distance[name][k] / 100, .002, .998))
    return np.array(out)


def rake(start: np.ndarray, x: np.ndarray, to: np.ndarray, ridge: float) -> np.ndarray:
    """The weights nearest to start with which the averages of x are `to`: start times the exponential of a sum over the columns of x."""
    seen = (x != 0).sum(0) >= SEEN
    z = (x[:, seen] - to[seen]) / (x[:, seen].std(0) + 1e-9)
    p, b = start / start.sum(), np.zeros(seen.sum())
    for _ in range(80):
        e = z @ b
        w = p * np.exp(np.clip(e - e.max(), -60, 0))
        w /= w.sum()
        mean = z.T @ w
        slope = mean + ridge * b
        step = np.linalg.solve((z * w[:, None]).T @ z - np.outer(mean, mean) + ridge * np.eye(len(b)), slope)
        b -= step * min(1, 1.5 / max(np.abs(step).max(), 1e-9))
        if np.abs(slope).max() < 1e-6:
            break
    return w


def factors(a: pd.DataFrame, b: pd.DataFrame, by=FACTORS) -> np.ndarray:
    """a, b: the same people at two interviews."""
    was, now = (lambda c: a[c].to_numpy(float)), (lambda c: b[c].to_numpy(float))
    return np.select([(was("athome") == 1) & (now("athome") == 0), (was("partner") == 1) & (now("partner") == 0), (was("partner") == 0) & (now("partner") == 1)], by, 1.)


def weights(people: pd.DataFrame, waves: pd.DataFrame, field: pd.DataFrame, marches: dict, by=FACTORS, distance=None) -> pd.Series:
    """They add up to the weights of everybody at the first interviews. Panels with fewer than ENOUGH pairs are taken together."""
    w = waves.merge(field[["pid", "year", "wave", "age", "fair"]].rename(columns={"age": "old"}), on=["pid", "year"]).merge(people[["pid", "woman", "abroad"]], on="pid")
    w["panel"] = w.year - w.wave + 1
    a, b = w[(w.wave == 1) & w.old.between(16, 35) & (w.fair > 0)].set_index("pid"), w[w.wave == 4].set_index("pid")
    met = a.index.intersection(b.index)
    size = a.panel[met].value_counts()
    alone = [p for p in sorted(size.index) if size[p] >= ENOUGH]
    rest = [p for p in sorted(size.index) if p not in alone]
    out = []
    for panels in [[p] for p in alone] + [rest] * bool(rest):
        everybody = a[a.panel.isin(panels)]
        i = everybody.index.intersection(met)
        x, y = a.loc[i], b.loc[i]
        y = y.assign(old=y.old.clip(LAST[0][0], LAST[-1][1]))           # the interviews are not exactly three years apart
        many, start = len(i) >= ENOUGH, x.fair.to_numpy(float)
        ridge = RIDGE * (1 if many else 4)
        first, first_to = at_first(x, many), np.average(at_first(everybody, many), axis=0, weights=everybody.fair)
        plain = rake(start, first, first_to, ridge)                     # how many of each age and panel the fourth interview should have
        last, names = at_last(y, many)
        last_to = np.zeros(len(names))
        for p in panels:
            k = (x.panel == p).to_numpy()
            last_to += plain[k].sum() * wanted(y[k], names, plain[k], marches[p + 3], distance or DISTANCE)
        w_ = rake(start * factors(x, y, by), np.column_stack([first, last]), np.concatenate([first_to, last_to]), ridge)
        out.append(pd.Series(w_ * everybody.fair.sum(), index=i))
    return pd.concat(out).rename("weight").sort_index()
