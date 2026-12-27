"""The weights for SIPP's pairs, on a made-up country in which it is known who moved out and was lost."""
import numpy as np
import pandas as pd
import pytest
from lives import movers

ZERO = {k: (0,) * 5 for k in movers.DISTANCE}


def country(n, seed):
    """People of 16 to 35 at a first interview and what has become of them three years later."""
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"old": r.integers(16, 36, n), "woman": r.integers(0, 2, n).astype(float), "abroad": (r.random(n) < .1).astype(float)})
    yes = lambda p: (r.random(n) < p).astype(float)
    d["athome"] = yes(np.clip(1.5 - d.old / 22, .1, .95))
    d["partner"] = yes(np.where(d.athome == 1, .05, .6))
    d["athome4"] = np.where(d.athome == 1, yes(.6), yes(.05))
    d["partner4"] = np.where(d.partner == 1, yes(.85), np.where((d.athome == 1) & (d.athome4 == 0), yes(.6), yes(.15)))
    d["married"], d["married4"] = d.partner * yes(.6), d.partner4 * yes(.7)
    for c in ("owner", "work", "student"):
        d[c] = yes(.4)
        d[c + "4"] = np.where(yes(.7) == 1, d[c], yes(.4))
    d["kids"], d["degree"], d["health"] = yes(.3), 4. * yes(.3), 1. + r.integers(0, 5, n)
    return d


def survey(d, seed, lost=True):
    """(people, waves, field) of a panel that began in 2018; whoever left home or a partner, or found one, is met less often the fourth time."""
    r = np.random.default_rng(seed)
    chance = np.select([(d.athome == 1) & (d.athome4 == 0), (d.partner == 1) & (d.partner4 == 0), (d.partner == 0) & (d.partner4 == 1)], [.25, .4, .35], .7) if lost else np.full(len(d), .7)
    back = r.random(len(d)) < chance
    pid = np.arange(len(d)) + 1
    now = ["athome", "partner", "married", "owner", "work", "student"]
    one = d[now + ["kids", "degree", "health"]].assign(pid=pid, year=2018)
    four = pd.DataFrame({c: d[c + "4"] for c in now}).assign(pid=pid, year=2021, kids=d.kids, degree=d.degree, health=d.health)[back]
    field = pd.concat([pd.DataFrame({"pid": pid, "year": 2018, "wave": 1, "age": d.old, "fair": 1000.}), pd.DataFrame({"pid": pid, "year": 2021, "wave": 4, "age": d.old + 3, "fair": 1000.})[back]])
    return pd.DataFrame({"pid": pid, "woman": d.woman, "abroad": d.abroad}), pd.concat([one, four], ignore_index=True), field.reset_index(drop=True)


def march(d):
    return pd.DataFrame({c: d[c + "4"] for c in ("athome", "partner", "married", "owner", "work", "student")}).assign(age=d.old + 3.5, woman=d.woman, weight=1.)


@pytest.fixture(scope="module")
def made():
    d = country(9000, 1)
    return d, survey(d, 2), {2021: march(country(60_000, 3))}


def rate(w, d, start, value, now):
    i = w.index.to_numpy() - 1
    k = d[start].to_numpy()[i] == value
    return np.average(d[now].to_numpy()[i][k], weights=w.to_numpy()[k])


def test_changes_come_right(made):
    d, tables, marches = made
    w = movers.weights(*tables, marches, distance=ZERO)
    even = pd.Series(1., index=w.index)
    for start, value, now in (("athome", 1, "athome4"), ("partner", 0, "partner4"), ("partner", 1, "partner4")):
        true, before, after = d[now][d[start] == value].mean(), rate(even, d, start, value, now), rate(w, d, start, value, now)
        assert abs(before - true) > .05 and abs(after - true) < .035, (start, value, true, before, after)


def test_both_ends_are_right(made):
    d, tables, marches = made
    w = movers.weights(*tables, marches, distance=ZERO)
    i = w.index.to_numpy() - 1
    mean = lambda c: np.average(d[c].to_numpy()[i], weights=w)
    assert (w > 0).all() and w.sum() == pytest.approx(9000 * 1000)
    assert all(abs(mean(c) - d[c].mean()) < .01 for c in ("athome", "partner", "married", "work", "woman"))
    assert all(abs(mean(c + "4") - d[c + "4"].mean()) < .02 for c in ("athome", "partner", "married", "work"))


def test_nothing_to_mend():
    d = country(6000, 5)
    w = movers.weights(*survey(d, 6, lost=False), {2021: march(country(60_000, 7))}, by=(1, 1, 1), distance=ZERO)
    assert w.std() / w.mean() < .25                                     # only chance is evened out


def test_distance_moves_the_target(made):
    _, tables, marches = made
    d = made[0]
    near, far = (movers.weights(*tables, marches, distance={**ZERO, "athome": (z,) * 5}) for z in (0, 5))
    i = near.index.to_numpy() - 1
    assert np.average(d.athome4.to_numpy()[i], weights=far) - np.average(d.athome4.to_numpy()[i], weights=near) == pytest.approx(.05, abs=.012)


def test_blanks_and_small_panels(made):
    _, (people, waves, field), marches = made
    few = people.pid <= 1200
    waves = waves[waves.pid.isin(people.pid[few])].copy()
    waves.loc[waves.pid % 10 == 0, ["student", "owner"]] = np.nan
    w = movers.weights(people[few], waves, field[field.pid <= 1200], marches, distance=ZERO)
    assert len(w) == (waves.year == 2021).sum() < movers.ENOUGH and w.notna().all() and (w > 0).all()
