"""The readings that are shown beside the exam (lives/after.py, own.meant), on made-up people."""
import copy
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent.parent))
from lives import after, exam, own


class Bench:
    """Just enough of a bench: one interview per person, half of the people scored."""
    def __init__(self, n=4000, seed=0):
        g = np.random.default_rng(seed)
        self.pid, self.panel = np.arange(n), np.arange(n) % 2 == 0
        self.said = g.choice([0., .25, .5, .75, 1.], n)
        self.year = g.choice([2001, 2009], n)
        self.pid = self.pid + 1_000_000                            # numbered like the NLSY97
        self.o = {"pid": pd.Series(self.pid), "year": pd.Series(self.year), "own_married_now": pd.Series(self.said)}
        self.real = (g.random(n) < .4 * self.said + .1 * (self.year == 2009)).astype(float)         # people say twice what comes true
        self.truth = pd.DataFrame(dict(pid=self.pid, year=self.year, married=self.real))
        q = self.panel
        self.d = pd.DataFrame(dict(event="married", year=self.year[q], pid=self.pid[q], said=self.said[q], real=self.real[q]))


def test_an_answer_becomes_the_share_that_came_true_for_others():
    B = Bench()
    m = own.meant(B, B.truth, B.d)
    q = (~B.panel) & (B.year == 2001) & (B.said == .75)
    want = (B.real[q].sum() + 10 * B.real[~B.panel & (B.year == 2001)].mean()) / (q.sum() + 10)
    assert np.allclose(m[(B.d.year == 2001) & (B.d.said == .75)], want)
    assert ((m - B.d.real) ** 2).mean() < ((B.d.said - B.d.real) ** 2).mean()


def test_scored_people_teach_nothing():
    B, C = Bench(), Bench()
    C.truth = C.truth.assign(married=np.where(C.panel, 1 - C.truth.married, C.truth.married))
    assert np.array_equal(own.meant(B, B.truth, B.d), own.meant(C, C.truth, C.d))


def test_the_earlier_round_reads_only_later_answers():
    B = Bench()
    m = own.meant(B, B.truth, B.d, earlier=2001)
    assert np.isnan(m[B.d.year == 2001]).all() and not np.isnan(m[B.d.year == 2009]).any()
    q = (~B.panel) & (B.year == 2001) & (B.said == 1.)
    want = (B.real[q].sum() + 10 * B.real[~B.panel & (B.year == 2001)].mean()) / (q.sum() + 10)
    assert np.allclose(m[(B.d.year == 2009) & (B.d.said == 1.)], want)


def test_same_as_today_with_odds():
    g, n = np.random.default_rng(1), 6000
    E = copy.copy(Bench(n))
    E.survey, E.fit_on = np.zeros(n), (0., 1., 2.)
    E.age, E.yb, E.five, E.kinds = np.full(n, 30.), np.where(np.arange(n) < 5000, 2005, 2015), np.ones(n, bool), {"work": "chance", "pay": "amount"}
    now, pay = g.integers(0, 2, n).astype(float), g.normal(3, 1, n)
    E.today = {"work": now, "pay": pay}
    E.Y = {"work": (g.random(n) < np.where(now == 1, .8, .3)).astype(float), "pay": 1 + .5 * pay + g.normal(0, .1, n)}
    E.Y["work"][5000:], E.Y["pay"][5000:] = 0., 99.                # after the year of the forecast: must not be used
    te = np.where(E.panel)[0]
    p, a = after.with_odds(E)(2010, te, "work"), after.with_odds(E)(2010, te, "pay")
    assert abs(p[now[te] == 1].mean() - .8) < .03 and abs(p[now[te] == 0].mean() - .3) < .03
    assert np.abs(a - (1 + .5 * pay[te])).max() < .05
    E.survey[~E.panel & (np.arange(n) % 4 == 1)] = 2.             # a new generation that the version being tested may not learn from
    E.Y["work"][E.survey == 2], E.fit_on = 0., (0., 1.)
    p = after.with_odds(E)(2010, te, "work")
    assert p[now[te] == 1].mean() > .7                             # it would be about .4 if they had taught it


def test_what_decides_is_run_first():
    p = after.parts()
    assert [n for _, n in p[:6]] == ["wide"] * 3 + ["rows"] * 3 and {T for T, _ in p[:6]} == set(exam.TESTS["B"])
    assert len(p) == len(set(p)) and {(T, "wide") for T in exam.FITS} <= set(p) and {(T, "rows") for T in exam.SCORED} <= set(p)
