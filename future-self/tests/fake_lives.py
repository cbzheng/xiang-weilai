"""Made-up lives with every shared column, two surveys. Only for finding bugs: no score from them means anything."""
import numpy as np
import pandas as pd


def both(n=2500, seed=0):
    r = np.random.default_rng(seed)
    P, W = [], []
    for k, (name, y0, y1, rounds) in enumerate([("nlsy79", 1957, 1965, list(range(1979, 1995)) + list(range(1996, 2017, 2))),
                                                ("nlsy97", 1980, 1985, list(range(1997, 2012)) + [2013, 2015, 2017])]):
        pid = np.arange(n) + k * 1_000_000
        p = pd.DataFrame(dict(pid=pid, fam=pid // 2, survey=name, woman=r.integers(0, 2, n).astype(float), born=r.uniform(y0, y1, n), mother_school=r.integers(6, 18, n).astype(float),
                              father_school=r.integers(6, 18, n).astype(float), ability=r.uniform(0, 100, n), ability_year=rounds[2], both_parents=(r.random(n) < .7) * 1., siblings=r.integers(0, 6, n).astype(float),
                              abroad=(r.random(n) < .1) * 1., sample=(r.random(n) < .6) * 1.))
        luck = r.normal(size=n)
        kids, school, wed, ever = np.zeros(n), np.full(n, 9.), np.zeros(n), np.zeros(n)
        youngest = np.full(n, np.nan)
        for t, y in enumerate(rounds):
            step = y - rounds[t - 1] if t else 1
            age = y + .5 - p.born
            grow = (r.random(n) < np.where(age < 22, .8, .08) * (1 + .3 * luck).clip(0, 2)) & (school < 20)
            school = school + grow * np.minimum(step, 2)
            new = (r.random(n) < np.where((age > 18) & (age < 40), .09, .005) * step)
            kids += new
            youngest = np.where(new, 0., youngest + step)
            wed = np.where(r.random(n) < .07 * step, 1 - wed, wed)
            ever = np.maximum(ever, wed)
            work = (r.random(n) < 1 / (1 + np.exp(-(luck + (age - 20) / 8).clip(-3, 2)))) * 1.
            pay = np.where(work == 1, np.exp(2.6 + .06 * (school - 12) + .3 * luck + .01 * (age - 20) + .25 * r.normal(size=n)), np.nan)
            w = pd.DataFrame(dict(pid=pid, year=y, when=y + r.uniform(.2, .8, n), work=work, looking=(work == 0) * (r.random(n) < .3) * 1., hours=work * r.normal(38, 8, n).clip(5, 90),
                                  hoursyear=work * r.normal(1800, 400, n).clip(0, 5000), pay=pay, weeks=work * r.uniform(.3, 1, n), jobs=r.integers(0, 4, n).astype(float), tenure=work * r.uniform(0, 5, n),
                                  earnings=work * np.nan_to_num(pay) * 1800, income=np.nan_to_num(pay) * 1800 + r.uniform(0, 5e4, n), wealth=r.normal(5e4, 1e5, n), jobsat=np.where(work == 1, r.uniform(0, 1, n), np.nan),
                                  school=school, degree=np.clip((school - 9) // 2, 0, 6), student=grow * 1., married=wed, partner=np.maximum(wed, r.random(n) < .1) * 1., kids=kids, youngest=youngest,
                                  owner=(r.random(n) < .4) * 1., athome=(age < 22) * 1., household=r.integers(1, 6, n).astype(float), urban=1., region=r.integers(1, 5, n).astype(float), limits=(r.random(n) < .1) * 1.,
                                  health=r.integers(1, 6, n).astype(float), mood=r.uniform(20, 100, n), happy=(r.random(n) < .7) * 1., x_poor=r.uniform(0, 8, n), x_expecting=(r.random(n) < .05) * 1., event_everwed=ever))
            if name == "nlsy97" and y in (2000, 2001, 2009, 2015):
                w["own_newchild"], w["own_married"] = r.uniform(0, 1, n), r.uniform(0, 1, n)
            w["age"] = w["when"] - p.born
            W.append(w[r.random(n) < .88])
        P.append(p)
    return pd.concat(P, ignore_index=True), pd.concat(W, ignore_index=True)


def sipp(n=1500, seed=5, first=3_000_001):
    """Four made-up panels of four yearly interviews each, in the shape lives/sipp.py gives."""
    r, P, W, at = np.random.default_rng(seed), [], [], first
    for panel in (2014, 2018, 2020, 2021):
        pid = np.arange(at, at + n)
        at += n
        p = pd.DataFrame(dict(pid=pid, fam=pid // 2 * 2, survey="sipp", woman=r.integers(0, 2, n).astype(float), born=r.uniform(panel - 60, panel - 14, n), abroad=(r.random(n) < .2) * 1., weight4=r.uniform(500, 5000, n)))
        age, luck, wed, kids, school = panel + .3 - p.born, r.normal(size=n), (r.random(n) < .4) * 1., r.integers(0, 3, n).astype(float), r.integers(10, 18, n).astype(float)
        for y in range(panel, panel + 4):
            work = (r.random(n) < 1 / (1 + np.exp(-(luck + .8)))) * 1.
            pay = np.where(work == 1, np.exp(2.9 + .05 * (school - 12) + .3 * luck + .25 * r.normal(size=n)), np.nan)
            wed, kids, school = np.where(r.random(n) < .06, 1 - wed, wed), kids + (r.random(n) < .05), school + (r.random(n) < .1)
            w = pd.DataFrame(dict(pid=pid, year=y, when=y + r.uniform(.1, .5, n), work=work, hours=work * r.normal(38, 8, n).clip(5, 90), pay=pay, income=np.nan_to_num(pay) * 1800 + r.uniform(0, 5e4, n), school=school, student=(r.random(n) < .1) * 1.,
                                  married=wed, partner=np.maximum(wed, r.random(n) < .1) * 1., kids=kids, youngest=np.where(kids > 0, 3., np.nan), owner=(r.random(n) < .5) * 1., athome=(age < 22) * 1., health=r.integers(1, 6, n).astype(float), event_proxy=(r.random(n) < .4) * 1.))
            w["age"] = w["when"] - p.born
            W.append(w[r.random(n) < (1. if y == panel else .85)])
        P.append(p)
    return pd.concat(P, ignore_index=True), pd.concat(W, ignore_index=True)
