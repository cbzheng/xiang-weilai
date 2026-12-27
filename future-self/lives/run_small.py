"""The model people talk to: about a dozen answers in, chances and ranges out. Tested on the bench like the large one.

    python -m lives.run_small <T> [name]       practice: fit as of T, forecast the panel
    python -m lives.run_small export <file> page/words.json      fit on every open person and year, write the page's model.json
    LIFE_BENCH=... python -m lives.run_small export <file> page/words.json young      the same for the version for young adults. In an exam's folder the
                                               sealed people are left out. A list of made-up people with their forecasts is written beside the model.
                                               `young nation`: with the surveys' weights (lives/nation.py); `young ageonly`: without the year of birth
    python -m lives.run_small asof <T> <file> page/words.json    the same as of year T and without the panel, for testing the conversation
    python -m lives.run_small reword <file> page/words.json results/age_averages.json      new wording in a finished model; the fit stays as it is

Pay is forecast for those in work, hours too; whether they work is its own forecast. Blanks are allowed (see small.py).
"""
from __future__ import annotations
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from . import bench, own, small as S
from .link import link, rank_of
from .model import folds

# the age comes first: small.read() needs it
FORM = [dict(id="age", col="age", flag=False), dict(id="woman", col="woman", flag=True), dict(id="school", col="school_last", flag=True),
        dict(id="student", col="student_last", flag=True), dict(id="work", col="work_last", flag=True),
        dict(id="hours", col="hours_last", flag=True, needs="work"), dict(id="pay", col="pay_last", f="log", floor=2, flag=True, needs="work"),
        dict(id="partner", col="partner_last", flag=True), dict(id="married", col="married_last", flag=True, needs="partner"),
        dict(id="kids", col="kids_last", flag=True), dict(id="youngest", col="youngest_last", flag=True, needs="kids"),
        dict(id="owner", col="owner_last", flag=True), dict(id="athome", col="athome_last", flag=True), dict(id="health", col="health_last", flag=True),
        dict(id="work2", col="work_ago2", flag=True), dict(id="pay2", col="pay_ago2", f="log", floor=2, flag=True, needs="work2"),
        dict(id="partner2", col="partner_ago2", flag=True),
        dict(id="income", col="income_last", f="shift", flag=True), dict(id="expecting", col="x_expecting", flag=True),
        # the person's own chances, 0-1, as the survey asked them; mostly blank, and blank is allowed
        dict(id="own_married", col="own_married_now", flag=True), dict(id="own_newchild", col="own_newchild_now", flag=True), dict(id="own_student", col="own_student_now", flag=True),
        dict(id="gap", col=None, flag=False)]
OUT = [dict(id="work", y="work", kind="odds"), dict(id="hours", y="hours", kind="span", given="work", lo=1, hi=100),
       dict(id="pay", y="pay", kind="span", f="log", given="work", lo=2, hi=500), dict(id="income", y="income", kind="span", f="shift", lo=0, hi=3e6),
       dict(id="school", y="moreschool", kind="odds"), dict(id="student", y="student", kind="odds"),
       dict(id="partner", y="partner", kind="odds"), dict(id="married", y="married", kind="odds", given="partner"),
       dict(id="newchild", y="newchild", kind="odds"), dict(id="owner", y="owner", kind="odds"), dict(id="athome", y="athome", kind="odds"),
       dict(id="goodhealth", y="poorhealth", kind="odds", flip=True), dict(id="happy", y="happy", kind="odds")]


# The version for young adults (PROTOCOL.md, item 60): it also knows in which year someone was born, and takes the coming years to be like the
# last three instead of the last ten, because marriage and the rest keep changing. It is the average of ten fits instead of five.
YOUNG = [*FORM[:-1], dict(id="born", col="born", flag=False), FORM[-1]]
LEVEL = {y["id"]: 3 for y in OUT if y["kind"] == "odds"}
FOR_YOUNG = dict(form=YOUNG, level=LEVEL, k=10)
# The same fitted again for the page after the second exam. Three years had been the wrong choice: as of 2010 to 2014 they were a slump. By the rule of
# PROTOCOL.md, item 67, all take the last ten years but two, a new child and health, which kept moving one way (item 71). Amounts as before.
FOR_PAGE = dict(FOR_YOUNG, level={y["id"]: 2 if y["id"] in ("newchild", "goodhealth") else 10 for y in OUT if y["kind"] == "odds"})


def tables(B, rows, form=None, out=None):
    form, out = form or [f for f in FORM if f["col"] is None or f["col"] in B.o], out or [y for y in OUT if y["y"] in B.Y]
    a = B.a[rows]
    X = []
    for f in form:
        v = B.gap[rows] if f["col"] is None else B.o[f["col"]].to_numpy(float)[a]
        X.append(np.exp(v) if f.get("f") == "log" else np.exp(v) - 2000 if f.get("f") == "shift" else v)
    Y = []
    for y in out:
        v = B.Y[y["y"]][rows].copy()
        if y.get("flip"):
            v = 1 - v
        if y.get("given"):
            g = B.Y[next(q["y"] for q in out if q["id"] == y["given"])][rows]
            v = np.where(g == 1, v, np.nan)
        Y.append(v)
    return np.stack(X, 1), np.stack(Y, 1), form, out


def weigh(B, rows, T, half=12.):
    return (np.where(B.five[rows], 1., .5) * .5 ** ((T - B.yb[rows]) / half)).astype(np.float32)


def fit(B, rows, T, k=5, epochs=9, threads=1, width=(128, 96), cycle=10, trees=True, form=None, level=None, nation=None):
    """form: the inputs, FORM unless given. level: see small.fit. Outcomes with a level of their own are adjusted with the shift of each row's year put back, or the adjustment
    would pull them to the average of the last ten years again. nation: how many people in the country each row stands for (lives/nation.py), so that the
    odds are right on average for the country's mix."""
    X, Y, form, out = tables(B, rows, form)
    ys = [{k2: v for k2, v in y.items() if k2 in ("id", "kind", "f")} for y in out]
    m, oof = S.fit(X, Y, [{k2: v for k2, v in f.items() if k2 != "col"} for f in form], ys, folds(B.fam[rows], k, 5), k=k, width=width, epochs=epochs,
                   weight=weigh(B, rows, T) if nation is None else (weigh(B, rows, T) * nation).astype(np.float32), threads=threads, year=B.yb[rows] if cycle else None, cycle=cycle, trees=trees, level=level)
    late = B.five[rows] & (B.yb[rows] > T - 10)
    if level:
        for y in m["ys"]:
            if y["id"] in level:
                c = slice(y["at"], y["at"] + (1 if y["kind"] == "odds" else 11))
                oof[:, c] += m["moved"][:, c]
    S.calibrate(m, oof[late], Y[late], None if nation is None else nation[late])
    return m, oof, X, Y, form, out


def mean_of(q):
    return q @ np.r_[.075, .075, .1, .1, .1, .1, .1, .1, .1, .075, .075]


def forecast(B, m, form, out, te):
    """In the bench's outcomes and scales, so it can stand beside the large model."""
    X, _, _, _ = tables(B, te, form, out)
    outs = S.raw(m, X)
    R = {y["id"]: S.read(m, outs, y, X[:, 0]) for y in m["ys"]}
    M, Q = {}, {}
    for y in out:
        v = R[y["id"]]
        if y["kind"] == "odds":
            p = 1 - v if y.get("flip") else v
            if y.get("given") == "partner":
                p = p * R["partner"]                            # married = has a partner x married if so
            M[y["y"]] = p
        else:
            M[y["y"]], Q[y["y"]] = mean_of(v), v
    return M, Q, R


def shown(y, z):
    """The low, middle and high amount as the page prints them, so that nobody's exact answer is in the file."""
    return dict(zip(("lo", "mid", "hi"), (int(round(float(v), -3 if y.get("f") == "shift" else 0)) for v in z)))


def enough(age, people, children):
    """Whether an average may stand for "people that age": it rests on 60 people or more, and past 30 not mostly on the children of the NLSY79 women,
    because those who are that old in the years used had very young mothers."""
    return people >= 60 and (age <= 30 or children < people / 2)


def reword(file, words, counts=None):
    """New wording in a finished model. The fit is not touched. counts: results/age_averages.json, how many people stand behind each average by age, for a
    model whose averages come from the surveys themselves: those that rest on too few are taken out."""
    m, words, counts = json.load(open(file)), json.load(open(words)), json.load(open(counts))["by_outcome_and_age"] if counts else None

    def children(c):                                             # where one survey has fewer than 60 people the file gives no numbers, only who has the rest
        n = c["by_survey"]["children of the NLSY79 women"]
        return n if isinstance(n, int) else {"none": 0, "fewer than 60": 0, "all the others": c["people"]}[n]
    for y in m["y"]:
        y.update(words["outcomes"][y["id"]])
        if not counts:
            continue
        old, c = m["overall"][y["id"]], counts[y["id"]]
        m["overall"][y["id"]] = {a: shown(y, (v["lo"], v["mid"], v["hi"])) if y["kind"] == "span" else v for a, v in old.items() if enough(int(a), c[a]["people"], children(c[a]))}
    m.update(words["meta"], derived=words["derived"])
    json.dump(m, open(file, "w"), separators=(",", ":"))


def back(y, v):
    v = np.asarray(v, float)
    return np.exp(v) if y.get("f") == "log" else np.exp(v) - 2000 if y.get("f") == "shift" else v


def release(B, rows, T, file, words, threads=1, epochs=9, guesses=True, sample=None, before=None, **how):
    """Fit on these rows and write everything the page needs: the fitted weights, how outcomes move together, averages by age,
    the wording, and how people who gave a certain chance themselves fared. words: page/words.json. sample: the people who belong to the
    nationally representative part of their survey; "people that age overall" then means them alone. before: an earlier model of the page, to take from it
    how people who gave a certain chance fared (only the NLSY97 asked for one, so later interviews of others change nothing). how: form and level, see fit().
    One thread: with more, the same rows give a slightly different file every time."""
    m, oof, X, Y, form, out = fit(B, rows, T, threads=threads, epochs=epochs, **how)
    five = np.where(B.five[rows])[0]
    pick = np.random.default_rng(1).permutation(five)[:40000]
    items = []
    for j, y in enumerate(m["ys"]):
        v = S.read(m, [oof[pick]], y, X[pick, 0])
        items.append(dict(kind=y["kind"], y=Y[pick, j], p=v if y["kind"] == "odds" else np.where(np.isnan(Y[pick, j]), np.nan, rank_of(np.nan_to_num(Y[pick, j]), v, S.LEVELS))))
    R = link(items)
    age, rep = B.age[rows][five], np.isin(B.pid[rows][five], sample) if sample is not None else np.ones(len(five), bool)
    late, kid, pid = B.late[rows][five] == 1, B.survey[rows][five] == 2, B.pid[rows][five]
    overall = {}
    for j, y in enumerate(m["ys"]):
        overall[y["id"]] = {}
        for q in range(16, 56):
            g = np.where(rep & (np.abs(age - q - .5) <= 1.5) & ((late) if q <= 30 else True) & (sample is None or B.yb[rows][five] > T - 12) & ~np.isnan(Y[five, j]))[0]
            who, one = np.unique(pid[g], return_index=True)
            if len(g) >= 100 and enough(q, len(who), kid[g][one].sum()):
                v = Y[five[g], j]
                overall[y["id"]][str(q)] = round(float(v.mean()), 3) if y["kind"] == "odds" else shown(y, back(y, np.quantile(v, [.1, .5, .9])))
    for y, o in zip(m["ys"], out):
        y.update({k2: o[k2] for k2 in ("given", "lo", "hi") if k2 in o}, **words["outcomes"][y["id"]])
    # How people who gave a certain number about themselves fared (open people): "your guess and theirs" on the page.
    extra = {k2: v for k2, v in json.load(open(before)).items() if k2 in ("guesses", "guess_until")} if before else {}
    if guesses and os.path.exists(f"{bench.KEEP}/truth.parquet"):
        everyone = bench.load()
        everyone.panel = np.ones(len(everyone.a), bool)
        d = own.table(everyone, pd.read_parquet(f"{bench.KEEP}/truth.parquet"), {T2: {} for T2 in own.YEARS})
        bins = own.fared_by(everyone, d)
        name = {"married": ("own_married", "wed", "be married"), "newchild": ("own_newchild", "newchild", "have had a child"), "student": ("own_student", "student", "be in school")}
        extra = {"guesses": {v[0]: dict(fact=v[1], text=v[2], **bins[k2]) for k2, v in name.items() if k2 in bins}, "guess_until": 36}
        for k2, v in {"own_married": ("were not married at the time", "were already married"), "own_newchild": ("had no partner at the time", "lived with a partner"),
                      "own_student": ("were not in school at the time", "were in school at the time")}.items():
            extra["guesses"][k2]["who"] = {str(i): f"people who {w}" for i, w in enumerate(v)}
        extra["guesses"]["g_work"] = dict(fact="work", text="have paid work")
    meta = {**words["meta"], **extra, "link": dict(order=[y["id"] for y in m["ys"]], chol=np.linalg.cholesky(R).round(4).tolist()), "overall": overall, "derived": words["derived"], "fixed": {"gap": 5}}
    S.export(m, file, meta, digits=3)
    made_up(m, form, out, file + ".check.json")
    return R


def made_up(m, form, out, file, n=300):
    """People who do not exist, with blanks here and there, and what this fit says about them: the page's own arithmetic must give the same."""
    g = np.random.default_rng(3)
    draw = dict(age=lambda: g.uniform(16, 54), school=lambda: g.integers(9, 21), hours=lambda: g.integers(5, 70), pay=lambda: g.uniform(8, 90), pay2=lambda: g.uniform(8, 90),
                kids=lambda: g.integers(0, 5), youngest=lambda: g.integers(0, 18), health=lambda: g.integers(1, 6), income=lambda: g.uniform(0, 250000), born=lambda: g.integers(1960, 2009), gap=lambda: 5.)
    X = np.array([[np.nan if f["flag"] and g.random() < .15 else float(draw.get(f["id"], lambda: g.integers(0, 2))()) for f in form] for _ in range(n)])
    outs = S.raw(m, X)
    says = {y["id"]: np.round(S.read(m, outs, y, X[:, 0]), 6).tolist() for y in m["ys"]}
    json.dump(dict(x=[f["id"] for f in form], people=[[None if np.isnan(v) else round(v, 6) for v in r] for r in X.tolist()], says=says), open(file, "w"))


if __name__ == "__main__":
    if sys.argv[1] == "reword":
        reword(*sys.argv[2:5])                                   # <file> page/words.json [results/age_averages.json]
        sys.exit()
    t0, B = time.time(), bench.load()
    if sys.argv[1] == "export":
        T = int(B.yb.max())
        rows, how = np.where((B.five | (np.random.default_rng(0).random(len(B.a)) < .12)) & ~B.ask)[0], {}
        if "young" in sys.argv[4:]:                              # the recipe and rows of the tested version (lives/young.py), as of the last year there is
            from .load import both
            people = both(children=True)[0]
            print("one more year of school made certain in", B.sure_of_school(), "pairs of interviews")
            rows, how = B.rows(T, extra=120000, panel=B.exam)[0], dict(FOR_PAGE, sample=people.pid[people["sample"] == 1].to_numpy())
        if "ageonly" in sys.argv[4:]:
            how["form"] = None                                   # FORM, which has no year of birth
        if "nation" in sys.argv[4:]:
            from .nation import weights
            how["nation"] = weights(B)[0][rows]
            assert not np.isnan(how["nation"]).any(), "someone in the fit has no weight"
        assert not B.exam or not np.isin(B.fam[rows], B.fam[B.panel]).any(), "a sealed family is in the fit"
        R = release(B, rows, T, sys.argv[2], json.load(open(sys.argv[3])), guesses=not B.exam, before=os.path.join(os.path.dirname(sys.argv[3]), "model.json") if B.exam else None, **how)
        if not B.exam:
            np.savez(f"{bench.KEEP}/small_export.npz", link=R)
        pid, s_ = B.o["pid"].to_numpy(), own.survey_of(B.o["pid"].to_numpy())
        used = {n: dict(people=int(len(np.unique(B.pid[rows][B.survey[rows] == s]))), interviews=int(((s_ == s) & np.isin(pid, B.pid[rows])).sum()), last=int(B.yb[rows][B.survey[rows] == s].max()))
                for s, n in enumerate(("NLSY79", "NLSY97", "children of the NLSY79 women")) if (B.survey[rows] == s).any()}
        for s, n in enumerate(used):
            y, c = np.unique(pd.Series(np.floor(B.o["born"].to_numpy()[B.a[rows][B.survey[rows] == s]]), B.pid[rows][B.survey[rows] == s]).groupby(level=0).first(), return_counts=True)
            used[n]["born"] = [int(y[c >= 10].min()), int(y[c >= 10].max())] if (c >= 10).any() else None      # years with at least ten people
        print("exported", len(rows), "rows, as of", T, json.dumps(used), f"{time.time() - t0:.0f}s")
    elif sys.argv[1] == "asof":                                  # a page model that knows nothing later than T, without the panel: for testing the conversation
        T = int(sys.argv[2])
        release(B, B.rows(T, extra=120000)[0], T, sys.argv[3], json.load(open(sys.argv[4])), threads=1, guesses=False)
        print("as of", T, f"{time.time() - t0:.0f}s")
    else:
        T = int(sys.argv[1])
        tr, te = B.rows(T, extra=120000)
        m, _, _, _, form, out = fit(B, tr, T)
        M, Q, _ = forecast(B, m, form, out, te)
        bench.save(sys.argv[2] if len(sys.argv) > 2 else "small", T, B, te, M, Q)
        print("small", T, len(tr), f"{time.time() - t0:.0f}s", flush=True)
