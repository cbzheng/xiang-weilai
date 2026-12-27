"""The third round (lives/today.py), on made-up lives: who teaches, who is judged, and that every way runs from rows to figures."""
import json
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import fake_lives
from lives import bench, today


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    d, was = tmp_path_factory.mktemp("today"), (today.OLD, today.NOW, today.RUNS, today.ENOUGH)
    people, waves = fake_lives.both(900)
    bench.build(people, waves, [c for c in waves if c.startswith(("x_", "own_"))], keep=f"{d}/old")
    for name, first, seed in (("now", 3_000_001, 5), ("shut", 3_500_001, 6)):                     # open people, and others for the exam
        people, waves = fake_lives.sipp(2500, seed, first)
        bench.build(people, waves, [], keep=f"{d}/{name}")
        people[["pid", "weight4", "abroad"]].to_parquet(f"{d}/{name}/people.parquet")
    today.OLD, today.NOW, today.RUNS, today.ENOUGH = f"{d}/old", f"{d}/now", f"{d}/now/runs", 20
    (d / "now" / "xgbtoday").mkdir()
    for k in today.TEN:
        s = dict(max_depth=3, eta=.2, min_child_weight=20., subsample=.8, colsample_bytree=.8, reg_lambda=1., gamma=0., rows="five", rounds=20)
        json.dump(dict(best=s), open(d / "now" / "xgbtoday" / f"{k}.json", "w"))
    keep = today.now.__defaults__
    today.now.__defaults__ = (today.NOW,)
    yield d
    today.OLD, today.NOW, today.RUNS, today.ENOUGH = was
    today.now.__defaults__ = keep


def test_the_first_and_the_fourth_interview_are_judged(made):
    C = today.now()
    assert (C.yb[C.judged] - C.ya[C.judged] == 3).all() and np.isin(C.ya[C.judged], [2014, 2018, 2020, 2021]).all()
    assert len(np.unique(C.pid[C.judged])) == C.judged.sum()                          # once for each person


def test_nobody_teaches_about_their_own_unit_and_no_later_year(made):
    C, D = today.now(), today.Rows(2021, 1, 1, shut=lambda B: B.part == 0)
    assert not np.isin(D.fam[D.sipp], C.fam[C.part == 0]).any()
    assert (D.year <= 2021).all() and (D.code[D.sipp] == D.year[D.sipp] + today.AWAY).all() and (D.code[~D.sipp] == D.year[~D.sipp]).all()
    assert len(D.X) == len(D.Y) == len(D.w) == len(D.fam) and D.sipp.any() and not D.sipp.all()
    gap = D.X[:, [f["id"] for f in D.form].index("gap")]
    assert np.nanmax(gap[D.sipp]) < 3.6 and np.isnan(D.X[D.sipp][:, [f["id"] for f in D.form].index("own_newchild")]).all()       # blank, because SIPP asks nobody


def test_every_way_runs(made):
    for way in ("stands", "learns", "alone"):
        today.practice(2021, way, 0, k=2, epochs=1, width=(16, 8))
    today.practice(2021, "learns", 0, "told", k=2, epochs=1, width=(16, 8), form=today.TOLD, count=2.)
    today.practice(2021, "learns", 0, "three", k=2, epochs=1, width=(16, 8), form=today.TOLD, share=.5, seeds=2)
    today.practice(2021, "xgb", 0)
    today.board(str(made / "board.json"), ["stands", "learns", "learnstold", "alone", "learnsthree", "xgb"], Ts=(2021,))
    b = json.load(open(made / "board.json"))["ways"]
    assert set(b) == {"stands", "learns", "learnstold", "alone", "learnsthree", "xgb"} and all("against_today" in v for v in b.values())
    assert set(b["learns"]["against_stands"]["outcomes"]) == set(today.TEN) and "all" in b["learns"]["ranges"]


from lives.run_small import OUT as R_OUT


def people_met(year, seed=0, n=3000, first=2018):
    """Made-up people as a survey meets them in one year, in the columns both cps.march() and today.first_met() give."""
    import pandas as pd
    g = np.random.default_rng(seed + year)
    d = pd.DataFrame(dict(pid=np.arange(n), fam=np.arange(n) // 2, year=year, age=g.uniform(16, 41, n), woman=g.integers(0, 2, n) * 1., weight=g.uniform(1, 3, n), weight_pay=g.uniform(1, 3, n), arrived=np.nan, abroad=0., event_proxy=0.,
                          work=(g.random(n) < .9) * 1., student=(g.random(n) < .1) * 1., partner=(g.random(n) < .6) * 1., owner=(g.random(n) < .5) * 1., athome=(g.random(n) < .2) * 1., health=4., poorhealth=(g.random(n) < .1) * 1.,
                          kids=(g.random(n) < .5) * 1., youngest=2., hours=40., pay=20., pay_form=20., income=5e4, school=12.))
    return d.assign(married=d.partner * (g.random(n) < .7))


def test_the_exam_runs_and_judges_only_strangers(made):
    import pandas as pd
    page = str(Path(__file__).resolve().parents[1] / "page" / "model.json")
    today.rivals(seeds=2)
    real, today.rival = today.rival, lambda way, X, seeds=1: real(way, X, min(seeds, 2))
    table = pd.concat([people_met(y) for y in range(2018, 2027)], ignore_index=True)
    try:
        models = {"now": (page, "xgbold"), "new": (page, "xgb")}
        r = today.exam(str(made / "shut"), models, table, str(made / "exam.json"), fresh=table)
        with pytest.raises(AssertionError, match="among the open people"):
            today.singles(str(made / "now"), models)
    finally:
        today.rival = real
    assert r["single"]["people"] > 1000 and set(r["models"]["now"]["verdict"]) == set("abcd") | {"all"}
    assert r["models"]["new"]["single"]["against_the now model"]["pooled"]["less_error_pct"] == 0 and not r["the_new_model_takes_the_page"]      # the same file twice
    assert {"16-24", "25-35", "born outside the US"} <= set(r["models"]["now"]["single"]["ranges"])
    now, single = r["models"]["now"], r["models"]["now"]["single"]
    assert set(now["crowd"]) == {"2019 to 2025", "2020 to 2025", "2021 to 2026", "2022 to 2026"}
    assert now["crowd"]["2019 to 2025"]["people"][0] == int(((table.year == 2019) & (table.age >= 16) & (table.age < 36)).sum())                  # everybody, no sample
    assert set(r["yardstick_for_the_country"]["crowd"]["2019 to 2025"]["outcomes"]) == set(today.SEVEN)
    assert all(0 <= v["said"] <= 100 and v["n"] >= 300 for v in single["odds_level_by_level"]) and set(single["one_year_ahead"]) == {"met a fourth time", "not met a fourth time"}
    assert single["one_answer_in_five_left_out"]["against_today"] and single["latest_panel"]["against_the new model"]["pooled"]["less_error_pct"] == 0
    assert set(r["models"]["now"]["crowd"]["2019 to 2025"]["outcomes"]) == set(today.SEVEN) and "poorhealth" in r["models"]["now"]["fresh_sipp_samples"]["2018 to 2023"]["outcomes"]


def test_the_kept_rivals_say_what_the_fit_says(made):
    """The answers must reach XGBoost in the columns it was taught with: years ahead as years ahead, the survey as the survey."""
    today.rivals(seeds=1)
    C = today.now()
    te = np.where(C.judged)[0][:300]
    for way in ("xgbold", "xgb"):
        D = today.Rows(2024, *today.WAYS[way])
        fresh = today.boosted(D, today.tables(C, te, D.form, D.out)[0], ks=["work", "pay"])
        kept = today.rival(way, today.tables(C, te, today.TOLD, D.out)[0])
        assert all(np.abs(fresh[k] - kept[k]).max() < 1e-5 for k in fresh), way
        assert all(np.abs(kept[k] - today.rival(way, today.tables(C, te, D.form, D.out)[0], form=D.form)[k]).max() < 1e-6 for k in kept)
    with pytest.raises(AssertionError, match="another form"):
        today.rival("xgb", today.tables(C, te, D.form, D.out)[0])
    few, today.ENOUGH = today.ENOUGH, 10 ** 6
    try:
        with pytest.raises(AssertionError, match="to choose the number of trees"):       # an empty yardstick would leave XGBoost with twenty trees
            today.boosted(today.Rows(2024, 1, 0), ks=["work"])
    finally:
        today.ENOUGH = few


def test_the_page_file_of_a_settled_model(made, tmp_path):
    """Written with the page's wording, averages by age from the model itself; the page's code reads it and says what Python says."""
    import pandas as pd
    from lives import small as S
    table = pd.concat([people_met(y) for y in range(2014, 2025)], ignore_index=True)
    m = today.fit(today.Rows(2024, 1, 1, form=today.TOLD), k=2, epochs=1, width=(16, 8), share=.4, seeds=2)
    today.settle(m, 2024, table, most=1500)
    today.release(m, str(tmp_path / "m.json"), table, (2022, 2023, 2024))
    f, p = json.load(open(tmp_path / "m.json")), today.Pair(table, 2019, 2024, "cps", 400)
    assert f["fixed"] == {"gap": 5, "sipp": 1} and set(f["overall"]) == {y["id"] for y in f["y"]} and {"16", "35"} <= set(f["overall"]["work"]) and f["larger"] and f["share"] == .4
    assert f["overall"]["partner"]["40"] == json.load(open(Path(today.__file__).parents[1] / "page" / "model.json"))["overall"]["partner"]["40"]
    X = today.form_of(p.base, today.TOLD, 5.)
    here, there = today.said(m, X, R_OUT), today.by_page(str(tmp_path / "m.json"), X, today.TOLD, R_OUT, str(tmp_path))
    assert all(np.abs(here[0][k] - there[0][k]).max() < 2e-2 for k in today.SEVEN)
    r = today.averages(lambda q, g: today.said(m, today.form_of(q, today.TOLD, float(g)), R_OUT)[0], [p], today.SEVEN)
    assert r["2019 to 2024"]["average_gap"] < 6


def test_the_verdict_needs_all_four_parts():
    ok = lambda v: {"pooled": {"passes": v}}
    r = lambda a=True, b=True, all=80., young=79., old=81., late=True, new=78.: dict(against_today=ok(a), against_xgb=ok(b), latest_panel=dict(who="first interview in 2022", against_today=ok(late)),
                                                                                     ranges={"everyone": dict(all=all), "16-24": dict(all=young), "25-35": dict(all=old), "first interview in 2022": dict(all=new)})
    crowd = lambda *gaps: {str(i): dict(average_gap=g) for i, g in enumerate(gaps)}
    assert today.verdict(r(), crowd(2., 4., 3., 3.), "xgb")["all"]
    for part, single, gaps in (("a", r(a=False), (1.,)), ("a", r(late=False), (1.,)), ("c", r(new=75.), (1.,)), ("b", r(b=False), (1.,)), ("c", r(all=82.1), (1.,)), ("c", r(young=75.9), (1.,)), ("c", r(old=84.1), (1.,)), ("d", r(), (3.1, 3.))):
        v = today.verdict(single, crowd(*gaps), "xgb")
        assert not v[part] and not v["all"] and sum(v[k] for k in "abcd") == 3


def test_the_last_march_read_by_age_is_what_anybody_can_look_up():
    """People of 25 in 2019 are 30 in 2024: the share among those who are 30 in 2024, whatever they said in 2019."""
    import pandas as pd
    t = pd.concat([people_met(2019), people_met(2024)], ignore_index=True)
    t["work"] = np.where(t.year == 2024, np.where(t.age.between(29, 32), 1., 0.), t.work)
    p = today.Pair(t, 2019, 2024, "cps")
    M = today.read_by_age(t, 2024, p, today.SEVEN)
    a = np.floor(p.base.age)
    assert (M["work"][a == 25] == 1).all() and (M["work"][a == 20] == 0).all() and set(M) == set(today.SEVEN)
    r = today.averages(lambda q, g: M, [p], today.SEVEN)["2019 to 2024"]
    assert r["average_gap"] < 3                                            # the same March judges and is read here
    with pytest.raises(AssertionError, match="not in the table"):
        today.read_by_age(t, 2023, p, today.SEVEN)
    from lives import open_today
    assert {y for pair in today.AHEAD for y in pair} | {today.exam.__defaults__[-1]} <= set(open_today.YEARS)             # every March the exam needs is loaded


def test_income_ranges_are_widened_once_and_levels_depend_on_the_years_ahead(made):
    import pandas as pd
    from lives import small as S
    table = pd.concat([people_met(y) for y in range(2014, 2025)], ignore_index=True)
    m = today.fit(today.Rows(2024, 1, 1), k=2, epochs=1, width=(16, 8))
    was = {y["id"]: dict(y) for y in m["ys"]}
    today.settle(m, 2024, table, most=600)
    for y in m["ys"]:
        if y["kind"] == "span":
            wider = today.WIDER.get(y["id"], 1.)
            assert np.allclose(y["stretch"], [v * wider for v in was[y["id"]]["stretch"]])
        assert ("by_gap" in y) == (y["id"] in today.SEVEN)
    X = today.form_of(table[table.year == 2020][:50], today.form_in(m), 3.)
    outs, y = S.raw(m, X), next(y for y in m["ys"] if y["id"] == "owner")
    y["by_gap"] = .5
    z = lambda gap: (lambda p: np.log(p / (1 - p)))(S.read(m, outs, y, X[:, 0], gap=gap))
    assert np.allclose(z(3.) + 1., z(5.)) and np.allclose(today.said(m, X, R_OUT, outs)[0]["owner"], S.read(m, outs, y, X[:, 0], gap=3.))


def test_the_cps_judges_births_by_women_and_home_from_22_on():
    import pandas as pd
    p = today.Pair(pd.concat([people_met(2019), people_met(2024)]), 2019, 2024, "cps")
    assert (p.base.woman[p.counts(p.base, "newchild", False)] == 1).all() and p.late.age[p.counts(p.late, "athome", True)].min() >= 22
    assert not p.counts(p.late, "poorhealth", True).any() and (p.late.age - 5).between(16, 36).all()
    women = p.late[p.late.woman == 1]
    assert abs(p.share("newchild")[0] - np.average(women.kids > 0, weights=women.weight) / today.FOUND) < 1e-9


def test_lining_up_repairs_a_wrong_level(made):
    """Fresh samples say who was right: a model whose chances are too low by one on the logit scale is moved back."""
    import pandas as pd
    from lives import run_small as R, small as S
    g, n = np.random.default_rng(0), 6000
    D = today.Rows(2021, 0, 1)
    m = today.fit(D, k=2, epochs=1, width=(8, 8))
    w = lambda year: pd.DataFrame(dict(pid=np.arange(n), fam=np.arange(n) // 2, year=year, age=g.uniform(16, 36, n) + year - 2018, woman=g.integers(0, 2, n) * 1., weight=g.uniform(1, 3, n), arrived=np.nan, abroad=0., event_proxy=0.,
                                       work=(g.random(n) < .9) * 1., student=(g.random(n) < .1) * 1., partner=(g.random(n) < .6) * 1., owner=(g.random(n) < .5) * 1., athome=(g.random(n) < .2) * 1., health=4., poorhealth=(g.random(n) < .1) * 1.,
                                       kids=(g.random(n) < .5) * 1., youngest=2., hours=40., pay=20., income=5e4, school=12.)).assign(married=lambda d: d.partner * (g.random(n) < .7))
    both = pd.concat([w(2018), w(2023)], ignore_index=True)
    pairs = [today.Pair(both, 2018, 2023)]
    say = lambda f, gap: today.said(m, today.form_of(f, R.FORM, float(gap)), R.OUT)[0]
    ks = [k for k in today.STATES if k != "athome"]                   # made-up people all leave home at 22: no smooth shift by age can repair that
    was = today.averages(say, pairs, ks)["2018 to 2023"]["average_gap"]
    today.line_up(m, R.OUT, pairs, ks, hold=5.)
    new = today.averages(say, pairs, ks)["2018 to 2023"]
    assert was > 5 and new["average_gap"] < 1 and max(new["average_gap_by_age"].values()) < 4
    # and pay: the made-up fresh sample earns $20 an hour, whoever they are
    def middle():
        p = pairs[0]
        X = today.form_of(p.base, R.FORM, 5.)
        M, Q = today.said(m, X, R.OUT)
        return np.array([f[0] for f, _, _ in today.middles(p, "pay", Q["pay"], M["work"], (.5,))])
    before = middle()
    today.line_up_amounts(m, R.OUT, pairs, hold=5.)
    assert {y["id"] for y in m["ys"] if "move" in y} == {"pay", "income", "hours"}
    assert np.abs(middle() - np.log(20)).max() < .06 < np.abs(before - np.log(20)).max()


def page_without_levels(folder):
    """The page's model as it would be without levels set by age and years ahead: a clean start for the tests that add them."""
    m = json.load(open(Path(__file__).resolve().parents[1] / "page" / "model.json"))
    for y in m["y"]:
        for k in ("move", "by_age", "by_gap"):
            y.pop(k, None)
    json.dump(m, open(folder / "was.json", "w"))
    return m


def test_the_page_moves_amounts_as_the_fit_does(tmp_path):
    import subprocess
    page = Path(__file__).resolve().parents[1]
    m = page_without_levels(tmp_path)
    for y in m["y"]:
        if y["id"] == "pay":
            y["move"], y["by_age"], y["lo"], y["hi"] = .1, .2, 0, 1e9
    json.dump(m, open(tmp_path / "m.json", "w"))
    code = f"""import {{readFileSync}} from 'node:fs'; import {{forecast}} from '{page}/talk/futures.js';
    const m = JSON.parse(readFileSync('{tmp_path}/m.json')), was = JSON.parse(readFileSync('{tmp_path}/was.json'));
    console.log(JSON.stringify([16, 26, 36, 50].map(age => Math.log(forecast(m, {{age, gap: 5, work: 1, pay: 20}}).spans.pay[5] / forecast(was, {{age, gap: 5, work: 1, pay: 20}}).spans.pay[5]))));"""
    got = json.loads(subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, check=True).stdout)
    assert np.allclose(got, [-.1, .1, .3, .3], atol=1e-6)


def test_the_page_lines_up_by_age_as_the_fit_does(tmp_path):
    import subprocess
    page = Path(__file__).resolve().parents[1]
    m = page_without_levels(tmp_path)
    for y in m["y"]:
        if y["kind"] == "odds":
            y["by_age"] = .4
    json.dump(m, open(tmp_path / "m.json", "w"))
    code = f"""import {{readFileSync}} from 'node:fs'; import {{forecast}} from '{page}/talk/futures.js';
    const m = JSON.parse(readFileSync('{tmp_path}/m.json')), was = JSON.parse(readFileSync('{tmp_path}/was.json')), l = p => Math.log(p / (1 - p));
    console.log(JSON.stringify([10, 16, 26, 31, 36, 50].map(age => l(forecast(m, {{age, gap: 5}}).odds.work) - l(forecast(was, {{age, gap: 5}}).odds.work))));"""
    got = json.loads(subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, check=True).stdout)
    from lives.small import tens
    assert np.allclose(got, .4 * tens([10, 16, 26, 31, 36, 50]), atol=1e-6)


def test_the_page_adds_the_third_member_as_the_fit_does(made, tmp_path):
    """From a fit with all three members to a file, and through the page's own code: the same chances and ranges."""
    from lives import run_small as R, small as S
    from lives.look import page
    D = today.Rows(2021, 1, 1, form=today.TOLD)
    m = today.fit(D, k=2, epochs=1, width=(16, 8), share=.4, seeds=2)
    for y, o in zip(m["ys"], R.OUT):
        y.update({q: o[q] for q in ("given", "lo", "hi") if q in o}, move=.05, by_age=.1, by_gap=.2)
    S.export(m, str(tmp_path / "m.json"), dict(fixed={"gap": 5, "sipp": 1}), digits=5)
    X = D.X[D.sipp][:40]
    X = X[~np.isnan(X).all(1)]
    told, outs = page(str(tmp_path / "m.json"), today.TOLD, X, str(tmp_path)), S.raw(m, X)
    for y, o in zip(m["ys"], R.OUT):
        v = S.read(m, outs, y, X[:, 0], gap=X[:, -1])
        if y["kind"] == "odds":
            assert np.abs(v - [r["odds"][y["id"]] for r in told]).max() < 2e-3, y["id"]
        else:
            assert np.abs(np.clip(R.back(o, v), o["lo"], o["hi"]) / np.maximum([r["spans"][y["id"]] for r in told], 1) - 1).max() < 2e-2, y["id"]
