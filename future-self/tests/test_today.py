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
    d, was = tmp_path_factory.mktemp("today"), (today.OLD, today.NOW, today.RUNS)
    people, waves = fake_lives.both(900)
    bench.build(people, waves, [c for c in waves if c.startswith(("x_", "own_"))], keep=f"{d}/old")
    for name, first, seed in (("now", 3_000_001, 5), ("shut", 3_500_001, 6)):                     # open people, and others for the exam
        people, waves = fake_lives.sipp(2500, seed, first)
        bench.build(people, waves, [], keep=f"{d}/{name}")
        people[["pid", "weight4", "abroad"]].to_parquet(f"{d}/{name}/people.parquet")
    today.OLD, today.NOW, today.RUNS = f"{d}/old", f"{d}/now", f"{d}/now/runs"
    keep = today.now.__defaults__
    today.now.__defaults__ = (today.NOW,)
    yield d
    today.OLD, today.NOW, today.RUNS = was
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
    (made / "now" / "xgbtoday").mkdir(exist_ok=True)
    for k in today.TEN:
        s = dict(max_depth=3, eta=.2, min_child_weight=20., subsample=.8, colsample_bytree=.8, reg_lambda=1., gamma=0., rows="five", rounds=20)
        json.dump(dict(best=s), open(made / "now" / "xgbtoday" / f"{k}.json", "w"))
    for way in ("stands", "learns", "alone"):
        today.practice(2021, way, 0, k=2, epochs=1, width=(16, 8))
    today.practice(2021, "xgb", 0)
    today.board(str(made / "board.json"), ["stands", "learns", "alone", "xgb"], Ts=(2021,))
    b = json.load(open(made / "board.json"))["ways"]
    assert set(b) == {"stands", "learns", "alone", "xgb"} and all("against_today" in v for v in b.values())
    assert set(b["learns"]["against_stands"]["outcomes"]) == set(today.TEN) and "all" in b["learns"]["ranges"]


def test_the_exam_runs_and_judges_only_strangers(made):
    page = str(Path(__file__).resolve().parents[1] / "page" / "model.json")
    today.rivals(seeds=2)
    keep, today.rival.__defaults__ = today.rival.__defaults__, (1,)
    try:
        real = today.rival
        today.rival = lambda way, X, seeds=1: real(way, X, min(seeds, 2))
        r = today.exam(str(made / "shut"), {"stands": (page, "xgbold"), "learns": (page, "xgb")}, str(made / "exam.json"))
        with pytest.raises(AssertionError, match="among the open people"):
            today.exam(str(made / "now"), {"stands": (page, "xgbold")}, str(made / "no.json"))
    finally:
        today.rival, real.__defaults__ = real, keep
    assert r["people"] > 1000 and set(r["stands"]["verdict"]) == set("abcd") | {"all"}
    assert r["learns"]["against_stands's forecast"]["pooled"]["less_error_pct"] == 0              # the same file twice
    assert {"16-24", "25-35", "born outside the US"} <= set(r["stands"]["ranges"])


def test_the_verdict_needs_all_four_parts():
    ok = lambda v: {"pooled": {"passes": v}}
    r = lambda a=True, b=True, all=80., young=79., old=81., gap=2.: dict(against_today=ok(a), against_xgb=ok(b), chances=dict(for_the_country=dict(average_gap=gap)),
                                                                       ranges={"everyone": dict(all=all), "16-24": dict(all=young), "25-35": dict(all=old)})
    assert today.verdict(r(), "xgb")["all"]
    for part, bad in (("a", r(a=False)), ("b", r(b=False)), ("c", r(all=82.1)), ("c", r(young=75.9)), ("c", r(old=84.1)), ("d", r(gap=3.01))):
        v = today.verdict(bad, "xgb")
        assert not v[part] and not v["all"] and sum(v[k] for k in "abcd") == 3
