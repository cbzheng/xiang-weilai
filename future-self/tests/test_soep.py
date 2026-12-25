"""The SOEP loader on made-up files. Expected values are worked out here or looked up in the files, never taken from the loader."""
import socket
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import fake_soep
from lives import pairs, soep
from lives.panel import check


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("soep")
    files = fake_soep.make(folder)
    return folder, files, *soep.load(folder)


def one(waves, pid, year):
    row = waves[(waves.pid == pid) & (waves.year == year)]
    assert len(row) == 1
    return row.iloc[0]


def test_shape(made):
    _, files, people, waves = made
    check(people, waves)
    assert set(people) == {"pid", "fam", "survey", "woman", "born", "mother_school", "father_school"}
    assert set(waves) == {"pid", "year", "when", "age", "work", "hours", "pay", "earnings", "income", "jobsat", "school", "student", "married",
                          "partner", "kids", "youngest", "owner", "x_state", "health", "mood", "satisfaction", "own_satisfaction"}
    assert set(people.survey) == {"soep"} and (people.fam > 0).all() and people.fam.dtype == waves.pid.dtype == "int64"
    assert set(zip(waves.pid, waves.year)) == set(zip(files["pl"].pid, files["pl"].syear))      # every interview, and nothing else
    assert waves.satisfaction.notna().mean() > .9 and waves[["own_satisfaction", "work", "income", "health", "kids"]].notna().mean().min() > .3
    order = waves.groupby("pid")
    assert order.year.is_monotonic_increasing.all() and (order.when.diff().dropna() > 0).all()


@pytest.mark.parametrize("kind", ["csv", "labels"])
def test_csv_gives_the_same(made, tmp_path, kind):
    fake_soep.make(tmp_path, kind)
    for a, b in zip(made[2:], soep.load(tmp_path)):
        pd.testing.assert_frame_equal(a, b)


def test_values_by_hand(made):
    _, _, people, waves = made
    who = people.set_index("pid").loc[100101]
    assert who.woman == 1 and who.born == pytest.approx(1960 + 5.5 / 12)
    assert (who.mother_school, who.father_school) == (9 + 1.5, 13 + 5)
    w = one(waves, 100101, 1992)
    assert w["when"] == pytest.approx(1992 + 2 / 12 + 14.5 / 365) and w.age == pytest.approx(w["when"] - who.born)
    assert (w.satisfaction, w.own_satisfaction, w.health, w.x_state, w.school) == (7, 8, 4, 5, 11.5)
    assert (w.work, w.hours, w.student, w.married, w.partner, w.owner) == (1, 40, 0, 1, 1, 0) and w.jobsat == pytest.approx(.6)
    # 2024 euros: prices stood at 119.3 in 2024, 65.7 in 1992 and 63.2 in 1991. Pay from work is that of the year before.
    assert w.pay == pytest.approx(2600 / (40 * 52 / 12) * 119.3 / 65.7)
    assert w.earnings == pytest.approx(30000 * 119.3 / 63.2) and w.income == pytest.approx(12 * 3000 * 119.3 / 65.7)
    assert np.isnan(w.mood)
    assert one(waves, 100201, 2008).mood == pytest.approx(100 * ((5 - 2) + (5 - 1) + (4 - 1) + (5 - 2)) / 16)
    w = one(waves, 100101, 1997)
    assert (w.satisfaction, w.work, w.hours, w.married, w.partner) == (3, 0, 0, 0, 0) and np.isnan(w.pay) and np.isnan(w.jobsat)
    # Marriage was asked in a form of its own in the guest worker sample and in the refugee samples.
    assert [one(waves, 100701, y).married for y in (1986, 1987)] == [1, 0]
    assert [one(waves, 100801, y).married for y in (2016, 2017, 2018)] == [0, 1, 0]
    # East Germany had its own prices until 1999 and none before 1991.
    assert np.isnan(one(waves, 100601, 1990).pay) and np.isnan(one(waves, 100601, 1990).income)
    assert one(waves, 100601, 1991).pay == pytest.approx(1040 / (40 * 52 / 12) * 119.3 / 53.6)


def test_own_forecast_meets_the_answer_five_years_later(made):
    """Through the code that the exam uses: forecast of year T against satisfaction of the same person in T + 5."""
    _, files, people, waves = made
    o = pairs.origins(people, waves, extra=["own_satisfaction"])
    p = pairs.pairs(o)
    p = p[p.five]
    a, b = o.iloc[p.a].reset_index(drop=True), o.iloc[p.b].reset_index(drop=True)
    assert (a.pid == b.pid).all()
    raw = files["pl"].set_index(["pid", "syear"])
    said, felt = raw.plh0183.where(raw.plh0183 >= 0), raw.plh0182.where(raw.plh0182 >= 0)
    np.testing.assert_array_equal(a.own_satisfaction_now, said.reindex(list(zip(a.pid, a.year))))
    np.testing.assert_array_equal(b.satisfaction, felt.reindex(list(zip(b.pid, b.year))))
    scored = a.own_satisfaction_now.notna() & b.satisfaction.notna()
    assert scored.sum() > 1000 and set(a.year[scored]) <= set(soep.FORECASTS)
    years = set(zip(raw.index.get_level_values(0), raw.index.get_level_values(1)))
    assert all(y1 - y0 == 5 or (i, y0 + 5) not in years for i, y0, y1 in zip(a.pid, a.year, b.year))
    mine = scored & (a.pid == 100101) & (a.year == 1992)
    assert (a.own_satisfaction_now[mine].item(), b.satisfaction[mine].item(), b.year[mine].item()) == (8, 3, 1997)


def test_missing_codes(made):
    _, files, _, waves = made
    assert sorted(files["pl"][files["pl"].pid == 100501].plh0182) == sorted(soep.MISSING)      # each code from -9 to -1 once
    nobody = waves[waves.pid == 100501].drop(columns=["pid", "year", "when", "age", "x_state"])
    assert len(nobody) == 9 and nobody.isna().all().all()
    assert (waves[waves.pid == 100501].x_state == 21).all()                   # state unknown, but West is known
    assert (one(waves, 100501, 2010)["when"], one(waves, 100501, 2015)["when"]) == (2010.5, 2015.5)     # no month: middle of the year
    assert not (waves.select_dtypes("number") < 0).any().any()
    raw = waves.merge(files["pl"].rename(columns={"syear": "year"}), on=["pid", "year"]).merge(
        files["pgen"].rename(columns={"syear": "year"})[["pid", "year", "pgemplst", "pgbilzeit"]], on=["pid", "year"])
    for mine, theirs in [("satisfaction", "plh0182"), ("own_satisfaction", "plh0183"), ("jobsat", "plh0173"), ("health", "ple0008"),
                         ("student", "plg0012_h"), ("married", "pld0131_h"), ("work", "pgemplst"), ("school", "pgbilzeit")]:
        elsewhere = raw.pid.isin([100701, 100801]) & (mine == "married")
        assert (raw[mine].isna() == (raw[theirs] < 0))[~elsewhere].all(), mine
        assert (raw[theirs] < 0).sum() > 50


def test_split_off_household_stays_in_its_family(made):
    _, files, people, _ = made
    fam = people.set_index("pid").fam
    homes = files["ppathl"].groupby("pid").hid.unique()
    assert set(homes[100203]) == {1002, 900001} and set(homes[100201]) == {1002}
    assert fam[100203] == fam[100201] == 1002
    cid = files["ppathl"].groupby("pid").cid.first()[fam.index]
    joined = cid.isin([1003, 1004])                                         # see the next test
    assert (fam[~joined] == cid[~joined]).all()
    assert (homes[fam.index].map(len) > 1).sum() > 20                       # many who moved out were among them


def test_two_original_households_that_became_one(made):
    """A couple from two original households must be sealed together, and so must both of their families."""
    fam = made[2].set_index("pid").fam
    assert fam[[100301, 100303, 100401, 100403]].tolist() == [1003] * 4 and (fam == 1003).sum() == 4


def test_nothing_later_than_the_interview(made):
    _, files, _, waves = made
    kids = {y: one(waves, 100101, y) for y in (1993, 1994, 2000)}
    assert [kids[y].kids for y in kids] == [1, 2, 2]                        # the second was born in February 1994, she was asked in March
    assert kids[1993].youngest == pytest.approx(1993 + 2 / 12 + 14.5 / 365 - (1985 + 6.5 / 12)) and kids[1994].youngest < .2
    assert files["biobirth"].set_index("pid").sumkids[100101] == 2
    assert np.isnan(one(waves, 100601, 1992).kids)                         # one birth year unknown: no guess
    assert one(waves, 100101, 1997).married == 0                           # as she said, though the repaired variable says 1
    assert np.isnan(one(waves, 100101, 1996).earnings)                     # imputed, so it may rest on later interviews
    late, after = one(waves, 100101, 1995), one(waves, 100101, 1996)       # asked in January 1996, in the round of 1995
    assert late["when"] == 1995.99 < after["when"]


def test_only_two_files_are_needed(made, tmp_path):
    folder, _, people, waves = made
    for name in ("ppathl", "pl"):
        (tmp_path / f"{name}.dta").write_bytes((folder / "soepdata" / f"{name}.dta").read_bytes())
    with pytest.warns(UserWarning) as told:
        few, less = soep.load(tmp_path)
    assert [str(w.message).split(".")[0] for w in told] == ["no pgen", "no pequiv", "no hgen", "no biobirth", "no bioparen"]
    same = ["pid", "year", "satisfaction", "own_satisfaction", "health", "student", "married", "partner", "jobsat", "mood"]
    pd.testing.assert_frame_equal(less[same], waves[same])
    pd.testing.assert_series_equal(few.fam, people.fam)
    assert less[["work", "hours", "pay", "earnings", "income", "school", "kids", "owner", "x_state"]].isna().all().all()
    (tmp_path / "pl.dta").unlink()
    with pytest.raises(FileNotFoundError, match="pl.dta"):
        soep.load(tmp_path)


def test_another_release_is_noticed(made, tmp_path):
    folder, files, *_ = made
    files["ppathl"].to_csv(tmp_path / "ppathl.csv", index=False)
    files["pl"].drop(columns="plh0183").to_csv(tmp_path / "pl.csv", index=False)
    with pytest.raises(ValueError, match="plh0183"):
        soep.load(tmp_path)


@pytest.mark.parametrize("edition", ["international", "blank"])
def test_without_the_federal_state(tmp_path, edition):
    fake_soep.make(tmp_path, families=5, edition=edition)
    _, waves = soep.load(tmp_path)
    assert set(waves.x_state.dropna()) == {21, 22}


def test_opens_no_connection(made, monkeypatch, capsys):
    def refuse(*a, **k):
        raise AssertionError("tried to open a connection")
    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    soep.main(made[0])
    shown = capsys.readouterr().out
    assert "five-year forecasts" in shown and "100101" not in shown         # counts only, nobody's number
