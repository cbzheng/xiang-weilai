"""Opening the sealed files, on made-up answers of a few hundred people. Nothing here comes from the surveys: question names do, answers do not."""
import json
import os
import shutil
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import fake_lives
from lives import bench, nlsy79, nlsy97, official, open_exam, own, pairs, seal
from lives.load import both

KEY = "5e" * 32
CUT = {"nlsy79": 2016, "nlsy97": 2017}
SECRET = 98_765                                                      # a wage that only sealed people earn: it must never be printed


class Answers:
    """Made-up answers, a column at a time, with the list of questions that goes with them."""
    def __init__(self, n, seed):
        self.n, self.r, self.wide, self.list = n, np.random.default_rng(seed), {}, []

    def add(self, name, year, v, role="", keep=0, asof="", rnum=None):
        rnum = rnum or f"T{len(self.list) + 1:05d}00"
        self.wide[rnum] = np.broadcast_to(np.asarray(v), self.n).astype(int)
        self.list.append(dict(rnum=rnum, qname=name, year=str(year), role=role, keep=keep, asof=asof))
        return rnum

    def pick(self, *v):
        return self.r.choice(v, self.n)

    def between(self, lo, hi):
        return self.r.integers(lo, hi + 1, self.n)


def older(n, seed=1):
    a = Answers(n, seed)
    a.add("CASEID", 1979, np.arange(1, n + 1), rnum="R0000100")
    a.add("HHID", 1979, np.arange(n) // 2 + 1), a.add("SAMPLE_SEX", 1979, a.pick(1, 2)), a.add("Q1-3_A~Y", 1979, a.between(57, 64)), a.add("Q1-3_A~M", 1979, a.between(1, 12))
    kids, asked = a.between(0, 3), {}
    for y in (2012, 2014, 2016, 2018, 2020):
        met = a.r.random(n) < .93
        put = lambda name, v, met=met, y=y: a.add(name, y, np.where(met, v, -5))
        works, kids = a.r.random(n) < .7, kids + (a.r.random(n) < .1)
        put("CURDATE~M", a.between(1, 12)), put("CURDATE~Y", y), put("DOI_EMPLOYED", works), put("MARSTAT-KEY", a.pick(0, 1, 1, 2, 3)), put(f"NUMKID{y % 100:02d}", kids)
        for month, year in (("MOBG1M{}", "YRBG1M{}"), ("C1DOB{}~M", "C1DOB{}~Y")):
            put(month.format(f"{y % 100:02d}"), a.between(1, 12)), put(year.format(f"{y % 100:02d}"), a.between(1985, y - 1))
        put("QES-23.01", np.where(works, 1, -4)), put("HOURS_WORKED_WEEK_ALL.01", np.where(works, a.between(10, 60), -4)), put("OCCALL-EMP.01", np.where(works, a.pick(500, 1000, 4700), -4))
        put("HRP1", np.where(works, a.between(900, 6000), -4)), put("QES-89.01", np.where(works, a.between(1, 4), -4))
        wages = np.where(a.r.random(n) < .02, -4, works * a.between(5_000, 90_000)) if y > 2016 else works * a.between(5_000, 90_000)
        asked[y] = put("Q13-5_TRUNC", wages), put("HRSWK-PCY", works * a.between(200, 2500))
        put("TNFI_TRUNC", np.where(np.arange(n) % 50 == 0, 2_900_000 if y == 2018 else 1_300_000, a.between(0, 150_000))), put("Q3-1", a.r.random(n) < .1), put("Q3-4", a.between(10, 18))
        put("FORECLOSURE-2" if y in (2014, 2018) else "NFA_1", np.where(a.r.random(n) < (.95 if y == 2018 else .05), -4, a.r.random(n) < .7))      # in 2018 only a few were asked
    held = a.add("H60-SOURCEYR", "XRND", a.pick(-4, 2018, 2020))
    a.add("H60SF12-2", "XRND", a.between(1, 5), asof=held), a.add("H60-CESD_SCORE_7_ITEM", "XRND", a.between(0, 21), asof=held)
    return a, asked


def younger(n, seed=2):
    a = Answers(n, seed)
    a.add("PUBID", 1997, np.arange(1, n + 1), rnum="R0000100")
    a.add("SIDCODE", 1997, np.arange(n) // 2 + 1, rnum="R1193000"), a.add("KEY!SEX", 1997, a.pick(1, 2)), a.add("KEY!BDATE_M", 1997, a.between(1, 12)), a.add("KEY!BDATE_Y", 1997, a.between(1980, 1984))
    a.add("ASVAB_MATH_VERBAL_SCORE_PCT", "XRND", a.between(0, 99_999), keep=1)
    last = np.zeros(n, int)
    for y in (2009, 2013, 2015, 2017, 2019, 2021, 2023):
        met, month = a.r.random(n) < .93, (y - 1980) * 12 + a.between(10, 14)
        last = np.where(met, month, last)
        put = lambda name, v, role="", met=met, y=y: a.add(name, y, np.where(met, v, -5), role)
        works, wed, child = a.r.random(n) < .8, a.pick(0, 1, 3), a.r.random(n) < .6
        put("CV_INTERVIEW_CMONTH", month), put("CV_MARSTAT_COLLAPSED", wed), put("CV_MARSTAT", np.select([wed == 0, wed == 1], [2, 3], 8)), put("CV_HGC_EVER_EDT", a.between(10, 18)), put("CV_ENROLLSTAT", a.pick(3, 5, 6, 10))
        put("YEMP_UID.01", np.where(works, 100 * y + 1, -4)), put("YEMP_CURFLAG.01", np.where(works, 1, -4)), put("CV_MAINJOB_FLG", np.where(works, 1, -4)), put("CV_HRS_PER_WEEK.01", np.where(works, a.between(10, 60), -4))
        put("CV_HRLY_COMPENSATION.01", np.where(works, a.between(900, 6000), -4)), put("YEMP_STARTDATE.01~M", np.where(works, 6, -4)), put("YEMP_STARTDATE.01~Y", np.where(works, y - 3, -4)), put("CV_WKSWK_JOB_DLI.01", np.where(works, 150, -4))
        put("YEMP-101200.01", np.where(works, a.between(1, 5), -4)), put("YEMP_OCCODE-2002.01", np.where(works, a.pick(500, 1000, 4700), -4))
        put("CV_CHILD_STATUS.01", np.where(child, 5, -4)), put("CV_CHILD_BIRTH_MONTH.01", np.where(child, month - a.between(1, 90), -4)), put("YHEA-100", a.between(1, 5))
        put("YINC-1400", works), put("YINC-1700", np.where(works, a.between(5_000, 90_000), -4)), put("CV_INCOME_FAMILY", a.between(0, 150_000)), put("YAST-CH1" if y < 2015 else "YHOU-CH1", a.pick(1, 2, 6, 7))
        if y in (2009, 2015):
            put("YFER-4861", a.between(0, 100))
        if y >= 2019:                                                # first asked after the cut: no open person has it
            put("YEMP-EXP1", a.between(0, 100))
    for k in range((2014 - 1980) * 12 + 1, (2025 - 1980) * 12 + 1):  # the monthly record goes to each person's last interview
        a.add(f"MAR_STATUS_{1980 + (k - 1) // 12}.{(k - 1) % 12 + 1:02d}", "XRND", np.where(k < last, a.pick(0, 2, 4), -4), "array_marital")
    return a, None


def close(a: Answers, name, folder: Path, key: bytes):
    """Seal the made-up survey the way official.py does, and write everybody's full answers beside it for comparison."""
    q, wide = pd.DataFrame(a.list), pd.DataFrame(a.wide)
    fam = q.rnum[q.qname.isin(["HHID", "SIDCODE"])].iloc[0]
    hidden = wide[fam].map(lambda f: seal.family_is_sealed(name, f, key))
    wage = q.rnum[q.qname.isin(["Q13-5_TRUNC", "YINC-1700"]) & (q.year.astype(str) == str(CUT[name] + 2))].iloc[0]
    wide.loc[hidden & (wide[wage] > 0), wage] = SECRET
    year = pd.to_numeric(q.year, errors="coerce").where(q.keep == 0, 1997)
    columns = pd.DataFrame(dict(rnum=q.rnum, label=q.qname, qname=q.qname, year=year))
    people = pd.DataFrame(dict(pid=wide.R0000100, fam=wide[fam]))
    met = []
    for r in q[q.qname.isin(["CURDATE~M", "CV_INTERVIEW_CMONTH"])].itertuples():
        when = 1980 + (wide[r.rnum] - .5) / 12 if name == "nlsy97" else int(r.year) + (wide[r.rnum] - .5) / 12
        met.append(pd.DataFrame(dict(pid=wide.R0000100, year=int(r.year), when=when))[wide[r.rnum] != -5])
    met, crossing = pd.concat(met, ignore_index=True), list(columns.rnum[columns.year.isna()])
    told = official.told_by_cut(wide.loc[~hidden, ["R0000100", *crossing]], q.set_index("rnum").qname, q[q["asof"] != ""].set_index("rnum")["asof"], met, "R0000100", CUT[name])
    seal.seal(name, name, CUT[name], wide, columns, people, met, "R0000100", {"from": ["made up"]}, key, told, work=folder, manifest=folder / "manifest.json")
    want = q.assign(year=q.qname.str.extract(r"_(\d{4})\.\d\d$")[0].fillna(q.year))        # the dated records are listed by calendar year
    want.to_csv(folder / "data" / "open" / f"want{name[-2:]}.csv", index=False)
    (folder / "full").mkdir(exist_ok=True)
    wide.assign(fam=wide[fam]).to_parquet(folder / "full" / f"{name}_open.parquet", index=False)
    return people.pid[hidden].to_numpy()


def everything_in(folder):
    return {str(f): seal.sha256(f.read_bytes()) for f in Path(folder).rglob("*") if f.is_file()}


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """Two sealed surveys, the practice bench of their open part and, for the known answer, the loaders on everybody's full answers."""
    home, old = tmp_path_factory.mktemp("keeper"), (nlsy79.OPEN, nlsy97.OPEN, os.environ.get("SEAL_KEY"))
    a, asked = older(240)
    shut = {"nlsy79": close(a, "nlsy79", home, bytes.fromhex(KEY)), "nlsy97": close(younger(240)[0], "nlsy97", home, bytes.fromhex(KEY))}
    nlsy79.OPEN = nlsy97.OPEN = str(home / "data" / "open")
    for source, keep in (("data/open", "practice"), ("full", "all")):             # the open folder first: it makes the pay ranks of occupations
        people, waves, extra = both(str(home / source))
        bench.build(people, waves, extra, keep=str(home / keep))
        own.truth(str(home / source)).to_parquet(home / keep / "truth.parquet")
    before = everything_in(home)
    args = [f"--open={home}/data/open", f"--locked={home}/sealed", f"--exam={home}/exam", f"--manifest={home}/manifest.json", f"--practice={home}/practice"]
    os.environ["SEAL_KEY"] = KEY
    yield dict(home=home, args=args, shut=shut, before=before, asked=asked, wide=a.wide, waves=waves)
    nlsy79.OPEN, nlsy97.OPEN = old[:2]
    os.environ.pop("SEAL_KEY", None) if old[2] is None else os.environ.update(SEAL_KEY=old[2])


def test_wrong_key_or_file_opens_nothing(made, monkeypatch):
    monkeypatch.setenv("SEAL_KEY", "00" * 32)
    with pytest.raises(SystemExit, match="not the key"):
        open_exam.main(made["args"])
    monkeypatch.setenv("SEAL_KEY", KEY)
    locked = made["home"] / "sealed" / "nlsy97_sealed.enc"
    whole = locked.read_bytes()
    locked.write_bytes(whole[:-1] + b"?")
    with pytest.raises(SystemExit, match="not the file in the manifest"):
        open_exam.main(made["args"])
    locked.write_bytes(whole)
    assert not (made["home"] / "exam").exists()


def test_unlocks_nothing_while_open_people_differ_from_practice(made, monkeypatch, tmp_path):
    shutil.copytree(made["home"] / "practice", tmp_path / "practice")
    meta = json.loads((tmp_path / "practice" / "meta.json").read_text())
    (tmp_path / "practice" / "meta.json").write_text(json.dumps({**meta, "names": meta["names"][1:]}))
    monkeypatch.setenv("SEAL_KEY", KEY)
    monkeypatch.setattr(seal, "unlock", lambda *_: pytest.fail("a locked file was opened"))
    with pytest.raises(SystemExit, match="the list of inputs"):
        open_exam.main([*made["args"], f"--exam={tmp_path}/exam", f"--practice={tmp_path}/practice"])
    assert not list((tmp_path / "exam").iterdir())


def test_opening(made, capsys):
    home, exam = made["home"], str(made["home"] / "exam")
    open_exam.main(made["args"])
    said = capsys.readouterr().out
    assert "is ready for exam.py" in said and "same as in the practice bench" in said and str(SECRET) not in said
    assert {f: h for f, h in everything_in(home).items() if not f.startswith(exam)} == made["before"]      # nothing written outside the exam folder
    assert set(os.listdir(exam)) == {"id.npz", "m.npy", "p.parquet", "y.npz", "meta.json", "sealed_people.npy", "truth.parquet", "flagged.json"}
    with pytest.raises(SystemExit, match="not empty"):
        os.environ["SEAL_KEY"] = KEY
        open_exam.main(made["args"])

    E, A = bench.Bench(exam), bench.Bench(str(home / "all"))
    shut = np.r_[made["shut"]["nlsy79"], made["shut"]["nlsy97"] + 1_000_000]
    assert np.array_equal(np.load(f"{exam}/sealed_people.npy"), np.sort(shut))
    e, k = (np.isin(B.o["pid"].to_numpy(), shut) for B in (E, A))
    assert e.sum() == k.sum() > 0 and (E.o["year"].to_numpy()[e] > 2017).sum() > 100
    assert (E.o["year"].to_numpy()[~e] <= np.where(E.o["late"].to_numpy()[~e] == 1, 2017, 2016)).all()
    for c in A.o._i:
        if c in E.o:
            np.testing.assert_array_equal(E.o[c].to_numpy()[e], A.o[c].to_numpy()[k], err_msg=c)
    u, v = np.isin(E.pid, shut), np.isin(A.pid, shut)
    for name in E.kinds:
        np.testing.assert_array_equal(E.Y[name][u], A.Y[name][v], err_msg=name)
    t, s = (pd.read_parquet(f"{d}/truth.parquet").loc[lambda x: x.pid.isin(shut)].sort_values(["pid", "year"], ignore_index=True) for d in (exam, str(home / "all")))
    pd.testing.assert_frame_equal(t, s)
    assert t.newchild[(t.year == 2015) & (t.pid > 1_000_000)].notna().sum() > 10

    # Inputs that no open person has are not offered to the models; people examined are never fitted on
    assert "own_work_in1" in E.o and "own_work_in1" not in E.names and E.names == bench.Bench(str(home / "practice")).names
    tr, te = E.rows(2017)
    assert len(te) and np.isin(E.pid[te], shut).all() and not np.isin(E.pid[tr], shut).any()


def test_later_rounds_of_the_older_survey(made):
    """Not asked is a no only as long as nearly everybody is asked; a skipped wage is no zero for someone who worked; a wild top income is cut."""
    w = made["waves"][made["waves"].pid < 1_000_000]
    known = w.groupby("year").owner.apply(lambda s: s.notna().mean())
    assert known[2018] == 0 and (known.drop(2018) == 1).all()
    wages, hours = (pd.Series(made["wide"][c], made["wide"]["R0000100"]) for c in made["asked"][2020])
    got = w[w.year == 2020].set_index("pid").earnings
    skipped = wages[wages == -4].index
    assert len(skipped) and all(np.isnan(got[p]) if hours[p] > 0 else got[p] == 0 for p in skipped)
    top = w.groupby("year").income.max()
    assert top[2018] == nlsy79.TOP_LATER["use"] and 1_500_000 < top[2020] < nlsy79.TOP_LATER["over"]


def test_pay_ranks_never_come_from_sealed_people(made, tmp_path):
    for m, no in ((nlsy79, "79"), (nlsy97, "97")):
        old, m.OPEN = m.OPEN, str(tmp_path)
        (tmp_path / f"want{no}.csv").write_bytes((made["home"] / "data" / "open" / f"want{no}.csv").read_bytes())
        with pytest.raises(AssertionError, match="load the open folder first"):
            m.load(str(made["home"] / "full"))
        m.OPEN = old


def test_rows_in_blocks_are_the_same_rows():
    people, waves = fake_lives.both(n=300)
    extra = [c for c in waves if c.startswith(("x_", "own_"))]
    a, b = pairs.origins(people, waves, extra), open_exam.lean(people, waves, extra)
    assert list(a) == list(b) and all(b[c].dtype == np.float32 for c in b if c not in ("pid", "fam", "year", "when", "age", "born"))
    for c in a:
        np.testing.assert_array_equal(a[c].to_numpy(b[c].dtype), b[c].to_numpy(), err_msg=c)
