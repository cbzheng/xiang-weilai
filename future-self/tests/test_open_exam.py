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
import test_nlsya
from lives import bench, nlsy79, nlsy97, nlsya, official, open_exam, own, pairs, seal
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
    a.add("C_SAMPWEIGHT", 1979, np.arange(n) % 2 * 400)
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


# ---- the second exam: the children of the older survey's women ----

def replies(q, y, n, r, born):
    """Made-up answers of n young adults to one question of test_nlsya.codebook in round y. -7: not asked."""
    some, between = (lambda p: r.random(n) < p), (lambda lo, hi: r.integers(lo, hi + 1, n))
    k, age, none = q.number, y - born, np.full(n, -7)
    first = k == 1                                                   # everybody has one job, one child on the list and one member of the household at most
    return {
        "month": lambda: np.where(some(.03), -2, between(1, 12)), "year": lambda: y + some(.3), "military": lambda: some(.03), "marital": lambda: r.choice([0, 0, 1, 3], n), "cohabits": lambda: some(.2),
        "job": lambda: np.where(some(.8), 1, -7) if first else none, "job_now": lambda: some(.9) if first else none, "job_y": lambda: y - between(0, 4) if first else none, "job_m": lambda: between(1, 6) if first else none,
        "job_end_y": lambda: np.full(n, y) if first else none, "job_end_m": lambda: between(7, 12) if first else none, "hours": lambda: between(5, 60) if first else none, "liking": lambda: between(1, 4) if first else none,
        "class": lambda: r.choice([1, 1, 1, 4], n) if first else none, "occ_job": lambda: r.choice([500, 1000, 4700], n) if first else none, "rate": lambda: between(800, 4000) if first else none,
        "unit": lambda: np.ones(n) if first else none, "told": lambda: between(800, 4000) if first else none, "extra": lambda: np.zeros(n) if first else none,
        "wages": lambda: some(.8) * between(2_000, 70_000), "firm": lambda: np.zeros(n), "sp_wages": lambda: between(0, 50_000), "total": lambda: np.where(some(.4), between(0, 120_000), -7), "stamps": lambda: some(.1),
        "enrolled": lambda: r.choice([0, 0, 1, 2], n), "attended": lambda: some(.4), "grade": lambda: np.clip(between(9, 16), 0, age - 5), "level": lambda: between(2, 9), "diploma": lambda: some(.7), "which": lambda: r.choice([1, 2, -7], n),
        "place": lambda: r.choice([11, 19, 20], n), "member_of": lambda: r.choice([5, 1, 2, 33, -7], n), "owner": lambda: some(.4), "region": lambda: between(1, 4), "urban": lambda: some(.7), "moved": lambda: some(.3),
        "kids_first": lambda: some(.2), "kids_new": lambda: some(.15), "kid": lambda: np.where(some(.3), 1, -7) if first else none, "kid_age": lambda: between(0, 9) if first else none,
        "begin_y": lambda: np.where(some(.2), y - 1, -7) if first else none, "begin_m": lambda: between(1, 12) if first else none,
        "new_y": lambda: np.where(some(.3), y - 1, -7) if first else none, "new_m": lambda: between(1, 12) if first else none, "new_as_wed": lambda: some(.4) if first else none,
        "old_end_y": lambda: np.where(some(.1), y - 1, -7), "old_end_m": lambda: between(1, 12),
        "health": lambda: between(1, 5), "blue": lambda: between(0, 3), "happy": lambda: between(0, 3), "f_kids_any": lambda: 1 + some(.4), "f_kids": lambda: between(0, 3), "f_kid_y": lambda: between(0, 12),
        "f_kid_wait": lambda: 100 * between(1, 12), "f_kid_unit": lambda: np.full(n, 2), "f_wed": lambda: some(.7), "f_wed_in2": lambda: between(0, 100),
    }.get(q.role, lambda: none)().astype(int)


def young(mothers, n, folder: Path, key: bytes, seed=3):
    """Children of these women (person number to household), sealed the way official.py does it, everybody's full answers beside them."""
    r, book = np.random.default_rng(seed), test_nlsya.codebook()
    mother = np.sort(r.choice(list(mothers), n))
    child = mother * 100 + pd.Series(mother).groupby(mother).cumcount().to_numpy() + 1
    fixed = dict(woman=r.integers(1, 3, n), born_m=r.integers(1, 13, n), born_y=r.integers(1976, 2005, n), order=r.integers(1, 4, n), mother_age=r.integers(17, 36, n), mother=r.integers(8, 19, n),
                 father_home=r.integers(0, 2, n), husband=r.integers(8, 19, n), home_kids=r.integers(1, 5, n), maths=r.integers(1, 100, n), behaviour=r.integers(1, 1000, n))
    met = {y: (r.random(n) < .9) & (y - fixed["born_y"] >= (15 if y < 2016 else 12)) for y in test_nlsya.ROUNDS}      # as in the real survey
    wide = {nlsya.PID: child, nlsya.MOTHER: mother}
    for q in book.itertuples():
        y = 0 if q.year == "XRND" else int(q.year)
        wide[q.rnum] = met[y].astype(int) if q.role == "met" else fixed.get(q.role, np.full(n, -7)) if q.letter == "C" else np.where(met[y], replies(q, y, n, r, fixed["born_y"]), -7)
    wide, fam = pd.DataFrame(wide), pd.Series(mother).map(mothers)
    hidden = fam.map(lambda f: seal.family_is_sealed("nlsy79", f, key))
    late = book.rnum[(book.role == "wages") & (book.year == "2018")].iloc[0]
    wide.loc[hidden & (wide[late] > 0), late] = SECRET
    columns = pd.concat([pd.DataFrame(dict(rnum=[nlsya.PID, nlsya.MOTHER], label="number", qname="ID", year=1979)),
                         pd.DataFrame(dict(rnum=book.rnum, label=book.qname, qname=book.qname, year=pd.to_numeric(book.year, errors="coerce").fillna(1979)))])
    told = lambda role, y: wide[book.rnum[(book.role == role) & (book.year == str(y))].iloc[0]]
    when = lambda y: (told("year", y) + (told("month", y) - .5) / 12).where(told("month", y) > 0)      # official.interviews: no month, no date
    rounds = pd.concat([pd.DataFrame(dict(pid=child, year=y, when=when(y)))[met[y]] for y in met], ignore_index=True)
    opened = folder / "data" / "open"
    seal.seal("nlsya", "nlsy79", 2014, wide, columns, pd.DataFrame(dict(pid=child, fam=fam)), rounds, nlsya.PID, {"from": ["made up"]}, key, work=folder, manifest=folder / "manifest.json")
    book[["rnum", "qname", "year"]].to_parquet(opened / "cdbya.parquet", index=False), book[["rnum", "qname", "year", "role"]].to_csv(opened / "wantya.csv", index=False)
    wide.assign(fam=fam).to_parquet(folder / "full" / "nlsya_open.parquet", index=False)
    return child[hidden]


@pytest.fixture(scope="module")
def three(tmp_path_factory):
    """The same with the children as a third survey."""
    home, key = tmp_path_factory.mktemp("keeper3"), bytes.fromhex(KEY)
    modules, old = (nlsy79, nlsy97, nlsya), (nlsy79.OPEN, nlsy97.OPEN, nlsya.OPEN)
    shut = [close(older(240)[0], "nlsy79", home, key), close(younger(120)[0], "nlsy97", home, key)]
    shut.append(young({p: (p - 1) // 2 + 1 for p in range(1, 241)}, 500, home, key))
    for m in modules:
        m.OPEN = str(home / "data" / "open")
    for source, keep in (("data/open", "practice"), ("full", "all")):
        people, waves, extra = both(str(home / source), children=True)
        bench.build(people, waves, extra, keep=str(home / keep))
        own.truth(str(home / source), children=True).to_parquet(home / keep / "truth.parquet")
    args = ["--children", f"--open={home}/data/open", f"--locked={home}/sealed", f"--manifest={home}/manifest.json", f"--practice={home}/practice"]
    yield dict(home=home, args=args, shut=np.concatenate([p + k * 1_000_000 for k, p in enumerate(shut)]), before=everything_in(home))
    for m, folder in zip(modules, old):
        m.OPEN = folder


def test_second_opening(three, capsys, monkeypatch, tmp_path):
    exam, shut, read = str(tmp_path / "exam2"), three["shut"], {}
    unlock = seal.unlock
    monkeypatch.setattr(seal, "unlock", lambda path, key, only=None: read.setdefault(Path(path).stem, set(only)) and unlock(path, key, only))
    monkeypatch.setenv("SEAL_KEY", KEY)
    open_exam.main([*three["args"], f"--exam={exam}"])
    said = capsys.readouterr().out
    assert "is ready for young.py" in said and "same as in the practice bench" in said and str(SECRET) not in said
    met = pd.read_parquet(three["home"] / "data" / "open" / "nlsya_interviews.parquet")
    assert met["when"].isna().any() and met.pid.value_counts().min() == 1                                          # an unknown month, someone met only once
    assert everything_in(three["home"]) == three["before"] and "SEAL_KEY" not in os.environ
    assert set(os.listdir(exam)) == {"id.npz", "m.npy", "p.parquet", "y.npz", "meta.json", "sealed_people.npy", "truth.parquet", "flagged.json", "later_rounds.json"}
    # what the older surveys hold about open people after their cut was not even read
    assert read == {"nlsya_sealed": {"sealed_people", "people", "columns", "late", "interviews"}, "nlsy79_sealed": {"sealed_people", "people"}, "nlsy97_sealed": {"people"}}

    E, A, P = bench.Bench(exam), bench.Bench(str(three["home"] / "all")), bench.Bench(str(three["home"] / "practice"))
    assert np.array_equal(np.load(f"{exam}/sealed_people.npy"), np.sort(shut))
    pid, year = E.o["pid"].to_numpy(), E.o["year"].to_numpy()
    survey, hid = own.survey_of(pid), np.isin(pid, shut)
    assert not hid[survey < 2].any() and year[survey == 0].max() == 2016 and year[survey == 1].max() == 2017      # the older surveys: open people up to the cut
    assert {2016, 2018, 2020} <= set(year[(survey == 2) & hid]) & set(year[(survey == 2) & ~hid])                  # the children: everyone, every round
    assert E.exam and np.isin(E.pid, shut).tolist() == E.panel.tolist() and E.names == P.names

    line = next(x for x in said.splitlines() if x.startswith("16-24")).split("/")[0].split()[-1]                    # sealed children of 16 to 24 met in 2010
    age = E.o["age"].to_numpy()
    assert int(line) == ((survey == 2) & hid & (year == 2010) & (age >= 16) & (age < 25)).sum()

    # a sealed child's rows are those of the full answers; an open child's too, but for what its mother said after her own cut
    ep, ap = (pd.MultiIndex.from_arrays([B.o["pid"].to_numpy(), B.o["year"].to_numpy()]) for B in (E, A))
    at = ap.get_indexer(ep[survey == 2])
    assert (at >= 0).all() and (own.survey_of(A.o["pid"].to_numpy()) == 2).sum() == len(at)
    sealed, late = hid[survey == 2], year[survey == 2] > 2016
    of_income = lambda c: "income" in c or c.startswith("x_poor") or c.startswith("x_parents_poor")
    for c in A.o._i:
        x = A.o[c].to_numpy()[at]
        if c not in E.o:                                             # an older survey asked it after its cut
            assert np.isnan(x).all(), c
            continue
        e = E.o[c].to_numpy()[survey == 2]
        same = (e == x) | (np.isnan(e) & np.isnan(x))
        assert same[sealed].all() and same[~late].all() and (same.all() or of_income(c)), c
    way, used = A.o["event_income_way"].to_numpy()[at], E.o["event_income_way"].to_numpy()[survey == 2]      # 2: the mother's answer
    assert ((way == 2) & late & ~sealed).sum() > 10 and not (used == 2)[late & ~sealed].any() and (used == 2)[late & sealed].sum() > 10
    assert np.isnan(E.o["income"].to_numpy()[survey == 2][np.isnan(used)]).all()
    t, s = (pd.read_parquet(f"{d}/truth.parquet").sort_values(["pid", "year"], ignore_index=True) for d in (exam, three["home"] / "all"))
    pd.testing.assert_frame_equal(t[t.pid >= 2_000_000].reset_index(drop=True), s[s.pid >= 2_000_000].reset_index(drop=True))
    # young.py finds what it needs: children of 16 to 35, no sealed person in the fit, and in "learns" nobody of a tested family
    from lives import young
    monkeypatch.setattr(young, "DIR", exam), monkeypatch.setattr(young, "PRACTICE", str(three["home"] / "practice"))
    for version, fold in (("stands", 0), ("learns", 1)):
        B = young.ready(version, fold)
        tr, te, n5 = young.rows(B, 2014)
        assert 0 < n5 <= len(te) and (B.survey[te] == 2).all() and B.age[te].min() >= 16 and B.age[te].max() < 36 and (B.yb[te[:n5]] > 2014).all()
        assert not np.isin(B.pid[tr], np.r_[shut, B.pid[te]]).any() and (B.yb[tr] <= 2014).all() and (version == "stands" or not np.isin(B.fam[tr], B.fam[te]).any())
        assert (2. in B.survey[tr]) == (version == "learns") and (version == "learns" or {True, False} == set(np.isin(B.pid[te], shut)))
    # what practice has seen of open children does not count: their answers of 2014, and forecasts whose truth was on record. A sealed child keeps all
    B = young.ready("stands")
    _, te, n5 = young.rows(B, 2010)
    now, old = B.test & (B.ya == 2010), pd.read_parquet(three["home"] / "practice" / "truth.parquet").set_index(["pid", "year"]).newchild
    five, asked, hidden = te[:n5], te[n5:], np.isin(B.pid, shut)
    known = lambda at: old.reindex(pd.MultiIndex.from_arrays([B.pid[at], B.ya[at]])).notna().to_numpy()
    assert (now & B.five & ~hidden & (B.yb == 2014)).sum() > 5 and (B.yb[five][~hidden[five]] > 2014).all() and known(np.flatnonzero(now & B.ask & ~hidden)).sum() > 5 and not known(asked)[~hidden[asked]].any()
    assert set(np.flatnonzero(now & hidden & (B.five | B.ask))) == set(te[hidden[te]])
    with pytest.raises(SystemExit, match="not empty"):
        monkeypatch.setenv("SEAL_KEY", KEY)
        open_exam.main([*three["args"], f"--exam={exam}"])


@pytest.mark.parametrize("change, says", [("health", "outcome health"), ("truth", "truth.parquet"), ("names", "the list of inputs")])
def test_second_opening_stops_before_unlocking(three, monkeypatch, tmp_path, change, says):
    """One number of the practice bench off, and nothing is opened."""
    shutil.copytree(three["home"] / "practice", tmp_path / "practice")
    if change == "health":
        y = dict(np.load(tmp_path / "practice" / "y.npz"))
        k = np.flatnonzero(~np.isnan(y["health|y"]))[-1]
        y["health|y"][k] = 6 - y["health|y"][k] if y["health|y"][k] != 3 else 1
        np.savez(tmp_path / "practice" / "y.npz", **y)
    elif change == "truth":
        t = pd.read_parquet(tmp_path / "practice" / "truth.parquet")
        k = t.index[(t.pid >= 2_000_000) & t.married.notna()][0]
        t.loc[k, "married"] = 1 - t.married[k]
        t.to_parquet(tmp_path / "practice" / "truth.parquet")
    else:
        meta = json.loads((tmp_path / "practice" / "meta.json").read_text())
        (tmp_path / "practice" / "meta.json").write_text(json.dumps({**meta, "names": meta["names"][:-1]}))
    monkeypatch.setenv("SEAL_KEY", KEY)
    monkeypatch.setattr(seal, "unlock", lambda *_, **__: pytest.fail("a locked file was opened"))
    with pytest.raises(SystemExit, match=says):
        open_exam.main([*three["args"], f"--exam={tmp_path}/exam", f"--practice={tmp_path}/practice"])
    assert not list((tmp_path / "exam").iterdir())


class Lives:
    """A made-up table of children for the check of the later rounds: health and home change slowly, births come at random."""
    kinds = {"health": "amount", "owner": "chance", "newchild": "chance", "work": "chance", "pay": "amount"}

    def __init__(self, n=4000, seed=5):
        r, rows = np.random.default_rng(seed), []
        born, health, owner, kids, work = r.uniform(1972, 1994, n), r.normal(0, 1, n), r.random(n) < .3, np.zeros(n), r.random(n) < .7
        for y in range(1996, 2021, 2):
            health, owner, kids, work = .8 * health + .6 * r.normal(0, 1, n), owner ^ (r.random(n) < .06), kids + (r.random(n) < .12), np.where(r.random(n) < .2, r.random(n) < .75, work)
            rows.append(pd.DataFrame(dict(pid=np.arange(n) + 2_000_001, year=y, when=y + .5, age=y + .5 - born, health=np.clip(np.round(3.5 + health), 1, 5), owner=owner, kids=kids, work=work,
                                          pay=np.where(work, 3 + .3 * health + r.normal(0, .3, n), np.nan))))
        self.o = pd.concat(rows, ignore_index=True).astype(float).astype({"pid": int, "year": int})


@pytest.mark.parametrize("wrong", [None, "health read the other way round", "births not added", "a third of owners' answers lost", "pay in cents for a fifth", "a third of answers on work belong to others"])
def test_a_question_read_wrongly_stands_out(wrong, tmp_path, capsys):
    E, r = Lives(), np.random.default_rng(0)
    q = E.o.index[E.o.year == 2018]
    if wrong and "health" in wrong:
        E.o.loc[q, "health"] = 6 - E.o.health[q]
    elif wrong and "births" in wrong:
        E.o.loc[q, "kids"] = E.o.kids[E.o.year == 2016].to_numpy()
    elif wrong and "owners" in wrong:
        E.o.loc[q[r.random(len(q)) < .33], "owner"] = np.nan
    elif wrong and "cents" in wrong:
        E.o.loc[q, "pay"] += np.log(100) * (r.random(len(q)) < .2)
    elif wrong:
        some = q[r.random(len(q)) < .33]
        E.o.loc[some, "work"] = r.permutation(E.o.work[some])
    marked, look = open_exam.later_rounds(E, np.arange(len(E.o)) % 5 == 0, 2014, str(tmp_path))
    assert json.loads((tmp_path / "flagged.json").read_text()) == [list(m[:3]) for m in marked]
    if wrong is None:
        assert marked == look == [] and capsys.readouterr().out.count("none") == 2
    else:
        outcome = {"health": "health", "births": "newchild", "a": "owner" if "owners" in wrong else "work", "pay": "pay"}[wrong.split()[0]]
        assert (outcome, 2, 2018) in [m[:3] for m in marked] and all(y >= 2018 for _, _, y, _ in marked + look)


def test_an_exam_without_its_sealed_people_is_a_bench_of_its_own(tmp_path):
    """What the third round learns from (python -m lives.bench open): the rows drawn from it are those drawn from the exam's folder, and nobody sealed is left."""
    exam, folder = str(tmp_path / "exam"), str(tmp_path / "open")
    people, waves = fake_lives.both(700)
    bench.build(people, waves, [c for c in waves if c.startswith(("x_", "own_"))], keep=exam)
    shut = people.pid[people.fam % 5 == 0].to_numpy()
    np.save(f"{exam}/sealed_people.npy", shut)
    bench.without_sealed(exam, folder)
    E, N = bench.load(exam), bench.load(folder)
    assert E.exam and not N.exam and not np.isin(N.o["pid"], shut).any() and len(N.o["pid"]) == (~np.isin(E.o["pid"], shut)).sum()
    e, n = E.rows(2012, extra=2000, extra97=2000)[0], N.rows(2012, extra=2000, extra97=2000, panel=False)[0]      # fewer than there are, so that some are drawn
    assert len(e) == len(n) < (~E.panel & (E.yb <= 2012) & ~E.ask).sum() and (E.pid[e] == N.pid[n]).all() and (E.ya[e] == N.ya[n]).all() and (E.yb[e] == N.yb[n]).all()
    for c in E.names[:-1]:
        np.testing.assert_array_equal(E.o[c].to_numpy()[E.b[e]], N.o[c].to_numpy()[N.b[n]])
    assert all(np.array_equal(E.Y[k][e], N.Y[k][n], equal_nan=True) for k in E.kinds)
    assert not (tmp_path / "open" / "truth.parquet").exists()
    with pytest.raises(AssertionError, match="has rows already"):
        bench.without_sealed(exam, folder)
