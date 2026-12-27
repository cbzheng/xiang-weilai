"""The loader of SIPP on made-up answers. Nobody in them exists. Expected values are worked out here, never taken from the loader."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lives import sipp
from lives.pairs import origins, outcomes, pairs
from lives.panel import CPI

LIST = pd.read_csv(ROOT / "lives" / "columns" / "wantsipp.csv", dtype=str, keep_default_na=False)
FLAG = {r.role[8:r.role.index(";")]: r.name for r in LIST.itertuples() if r.role.startswith("flag of ")}
MIA, ANN, BOB, DAN, TOM, LEE, GIA, TWO, ZOE, EVA, FAY, KIT, UMA = range(3_000_001, 3_000_014)
FAM = {MIA: 1, ANN: 1, BOB: 1, DAN: 1, TOM: 2, LEE: 2, GIA: 3, TWO: 3, ZOE: 3, EVA: 4, FAY: 5, KIT: 5, UMA: 6}
PNUM = {MIA: 101, ANN: 102, BOB: 103, DAN: 301, TOM: 101, LEE: 102, GIA: 101, TWO: 102, ZOE: 103, EVA: 101, FAY: 101, KIT: 201, UMA: 101}
PANEL = {1: 2014, 2: 2018, 3: 2021, 4: 2018, 5: 2018, 6: 2018}


def in_2024(amount, year):
    return pytest.approx(amount * CPI[2024] / CPI[year])


def spell(*parts):
    """Twelve months from (how many, value) pairs."""
    return [v for n, v in parts for _ in range(n)]


def job(k, months=(1, 12), kind=1, hours=40, wage=None, hourly=None, year=None, tips=None, worked=None, said=1):
    """Job number k as the survey writes it. wage: for a full week. worked: hours a week where not the usual ones, by month."""
    first, last = months
    on = [first <= m <= last for m in range(1, 13)]
    at = lambda v: [x if q else None for x, q in zip(v if isinstance(v, list) else [v] * 12, on)]
    h = [hours] * 12 if worked is None else worked
    d = {f"EJB{k}_BMONTH": at(first), f"EJB{k}_EMONTH": at(last), f"EJB{k}_STARTWK": at(1 + round((first - 1) * 52 / 12)), f"EJB{k}_ENDWK": at(round(last * 52 / 12)), f"EJB{k}_JBORSE": at(kind),
         f"TJB{k}_JOBHRS1": (at(hours), said), f"TJB{k}_MSUM": (at([0 if wage is None else round(wage * x / hours * 52 / 12) for x in h]), 9)}
    for w in range(1, 6):
        d[f"TJB{k}_WKHRS{w}"] = at(h)
        d[f"TJB{k}_WKSUM{w}"] = at([None if wage is None else round(wage * x / hours) for x in h])
    if wage is not None:
        d[f"EJB{k}_PAYHR1"] = at(2 if hourly else 1)
        d[f"TJB{k}_HOURLY1" if hourly else f"TJB{k}_ANNSAL1"] = (at(hourly or year), said)
    if tips is not None:
        d[f"TJB{k}_TXAMT"] = at(tips)
    return d


def person(**more):
    """What everybody is asked, at first for somebody who is met, single, healthy, without work, school or children, in a rented home alone."""
    return {"THHLDSTATUS": 1, "EINTTYPE": 1, "EMS": 6, "TCEB": 0, "EHLTSTAT": 2, "EDISABL": 2, "ETENURE": 2, "ERELRPE": 2, "TVAL_HOME": 0, "THVAL_HOME": 0, "RREGION_INTV": 3, "EBORNUS": 1,
            "RENROLL": 2, "EED_SCRNR": 2, "SHHADID": 11, "ERESIDENCEID": 100001, "RFAMNUM": 1, "RWKSPERM": spell((11, 4), (1, 5)), "RMWKWJB": 0,
            **{f"RWKESR{w}": 5 for w in range(1, 6)}, "TPTOTINC": 0, "TFTOTINC": 0, "THTOTINC": 0, "EPNPAR1": (None, 1), "EPNPAR2": (None, 1), **more}


def at_work(status=1, weeks=None):
    return {"RMWKWJB": weeks or spell((11, 4), (1, 5)), **{f"RWKESR{w}": status for w in range(1, 6)}}


def lives():
    """{person: (what never changes, {wave: answers})}. An answer is a number, twelve of them, or a pair with its status flag; the flag is 1 if not given."""
    school = lambda grades: {"EEDGRADE": grades, "RENROLL": [1 if g else 2 for g in grades], "EED_SCRNR": 1}
    home = dict(ETENURE=1, THVAL_HOME=300_000)
    # At wave 1 Mia is in grade 12, at her mother's and stepfather's. Then college and a job with tips; then a partner and a child; then marriage, and she
    # left college some time in the year: one year of college then, one year or more now, so nobody can say how many
    mia = {1: person(EINTTYPE=2, ERELRPE=7, EPNPAR1=102, EPNPAR2=103, **home, **school(spell((5, 11), (3, None), (4, 12))), EEDUC=37, EHLTSTAT=1, TFTOTINC=6000, THTOTINC=6000),
           2: person(ERELRPE=7, EPNPAR1=102, EPNPAR2=103, **home, **school(spell((5, 12), (3, None), (4, 13))), EEDUC=39, RGED=1, TFTOTINC=6500, THTOTINC=6500,
                     **job(1, (7, 12), hours=20, wage=200, hourly=10, tips=80), **at_work(weeks=spell((6, 0), (5, 4), (1, 5))), TPEARN=spell((6, None), (6, 947)), TPTOTINC=spell((6, 0), (6, 947))),
           3: person(ERELRPE=4, EPNCOHAB=301, SHHADID=31, ERESIDENCEID=spell((9, 100001), (3, 300001)), **school(spell((5, 13), (3, None), (4, 14))), EEDUC=41, TCEB=1, TCBYR_1=2016, TFTOTINC=900, THTOTINC=3400,
                     **job(1, hours=20, wage=200, hourly=10), **at_work(), TPEARN=867, TPTOTINC=867),
           4: person(ERELRPE=3, EMS=1, EPNSPOUSE=301, SHHADID=31, ERESIDENCEID=300001, ETENURE=1, THVAL_HOME=150_000, **school(spell((5, 14), (7, None))), EEDUC=41, TCEB=1, TCBYR_1=2016, TFTOTINC=5200, THTOTINC=5200,
                     EHLTSTAT=(5, 2), **job(2, hours=30, wage=450, hourly=15, worked=spell((11, 30), (1, 0))), **at_work(2), TPEARN=spell((11, 1950), (1, 0)), TPTOTINC=spell((11, 1950), (1, 0)))}
    # her mother owns the home with her husband. In wave 2 her pay is filled in by the survey
    ann = {w: person(ERELRPE=1, EMS=1, EPNSPOUSE=103, **home, TVAL_HOME=150_000, EEDUC=43, TCEB=2, TCBYR_1=1997, TCBYR_2=2001, TFTOTINC=6000 + 500 * (w - 1), THTOTINC=6000 + 500 * (w - 1), **at_work(),
                     **job(1, wage=1000, year=52_000, said=4 if w == 2 else 1), TPEARN=4333, TPTOTINC=4333) for w in (1, 2, 3, 4)}
    # he is met in wave 1 only on paper, and gone after wave 2. His tie to Mia is that of a parent
    bob = {1: person(EINTTYPE=3, ERELRPE=3, EMS=1, EPNSPOUSE=102, **home, TVAL_HOME=150_000, EEDUC=39, TPTOTINC=1667, **at_work(), **job(1, wage=385, year=20_000, said=2), TPEARN=1667),
           2: person(ERELRPE=3, EMS=1, EPNSPOUSE=102, **home, TVAL_HOME=150_000, EEDUC=39, TPTOTINC=1220, **at_work(), **{**job(1, kind=2, hours=50), "TJB1_MSUM": 1220, "TJB1_PRFTB": 14_640}, TPEARN=1220)}
    dan = {3: person(ERELRPE=2, EPNCOHAB=101, SHHADID=31, ERESIDENCEID=spell((9, 300009), (3, 300001)), RFAMNUM=2, EEDUC=40, TCEB=1, TCBYR_1=2016, TFTOTINC=2500, THTOTINC=2500, TPTOTINC=2500, **at_work(),
                     **job(1, wage=577, year=30_000), TPEARN=2500),
           4: person(ERELRPE=1, EMS=1, EPNSPOUSE=101, SHHADID=31, ERESIDENCEID=300001, ETENURE=1, THVAL_HOME=150_000, TVAL_HOME=150_000, EEDUC=40, TCEB=1, TCBYR_1=2016, TFTOTINC=5200, THTOTINC=5200, TPTOTINC=3250,
                     **at_work(), **job(1, wage=750, year=39_000), TPEARN=3250)}
    # Tom rents with Lee, no relation. A GED; two jobs, the second one bigger since May; then laid off and looking. Wave 3 is missing
    tom = {1: person(EEDUC=39, RGED=2, ERELRPE=2, TFTOTINC=spell((4, 650), (8, 3683)), THTOTINC=spell((4, 4650), (8, 7683)), TPTOTINC=spell((4, 650), (8, 3683)), **at_work(),
                     **job(1, hours=10, wage=150, hourly=15), **job(2, (5, 12), hours=35, wage=700, hourly=20), TPEARN=spell((4, 650), (8, 3683))),
           2: person(EEDUC=39, RGED=2, ERELRPE=2, TFTOTINC=1000, THTOTINC=5000, TPTOTINC=1000, **at_work(4, 0), TUC1AMT=1000, TPSCININC=1000),
           4: person(EEDUC=39, RGED=2, ERELRPE=2, TFTOTINC=3000, THTOTINC=7000, TPTOTINC=3000, **at_work(), **job(1, hours=40, wage=692, year=36_000, said=4), TPEARN=3000)}
    lee = {w: person(EEDUC=44, ERELRPE=16, RFAMNUM=2, TFTOTINC=4000, THTOTINC={1: spell((4, 4650), (8, 7683)), 2: 5000, 4: 7000}[w], TPTOTINC=4000, **at_work(), **job(1, wage=923, year=48_000), TPEARN=4000) for w in (1, 2, 4)}
    # Gia goes back to school in wave 2 for a year, and comes out with an associate's degree in wave 3. Zoe's number may stand for two people; TWO is a child
    gia = {1: person(EEDUC=41, EMS=5, TCEB=2, TCBYR_1=2009, TCBYR_2=(2012, 2)), 2: person(EEDUC=41, EMS=4, TCEB=2, TCBYR_1=2009, TCBYR_2=2012, **school(spell((8, None), (4, 14)))),
           3: person(EEDUC=42, EMS=4, TCEB=2, TCBYR_1=2009, TCBYR_2=2012, **school(spell((5, 14), (7, None)))), 4: person(EEDUC=42, EMS=(1, 2), TCEB=2, TCBYR_1=2009, TCBYR_2=2012, ETENURE=3)}
    two = {w: person(ERELRPE=7, EPNPAR1=101) for w in (1, 2, 3, 4)}
    zoe = {w: person(ERELRPE=10, EEDUC=39) for w in (1, 2)}
    # Eva has one child. In wave 2 she tells of an older one left out before, in wave 3 one is born, in wave 4 there is a birth year too many. Whether she went to
    # school the survey takes from the year before: the months were told in wave 2, in wave 3 nobody said anything
    eva = {1: person(TCEB=1, TCBYR_1=2012, EEDUC=41), 2: person(TCEB=2, TCBYR_1=2010, TCBYR_2=2012, EEDUC=41, **{**school(spell((5, 14), (3, None), (4, 14))), "EED_SCRNR": (1, 4)}),
           3: person(TCEB=3, TCBYR_1=2010, TCBYR_2=2012, TCBYR_3=2019, EEDUC=41, EED_SCRNR=(2, 4)), 4: person(TCEB=3, TCBYR_1=2010, TCBYR_2=2012, TCBYR_3=2020, EEDUC=41)}
    # Fay's baby is on the list of the household in wave 2 and in nobody's count. In wave 3 she has moved out, and somebody else tells about the months before
    fay = {1: person(EEDUC=39), 2: person(EEDUC=39, ERELRPE=1), 3: person(THHLDSTATUS=4, EINTTYPE=2, EEDUC=39)}
    kit = {2: person(ERELRPE=7, EPNPAR1=101, EPAR1TYP=1)}
    uma = {1: person(EINTTYPE=3, EEDUC=39)}                                       # as old as Eva and alone like her, but made up as a whole
    never = {EVA: (2, 1990, 6), FAY: (2, 1985, 6), KIT: (1, 2018, 9), UMA: (2, 1991, 6), MIA: (2, 1997, 3), ANN: (2, 1975, 6), BOB: (1, 1970, 1), DAN: (1, 1994, 11), TOM: (1, 1990, 9), LEE: (1, 1988, 2), GIA: (2, 1990, 4), TWO: (1, 2012, 5), ZOE: (2, 1995, 5)}
    return {p: (never[p], a) for p, a in zip((MIA, ANN, BOB, DAN, TOM, LEE, GIA, TWO, ZOE, EVA, FAY, KIT, UMA), (mia, ann, bob, dan, tom, lee, gia, two, zoe, eva, fay, kit, uma))}


def write(folder):
    cols, rows = list(LIST.name), []
    for pid, ((sex, born_y, born_m), waves) in lives().items():
        for wave, said in waves.items():
            panel = PANEL[FAM[pid]]
            age = panel + wave - 1 - born_y - (born_m > 3)
            said = {"ESEX": sex, "TDOB_BYEAR": born_y, "EDOB_BMONTH": born_m, "TAGE": age, **said}
            for m in range(1, 13):
                r = {"pid": pid, "fam": 3_000_000 + FAM[pid], "linked": int(pid != ZOE), "weight4": 1000. if wave and set(waves) == {1, 2, 3, 4} else None, "SSUID": f"{FAM[pid]:012d}", "PNUM": PNUM[pid],
                     "SPANEL": panel, "SWAVE": wave, "MONTHCODE": m, "WPFINWGT": 900. + m}
                for c, v in said.items():
                    assert c in cols, f"{c} is not on the list"
                    v, a = v if isinstance(v, tuple) else (v, 1)
                    v = v[m - 1] if isinstance(v, list) else v
                    r[c] = v
                    if c in FLAG:
                        r[FLAG[c]] = a if v is not None or c.startswith("EPNPAR") else 0
                for k in range(1, 6):                                             # hours of all jobs together
                    hours = [r[f"TJB{j}_WKHRS{k}"] for j in (1, 2) if r.get(f"TJB{j}_WKHRS{k}") is not None]
                    r[f"TWKHRS{k}"] = sum(hours) if hours else None
                rows.append(r)
    t = pd.DataFrame(rows).reindex(columns=["pid", "fam", "linked", "weight4", *cols])
    text = {"SSUID", "SHHADID", "ERESIDENCEID", "EHRESIDENCID", *(c for c in cols if c.endswith(("_OCC", "_IND")))}
    t = t.assign(**{c: t[c].map(lambda v: str(int(v)), na_action="ignore") for c in ("SHHADID", "ERESIDENCEID")})
    t = t.astype({c: "string" if c in text else "float64" for c in t}).astype({"pid": "int32", "fam": "int32", "linked": "int8", "PNUM": "int32", "SPANEL": "int32", "SWAVE": "int32", "MONTHCODE": "int32"})
    t.sample(frac=1, random_state=1).to_parquet(folder / "sipp_open.parquet", index=False)                       # in any order


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("sipp")
    write(folder)
    return folder, *sipp.load(str(folder))


def one(table, pid, year):
    row = table[(table.pid == pid) & (table.year == year)]
    assert len(row) == 1
    return row.iloc[0]


def test_who(made):
    _, people, w = made
    assert set(people.pid) == {MIA, ANN, BOB, DAN, TOM, LEE, GIA, EVA, FAY}       # no child, and nobody whose number may stand for two
    who = people.set_index("pid")
    assert who.woman[MIA] == 1 and who.woman[TOM] == 0 and who.born[MIA] == pytest.approx(1997 + 2.5 / 12) and who.abroad[MIA] == 0 and who.fam[DAN] == 3_000_001
    assert who.weight4[MIA] == 1000 and np.isnan(who.weight4[TOM])
    assert list(w.year[w.pid == BOB]) == [2015]                                   # wave 1 was made up as a whole
    assert list(w.year[w.pid == TOM]) == [2018, 2019, 2021] and one(w, TOM, 2018)["when"] == 2018.25
    assert one(w, MIA, 2014).event_proxy == 1 and one(w, MIA, 2015).event_proxy == 0


def test_mia(made):
    a, b, c, d = (one(made[2], MIA, y) for y in (2014, 2015, 2016, 2017))
    assert [x.student for x in (a, b, c, d)] == [1, 1, 1, 0]
    assert [x.school for x in (a, b, c)] == [11, 12, 13] and np.isnan(d.school) and [x.degree for x in (a, b, c, d)] == [0, 2, 2, 2]
    assert [x.athome for x in (a, b, c, d)] == [1, 1, 0, 0] and [x.household for x in (a, b, c, d)] == [3, 3, 2, 2]
    assert [x.partner for x in (a, b, c, d)] == [0, 0, 1, 1] and [x.married for x in (a, b, c, d)] == [0, 0, 0, 1] and [x.event_everwed for x in (a, b, c, d)] == [0, 0, 0, 1]
    assert [x.kids for x in (a, b, c, d)] == [0, 0, 1, 1] and np.isnan(b.youngest) and c.youngest == pytest.approx(.1) and d.youngest == pytest.approx(.75)
    assert [x.owner for x in (a, b, c, d)] == [0, 0, 0, 1]                          # her parents', her parents', rented, her husband's
    assert [x.health for x in (a, b, c)] == [5, 4, 4] and np.isnan(d.health)      # filled in
    assert [x.work for x in (a, b, c, d)] == [0, 1, 1, 1] and [x.hours for x in (a, b, c, d)] == [0, 20, 20, 30]      # in 2016 on leave without pay
    assert np.isnan(a.pay) and np.isnan(d.pay)
    hours = 6 * 5 * 20                                                            # six months, each written with five weeks here
    assert b.pay == in_2024(10 + 6 * 80 / hours, 2014) and c.pay == in_2024(10, 2015)
    assert b.earnings == in_2024(6 * 947, 2014) and a.earnings == 0 and b.hoursyear == pytest.approx(hours)


def test_income(made):
    w = made[2]
    assert one(w, MIA, 2014).income == pytest.approx(one(w, ANN, 2014).income) if not np.isnan(one(w, MIA, 2014).income) else True
    # wave 1: her stepfather's 1,667 of 6,000 a month were made up, 28%: not enough was said. Wave 2: her mother's 4,333 of 6,500 were filled in
    assert np.isnan(one(w, MIA, 2014).income) and np.isnan(one(w, ANN, 2015).income)
    assert one(w, ANN, 2015).earnings != one(w, ANN, 2015).earnings and one(w, ANN, 2014).earnings == in_2024(12 * 4333, 2013)
    # no relation: each their own family, one household
    tom, lee = one(w, TOM, 2018), one(w, LEE, 2018)
    assert tom.income == in_2024(4 * 650 + 8 * 3683, 2017) and lee.income == in_2024(48_000, 2017)
    assert tom.event_income_household == in_2024(4 * 650 + 8 * 3683 + 48_000, 2017) and lee.event_income_household == tom.event_income_household
    assert np.isnan(one(w, TOM, 2021).income) and one(w, LEE, 2021).income == in_2024(48_000, 2020)
    # three sevenths of the household's income in 2020 was filled in
    assert np.isnan(one(w, LEE, 2021).event_income_household)


def test_tom(made):
    a, b, d = (one(made[2], TOM, y) for y in (2018, 2019, 2021))
    assert a.hours == 45 and a.pay == in_2024(20, 2017)                            # two jobs; the pay is that of the one with more hours
    assert (b.work, b.looking, b.hours) == (0, 1, 0) and np.isnan(b.pay)
    assert d.work == 1 and np.isnan(d.hours) and np.isnan(d.pay) and np.isnan(d.earnings)      # there is a job, but its hours and pay were filled in
    assert a.school == b.school == d.school == 10 and a.degree == 1 and a.partner == 0 and a.household == 2
    bob = one(made[2], BOB, 2015)
    assert np.isnan(bob.pay) and bob.hours == 50 and bob.work == 1                 # his own business: a profit, no wage


def test_gia(made):
    a, b, c, d = (one(made[2], GIA, y) for y in (2021, 2022, 2023, 2024))
    assert [x.married for x in (a, b, c)] == [0, 0, 0] and np.isnan(d.married) and np.isnan(d.partner) and a.event_everwed == 1
    assert np.isnan(a.youngest) and b.youngest == pytest.approx(2022.25 - 2012.5) and a.kids == 2
    assert a.school == 13 and b.school == 13 and c.school == 14 and d.school == 14 and d.owner == 0


def test_children_since_the_first_interview(made):
    eva, w = [one(made[2], EVA, y) for y in (2018, 2019, 2020, 2021)], made[2]
    assert [x.kids for x in eva[:3]] == [1, 1, 2] and np.isnan(eva[3].kids)       # a child told late is not a new one; a year without a count leaves it open
    assert one(w, FAY, 2018).kids == 0 and one(w, FAY, 2019).kids == 1            # the baby is there


def test_school_taken_from_the_year_before(made):
    a, b, c, d = (one(made[2], EVA, y) for y in (2018, 2019, 2020, 2021))
    assert (a.student, b.student, d.student) == (0, 1, 0) and np.isnan(c.student)


def test_gone(made):
    assert list(made[2].year[made[2].pid == FAY]) == [2018, 2019]                 # told about, but not met


def test_weights(made):
    folder, _, w = made
    f = sipp.fieldwork(str(folder))
    row = lambda pid, wave: f[(f.pid == pid) & (f.wave == wave)].iloc[0]
    assert row(EVA, 1).weight == 912 and row(EVA, 1).fair == 2 * 912 and row(UMA, 1).fair == 0      # Eva stands for Uma too
    assert row(FAY, 1).fair == 912 and row(FAY, 3).fair == 0 and row(TWO, 1).fair == 0 and row(ZOE, 1).fair == 0
    assert set(zip(f.pid[f.fair > 0], f.year[f.fair > 0])) == set(zip(w.pid, w.year))


def test_any_reader(made):
    """The keeper gives an object that reads like a parquet file instead of a folder."""
    import pyarrow.parquet as pq
    folder, people, w = made
    again = sipp.load(pq.ParquetFile(folder / "sipp_open.parquet"))
    pd.testing.assert_frame_equal(again[0], people)
    pd.testing.assert_frame_equal(again[1], w)


def test_more_school(made):
    """What pairs.py makes of it: certain rises are one, certain standstills none, the rest unknown."""
    _, people, w = made
    o = origins(people, w)
    p = pairs(o)
    y = outcomes(o, p, ["moreschool", "newchild"])
    got = {(o.pid[a], o.year[a], o.year[b]): (m, k) for a, b, m, k in zip(p.a, p.b, y["moreschool"]["y"], y["newchild"]["y"])}
    assert got[MIA, 2014, 2016] == (1, 1) and got[MIA, 2015, 2016] == (1, 1) and np.isnan(got[MIA, 2016, 2017][0]) and got[MIA, 2016, 2017][1] == 0
    assert got[ANN, 2014, 2017] == (0, 0) and got[TOM, 2018, 2021] == (0, 0) and got[GIA, 2021, 2024][0] == 1
