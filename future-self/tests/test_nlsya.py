"""The loader of the NLSY79 young adults on made-up answers. Nobody in them exists. Expected values are worked out here, never taken from the loader."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lives import nlsya
from lives.panel import CPI

ROUNDS = [2010, 2012, 2014, 2016, 2018, 2020]
ANNA, BEN, CARA = 101, 102, 103
# Rounds in which a question was asked, where that is not all of them. The survey really did so.
SPAN = {"total total_band rate extra_hours week_all a_week two_weeks a_month a_year a_year_guess extra_1 extra_2 extra_3 extra_5 extra_6 extra_7 off_weeks bet": (2010, 2014),
        "grade limits always_here here_y here_m addresses act_young": (2010, 2012), "level moved": (2014, 2020), "told told_extra": (2016, 2020),
        "f_kids_any f_kid_m f_kid_y": (2010, 2016), "f_kid_wait f_kid_unit": (2018, 2020)}
SPAN = {role: span for roles, span in SPAN.items() for role in roles.split()}
OLD = ("odd", "looked", "covered", "member", "occ_main", "act", "trained", "days_drank", "f_seek", "f_promoted", "army", "sp_army")      # not after 2009


def in_2024(amount, year):
    return pytest.approx(amount * CPI[2024] / CPI[year])


def codebook():
    """rnum, qname and year for every question of the loader, its role, and a number where it has one: four jobs, members, children ..., seven moods."""
    rows = []
    for letter, asked, years in (("C", nlsya.CHILD, [2008, *ROUNDS]), ("Y", nlsya.ASK, ROUNDS)):
        for role, line in asked.items():
            names, (first, last) = [n for n in line.split() if "@" not in n], SPAN.get(role, (2008, 2020))
            if role in OLD or not names or role.startswith(("off_y", "off_m", "off_end", "now_", "last_", "prev_", "first_")):
                continue
            for y in years if "{}" in line or letter == "Y" else ["XRND"]:
                if y == "XRND" or max(first, 2010 if role == "met" else 0) <= y <= last:
                    name = names[(role == "extra_unit" and y >= 2016) or (role == "insured" and y >= 2018) or 0]
                    asks = enumerate(names) if role == "blue" else [(k, name.replace("#", str(k))) for k in range(1, 5)] if name.count("#") == 1 else [(None, name)]
                    rows += [(q.replace("{}", str(y)), str(y), role, k) for k, q in asks]
    book = pd.DataFrame(rows, columns=["qname", "year", "role", "number"]).assign(letter=lambda b: np.where(b.role.isin(nlsya.CHILD), "C", "Y"))
    return book.assign(rnum=[f"{r.letter}{i:07d}" for i, r in enumerate(book.itertuples())])


def answers():
    """{person: {year or 0: {role or (role, number): answer}}}. Money as it was typed: pay in cents, except by the year until 2014."""
    job = lambda k, now, start, end, hours, **more: {("job", k): k, ("job_now", k): now, ("job_y", k): start[0], ("job_m", k): start[1], ("job_end_y", k): end[0],
                                                     ("job_end_m", k): end[1], ("hours", k): hours, **{(r, k): v for r, v in more.items()}}
    at = lambda y, m, **more: {"met": 1, "year": y, "month": m, "marital": 0, "cohabits": 0, "enrolled": 0, "military": 0, "attended": 0, "owner": 0, **more}
    blue = {("blue", k): v for k, v in enumerate((0, 1, 0, 2, 0, 0, 1))}
    anna = {
        0: dict(woman=2, born_y=1994, born_m=7, mother=11, order=2, mother_age=30),
        2008: dict(mother=14, father_home=1, husband=16, home_kids=3, maths=70, behaviour=655),
        # in grade 10, at home with both parents and a brother
        2010: {**at(2010, 3, place=19, enrolled=1, grade_now=10, grade=9, total=52_000, health=4, f_kids_any=1, f_kids=2, f_kid_y=8, f_wed=1, f_wed_in2=10),
               **blue, ("member_of", 1): 5, ("member_of", 2): 4, ("member_of", 3): 6},
        # at her mother's, in college, with a diploma though she says eleven grades; paid by the hour, with five hours of overtime. One job is over
        2012: {**at(2012, 9, place=20, enrolled=2, attended=1, grade=11, diploma=1, which=1, wages=9000, total=-2, total_band=4, f_wed=0, f_live=1, f_live_in2=60), ("member_of", 1): 5,
               **job(1, 1, (2011, 6), (2012, 9), 20, rate=800, extra=1, extra_unit=1, extra_1=1200, extra_hours=5, liking=1), **job(2, 0, (2011, 1), (2011, 5), 10, rate=700)},
        # met in the year after the round; lives with a partner since June 2014; paid by the year
        2014: {**at(2015, 3, place=11, cohabits=1, attended=1, level=6, left_y=2013, left_m=12, moved=1, f_kids_any=1, f_kids=2, f_kid_y=1, wages=15_000,
                    stamps=1, stamps_paid=100, stamps_time=3, other=5000), ("member_of", 1): 33, ("new_y", 1): 2014, ("new_m", 1): 6, ("new_as_wed", 1): 0,
               **job(1, 1, (2013, 1), (2015, 3), 40, a_year=26_000, unit=6)},
        # married in May 2016, a son in October; paid by the month, with extra pay by the week. Nothing on school
        2016: {**at(2016, 10, place=11, marital=1, moved=0, old_wed=1, old_wed_y=2016, old_wed_m=5, kids_new=1, level=6, wages=20_000, sp_wages=30_000), ("member_of", 1): 87,
               ("member_of", 2): 2, ("begin_y", 1): 2016, ("begin_m", 1): 1, ("kid", 1): 1, ("kid_age", 1): 0,
               **job(1, 1, (2013, 1), (2016, 10), 40, unit=5, told=260_000, extra=1, extra_unit=3, told_extra=5000)},
        # missed 2018. Husband gone since February 2019, in college again since September 2018: some college then, some college now
        2020: {**at(2020, 11, place=11, marital=2, moved=1, old_end_y=2019, old_end_m=2, enrolled=3, attended=1, level=6, college_y=2018, college_m=9, f_kids=1, f_kid_wait=1800, f_kid_unit=1),
               ("member_of", 1): 2, ("kid", 1): 1, ("kid_age", 1): 4, **job(1, 1, (2017, 1), (2020, 11), 30, unit=1, told=2000, extra=0)}}
    ben = {
        0: dict(woman=1, born_y=1988, born_m=2, mother=12, order=1, mother_age=17),
        2008: dict(mother=10, father_home=0, home_kids=2),
        # a soldier in barracks: the list shows his parents' home. He would not say what he earned, only the range
        2010: {**at(2010, 6, place=1, military=1, father=2, grade=12, diploma=1, which=2, wages=-2, wages_band=4, total=-1), ("member_of", 1): 5},
        # works for himself, a child was born, whose age is all that is known
        2012: {**at(2012, 10, place=11, wages=0, firm=20_000, kids_new=1), ("kid", 1): 1, ("kid_age", 1): 0, **job(1, 1, (2011, 3), (2012, 10), 50, a_week=60_000, unit=3, **{"class": 4})},
        2014: {**at(2015, 1, place=11, wages=0, firm=25_000, level=3), ("kid", 1): 1, ("kid_age", 1): 2, **job(1, 1, (2011, 3), (2015, 1), 50, **{"class": 4})},
        2016: {**at(2016, 12, place=11, wages=0, firm=0, level=3), **job(1, 0, (2011, 3), (2015, 6), 50, **{"class": 4})}}
    cara = {
        0: dict(woman=2, born_y=2004, born_m=8, mother=12, order=2, mother_age=34), 2008: dict(mother=12, father_home=1, husband=12, home_kids=2),
        2016: at(2016, 9, place=19, enrolled=1, grade_now=7), 2018: {**at(2018, 11, place=19, enrolled=1, grade_now=9, health=-1), ("member_of", 1): 5},
        2020: {**at(2020, 11, place=19, enrolled=1, grade_now=11, attended=1, health=5), ("member_of", 1): 5}}
    return {ANNA: anna, BEN: ben, CARA: cara}


def write(folder):
    book = codebook()
    book[["rnum", "qname", "year"]].to_parquet(folder / "cdbya.parquet", index=False)
    book[["rnum", "qname", "year", "role"]].to_csv(folder / "wantya.csv", index=False)
    told = answers()
    mother = [a[0]["mother"] for a in told.values()]
    wide = {nlsya.PID: list(told), nlsya.MOTHER: mother, "fam": [m + 1000 for m in mother]}
    for r in book.itertuples():                                                 # -7: not asked, or not met
        y, key = 0 if r.year == "XRND" else int(r.year), r.role if pd.isna(r.number) else (r.role, int(r.number))
        wide[r.rnum] = [a.get(y, {}).get(key, -7) for a in told.values()]
    pd.DataFrame(wide).to_parquet(folder / "nlsya_open.parquet", index=False)
    # the mothers: Anna's is met every other year and belongs to the representative part, the others' was last met in 2004
    rows, cols = [("R0000001", "C_SAMPWEIGHT", "1979")], {"R0000100": [11, 12], "R0000001": [500, 0]}
    met = {2004: (2, 5), 2010: (2, None), 2012: (10, None), 2014: (12, None), 2016: (11, None), 2018: (5, None), 2020: (12, None)}
    for y in range(2004, 2021, 2):
        for name, value in (("CURDATE~M", lambda k: met.get(y, (None, None))[k]), ("CURDATE~Y", lambda k: y), ("TNFI_TRUNC", lambda k: (50_000 + 1000 * (y - 2010), 30_000)[k])):
            rows.append((f"R{len(rows) + 1:07d}", name, str(y)))
            cols[rows[-1][0]] = [value(k) if met.get(y, (None, None))[k] else -5 for k in (0, 1)]
    pd.DataFrame(rows, columns=["rnum", "qname", "year"]).to_csv(folder / "want79.csv", index=False)
    pd.DataFrame(cols).to_parquet(folder / "nlsy79_open.parquet", index=False)
    return book


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder, old = tmp_path_factory.mktemp("nlsya"), nlsya.OPEN
    book = write(folder)
    nlsya.OPEN = str(folder)
    yield folder, book, *nlsya.load(str(folder))
    nlsya.OPEN = old


def one(table, pid, year):
    row = table[(table.pid == pid) & (table.year == year)]
    assert len(row) == 1
    return row.iloc[0]


def test_people(made):
    who = made[2].set_index("pid")
    assert (who.loc[ANNA, ["woman", "mother_school", "father_school", "both_parents", "siblings", "sample", "fam"]] == [1, 14, 16, 1, 2, 1, 1011]).all()
    assert (who.loc[BEN, ["woman", "mother_school", "father_school", "both_parents", "siblings", "sample"]] == [0, 10, 12, 0, 1, 0]).all()      # father: only his word
    assert who.born[ANNA] == pytest.approx(1994 + 6.5 / 12)


def test_anna(made):
    w = made[3]
    assert list(w.year[w.pid == ANNA]) == [2010, 2012, 2014, 2016, 2020]
    a, b, c, d, e = (one(w, ANNA, y) for y in (2010, 2012, 2014, 2016, 2020))
    assert c["when"] == pytest.approx(2015 + 2.5 / 12) and c.age == pytest.approx(c["when"] - 1994 - 6.5 / 12)
    assert list(w.school[w.pid == ANNA])[:4] == [9, 12, 13, 13] and np.isnan(e.school)      # college again, and no word on how many years
    assert [x.degree for x in (a, b, c, d, e)] == [0, 2, 2, 2, 2] and [x.student for x in (a, b, c, d, e)] == [1, 1, 0, 0, 1]
    assert [x.athome for x in (a, b, c, d, e)] == [1, 1, 0, 0, 0] and [x.household for x in (a, b, c, d, e)] == [4, 2, 2, 3, 2]
    assert [x.partner for x in (a, b, c, d, e)] == [0, 0, 1, 1, 0] and [x.married for x in (a, b, c, d, e)] == [0, 0, 0, 1, 0]
    assert [x.event_everwed for x in (a, b, c, d, e)] == [0, 0, 0, 1, 1] and d.x_years_wed == pytest.approx(5 / 12) and e.x_marriages == 1
    born = 2016 + .5 / 12 + 38 / 52.18                                          # 38 weeks after mid-January
    assert [x.kids for x in (a, b, c, d, e)] == [0, 0, 0, 1, 1] and [d.youngest, e.youngest] == pytest.approx([2016 + 9.5 / 12 - born, 2020 + 10.5 / 12 - born])
    assert a.mood == pytest.approx(100 * (1 - 4 / 21)) and np.isnan(b.mood) and a.x_maths == 70 and a.x_behaviour == 65.5
    # pay an hour: 20 hours at 8 dollars and 5 at 12; 26,000 a year; 2,600 a month and 50 a week; 20 dollars
    assert b.pay == in_2024((20 * 8 + 5 * 12) / 20, 2012) and c.pay == in_2024(26_000 / 52 / 40, 2015)
    assert d.pay == in_2024((2600 * 12 / 52 + 50) / 40, 2016) and e.pay == in_2024(20, 2020)
    assert (a.work, a.hours, b.work, b.hours, b.jobs, b.jobsat) == (0, 0, 1, 20, 2, 1) and np.isnan(a.pay) and b.tenure == pytest.approx(1.25)
    assert b.hoursyear == pytest.approx(52.18 * (4 / 12 * 10 + 6.5 / 12 * 20))      # in 2011: from mid-January to mid-May, then from mid-June


def test_ways_to_income(made):
    w = made[3]
    a, b, c, d = (one(w, ANNA, y) for y in (2010, 2012, 2014, 2016))
    assert a.income == in_2024(50_000, 2009) and a.event_income_way == 2        # her mother's figure comes before the 52,000 she told herself
    assert b.income == in_2024(50_000, 2009) and b.event_income_way == 2        # her mother's figure of February 2010: the next came a month later
    assert c.income == in_2024(15_000 + 300 + 5000, 2014) and c.event_income_way == 4      # added up, without the partner. Met in 2015: last year was 2014
    assert d.income == in_2024(20_000 + 30_000, 2015) and d.x_spouse_earn == in_2024(30_000, 2015)
    assert d.x_poor == pytest.approx(d.income / (15_200 + 2 * 5250))            # for three: herself, a husband (code 87) and a son
    assert np.isnan(one(w, BEN, 2010).income)                                   # his mother's last word is six years old


def test_ben_and_cara(made):
    w = made[3]
    a, b, c, d = (one(w, BEN, y) for y in (2010, 2012, 2014, 2016))
    assert (a.work, a.athome) == (1, 0) and np.isnan([a.hours, a.pay, a.hoursyear, a.weeks]).all() and a.earnings == in_2024(37_500, 2009)
    assert b.pay == in_2024(600 / 50, 2012) and (c.work, c.hours, c.x_selfemp) == (1, 50, 1) and np.isnan(c.pay)      # since 2014 no question on pay
    assert (d.work, d.hours, d.pay) == (0, 0, pytest.approx(np.nan, nan_ok=True)) and (a.degree, d.school) == (1, 12)
    assert [x.kids for x in (a, b, c, d)] == [0, 1, 1, 1] and b.youngest == pytest.approx(.5) and d["when"] - b["when"] + .5 == pytest.approx(d.youngest)
    assert list(w.year[w.pid == CARA]) == [2018, 2020]                          # twelve in 2016
    assert list(w.school[w.pid == CARA]) == [8, 10] and list(w.health[w.pid == CARA].fillna(-9)) == [-9, 5]


def test_own_forecasts(made):
    a, b, c, e = (one(made[3], ANNA, y) for y in (2010, 2012, 2014, 2020))
    assert (a.own_newchild, a.own_nextchild_years, c.own_newchild, c.own_nextchild_years) == (0, 8, 1, 1)
    assert (e.own_newchild, e.own_nextchild_years, e.x_wants_kids) == (1, 1.5, 2)      # 18 months, typed with two decimals
    assert (a.own_wed2, b.own_wed2, b.own_partner_in2, b.own_wed_age) == (.1, 0, .6, 45) and np.isnan(c.own_wed2)


def test_truth_by_hand(made):
    folder, _, _, waves = made
    t = nlsya.truth(str(folder), waves)
    names = ["newchild", "firstwed", "married", "partner", "student", "work20", "wed2", "known"]
    of = lambda pid, y: one(t, pid, y)[names].astype(float).tolist()
    nan = np.nan
    np.testing.assert_equal(of(ANNA, 2010), [0, 0, 0, 1, 0, 1, 0, 2014])        # March 2015, the month of an interview
    np.testing.assert_equal(of(ANNA, 2012), [1, 1, 1, 1, 0, 1, 0, 2020])        # September 2017: between May 2016 and February 2019, before college
    np.testing.assert_equal(of(ANNA, 2014), [1, 1, 0, 0, 1, 1, 1, 2020])        # March 2020
    np.testing.assert_equal(of(ANNA, 2016), [nan] * 8)                          # October 2021: nobody asked after that
    np.testing.assert_equal(of(BEN, 2010), [1, 0, 0, 0, 0, 1, 0, 2016])         # June 2015: his job ended that month
    np.testing.assert_equal(of(BEN, 2012), [nan] * 6 + [0, nan])                # October 2017 is past his last interview, October 2014 is not


def test_stops_when_a_column_is_missing(made, tmp_path):
    folder, book, *_ = made
    whole = pd.read_parquet(folder / "nlsya_open.parquet")
    pd.read_parquet(folder / "nlsy79_open.parquet").to_parquet(tmp_path / "nlsy79_open.parquet")
    gone = book[(book.role == "told") & (book.year == "2018")].iloc[0]
    whole.drop(columns=gone.rnum).to_parquet(tmp_path / "nlsya_open.parquet")
    with pytest.raises(KeyError, match=gone.rnum):
        nlsya.load(str(tmp_path))
    whole.to_parquet(tmp_path / "nlsya_open.parquet")
    pd.read_parquet(folder / "nlsy79_open.parquet").iloc[:, :-3].to_parquet(tmp_path / "nlsy79_open.parquet")
    with pytest.raises(KeyError, match="2020"):                                 # the mothers' last round
        nlsya.load(str(tmp_path))


def test_nothing_later_than_the_interview(made, tmp_path):
    """The file cut after 2014 gives the same rows as the whole one."""
    folder, book, people, waves = made
    late = book.rnum[pd.to_numeric(book.year, errors="coerce") > 2014]
    pd.read_parquet(folder / "nlsya_open.parquet").drop(columns=late).to_parquet(tmp_path / "nlsya_open.parquet")
    pd.read_parquet(folder / "nlsy79_open.parquet").to_parquet(tmp_path / "nlsy79_open.parquet")
    p, w = nlsya.load(str(tmp_path))
    pd.testing.assert_frame_equal(w, waves[waves.year <= 2014][list(w)].reset_index(drop=True))
    pd.testing.assert_frame_equal(p[p.pid != CARA], people[people.pid != CARA])      # she was first met later


def test_cents_or_dollars():
    assert list(nlsya.dollars(pd.Series([900., 1250.]), 90)) == [9, 12.5] and list(nlsya.dollars(pd.Series([9., 12.5]), 90)) == [9, 12.5]
