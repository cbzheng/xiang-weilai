"""The March supplement of the Current Population Survey (CPS), the government's survey of some 60,000 households a month: the judge of averages
(PROTOCOL.md, item 84).

    python -m lives.cps 2019 2020 ...    downloads the files of these years into the folder cps beside the data
    march(year)                          one row per person of 15 to 45 in that March: what the page's form asks, named as in sipp.py
    newchild(table, years)               a child of theirs born within so many years lives with them

The CPS follows addresses and not people, so every March is a table of its own. Whoever is a years old in one March is a + 5 years old five Marches later:
the same birth years. Those who came to the country in between have abroad = 1 and arrived later than the first of the two years.

Everything is as of the March interview, only income, earnings, pay_year, hoursyear and weeks are of the calendar year before. Definitions are those of
sipp.py. Where the CPS differs:

work        in the week before the interview; soldiers who live in a household count as working
hours       usual hours of the main job alone, and blank for those whose hours vary
pay         weekly pay before taxes, with tips, commissions and overtime, over usual hours. Only employees in their fourth or eighth month in the survey are
            asked, a sixth of those in the table; averages of it need weight_pay. It is read from the monthly file of the same March, because the supplement
            of 2024 has lost half of it. Weekly pay above 2,885 dollars is written down as 2,885
pay_year    wages of the year before over weeks and hours worked in that year, for everybody who had some. For those who told both, the median is that of `pay`
            within 2% (correlation of the logs 0.77): good for where `pay` was not asked
school      from the highest level; the grade someone is in is not asked. Some college without a degree is 13 years, for those still in school 12 to 14 by age
student     high school, college or university in the week before; asked up to 54. Students in dormitories count at their parents' home, with athome = 1
kids        own biological children of any age in the household, `youngest` the youngest of them. Children who live elsewhere are not known: see newchild
owner       the home is owned, and this person or their spouse or partner is the one in whose name it is. sipp.py knows all names on the deed
health      one person answers for the whole household (event_proxy = 1: somebody else than this one). Whoever answers, health is better than in sipp.py: of
            those of 20 to 35 who answered for themselves 5.3% call it fair or poor, in SIPP 7.8% of the same mix of people (standard errors .2 and .4), and
            4.6 against 6.1% where somebody else answered. The CPS cannot say how high a forecast of health should be
income      of the family as it is in March. income_household: of everybody in the household

What counts as an answer: as in sipp.py only what somebody in the household has said; answers that the Bureau filled in are blank. made_up = 1: the whole
supplement was filled in, for a fifth to a quarter of the young: health, income and the year before are blank then, work, school and family were asked. The
weights are made for all answers together: to compare with published figures, use march(year, told=False).

What changed between the years: not the questions. 2014: three eighths of the sample were asked about income in a new way, since 2015 everybody. 2019: new
processing. Only since then can an amount from a range that was told be known from a guess, so that up to 2018 fewer incomes count; and the health that is
filled in is worse than before, so that poor health rises by a point with told=False but not with told=True. 2020: visits stopped in the middle of March,
fewer households answered, and they were better off: the incomes of that file are too high, above all at 16 to 24.
"""
from __future__ import annotations
import gzip
import os
import re
import subprocess
import sys
import zipfile
import numpy as np
import pandas as pd
from .panel import to_2024
from .sipp import find, of, when_known
from .where import HOME

FOLDER, SITE = os.environ.get("LIFE_CPS", f"{HOME}/cps"), "https://www2.census.gov/programs-surveys/cps/datasets"
SEALED = 2025                                                           # from this year on the files are the keeper's, until the exam
# Up to 2018 rows of fixed width, with a dictionary that says where everything is. In 2014 three eighths of the sample got new questions about income
FIXED = {2014: ("asec2014R_pubuse.dd.txt", "asec2014_pubuse_tax_fix_5x8_2017.dat.gz", "asec2014_pubuse_3x8_rerun_v2.dat.gz"), 2015: ("asec2015early_pubuse.dd.txt", "asec2015_pubuse.dat.gz"),
         2016: ("Asec2016_Data_Dict_Full.txt", "asec2016_pubuse_v3.dat.gz"), 2017: ("08ASEC2017_Data_Dict_Full.txt", "asec2017_pubuse.dat.gz"),
         2018: ("08ASEC2018_Data_Dict_Full.txt", "asec2018_pubuse.dat.gz")}
HOUSE, FAMILY = ["H_SEQ", "H_TENURE", "GEREG", "H_NUMPER", "HTOTVAL", "H_RESPNM"], ["FH_SEQ", "FFPOS", "FTOTVAL"]
PERSON = ["PERIDNUM", "PH_SEQ", "PF_SEQ", "A_LINENO", "A_AGE", "A_SEX", "A_MARITL", "A_SPOUSE", "PECOHAB", "A_EXPRRP", "P_STAT", "A_HGA", "A_ENRLW", "PEMLR", "A_USLHRS", "WSAL_VAL",
          "PEARNVAL", "PTOTVAL", "ERN_VAL", "WS_VAL", "SE_VAL", "FRM_VAL", "WKSWORK", "HRSWK", "HEA", "PENATVTY", "PEINUSYR", "MARSUPWT", "FL_665", "PEPAR1", "PEPAR2", "PEPAR1TYP", "PEPAR2TYP",
          # what was filled in
          "AXAGE", "AXHGA", "AXENRLW", "AXLFSR", "AXUSLHRS", "PXMARITL", "I_HEA", "I_ERNVAL", "I_WSVAL", "I_SEVAL", "I_FRMVAL", "I_WKSWK", "I_HRSWK"]
# The monthly file: first and last column, the same in all layouts from 2014 to 2025. id, id2 and line together are PERIDNUM
MONTHLY = {"id": (1, 15), "id2": (71, 75), "line": (147, 148), "asked": (498, 499), "weekly": (527, 534), "hourly": (520, 523), "usual": (218, 219), "weight": (603, 612), "filled": (639, 640)}
OLD = {"PEPAR1": "PELNMOM", "PEPAR2": "PELNDAD", "PEPAR1TYP": "PEMOMTYP", "PEPAR2TYP": "PEDADTYP", "PXMARITL": "AXMARITL"}      # names up to 2018
YEARS = {31: 0, 32: 3, 33: 6, 34: 8, 35: 9, 36: 10, 37: 11, 38: 11, 39: 12, 40: 13, 41: 14, 42: 14, 43: 16, 44: 18, 45: 19, 46: 20}
DEGREE = {**{k: 0 for k in range(31, 39)}, 39: 2, 40: 2, 41: 3, 42: 3, 43: 4, 44: 5, 45: 6, 46: 6}      # diploma and GED are not told apart
LEAST = .8                                                              # as in sipp.py: a family's income counts if this share of it was said


def files(year: int) -> list:
    return [f"march/{n}" for n in FIXED.get(year) or [f"asecpub{year % 100:02d}csv.zip"]] + [f"basic/mar{year % 100:02d}pub.dat.gz"]


def locked(year: int, opening: bool) -> None:
    if year >= SEALED and not opening:
        raise PermissionError(f"the CPS of {year} is sealed until the exam (PROTOCOL.md, item 84)")


def fetch(year: int, folder: str = FOLDER, opening: bool = False) -> None:
    locked(year, opening)
    os.makedirs(f"{folder}/{year}", exist_ok=True)
    for name in files(year):
        to = f"{folder}/{year}/{os.path.basename(name)}"
        if not os.path.exists(to):
            subprocess.run(["curl", "-sSf", "-o", to + ".part", f"{SITE}/{year}/{name}"], check=True)
            os.replace(to + ".part", to)


# ---- the raw files ----

def positions(path: str) -> dict:
    """Name -> first column and length, from a dictionary of the years up to 2018: 'D A-AGE  2  19  (00:85)'."""
    with open(path, encoding="latin1") as f:
        return {m[0].replace("-", "_"): (int(m[2]), int(m[1])) for m in re.findall(r"(?m)^D\s+(\S+)\s+(\d+)\s+(\d+)", f.read())}


def raw(year: int, folder: str = FOLDER) -> list:
    """(persons, families, households) for each file of the year."""
    if year not in FIXED:
        with zipfile.ZipFile(f"{folder}/{year}/asecpub{year % 100:02d}csv.zip") as z:
            def table(start, cols):
                name = next(n for n in z.namelist() if os.path.basename(n).lower().startswith(start))
                return pd.read_csv(z.open(name), usecols=cols, dtype={"PERIDNUM": str})[cols]
            return [(table("pppub", PERSON), table("ffpub", FAMILY), table("hhpub", HOUSE))]
    at, out = positions(f"{folder}/{year}/{FIXED[year][0]}"), []
    for name in FIXED[year][1:]:
        with gzip.open(f"{folder}/{year}/{name}") as f:
            lines = f.read().split(b"\n")

        def table(kind, cols):
            rows, t = [r for r in lines if r[:1] == kind], {}
            for c in cols:
                a, n = at[c if c in at else OLD[c]]
                v = pd.Series([r[a - 1:a - 1 + n].decode() for r in rows], dtype=object)
                t[c] = v if c == "PERIDNUM" else pd.to_numeric(v.str.strip(), errors="coerce")
            return pd.DataFrame(t)
        out.append((table(b"3", PERSON), table(b"2", FAMILY), table(b"1", HOUSE)))
    return out


def pay_now(year: int, folder: str = FOLDER) -> pd.DataFrame:
    """Those asked about their pay in the monthly file of March, by PERIDNUM."""
    a, b = MONTHLY["asked"]
    with gzip.open(f"{folder}/{year}/mar{year % 100:02d}pub.dat.gz") as f:
        rows = [r for r in f if r[a - 1:b].strip() == b"1"]
    t = pd.DataFrame({k: [r[a - 1:b].decode() for r in rows] for k, (a, b) in MONTHLY.items()}, dtype=object)
    t["PERIDNUM"] = t.id + t.id2 + t.line.str.strip().str.zfill(2)
    n = t[["weekly", "hourly", "usual", "weight", "filled"]].apply(lambda v: pd.to_numeric(v.str.strip(), errors="coerce"))
    hourly = (n.weekly.where(n.weekly > 0) / n.usual.where(n.usual > 0)).fillna(n.hourly.where(n.hourly > 0)) / 100      # hours vary: pay by the hour, if told
    return pd.DataFrame({"PERIDNUM": t.PERIDNUM, "PAY": hourly, "PAY_WEIGHT": n.weight / 10_000, "PAY_FILLED": n.filled}).drop_duplicates("PERIDNUM")


# ---- the table ----

def march(year: int, folder: str = FOLDER, told: bool = True, opening: bool = False) -> pd.DataFrame:
    """told=False: with everything the Bureau filled in, as in the published figures. opening: for the keeper, on the day of the exam."""
    locked(year, opening)
    pay, parts = pay_now(year, folder), []
    for persons, families, houses in raw(year, folder):
        parts.append(people(year, persons.merge(pay, on="PERIDNUM", how="left"), families, houses, told))
    for k, t in enumerate(parts):                                       # each file stands for the whole country: together they count by their size
        t[["weight", "weight_pay"]] *= len(t) / sum(map(len, parts))
        t[["pid", "fam"]] += k * 10 ** np.array([9, 7])
    return pd.concat(parts, ignore_index=True)


def people(year: int, p: pd.DataFrame, families: pd.DataFrame, houses: pd.DataFrame, told: bool = True) -> pd.DataFrame:
    p = p.merge(houses.rename(columns={"H_SEQ": "PH_SEQ"}), on="PH_SEQ", how="left").merge(
        families.rename(columns={"FH_SEQ": "PH_SEQ", "FFPOS": "PF_SEQ"}), on=["PH_SEQ", "PF_SEQ"], how="left")
    said = lambda filled: ~np.asarray(filled) if told else np.ones(len(p), bool)
    supplement = said(p.FL_665 != 1)
    seat = (p.PH_SEQ * 100 + p.A_LINENO).to_numpy()
    line = lambda c: find(seat, np.where(p[c] > 0, p.PH_SEQ * 100 + p[c], -1))
    t = pd.DataFrame({"pid": (year % 100) * 10 ** 10 + seat, "fam": (year % 100) * 10 ** 8 + p.PH_SEQ, "year": year, "when": year + .2, "age": p.A_AGE + .5, "born": year + .2 - p.A_AGE - .5,
                      "woman": (p.A_SEX == 2).astype(float), "weight": p.MARSUPWT / 100, "weight_pay": p.PAY_WEIGHT, "made_up": (p.FL_665 != 1).astype(float)})
    t["event_proxy"] = when_known(p.A_LINENO != p.H_RESPNM, p.H_RESPNM > 0)
    t["abroad"] = (p.PENATVTY != 57).astype(float)
    t["arrived"] = np.where(p.PEINUSYR > 0, np.minimum(p.PEINUSYR.map({1: 1949, 2: 1959, 3: 1964, 4: 1969, 5: 1974, 6: 1979}).fillna(1981 + 2 * (p.PEINUSYR - 7)), year), np.nan)

    # school
    enrolled = p.A_ENRLW == 1
    done = p.A_HGA.map(YEARS).astype(float)
    done = done.mask(enrolled & (p.A_HGA == 40), np.select([p.A_AGE <= 19, p.A_AGE == 20, p.A_AGE <= 24], [12., 13., 14.], 13.))      # as sipp.py finds them
    t["school"], t["degree"] = done.where(said(p.AXHGA > 0)), p.A_HGA.map(DEGREE).astype(float).where(said(p.AXHGA > 0))
    t["student"] = when_known(enrolled, p.A_ENRLW.isin([1, 2]) & said(p.AXENRLW > 0))

    # work and pay now
    at_work = p.PEMLR.isin([1, 2]) | (p.P_STAT == 2)
    known = said(p.AXLFSR > 0)
    t["work"], t["looking"] = when_known(at_work, known), when_known(p.PEMLR.isin([3, 4]), known)
    usual = p.A_USLHRS.where((p.A_USLHRS > 0) & at_work & (p.P_STAT == 1))
    t["hours"] = np.where(t.work == 1, usual.where(said(p.AXUSLHRS > 0)), t.work)
    t["pay"] = pd.Series(to_2024(p.PAY, p.PH_SEQ * 0 + year)).where((t.work == 1) & said(p.PAY_FILLED > 0)).where(lambda v: v.between(2, 500))

    # the year before. An amount from a range that was told counts as told (codes 1 to 3 since 2019)
    before = lambda v: to_2024(v, p.PH_SEQ * 0 + year - 1)
    guess = {c: p[f] > (3 if year not in FIXED else 0) for c, f in (("ERN_VAL", "I_ERNVAL"), ("WS_VAL", "I_WSVAL"), ("SE_VAL", "I_SEVAL"), ("FRM_VAL", "I_FRMVAL"))}
    t["weeks"], t["hoursyear"] = (p.WKSWORK / 52).where(supplement & said(p.I_WKSWK > 0)), (p.WKSWORK * p.HRSWK).where(supplement & said((p.I_WKSWK > 0) | (p.I_HRSWK > 0)))
    paid = supplement & said(np.any([g & (p[c] != 0) for c, g in guess.items()], axis=0))
    t["earnings"] = pd.Series(before(p.PEARNVAL.clip(lower=0))).where(paid)
    t["pay_year"] = pd.Series(before(p.WSAL_VAL / t.hoursyear.where(t.hoursyear > 0))).where(paid & (p.WSAL_VAL > 0)).where(lambda v: v.between(2, 500))

    # partner, children, parents, home
    known, together = said(p.PXMARITL >= (40 if year not in FIXED else 1)), p.PECOHAB > 0
    t["married"], t["partner"] = when_known(p.A_MARITL <= 3, known), when_known((p.A_MARITL <= 3) | together, known)
    kids, youngest = np.zeros(len(p)), np.full(len(p), np.inf)
    for parent, kind in (("PEPAR1", "PEPAR1TYP"), ("PEPAR2", "PEPAR2TYP")):
        i = np.where(p[kind] == 1, line(parent), -1)
        np.add.at(kids, i[i >= 0], 1)
        np.minimum.at(youngest, i[i >= 0], p.A_AGE.to_numpy(float)[i >= 0] + .5)
    t["kids"], t["youngest"] = kids, np.where(kids > 0, youngest, np.nan)
    t["athome"] = ((p.PEPAR1 > 0) | (p.PEPAR2 > 0)).astype(float)
    head, mate = p.A_EXPRRP.isin([1, 2]).to_numpy(), np.where(together, line("PECOHAB"), line("A_SPOUSE"))
    t["owner"] = ((p.H_TENURE == 1) & (head | of(head, mate, False))).astype(float)
    t["household"], t["region"] = p.H_NUMPER.astype(float), p.GEREG.astype(float)

    t["health"] = (6. - p.HEA).where(p.HEA.between(1, 5) & said(p.I_HEA.isin([1, 3]) | (p.FL_665 != 1)))
    filled_in = sum(p[c].abs() * g for c, g in guess.items())
    amount = p.PTOTVAL.abs()
    some = (amount - filled_in).clip(lower=0).where(p.FL_665 == 1, 0).groupby([p.PH_SEQ, p.PF_SEQ]).transform("sum")
    whole = amount.groupby([p.PH_SEQ, p.PF_SEQ]).transform("sum")
    enough = said((some < LEAST * whole) | (p.FL_665 != 1))
    t["income"], t["income_household"] = (pd.Series(before(v.clip(lower=0))).where(enough) for v in (p.FTOTVAL, p.HTOTVAL))
    return t[(p.A_AGE >= 15) & (p.A_AGE <= 45) & (t.weight > 0) & (said(p.AXAGE > 0))].reset_index(drop=True)


def newchild(t: pd.DataFrame, years: float) -> pd.Series:
    """1 if a biological child born within so many years lives with them. That is not the same as having had one.

    Women: some children live elsewhere, and the CPS misses others, babies most of all. The share of women of 20 to 40 with a child of the last four to six
    years is .91 of the share that tells SIPP of one (standard error .013; the first interviews of 2014 to 2021, whose births are those of the official
    rates): .83 at 20 to 24 (.03), .92 from 25 on (.013), and no different from year to year. So divide by .91 before setting it beside a forecast.
    (Counted by children instead of mothers the CPS has only 82 to 85% of the births since 2019: a mother of two is found if one of them is.)
    Men: of the recent children they tell of, 65% live with men of 20 to 24, 79% with men of 25 to 29 and 89% from 30 on. This says who lives with a small
    child, and cannot judge a forecast of births."""
    return (t.youngest < years).astype(float).where(t.kids.notna())


if __name__ == "__main__":
    for y in map(int, sys.argv[1:]):
        fetch(y)
        t = march(y)
        print(y, len(t), "people of 15 to 45")
