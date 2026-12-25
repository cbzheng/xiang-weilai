"""NLSY97, official files: people born 1980-84, met in 21 rounds from 1997 to 2023, as the shared tables of panel.py.

    python -m lives.nlsy97 want [folder]    writes want97.csv, the columns the keeper extracts, from the table ASKED
    load(folder)                   (people, waves) from nlsy97_open.parquet
    truth(folder)                  what was the case exactly 60 months after each interview, from the dated records
    fieldwork(folder)              one row per person and round: met or not, and the weight

Known at the interview: every value comes from its own round's file, which later rounds do not correct, with two exceptions
handled here. Grades and degrees of 1998-2004 have a second, edited version, the only one from 2005 on: it no longer counts a
GED as twelve grades. It is used, but never above what was known at the time. Some job details of 2004 and 2005 were only asked
in 2006: they count from 2006 on. Not used: race, and cross-round summaries (hours worked last year and weeks worked are rebuilt
from the job lists of this and earlier rounds). The month-by-month and week-by-week records are read by truth() only, never as
an input. Checked against published figures and the survey's own counts: see the end of the file.

work        a job on the round's list is current on the interview day: employee jobs, armed forces and, for those born
            1980-82 from 2000, 1983 from 2001, everyone from 2002, own business. On unpaid leave counts as working
hours       all current jobs together, usual hours without overtime; more than 100 a week is set to 100. If a round has no valid
            answer for a job, the hours told for it before; soldiers were not asked
pay         main job, usual pay per hour with tips and overtime; under $2 or over $500 in 2024 dollars is taken as an error. From
            2019 on the survey replaces the highest answers by their average, before that it gives them as told
looking     past four weeks in 1997, 2000, 2006 and from 2010. Other rounds: in at least a fifth of the weeks of the jobless spell
            still running (at any time in it before 2002), which gives about the same share where both are known
earnings    wages, armed forces pay and own business last calendar year; losses count as 0; a range counts as its middle
income      household; from 2004 only members of the family. 1997: as told by the parent. Known for few in 1998-2001. In 2019 a mistake
            in the questionnaire left out government benefits for part of the people
married     separated counts as not married (the survey's published figures count it as married)
owner       the person or partner owns the home. Before 2010 only part of the people were asked each year, in 2005 and 2006 too few
wealth      household net worth, 1997-2003 only
mood        2000, 2002, 2004, 2006, 2008, 2010, 2015, 2017, 2019. Until 2015 people answered on a screen, alone; from 2017 the questions
            are read out, mostly by telephone, and answers came out 6 points better: see READ_OUT. happy ends in 2015
x_welfare   food stamps or cash welfare since the last interview; from 2010 also food aid for mothers and small children (WIC)
Amounts at the top are averages of the top 2% (NLS hides the real ones) and are left as they are.

A person's own forecasts are in OWN: own_x looks five years ahead and is judged against column x of truth().
"""
from __future__ import annotations
import os
import re
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from . import panel
from .panel import to_2024, check

OPEN = "/home/user/lifework/data/open"
YEARS = [*range(1997, 2012), 2013, 2015, 2017, 2019, 2021, 2023]
PID, FAM = "R0000100", "R1193000"
SKIP = ["YEXP-1400", "YEXP-1900", "YEXP-1900A", "RNI", "YHEA-1900"]     # in the extract, but never read: dying, and a question few were asked
PLACES = 24                                                             # room for the longest list (numbers go up to 21)

# When people were met (year and month, first to last), from the survey's guide.
FIELD = dict(zip(YEARS, """9701-9805 9810-9904 9910-0004 0011-0105 0111-0205 0211-0307 0310-0407 0410-0507 0510-0607 0610-0707 0710-0807
    0810-0907 0909-1004 1010-1106 1109-1206 1311-1407 1510-1608 1710-1810 1909-2007 2109-2210 2309-2409""".split()))
ASKED_AHEAD = [2000, 2001, 2009, 2010, 2011, 2015, 2019]                # rounds with questions about five years ahead
AHEAD = 60                                                              # months

# What it feeds | the survey's names (# = digit, @@ = the year before the round) | rounds, if a name was reused for something else.
# Two things have no round (XRND): the aptitude test, taken once in 1997-98, before the second interview (keep = 1), and the month of
# first marriage, which may lie after the cut (keep = 0).
ASKED = """
woman | KEY!SEX
born | KEY!BDATE_M KEY!BDATE_Y
sample | CV_SAMPLE_TYPE
abroad | CV_CITIZENSHIP
mother_school | CV_HGC_BIO_MOM CV_HGC_RES_MOM
father_school | CV_HGC_BIO_DAD CV_HGC_RES_DAD
both_parents | CV_YTH_REL_HH_CURRENT | 1997
siblings | HHI2_RELY.## NONHHI_RELATION.##
ability | ASVAB_MATH_VERBAL_SCORE_PCT
ability_year | ASVAB_TEST_DATE~M ASVAB_TEST_DATE~Y
when | CV_INTERVIEW_CMONTH CV_INTERVIEW_DATE~M CV_INTERVIEW_DATE~Y CV_INTERVIEW_DATE_M CV_INTERVIEW_DATE_Y
fieldwork | SAMPLING_WEIGHT_CC SYMBOL!TXGROUP VSTRAT VPSU
work jobs | YEMP_UID.## YEMP_CURFLAG.## CV_MAINJOB_FLG YEMP_RECOVERED.##
looking, check of work | CV_ESR CV_DOI_EMPLOYED CV_DOI_HOURS_WORKED CV_DOI_DISABLED YEMP_MILFLAG.##
hours hoursyear | CV_HRS_PER_WEEK.##
hoursyear weeks | YEMP_STARTDATE.##~M YEMP_STARTDATE.##~Y YEMP_STOPDATE.##~M YEMP_STOPDATE.##~Y YEMP_STARTDATE.##_M YEMP_STARTDATE.##_Y YEMP_STOPDATE.##_M YEMP_STOPDATE.##_Y
tenure hoursyear weeks | CV_WKSWK_JOB_DLI.##
check of weeks | CV_WKSWK_DLI_SE CV_WKSWK_DLI_ET CV_WKSWK_DLI_ALL CV_WKSWK_JOB_YR.##.@@
pay | CV_HRLY_COMPENSATION.## CV_HRLY_PAY.##
looking | YEMP-119000.## YEMP-119300.## YEMP-119400CHECK.## YEMP-119400CHECK2.## YEMP-119410A.## YEMP-119410AA.## YEMP-116200.## YEMP-117000.## YEMP-117900.##
earnings | YINC-1400 YINC-1500 YINC-1600 YINC-1700 YINC-1800 YINC-2000 YINC-2100 YINC-2200
income x_parents_poor | CV_INCOME_GROSS_YR CV_INCOME_FAMILY CV_HH_INCOME_SOURCE
wealth x_debt | CV_HH_NET_WORTH_P CV_HH_NET_WORTH_Y
jobsat | YEMP-101200.##
school | CV_HGC_EVER CV_HGC_EVER_EDT
degree | CV_HIGHEST_DEGREE_EVER CV_HIGHEST_DEGREE_EVER_EDT
student | CV_ENROLLSTAT CV_ENROLLSTAT_EDT
married partner event_everwed x_ever_div x_marriages x_years_wed | CV_MARSTAT CV_MARSTAT_COLLAPSED
x_marriages x_years_wed | PARTNERS_ID.## PARTNERS_UID.## PARTNERS_STATUS.## PARTNERS_STARTDATE.##~M PARTNERS_STARTDATE.##~Y PARTNERS_STARTDATE.##_M PARTNERS_STARTDATE.##_Y
kids | CV_CHILD_STATUS.## CV_BIO_CHILD_HH CV_BIO_CHILD_NR
youngest | CV_CHILD_BIRTH_MONTH.##
athome | HHI_RELY.##
household | CV_HH_SIZE CV_HH_UNDER_18
region | CV_CENSUS_REGION
urban | CV_URBAN-RURAL CV_MSA
owner | YINC-13300 YINC-14700 YAST-1600 YAST-2520 YAST-3310 YHHI-AST-3300 YHHI-AST-3301 YHHI-AST-3305 YHHI-AST-3310 YAST-1 YAST-2 YAST-DLIMORTGAGE YAST-DLIOWN2 YAST-CH1 YHOU-1 YHOU-2 YHOU-DLIMORTGAGE YHOU-DLIOWN2 YHOU-CH1 YHHI-4400 YHHI-4400A YHHI-4400X
limits | YHEA-1005 YHEA-1006
health | YHEA-100
mood happy | YSAQ-282C YSAQ-282D YSAQ-282E YSAQ-282F YSAQ-282G YHEA-SAQ-282C YHEA-SAQ-282D YHEA-SAQ-282E YHEA-SAQ-282F YHEA-SAQ-282G
mood on another scale, not loaded | YHEA-CESD-1A~###### CV_CESD_SCORE_R##
satisfaction own_satisfaction | YTEL-55 YTEL-70 YTEL-71 YTEL-72
x_occ_pay | YEMP_OCCODE-2002.##
x_selfemp | YEMP_SELFEMP.##
x_union | YEMP-101100.##
x_insured | YHEA-1910
x_train | YTRN-700 YTRN-710 TRAINING_UID.01
x_welfare | YPRG-2400 YPRG-2500 YPRG-16200 YPRG-18900 YPRG-16330_R2 YPRG-16375_R2 YPRG-16400_R2 YPRG-35650_R2 YPRG-35705_R2 YPRG-35730_R2 YPRG-16330_UPD YPRG-16400_UPD YPRG-35650_UPD YPRG-35730_UPD YPRGA-1200~000004 YPRGA-1200~000005 YPRGA-1200~000006 YINC-6000A YINC-6200A
x_poor | CV_HH_POV_RATIO
x_spouse_earn | YINC-2400 YINC-2500 YINC-2600 YINC-2700 YINC-2900 YINC-3000 YINC-3100
x_moved | YHHI-3500 YHHI-3700
x_smoke | YSAQ-359 YSAQ-360C YSAQ-361 YHEAB-360C YHEAB-361
x_drink | YSAQ-363 YSAQ-364D YSAQ-365 YHEAB-364D YHEAB-365
x_bmi | YHEA-2000 YHEA-2050 YHEA-2100 YHEA-2200 YHEA-2300 YSAQ-000A~###### YSAQ-000A###### YSAQ-000B YHEA-SAQ-000B
x_church | YSAQ-282A YHHI-SAQ-282A
x_arrest event_arrested | YSAQ-439B YSAQ-441 YSAQ-443 YSAQF-441 YSAQF-443
x_arrest event_arrested | YSAQ-439 YSAQ-440 | 1997
event_jailed | YSAQ-443D YSAQF-443D
event_pregnant x_expecting | YSAQ-314 YSAQ-314C YSAQ-315 YSAQ2-314 YSAQ2-314C YSAQ2-315 YFER-SAQ2-314 YFER-SAQ2-314C YFER-SAQ2-315
event_pregnant x_expecting | YSAQ-340C YSAQ2-340 YSAQ2-340C YSAQ2-342 YFER-SAQ2-340 YFER-SAQ2-340C YFER-SAQ2-342
event_pregnant x_expecting | YSAQ-340 YSAQ-342 | 1998-2001
x_risk | YTEL-80
x_wants_school | YSCH-3112B
x_wants_kids | YFER-5300B YFER-4863
own | YEXP-500 YEXP-600 YEXP-700 YEXP-900 YEXP-1000 YEXP-1100 YEXP-1200 YEXP-1300 YEXP-1500 YEXP-1600 YEXP-1800 YEXP-2000 YEXP-2100 | 1997
own | YEXP-500 YEXP-600 YEXP-700 YEXP-750 YEXP-900 YEXP-1000 YEXP-1100 YEXP-1200 YEXP-1300 YEXP-4500 YEXP-4600 YEXP-4700 YEXP-4750 YEXP-4900 YEXP-5000 YEXP-5100 YEXP-5200 YEXP-5300 | 2000
own | YEXP-210 YEXP-750A YEXP-900A YEXP-1000A YEXP-2000 YEXP-4500 YEXP-4750A YEXP-5400 YEXP-5410 YEXP-5420 YEXP-5430 YSAQ-338B YSAQ-338C YSAQ-338E YEMP-120010 YMAR-624B YMAR-624C YFER-5300C YFER-5300C1 | 2001
own | YMAR-620A YMAR-620B YFER-4861 YFER-4862 YSAQ-548 YSAQF-548 YEMP-EXP1 YEMP-EXP2 YSAQ2-298D21 YLOC-1500 YHHI-LOC-1500 YSCH-7100.##~M YSCH-7100.##~Y
x_parent_degree | PC11-005 PC11-006 PC11-008 PC11-011 PC11-013 PC11-014 PC11-015
x_grades | YSCH-6800 YSCH-7300
x_maths | CV_PIAT_PERCENTILE_UPD
x_maths | CV_PIAT_PERCENTILE_SCORE | 2000-2002
x_strain | YINC-7970 YINC-7980 YINC-7990
x_optimism | YSAQ-354 YSAQ-355 YSAQ-356 YSAQ-357 | 1997
x_mother_age | CV_BIO_MOM_AGE_YOUTH CV_BIO_MOM_AGE_CHILD1
x_home_risk | FP_ADHRISKI FP_ADPENVRI FP_ADENRCHI FP_YMSUPP FP_YFSUPP FP_YHROUTIN FP_YMMONIT FP_YFMONIT
x_trouble | FP_YYCRIMI FP_YYSUBSI FP_YYFBEHS FP_YYMBEHS FP_YYCRIMI_DLI FP_YYSUBSI_DLI YSAQ-369 YSAQ-370C YSAQ-371
x_dating | YSAQ2-298D1 YSAQ2-298D5A YSAQ2-705 YSAQ2-707 YSAQ2-298D18 YSAQ2-298D19 YSAQ2-298D20 YSAQ2-298D23A YMAR-2030 YMAR-2040 YMAR-2050 YSAQ2-292A2 YSAQ2-292A3 YSAQ2-292A4
x_outgoing x_agreeable x_diligent x_calm x_open | YTEL-TIPIA~######
first marriage, a check of array_marital | CVC_FIRST_MARRY_MONTH
other traits, not loaded | YTEL-IND~###### YTEL-TRAD~###### YSAQ-GRIT-# YSAQ-282J YSAQ-282K YSAQ-282L YSAQ-282M YSAQ-282N YSAQ-2820 YSAQ-282P YSAQ-282Q
"""

# Dated records, one column per month or week. In want97.csv their year is the calendar year, so that they can be cut like answers.
ARRAYS = {"MAR_STATUS": "array_marital", "SCH_COLLEGE_STATUS": "array_college", "SCH_STATUS": "array_school",
          "EMP_HOURS": "array_hours", "EMP_STATUS": "array_employment"}

# What people said about their own future, by round. Percent chances become 0-1; the YESNO questions are 0 or 1.
# own_<what> looks five years ahead; _in1, _in2: that many years; _by20, _by30: by that birthday; _ever: in their whole life; _yes: asked as
# yes or no. work: more than 20 hours a week. firstwed: getting married, for people never married. In 2001 the questions went to random
# groups (SYMBOL!TXGROUP). In 2010 and 2011 they went to people missed before; a few answered twice, and the first answer is the one to test.
OWN = {
    1997: {"student_in1": "YEXP-500", "work_in1_if_student": "YEXP-600", "work_in1_if_not": "YEXP-700", "pregnant_in1": "YEXP-900|YEXP-1000",
           "drunk_in1": "YEXP-1100", "victim_in1": "YEXP-1200", "arrested_in1": "YEXP-1300", "diploma_by20": "YEXP-1500",
           "jailed_by20": "YEXP-1600", "parent_by20": "YEXP-1800", "degree_by30": "YEXP-2000", "work_by30": "YEXP-2100",
           "move_in2": "YLOC-1500"},
    2000: {"student": "YEXP-4500", "work_if_student": "YEXP-4600", "work_if_not": "YEXP-4700", "firstwed": "YEXP-4750",
           "pregnant": "YEXP-4900|YEXP-5000", "drunk": "YEXP-5100", "victim": "YEXP-5200", "arrested": "YEXP-5300",
           "student_in1": "YEXP-500", "work_in1_if_student": "YEXP-600", "work_in1_if_not": "YEXP-700", "firstwed_in1": "YEXP-750",
           "pregnant_in1": "YEXP-900|YEXP-1000", "drunk_in1": "YEXP-1100", "victim_in1": "YEXP-1200", "arrested_in1": "YEXP-1300"},
    2001: {"student": "YEXP-4500", "married": "YEXP-4750A", "newchild": "YEXP-5400", "pregnant": "YSAQ-338C", "anywork_yes": "YEMP-120010",
           "married_yes": "YMAR-624C", "married_yes_in1": "YMAR-624B", "married_in1": "YEXP-750A", "move_chance_in1": "YEXP-210",
           "pregnant_in1": "YEXP-900A|YEXP-1000A|YSAQ-338B", "degree_by30": "YEXP-2000|YSAQ-338E",
           "child_ever": "YEXP-5410", "child3_ever": "YEXP-5420", "child2_ever": "YEXP-5430"},
    2009: {"married": "YMAR-620B", "married_in1": "YMAR-620A"},
}
OWN[2010] = OWN[2011] = OWN[2009]
OWN_ANY = {"newchild": "YFER-4861", "child_ever": "YFER-4862", "jailed": "YSAQ-548|YSAQF-548", "work": "YEMP-EXP2", "work_in1": "YEMP-EXP1"}
YESNO = {"YEMP-120010", "YMAR-624B", "YMAR-624C", "YLOC-1500"}

MIDDLE = np.array([2500, 7500, 17500, 37500, 75000, 175000, 300000.])   # of the ranges offered to those who do not know the amount
PARENTS, SIBLINGS = range(3, 11), range(13, 27)                         # codes of relation to the person
HELP = ("YPRG-16200 YPRG-18900 YPRG-2400 YPRG-2500 YPRG-16330_R2 YPRG-16375_R2 YPRG-16400_R2 YPRG-35650_R2 YPRG-35705_R2 YPRG-35730_R2 "
        "YPRG-16330_UPD YPRG-16400_UPD YPRG-35650_UPD YPRG-35730_UPD").split()       # food stamps and cash welfare, until 2009
# Mood score 0-15 when the questions are read out -> 0-100 on the earlier scale: the value that as many of the same 4,785 open people
# were below in 2015 as in 2017. It keeps everyone's place; two years apart the answers agree as well as before (correlation .52).
READ_OUT = np.array([0, 5, 10, 15, 21, 27, 34, 40, 46, 53, 58, 65, 74, 82, 88, 96.])


# ---- the list for the keeper ----

def month_no(year, month):
    """The survey's month number: 1 = January 1980."""
    return (year - 1980) * 12 + month


def week_no(month: int, day: int = 15) -> tuple[int, int]:
    """Year and week number that hold a day of a month (given by its number). Weeks end on Saturday; week 1 has the year's first one."""
    d = pd.Timestamp(1980 + (month - 1) // 12, (month - 1) % 12 + 1, day)
    d += pd.Timedelta(days=(5 - d.weekday()) % 7)
    return d.year, (d.day_of_year - 1) // 7 + 1


def weeks_needed() -> set:
    """Weeks in which people were met, and those 60 months after the rounds that asked about five years ahead; a month to spare on each side."""
    out = set()
    for y, span in FIELD.items():
        a, b = (month_no((1900 if t > "50" else 2000) + int(t[:2]), int(t[2:])) for t in span.split("-"))
        for shift in (0, AHEAD) if y in ASKED_AHEAD else (0,):
            out |= {week_no(m, d) for m in range(a + shift - 1, b + shift + 2) for d in (1, 8, 15, 22, 28)}
    return out


def want(folder: str = OPEN) -> pd.DataFrame:
    """The extract of 25 December 2026 was made from a list that also had the names in SKIP. Its fingerprint is in
    results/seal_manifest.json, so that list stays as it is."""
    assert not os.path.exists(f"{folder}/nlsy97_open.parquet"), "an extract was made from the list in this folder: write a new one elsewhere"
    book = pd.read_parquet(f"{folder}/cdb97.parquet", columns=["rnum", "qname", "year"])
    year = pd.to_numeric(book.year, errors="coerce")
    out = [book[book.rnum.isin([PID, FAM])].assign(role=["pid", "fam"], keep=0)]
    for line in ASKED.strip().splitlines():
        role, names, *span = [s.strip() for s in line.split("|")]
        inside = year.between(*(int(y) for y in (span[0].split("-") * 2)[:2])) if span else ~book.year.isna()
        for n in names.split():
            hit = book[inside & book.qname.str.fullmatch(re.escape(n).replace(r"\#", r"\d").replace("@@", r"\d\d"))]
            if "@@" in n:
                hit = hit[hit.qname.str[-2:].astype(int) == (hit.year.astype(int) - 1) % 100]
            assert len(hit), f"{n} is not in the codebook"
            out.append(hit.assign(role=role, keep=(hit.qname.str.startswith("ASVAB")).astype(int)))
    weeks = weeks_needed()
    for name, role in ARRAYS.items():
        at = book.qname.str.extract(rf"^{name}_(\d{{4}})\.(\d\d)$").dropna()
        if name.startswith("EMP"):
            at = at[[(int(y), int(w)) in weeks for y, w in zip(at[0], at[1])]]
        out.append(book.loc[at.index].assign(year=at[0], role=role, keep=0))
    out = pd.concat(out)
    assert not out.rnum.duplicated().any(), out[out.rnum.duplicated()]
    out.to_csv(f"{folder}/want97.csv", index=False)
    return out


# ---- reading ----

class Raw:
    """The extract by the survey's own names. "A|B" is A, or B for those not asked A. A question that is not there reads as not asked."""

    def __init__(self, folder: str, dated: bool = False):
        path, w = f"{folder}/nlsy97_open.parquet", pd.read_csv(f"{OPEN}/want97.csv", dtype=str)
        there = pq.read_schema(path).names
        w = w[w.rnum.isin(there) & ~w.qname.isin(SKIP) & (dated | ~w.role.isin(ARRAYS.values()))]
        self.t = pd.read_parquet(path, columns=[PID, *(["fam"] if "fam" in there else []), *w.rnum[w.rnum != PID]]).set_index(PID).sort_index()
        self.at = dict(zip(zip(w.qname, w.year), w.rnum))
        self.names = {y: list(g) for y, g in w.groupby("year").qname}

    def rounds(self) -> list[int]:
        return [y for y in YEARS if ("CV_INTERVIEW_CMONTH", str(y)) in self.at]

    def code(self, name: str, y) -> np.ndarray:
        """As coded: -1 refused, -2 don't know, -3 error, -4 not asked, -5 not interviewed."""
        out = np.full(len(self.t), -5.)
        for n in name.split("|"):
            if (n, str(y)) in self.at:
                v = self.t[self.at[n, str(y)]].to_numpy(float)
                out = np.where(np.isin(out, [-4, -5]) | (gone(out) & ~gone(v)), v, out)
        return out

    def __call__(self, name: str, y) -> np.ndarray:
        v = self.code(name, y)
        return np.where(gone(v), np.nan, v)

    def list(self, name: str, y, codes: bool = False) -> np.ndarray:
        """A list as people x places. Places go by their number, because rounds leave out numbers nobody reached."""
        rx, out = re.compile(re.escape(name).replace(r"\#\#", r"(\d\d)")), np.full((len(self.t), PLACES), -5.)
        for q in self.names.get(str(y), []):
            m = rx.fullmatch(q)
            if m:
                out[:, int(m[1]) - 1] = self.code(q, y)
        return out if codes else np.where(gone(out), np.nan, out)

    def month(self, name: str, m: np.ndarray) -> np.ndarray:
        """A month-by-month record, as coded, in each person's month number m."""
        out = np.full(len(m), -5.)
        for k in np.unique(m[np.isfinite(m)]).astype(int):
            y = 1980 + (k - 1) // 12
            out = np.where(m == k, self.code(f"{name}_{y}.{(k - 1) % 12 + 1:02d}", y), out)
        return out


def gone(v):
    """No answer. Only exactly these numbers are codes: a business may lose more than 5 dollars."""
    return np.isin(v, [-1, -2, -3, -4, -5])


def within(v, low, high):
    """Anything off the scale is missing."""
    return np.where((v >= low) & (v <= high), v, np.nan)


def either(one, zero):
    """1 where the first holds, else 0 where the second does, else missing."""
    return np.where(one, 1.0, np.where(zero, 0.0, np.nan))


def first(*v):
    """The first that is not missing."""
    out = v[0]
    for x in v[1:]:
        out = np.where(np.isnan(out), x, out)
    return out


def yes(*v):
    """1 if any says yes, 0 if none does and at least one was answered."""
    v = np.stack(v, 1)
    return either((v == 1).any(1), np.isfinite(v).any(1))


def pick(m, place):
    """From each person's list, the entry at their `place` (1 = first)."""
    i = np.nan_to_num(place, nan=0).astype(int) - 1
    ok = (i >= 0) & (i < m.shape[1])
    return np.where(ok, m[np.arange(len(m)), np.where(ok, i, 0)], np.nan)


def pick_range(ranges, middle):
    return pick(np.tile(middle, (len(ranges), 1)), ranges)


def marital(q, y, age):
    """Marital status in ten and in five groups. It exists from age 16 on; younger ones have never married."""
    status, short = q.code("CV_MARSTAT", y), q.code("CV_MARSTAT_COLLAPSED", y)
    young = (short == -4) & (age < 17)
    return np.where(young, 2, status), np.where(young, 0, short)


# ---- one round ----

def one_round(q: Raw, y: int, born: np.ndarray) -> pd.DataFrame:
    n, now = len(born), 1980 + (q("CV_INTERVIEW_CMONTH", y) - .5) / 12
    age = now - born
    price = to_2024(np.ones(n), np.nan_to_num(now, nan=y).astype(int))                      # 2024 dollars for a dollar on the day
    price_then = to_2024(1.0, [y - 1])[0]                                                   # and in the last calendar year
    d = {"pid": q.t.index.to_numpy(), "year": np.full(n, y), "when": now, "age": age}

    # work
    late = q.list("YEMP_RECOVERED.##", y) == 1
    job = lambda name: np.where(late, np.nan, q.list(name, y))
    flag, main = q.list("YEMP_CURFLAG.##", y, codes=True), q("CV_MAINJOB_FLG", y)
    on = flag == 1
    d["work"] = work = either(on.any(1), ~np.isin(flag, [-1, -2, -3]).any(1))
    idle = np.where(work == 0, 0.0, np.nan)
    main = np.where(on.any(1) & (pick(on * 1., main) != 1), on.argmax(1) + 1, main)          # the main job if it is current, else a current one
    of = lambda name: np.where(work == 1, pick(job(name), main), np.nan)
    hours = np.minimum(within(job("CV_HRS_PER_WEEK.##"), 0, 168), 100)
    unknown, hours = (on & np.isnan(hours)).any(1), np.where(on, np.nan_to_num(hours), 0).sum(1)
    d["hours"] = np.where(work == 1, np.where(unknown, np.nan, np.minimum(hours, 100)), idle)
    rate = [within(job(f"CV_HRLY_{k}.##") / 100 * price[:, None], 2, 500) for k in ("COMPENSATION", "PAY")]
    rate = np.where(on, first(*rate), np.nan)
    d["pay"] = first(pick(rate, main), *rate.T)
    d["tenure"] = np.minimum(of("CV_WKSWK_JOB_DLI.##") / 52.18, np.maximum(age - 12, 0))
    d["jobs"] = np.isfinite(q.list("YEMP_UID.##", y)).sum(1).astype(float)
    d["jobsat"] = (5 - within(of("YEMP-101200.##"), 1, 5)) / 4
    d["looking"] = looking(q, y, work)
    own = of("YEMP_SELFEMP.##")
    d["x_selfemp"] = first(own, idle) if y >= 2000 else np.full(n, np.nan)
    d["x_union"] = first(of("YEMP-101100.##"), np.where(own == 1, 0.0, idle))
    d["occupation"] = within(pick(job("YEMP_OCCODE-2002.##"), main), 1, 9899)               # when out of work: the last job

    # money
    wages = first(q("YINC-1700", y), pick_range(q("YINC-1800", y), MIDDLE))
    wages = np.where(q("YINC-1400", y) == 0, 0, np.where(np.isnan(wages) & (yes(q("YINC-1500", y), q("YINC-1600", y)) == 0), 0, wages))
    firm = np.where(q("YINC-2000", y) == 1, first(q("YINC-2100", y), pick_range(q("YINC-2200", y), np.r_[0, MIDDLE])), 0)
    d["earnings"] = np.maximum(wages + firm, 0) * price_then
    d["income"] = np.maximum(q("CV_INCOME_GROSS_YR|CV_INCOME_FAMILY", y), 0) * price_then
    d["wealth"] = q("CV_HH_NET_WORTH_P|CV_HH_NET_WORTH_Y", y) * price
    d["x_debt"] = either(d["wealth"] < 0, d["wealth"] >= 0)
    d["x_poor"] = np.minimum(q("CV_HH_POV_RATIO", y) / 100, 30)
    if y < 2010:
        d["x_welfare"] = first(yes(*[q(k, y) for k in HELP]), np.where(y >= 2004, 0.0, np.full(n, np.nan)))       # from 2004 people without any help skip these
    else:
        d["x_welfare"] = yes(q("YINC-6200A|YPRGA-1200~000004", y), q("YPRGA-1200~000006", y))

    # school
    lower = lambda a, b: np.where(np.isnan(a), b, np.where(b < a, b, a))                     # see the top of the file
    d["school"] = lower(within(q("CV_HGC_EVER_EDT", y), 0, 20), within(q("CV_HGC_EVER", y), 0, 20))      # 95 = ungraded
    d["degree"] = np.minimum(lower(q("CV_HIGHEST_DEGREE_EVER_EDT", y), q("CV_HIGHEST_DEGREE_EVER", y)), 6)
    s = q("CV_ENROLLSTAT", y)
    d["student"] = either(s >= 8, s < 8)

    # family and home
    status, short = marital(q, y, age)
    d["married"], d["divorced"], d["event_everwed"] = (either(k, short >= 0) for k in (short == 1, short == 3, short > 0))
    d["partner"] = partner = either(np.isin(status, [1, 3, 4, 5, 7, 9]), status > 0)
    child, birth = q.list("CV_CHILD_STATUS.##", y), 1980 + (q.list("CV_CHILD_BIRTH_MONTH.##", y) - .5) / 12
    alive = np.isin(child, [1, 3, 4, 5, 7])                                                  # 6 = listed by mistake, 2 = died
    d["kids"] = (alive | (child == 2)).sum(1).astype(float)
    last = np.where(alive, np.nan_to_num(birth, nan=-np.inf), -np.inf).max(1)
    d["youngest"] = np.where(np.isfinite(last), np.maximum(now - last, 0), np.nan)
    kin = q.list("HHI2_RELY.##|HHI_RELY.##".split("|")[y > 1997], y)
    d["household"] = np.minimum(q("CV_HH_SIZE", y), 20)
    d["athome"] = athome = either(np.isin(kin, PARENTS).any(1), np.isfinite(kin).any(1) | (d["household"] == 1))
    d["region"], d["urban"] = within(q("CV_CENSUS_REGION", y), 1, 4), within(q("CV_URBAN-RURAL", y), 0, 1)
    d["owner"] = owner(q, y, athome)
    d["x_moved"] = first(q("YHHI-3500", y), 1 - q("YHOU-1", y))                              # from 2015 on only half were asked the first
    spouse = first(q("YINC-2600", y), pick_range(q("YINC-2700", y), MIDDLE))
    spouse = np.where(yes(q("YINC-2400", y), q("YINC-2500", y)) == 0, 0, spouse)
    firm = np.where(q("YINC-2900", y) == 1, first(q("YINC-3000", y), pick_range(q("YINC-3100", y), np.r_[0, MIDDLE])), 0)
    d["x_spouse_earn"] = np.where(partner == 0, 0.0, np.maximum(spouse + firm, 0) * price_then)

    # health and wellbeing
    d["limits"] = yes(q("YHEA-1005", y), q("YHEA-1006", y))
    d["health"] = 6 - within(q("YHEA-100", y), 1, 5)
    nervous, calm, down, happy, dumps = (within(q(f"YSAQ-282{k}|YHEA-SAQ-282{k}", y), 1, 4) for k in "CDEFG")       # 1 all of the time ... 4 none
    score = nervous + down + dumps - 3 + 8 - calm - happy                                    # 0-15
    d["mood"] = 100 * score / 15 if y < 2017 else pick_range(score + 1, READ_OUT)
    d["happy"] = either(happy <= 2, happy > 2) if y < 2017 else np.full(n, np.nan)
    d["satisfaction"], d["own_satisfaction"] = within(q("YTEL-55|YTEL-70", y), 0, 10), within(q("YTEL-72", y), 0, 10)
    d["x_insured"], d["x_risk"] = q("YHEA-1910", y), within(q("YTEL-80", y), 0, 10)
    d["x_train"] = np.isfinite(q("TRAINING_UID.01", y)).astype(float)
    days, ever = within(q("YSAQ-361|YHEAB-361", y), 0, 31), q("YSAQ-360C|YHEAB-360C|YSAQ-359", y)
    never = (y >= 2013) & (q.code("YSAQ-360C|YHEAB-360C", y) == -4)                          # by then only asked of those who ever smoked
    d["x_smoke"] = either(days >= 30, (days < 30) | (ever == 0) | never)
    days, ever = within(q("YSAQ-365|YHEAB-365", y), 0, 31), q("YSAQ-364D|YHEAB-364D|YSAQ-363", y)
    d["x_drink"] = np.where(np.isnan(days) & (ever == 0), 0, days)
    d["x_church"] = np.minimum(within(q("YSAQ-282A|YHHI-SAQ-282A", y), 1, 8) - 1, 6)
    feet, inches = q("YHEA-2000|YHEA-2050|YSAQ-000A~000001|YSAQ-000A000001", y), q("YHEA-2100|YSAQ-000A~000002|YSAQ-000A000002", y)
    d["tall"], d["pounds"] = within(12 * feet + np.nan_to_num(inches), 48, 84), within(q("YHEA-2200|YHEA-2300|YSAQ-000B|YHEA-SAQ-000B", y), 70, 600)
    d["x_arrest"] = q("YSAQ-439" if y == 1997 else "YSAQ-441|YSAQF-441|YSAQ-439B", y)
    told = lambda *names: np.any([q(k, y) == 1 for k in names], axis=0).astype(float)        # 0 as far as told: only asked of those it may apply to
    d["jailed"] = told("YSAQ-443D|YSAQF-443D") if y >= 2003 else np.full(n, np.nan)
    d["pregnant"] = told("YSAQ-314C|YSAQ2-314C|YFER-SAQ2-314C|YSAQ-314|YSAQ2-314|YFER-SAQ2-314", "YSAQ-340C|YSAQ2-340C|YFER-SAQ2-340C|YSAQ-340|YSAQ2-340|YFER-SAQ2-340")
    d["x_expecting"] = told("YSAQ-315|YSAQ2-315|YFER-SAQ2-315", "YSAQ-342|YSAQ2-342|YFER-SAQ2-342")

    # what they expect
    for k, name in {**OWN_ANY, **OWN.get(y, {})}.items():
        d["own_" + k] = q(name, y) if name in YESNO else within(q(name, y), 0, 100) / 100
    if y >= 1998:
        d["own_move_in1"] = q("YLOC-1500|YHHI-LOC-1500", y)
    if y == 2000:
        s, a, b = d["own_student"], d["own_work_if_student"], d["own_work_if_not"]           # "if you are in school ..., if you are not ..."
        d["own_work"] = np.where(s == 0, 0, s * a) + np.where(s == 1, 0, (1 - s) * b)
        for k in ("own_firstwed", "own_firstwed_in1"):                                       # "get married" is clear only for these
            d[k] = np.where(d["event_everwed"] == 0, d[k], np.nan)
    d["own_together_inhalf"] = within(q("YSAQ2-298D21", y), 0, 10) / 10
    wait = within(q("YFER-5300C1", y), 0, 240) / np.where(q("YFER-5300C", y) == 1, 12, 1)
    d["own_nextchild_years"] = within(wait, 0, 30)
    if y == 2001:                                                                            # none = no; expects one but cannot say when = no answer
        d["own_newchild_yes"] = np.where(q("YFER-5300B", y) == 0, 0, either(wait <= 5, wait > 5))
    finish = np.nan_to_num(q.list("YSCH-7100.##~Y", y), nan=-np.inf).max(1) + .5 - now
    d["own_finish_years"] = np.maximum(within(finish, -1, 20), 0)
    d["x_wants_school"] = within(q("YSCH-3112B", y), 0, 20)
    d["x_wants_kids"] = d["kids"] + within(q("YFER-5300B|YFER-4863", y), 0, 12)
    return pd.DataFrame({**d, **spare(q, y, d)}).dropna(subset=["when"])


def spare(q, y, d) -> dict:
    """Inputs that only this survey has."""
    s = {"x_parent_degree": within(q("PC11-014", y), 0, 100) / 100,                          # 1997: a parent's chance that the child has a degree by 30
         "x_grades": within(q("YSCH-7300|YSCH-6800", y), 1, 8),                              # 1 below D ... 8 mostly A: high school, else 8th grade
         "x_maths": q("CV_PIAT_PERCENTILE_UPD|CV_PIAT_PERCENTILE_SCORE", y),
         "x_strain": within(q("YINC-7990", y), 1, 5),                                        # money: 1 comfortable ... 5 in over their head
         "x_optimism": q("YSAQ-354", y) - q("YSAQ-355", y) + q("YSAQ-356", y) - q("YSAQ-357", y),
         "x_mother_age": within(q("CV_BIO_MOM_AGE_YOUTH", y), 12, 50),
         "x_home_risk": q("FP_ADHRISKI", y) / 100, "x_trouble": q("FP_YYCRIMI|FP_YYCRIMI_DLI", y)}
    if 2002 <= y <= 2011:                                                                    # a steady partner, not living together
        still = np.stack([q(k, y) for k in ("YSAQ2-705", "YSAQ2-707", "YSAQ2-298D5A")], 1)   # the one from last time, or a new one
        s["x_dating"] = np.where(d["partner"] == 1, 0.0, either((still == 1).any(1), np.isfinite(still).any(1) | (q("YSAQ2-298D1", y) == 0)))
    trait = lambda k: within(q(f"YTEL-TIPIA~{k:06d}", y), 1, 7)
    for k, up, down in (("outgoing", 1, 6), ("agreeable", 7, 2), ("diligent", 3, 8), ("calm", 9, 4), ("open", 5, 10)):
        s["x_" + k] = (trait(up) + 8 - trait(down)) / 2
    return s


def looking(q, y, work):
    """1 has no job and looks for one."""
    if y in (1997, 2000, 2006):
        v = q("CV_ESR", y)
        v = either(np.isin(v, [3, 4]), np.isfinite(v))
    elif y < 2010:
        spell, looked = (q.list(k, y) for k in (("YEMP-119000.##", "YEMP-119300.##") if y >= 2002 else ("YEMP-116200.##", "YEMP-117900.##")))
        running = PLACES - (spell >= 1)[:, ::-1].argmax(1)                                   # weeks in each jobless spell; the last one is still running
        spell, looked = pick(spell, running), np.nan_to_num(pick(looked, running))
        v = either((looked > 0) & (looked >= .2 * spell * (y >= 2002)), spell >= 1)
    else:                                                                                    # past four weeks, or in every week of the spell
        v = either((q.list("YEMP-119410AA.##", y) == 1).any(1) | (q.list("YEMP-119410A.##", y) == 0).any(1), True)
    return np.where(work == 1, 0.0, np.where(work == 0, v, np.nan))


def owner(q, y, athome):
    """1 the person or partner owns all or part of the home. Those not asked stay missing, so that the known ones are not a special group."""
    def owns(name, codes):
        v = q(name, y)
        return either(np.isin(v, codes), np.isfinite(v))
    if y == 1997:                                                                            # only those on their own were asked
        return first(owns("YINC-14700", [1]), owns("YINC-13300", [1, 2]), either(False, athome == 1))
    if y in (2005, 2006):                                                                    # under 3% were asked, mostly people who had missed rounds
        return np.full(len(athome), np.nan)
    if y < 2010:
        same = either(np.isfinite(q("YHHI-AST-3301", y)), False)                             # still has the home and is asked about its mortgage
        return first(*[owns(k, [1, 2, 3]) for k in ("YAST-3310", "YHHI-AST-3310", "YHHI-AST-3305")],
                     owns("YAST-2520", [1, 2, 3, 4, 7]), owns("YAST-1600", [1, 2, 3, 4, 5]), same)
    same = either((q("YAST-DLIMORTGAGE|YHOU-DLIMORTGAGE", y) == 1) | (q("YAST-DLIOWN2|YHOU-DLIOWN2", y) == 1), False)
    away = np.isin(q("YHHI-4400", y), [5, 6, 7, 10, 11, 14]) | np.isin(q("YHHI-4400X", y), [4, 5, 6, 7, 9, 10])      # hotel, shelter, jail, hospital, dorm
    return first(owns("YAST-CH1|YHOU-CH1", [1, 2, 3, 4, 5]), same, either(False, away))


# ---- jobs over time ----

def spells(q: Raw, w: pd.DataFrame) -> pd.DataFrame:
    """One row per job and round: held from a to b, `full` = share of that time really worked, and the usual hours as told by then.

    A round's list holds the jobs since the last interview. For each, the survey counts the weeks really worked from its start to
    the interview, without unpaid gaps; how much that grew since the last interview says how full the job was in between.
    """
    rows = []
    for y in w.year.unique():
        def day(k):
            m = [q.list(f"YEMP_{k}DATE.##{'_' if y == 1997 else '~'}{u}", y) for u in "YM"]
            return m[0] + (first(within(m[1], 1, 12), np.full(m[1].shape, 6.5)) - .5) / 12
        t = dict(uid=q.list("YEMP_UID.##", y), begin=day("START"), end=day("STOP"), now=q.list("YEMP_CURFLAG.##", y), late=q.list("YEMP_RECOVERED.##", y) == 1,
                 hours=np.minimum(within(q.list("CV_HRS_PER_WEEK.##", y), 0, 168), 100), weeks=q.list("CV_WKSWK_JOB_DLI.##", y))
        t = pd.DataFrame({k: v.ravel() for k, v in t.items()}).assign(pid=np.repeat(q.t.index.to_numpy(), PLACES), year=y)
        rows.append(t[t.uid.notna()])
    j = pd.concat(rows).merge(w[["pid", "year", "when", "before", "since"]], on=["pid", "year"])
    twice = j.duplicated(["pid", "year", "uid"], keep=False)
    j.loc[twice, "uid"] = -np.arange(1., twice.sum() + 1)                                    # jobs that share a number cannot be followed
    j = j.sort_values(["pid", "uid", "year"], ignore_index=True)
    told = j.hours.where(~j.late).groupby([j.pid, j.uid], sort=False).ffill()                # what was known of the hours at the time
    weeks = j.weeks.where(~j.late)
    done = weeks.groupby([j.pid, j.uid], sort=False).shift()                                 # up to the last interview

    end = np.where(j.now == 1, j.when, np.minimum(j.end.fillna(j.when), j.when))
    begin = np.minimum(j.begin.fillna(j.before), end)
    a = np.maximum(begin, j.before.to_numpy())
    span, whole = np.maximum(end - a, 0), np.maximum(end - begin, 1 / 52.18)
    new = np.where(done.notna(), weeks - done, weeks * np.minimum(span / whole, 1)) / 52.18  # years worked in it since the last interview
    b = np.where(span < 1 / 12, a + np.clip(np.where(np.isnan(new), 1 / 52.18, new), 0, 1 / 12), end)       # dates have months only
    size = np.maximum(b - a, 1e-6)
    full = np.clip(np.where(np.isnan(new), 1, new / size), 0, 1 + 1 / 12 / size)             # above 1 when the months make the job look too short
    return j.assign(a=a, b=b, full=full, told=told)


def work_history(q: Raw, w: pd.DataFrame):
    """Hours worked last calendar year, share of weeks worked since the last interview (at the first one: in the last year), and the
    usual hours of all current jobs together, with those told earlier for the same job where a round has none."""
    j = spells(q, w)
    a, b, full, told = (j[c].to_numpy() for c in ("a", "b", "full", "told"))
    key, pid, year = pd.MultiIndex.from_frame(w[["pid", "year"]]), j.pid.to_numpy(), j.year.to_numpy()
    hours = np.full(len(w), np.nan)
    for y in w.year.unique():
        part = np.clip(np.minimum(b, y) - np.maximum(a, y - 1), 0, None) * full * (year <= y)
        use, h = part > 0, np.where(j.late & (y >= 2006), j.hours, told)
        t = pd.DataFrame({"h": part * 52.18 * h, "unknown": np.isnan(h)})[use].groupby(pid[use]).sum()
        here = (w.year == y).to_numpy()
        hours[here] = t.h.where(t.unknown == 0).reindex(w.pid[here]).fillna(np.inf).to_numpy()
        hours[here] = np.where(np.isfinite(hours[here]), hours[here], np.where(np.isin(w.pid[here], t.index), np.nan, 0))

    # months since the last interview, each filled by the jobs held in it
    low, high = np.maximum(a, j.since.to_numpy()) * 12, b * 12
    m0 = np.floor(low + 1e-9).astype(int)
    n = np.maximum(np.ceil(high - 1e-9).astype(int) - m0, 0)
    r = np.repeat(np.arange(len(j)), n)
    m = m0[r] + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    part = np.clip(np.minimum(high[r], m + 1) - np.maximum(low[r], m), 0, 1) * np.minimum(full[r], 1)
    busy = pd.Series(part).groupby([pid[r], year[r], m]).sum().clip(upper=1)                 # jobs within one month mostly follow each other
    busy = busy.groupby(level=[0, 1]).sum().reindex(key).fillna(0).to_numpy()
    usual = j[j.now == 1].groupby(["pid", "year"]).told.agg(["sum", "count", "size"]).reindex(key)
    return np.minimum(hours, 5200), np.clip(busy / np.maximum((w.when - w.since) * 12, 1), 0, 1), usual["sum"].where(usual["count"] == usual["size"]).to_numpy()


def occupation_rank(w: pd.DataFrame, folder: str) -> np.ndarray:
    """0-100: where the current or last occupation stands in pay, worked out for each round from open people in earlier rounds.
    Kept in a file, so that an exam uses open people only."""
    path, home = f"{OPEN}/nlsy97_occ.parquet", os.path.realpath(folder) == os.path.realpath(OPEN)
    assert home or os.path.exists(path), "load the open folder first: the table of occupations has to come from open people"
    if home:
        s = pd.DataFrame({"occ": w.occupation, "year": w.year, "p": np.log(w.pay)}).dropna()
        s["p"] -= s.groupby("year").p.transform("median")
        out = []
        for y in YEARS:
            t = s[s.year < y]
            if len(t) < 1000:
                continue
            t = t.assign(block=t.groupby(t.occ // 100).p.transform("mean")).groupby("occ").agg(n=("p", "size"), p=("p", "mean"), block=("block", "first"))
            t["p"] = (t.p * t.n + t.block * 20) / (t.n + 20)                                 # few people: lean on related occupations
            t = t.sort_values("p")
            out.append(pd.DataFrame({"year": y, "occ": t.index, "rank": 100 * (t.n.cumsum() - t.n / 2) / t.n.sum()}))
        rank = pd.concat(out, ignore_index=True) if out else pd.DataFrame({"year": [], "occ": [], "rank": []})
        rank.to_parquet(path, index=False)
    else:
        rank = pd.read_parquet(path)
    now = pd.DataFrame({"year": w.year, "occ": w.occupation.groupby(w.pid, sort=False).ffill()})
    return now.merge(rank, "left", ["year", "occ"])["rank"].to_numpy()


# ---- everything ----

def load(folder: str = OPEN) -> tuple[pd.DataFrame, pd.DataFrame]:
    q, y = Raw(folder), 1997
    grade = lambda who: first(*[within(q(f"CV_HGC_{k}_{who}", y), 0, 20) for k in ("BIO", "RES")])
    people = pd.DataFrame({
        "pid": q.t.index, "fam": q.t["fam" if "fam" in q.t else FAM].to_numpy(), "survey": "nlsy97",
        "woman": either(q("KEY!SEX", y) == 2, q("KEY!SEX", y) == 1), "born": q("KEY!BDATE_Y", y) + (q("KEY!BDATE_M", y) - .5) / 12,
        "mother_school": grade("MOM"), "father_school": grade("DAD"),
        "ability": within(q("ASVAB_MATH_VERBAL_SCORE_PCT", "XRND") / 1000, 0, 100), "ability_year": 1998.0,
        "both_parents": either(q("CV_YTH_REL_HH_CURRENT", y) == 1, q("CV_YTH_REL_HH_CURRENT", y) > 1),
        "siblings": sum(np.isin(q.list(k, y), SIBLINGS).sum(1) for k in ("HHI2_RELY.##", "NONHHI_RELATION.##")).astype(float),
        "abroad": either(q("CV_CITIZENSHIP", y) == 2, q("CV_CITIZENSHIP", y) == 1), "sample": q("CV_SAMPLE_TYPE", y)})
    people.loc[q("ASVAB_TEST_DATE~Y", "XRND") == 1997, "ability_year"] = 1997.0

    w = pd.concat([one_round(q, y, people.born.to_numpy()) for y in q.rounds()]).sort_values(["pid", "year"], ignore_index=True).copy()
    by = lambda c: w[c].groupby(w.pid, sort=False)
    last = by("when").shift()
    w["before"] = last.fillna(np.minimum(w.pid.map(people.set_index("pid").born) + 14, w.when - 1))      # the first list of jobs starts at age 14
    w["since"] = last.fillna(w.when - 1)
    w["hoursyear"], w["weeks"], usual = work_history(q, w)
    w["hours"] = np.where(w.work == 1, first(w.hours, np.minimum(usual, 100)), w.hours)
    for c in ("school", "degree", "event_everwed"):                                          # can only grow
        w[c] = by(c).cummax()

    w["x_occ_pay"] = occupation_rank(w, folder)
    w["x_bmi"] = within(703 * w.pounds / by("tall").ffill() ** 2, 12, 75)
    start = pd.Series(np.where(q("CV_HH_INCOME_SOURCE", y) == 1, np.maximum(q("CV_INCOME_GROSS_YR", y), 0), np.nan), q.t.index)
    w["x_parents_poor"] = to_2024(w.pid.map(start), np.full(len(w), 1996))
    wed = (w.married == 1) & (by("married").shift() != 1)                                    # first interview of each marriage
    w["x_marriages"] = np.maximum(wed.groupby(w.pid, sort=False).cumsum(), w.event_everwed.fillna(0))
    w["x_ever_div"] = ((by("divorced").cummax() == 1) | (w.x_marriages > 1)).astype(float)
    day = pd.Series(np.where(wed, np.where(by("married").shift() == 0, (w.when + last) / 2, w.when), np.nan)).groupby(w.pid, sort=False).ffill()
    w["x_years_wed"] = np.where(w.married == 1, w.when - day, np.where(w.married == 0, 0.0, np.nan))
    for c, e in (("x_arrest", "event_arrested"), ("jailed", "event_jailed"), ("pregnant", "event_pregnant")):
        w[e] = w[c].fillna(0).groupby(w.pid, sort=False).cumsum().where(w[c].notna().groupby(w.pid, sort=False).cummax())        # times so far

    w = w[[c for c in w if c in panel.WAVES or c.startswith(("x_", "own_", "event_"))]].dropna(axis=1, how="all")
    check(people, w)
    return people, w


def truth(folder: str = OPEN) -> pd.DataFrame:
    """What was the case exactly 60 months after each interview: one row per person and round.

    newchild   a child was born within the 60 months
    firstwed   married within the 60 months; only for people who had never married
    married    married in that month; separated counts as not
    student    in school or college in that month
    work20     more than 20 hours of work, or in the armed forces, in the week of the 15th of that month
    anywork    any work in that week

    From dated records, so it also holds for people who missed interviews and came back. Missing where no interview reaches that
    month, even if the event is already known to have happened: otherwise yes would be known more often than no.
    """
    q = Raw(folder, dated=True)
    born = q("KEY!BDATE_Y", 1997) + (q("KEY!BDATE_M", 1997) - .5) / 12
    met = {y: q("CV_INTERVIEW_CMONTH", y) for y in q.rounds()}
    children = {y: np.where(np.isin(q.list("CV_CHILD_STATUS.##", y), [1, 2, 3, 4, 5, 7]), np.nan_to_num(q.list("CV_CHILD_BIRTH_MONTH.##", y)), np.nan)
                for y in met}                                                                # months of birth, 0 = not known
    n = month_no(YEARS[-1] + 2, 1)
    wed = np.stack([q.month("MAR_STATUS", np.full(len(born), k)) for k in range(1, n)], 1) >= 2       # ever married, month by month
    wed = np.where(wed.any(1), wed.argmax(1) + 1, np.inf)
    out = []
    for y, m in met.items():
        then = m + AHEAD
        # children: from the first list made after that month, or in it if there is no later one. Born in the month of the interview: only if not on its list
        child = np.full(len(m), np.nan)
        for z in [z for z in met if z > y][::-1]:
            c = children[z]
            new = ((c > m[:, None]) & (c <= then[:, None])).sum(1) + (c == m[:, None]).sum(1) - (children[y] == m[:, None]).sum(1)
            undated = (c == 0).sum(1) > (children[y] == 0).sum(1)
            child = np.where((met[z] > then) | ((met[z] == then) & np.isnan(child)), either(new > 0, ~undated), child)
        status, college, school = (q.month(k, then) for k in ("MAR_STATUS", "SCH_COLLEGE_STATUS", "SCH_STATUS"))
        known, never = status >= 0, marital(q, y, 1980 + (m - .5) / 12 - born)[1] == 0
        hours, job = week(q, then)
        out.append(pd.DataFrame({
            "pid": q.t.index, "year": y, "newchild": child, "firstwed": np.where(known & never & (wed >= m), wed <= then, np.nan),
            "married": either(status == 2, known),
            "student": either(np.isin(college, [2, 3, 4]) | np.isin(school, [2, 4]), (college >= 1) | (school >= 1)),
            "work20": either((hours > 20) | (job == 6), (hours >= 0) & (job > 0) | np.isin(job, [1, 2, 4, 5])),       # without a job there are no hours on record
            "anywork": either(job >= 6, np.isin(job, [1, 2, 4, 5]))})[np.isfinite(m)])
    return pd.concat(out).sort_values(["pid", "year"], ignore_index=True)


def week(q: Raw, m: np.ndarray):
    """Hours and job status, as coded, in the week of the 15th of month m, or, if the last interview came just before, in the last week it
    covers in that month. The status says which weeks are covered; hours are also blank in weeks without a job."""
    hours, job = np.full((2, len(m)), -5.)
    for k in np.unique(m[np.isfinite(m)]).astype(int):
        h, s = np.full((2, len(m)), -4.)
        for day in (15, 8, 1):
            y, no = week_no(k, day)
            h, s = (np.where(s == -4, q.code(f"{name}_{y}.{no:02d}", y), v) for name, v in (("EMP_HOURS", h), ("EMP_STATUS", s)))
        hours, job = np.where(m == k, h, hours), np.where(m == k, s, job)
    return hours, job


def fieldwork(folder: str = OPEN) -> pd.DataFrame:
    """Who was met in each round, and the weight that makes the round stand for the country."""
    q = Raw(folder)
    return pd.concat([pd.DataFrame({"pid": q.t.index, "year": y, "met": np.isfinite(q("CV_INTERVIEW_CMONTH", y)), "weight": q("SAMPLING_WEIGHT_CC", y) / 100})
                      for y in q.rounds()], ignore_index=True)


if __name__ == "__main__" and sys.argv[1:2] == ["want"]:
    t = want(*sys.argv[2:3])
    print(len(t), "columns,", int(t.role.isin(ARRAYS.values()).sum()), "of them dated records;", int(t.keep.sum()), "to keep as facts of the first interview")


# CHECKED on 25 December 2026, open people, weighted, at exact ages. Published figures: Bureau of Labor Statistics releases on this survey
# (2014 to 2026), its articles on young parents and on men out of work, the National Center for Family & Marriage Research (FP-11-08),
# the Stanford Center on Longevity (homes).
#                                    ours  published                                     ours  published
#   married at 29 / 33               39.5 / 48.3   40 / 50 *      men at work at 25 / 30           81.3 / 82.5   82 / 84
#   cohabiting at 29 / 33            20.1 / 17.2   20 / 17        weeks worked, 18-23 / 24-29 / 30-38   68 / 77 / 78   70 / 78 / 79
#   bachelor or more at 27 / 29 / 31 28 / 30 / 32  28 / 30 / 32   in college at 19 / 20 / 22       44 / 41 / 28   45 / 42 / 27
#   a child by 25, women / men       43.0 / 28.1   41.3 / 26.9    owns the home at 30              34.9           35
#   married ever by 25               29.6          26 **          fair or poor health in 2001      5.9            6
#   full-time weekly pay, men 33-39  1,091 dollars of 2018        health limits work at 27         6.8            7
#                                    (national, 35-44: 1,085-1,098)
#   *  with separated people, as BLS counts: 39.2 / 49.8 from the monthly record
#   ** the survey's own monthly record gives 28.8; status at the interview and in the record agree in 99.9%
# Rebuilt weeks per job and year against the survey's own count (1998-2004): within 3 weeks in 95-98% of jobs. Share of weeks worked against
# the weekly record: correlation .95-.99, 1 point lower. Children: same count in 99.6-100%. truth() against interviews held in the same
# month: married 100%, firstwed 100%, newchild 98.5%, student 98%, anywork 97%, work20 93.5%.
