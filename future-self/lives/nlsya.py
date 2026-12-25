"""NLSY79 Child and Young Adult, official files: the children of the NLSY79 women, met from the age of 15 on in 14 rounds from 1994 to 2020, as the
shared tables of panel.py.

    load(folder)       (people, waves) from nlsya_open.parquet; two things about the mothers come from nlsy79_open.parquet in the same folder
    truth(folder)      what was so exactly 60 months after each interview, from dated records
    fieldwork(folder)  one row per person and round: met or not, and the weight

ASK says which question feeds which column, CHILD the same for the file of the children before 15. wantya.csv lists what the keeper extracted. The file
may end with any round; if it lacks a column of a round up to its last one, loading stops and names the column.

Known at the interview: every value is taken from its own round's file, or from childhood. Answers that a round skipped because nothing had changed
are carried forward. Not used: race, cross-round summaries, and the survey's own figures for years of school and highest degree (HGC, HSTDEGREE; equal
to ours in 84-93% and 97-98%). Names, units and definitions are those of nlsy79.py. Where this survey differs:

work        a regular job on the round's list held on the day of the interview, or active service. Odd jobs (babysitting, mowing lawns) were on the
            list until 2000. They are left out where they can be told apart, 1994-98; in 2000 they add some 8 points at 15 to 17
hours       all jobs held; more than 100 a week is set to 100. Soldiers are not asked: missing
pay         job with the most hours, with overtime, tips and commissions: see pay_per_hour. Since 2014 people who work for themselves are asked for
            their profit instead and have no pay. Since 2016 the highest 2% are replaced by their average
hoursyear, weeks   rebuilt from the list of jobs, civilian work only. From 2016 on nobody is asked about unpaid breaks: about 2% more hours
looking     1994-98 only: did anything to find work in the past four weeks
income      told, taken from the mother or added up: see ways_to_income. The total was asked in 2000-14 only, of people with relatives at home
student     regular school or college; training for a trade does not count
school      until 2012 grades, since 2014 steps such as "some college": see schooling
partner     married or living as a partner. Until 2014 the question named someone of the opposite sex, since 2016 "a marriage-like relationship"
kids        the count at the first interview and those born since. In 1-2% of interviews the list of children knows of one more; not used
owner       the person or spouse owns the home; not asked = someone else's home
limits      until 2012. Since 2014 another question, to which more than twice as many say yes
mood        the seven CES-D questions of the NLSY79 with the same answers to choose from in all rounds. In 2000 and 2002 only for people not met in the
            round before; from 2012 on only for those under 25 and those due for the longer health questions (in 2012 from 29 on, in 2014 at 29, 30, 40)
happy       since 2010, with mood: happy most or all of the time in the past week. In nlsy97.py it is the past month, and 5 points fewer
x_welfare   food stamps, welfare or SSI last year; in 2018 and 2020 at present, and without those of a spouse
x_arrest    convicted since the last interview (at the first: ever), or in jail. Arrests are not asked
x_trouble   damaged something, took something, hurt someone in the past year; from 2002 on asked only before 18
x_dating    goes out with one person only, a weaker word than the steady partner of nlsy97.py: 10 to 15 points more
own_wed2    chance of marrying within two years, 2008-20, from people who do not live with a partner; own_partner_in2 the same for living together
Not there: wealth, satisfaction with life (asked of all only once), country of birth, an aptitude test. School tests from before 15 are x_maths,
x_reading and x_words. Amounts at the top are averages of the top 2% (NLS hides the real ones) and are left as they are.
"""
from __future__ import annotations
import os
import re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from . import nlsy79
from .nlsy79 import date, flag, full_year, money, pick
from .panel import check

OPEN = "/home/user/lifework/data/open"
ROUNDS = [*range(1994, 2021, 2)]
PID, MOTHER = "C0000100", "C0000200"

# {} = the year in two or four digits, # = number of the job, person, child, partner or gap, ~ = "_" in 1994 and 1996, @ = only these years.
# From the file of the children, by round: facts of birth, the mother and the home before 15, tests, and who was met as a young adult.
CHILD = {
    "met": "YAINTV{}", "woman": "CSEX", "born_m": "CMOB", "born_y": "CYRB", "order": "BTHORDR", "mother_age": "MAGEBIR",
    "mother": "HGCDOI{}", "father_home": "DADHM{}", "husband": "HGCSPS{}", "home_kids": "NRSKID{}",
    "maths": "MATHP{}", "reading": "RECOGP{}", "words": "PPVTP{}", "home_score": "HOMEP{}", "behaviour": "BPIP{}",
}
# What the young adults said themselves
ASK = {
    # when, and the weight
    "month": "Q-1C~M SYMBOL!CURDATE~M CURDATE~M", "year": "Q-1C~Y SYMBOL!CURDATE~Y CURDATE~Y", "weight": "YA{}WEIGHT_REVISED YA{}WEIGHT",
    # work
    "military": "MILITARY{}", "job": "JOB-HISTORY_UID.#", "job_now": "JOB-HISTORY_CURRFLAG.#", "odd": "QES-56L.#",
    "job_y": "JOB-HISTORY_START-DATE.#~Y", "job_m": "JOB-HISTORY_START-DATE.#~M",
    "job_end_y": "JOB-HISTORY_STOP-DATE.#~Y", "job_end_m": "JOB-HISTORY_STOP-DATE.#~M",
    "off_y": "QES-30.#.#~Y", "off_m": "QES-30.#.#~M", "off_end_y": "QES-31.#.#~Y", "off_end_m": "QES-31.#.#~M", "off_weeks": "QES-6A.#",
    "hours": "QES-52D.# QES-52A.# Q7-28.#", "class": "QES-56C.# QES-56B.#", "liking": "QES-89.#", "covered": "QES-88B.#", "member": "QES-88A.#",
    "occ_main": "CPSOCC90 CPSOCC90.01", "occ_job": "OCC90-J# OCC90.# OCC2000.#", "looked": "Q6-60 Q6-60.# Q6BCK-60 Q6-53 Q6-53.#",
    # pay: each way of telling it has its own question; since 2016 one amount in the unit the person chose, and extra pay apart
    "rate": "QES-71I.# QES-71J.# QES-71P.#", "extra": "QES-71B.#", "extra_unit": "QES-71X.# QES-71X-A.#", "extra_hours": "QES-72G.# QES-72H.#",
    "extra_1": "QES-71XBB.#", "extra_2": "QES-71XF.#", "extra_3": "QES-71XC.#", "extra_5": "QES-71XD.#", "extra_6": "QES-71XE.#", "extra_7": "QES-71XG.#",
    "week_all": "QES-73BA.# QES-73B.#", "a_week": "QES-74E.# QES-74D.# QES-74K.#", "two_weeks": "QES-75Z.# QES-75Y.# QES-76F.#",
    "a_month": "QES-74V.# QES-74U.# QES-75B.#", "a_year": "QES-75K.# QES-75J.#", "a_year_guess": "QES-75Q.# QES-75V.#",
    "unit": "QES-71A.#", "told": "QES-71IA.# QES-71P-A.#", "told_extra": "QES-71XBBA.# QES-72C-A.#",
    # money of last year
    "wages": "Q15-5-TOP Q15-5@1994-1998", "wages_band": "Q15-5-A", "army": "Q15-3@1994-1998", "firm": "Q15-9-TOP Q15-9",
    "sp_wages": "Q15-18-TOP Q15-18", "sp_army": "Q15-16@1994-1998", "sp_firm": "Q15-24-TOP Q15-24",
    "total": "Q15-141-TOP Q15-141", "total_band": "Q15-142", "cash": "Q15A-3 Q15A-3.1 Q15-RECIP1~000001",
    "stamps": "Q15F-3 Q15F-3.1 Q15-RECIP1~000002", "welfare": "Q15W-3 Q15W-3.1 Q15-RECIP1~000003", "jobless": "Q15U-3",
    "cash_paid": "Q15A-5A", "cash_time": "Q15A-4A", "stamps_paid": "Q15F-5A", "stamps_time": "Q15F-4A", "welfare_paid": "Q15W-5A", "welfare_time": "Q15W-4A",
    "jobless_paid": "Q15U-5A", "jobless_time": "Q15U-4A", "sp_jobless_paid": "Q15S-5A", "sp_jobless_time": "Q15S-4A",
    "support": "Q15-33I", "sp_support": "Q15-33M", "other": "Q15-70", "strain": "Q15-144",
    # school
    "enrolled": "SCHOOL{}", "attended": "Q4-5C", "grade": "Q4-19", "level": "Q4-19AAA", "grade_now": "Q4-2", "grade_ever": "Q4-18A", "hgc": "HGC{}",
    "diploma": "Q4-28", "which": "Q4-29", "degree": "Q4-63", "degrees": "Q4-64C~#", "marks": "Q4-34",
    "left_y": "Q4-6A~Y", "left_m": "Q4-6A~M", "begun_y": "Q4-26~Y", "begun_m": "Q4-26~M", "college_y": "Q4-57~Y", "college_m": "Q4-57~M",
    "break_y": "Q4-11~Y", "break_m": "Q4-11~M", "back_y": "Q4-12~Y", "back_m": "Q4-12~M",
    # family. 1994-98: the present, the latest, the one before and the first partner; from 2000 the partner of the last interview, then everyone since
    "marital": "MARSTAT{}", "cohabits": "COHAB{}", "dating": "Q3-50 Q3-50A",
    "now_y": "Q3-6~Y", "now_m": "Q3-6~M", "now_as_wed": "Q3-8", "now_wed_y": "Q3-10~Y", "now_wed_m": "Q3-10~M",
    "last_y": "Q3-17~Y Q3-17A~Y", "last_m": "Q3-17~M Q3-17A~M", "last_as_wed": "Q3-19", "last_wed_y": "Q3-21~Y", "last_wed_m": "Q3-21~M",
    "last_end_y": "Q3-26~Y", "last_end_m": "Q3-26~M", "prev_y": "Q3-28~Y", "prev_m": "Q3-28~M", "prev_as_wed": "Q3-30",
    "prev_wed_y": "Q3-32~Y", "prev_wed_m": "Q3-32~M", "prev_end_y": "Q3-37~Y", "prev_end_m": "Q3-37~M",
    "first_y": "Q3-39~Y", "first_m": "Q3-39~M", "first_as_wed": "Q3-41", "first_end_y": "Q3-48~Y", "first_end_m": "Q3-48~M",
    "old_wed": "Q3-1M", "old_wed_y": "Q3-1N~Y", "old_wed_m": "Q3-1N~M", "old_end_y": "Q3-1P~Y", "old_end_m": "Q3-1P~M",
    "old_back_y": "Q3-1T~Y", "old_back_m": "Q3-1T~M", "new_y": "Q3-6.#~Y", "new_m": "Q3-6.#~M", "new_as_wed": "Q3-8.# Q3-8A.#", "new_wed": "Q3-9.#",
    "new_wed_y": "Q3-10.#~Y", "new_wed_m": "Q3-10.#~M", "new_end_y": "Q3-15.#~Y", "new_end_m": "Q3-15.#~M",
    # children
    "kids_first": "Q12-27B", "kids_new": "Q12-22BA", "kid": "KIDSHHI.ID# KIDSINHH_ID.#", "kid_age": "KIDSHHI.AGE# KIDSINHH_AGE.#",
    "begin_y": "Q12F-77.#~Y", "begin_m": "Q12F-77.#~M", "early": "Q12-106A.#", "early_weeks": "Q12-106B.#", "pregnant": "Q12-171",
    # home
    "place": "RESTYPE{}", "member_of": "HHI_FIN_RELC# HHIRELC# HHI_RELCODE.# HHI_FIN_RELCODE.#", "owner": "Q15-117",
    "region": "REGION{}", "urban": "URBAN-RURAL_REV URBAN-RURAL",
    "father": "Q2-34", "always_here": "Q2-8 Q2-4B1", "here_y": "Q2-9~Y Q2-4B~Y", "here_m": "Q2-9~M Q2-4B~M", "addresses": "Q2-3", "moved": "MIGR-1",
    # health and habits
    "health": "Q14-10G", "limits": "Q14-1A Q14-1B", "blue": "Q16-6A Q16-6B Q16-6C Q16-6D Q16-6E Q16-6F Q16-6G", "happy": "Q16-6EA",
    "feet": "Q14-20", "inches": "Q14-20A", "pounds": "Q14-21", "insured": "Q14-22 Q14-22A", "medicaid": "Q14-24",
    "smoked": "YASR-19A YASR-19C@1994-1998", "last_smoke": "YASR-21", "smokes": "YASR-22", "days_drank": "YASR-6D", "drinks": "YASR-7",
    "church": "Q2-43", "convicted": "YASR-62A", "trained": "Q11-1B Q11-1C",
    "act": "YASR-61E YASR-61F YASR-61G YASR-61I", "act_young": "YASR-60F YASR-60E YASR-60C",
    # attitudes
    "control": "Q16-5A Q16-5B Q16-5C Q16-5D Q16-5E Q16-5F Q16-5G", "daring": "Q16-5I-A Q16-5I-B Q16-5I-C Q16-5I-D Q16-5I-E Q16-5I-F",
    "bet": "JOB_RISK-#", "trait": "Q16-9~#",
    "esteem": "Q16-5H-A Q16-5H-B Q16-5H-C Q16-5H-D Q16-5H-E Q16-5H-F Q16-5H-G Q16-5H-H Q16-5H-I Q16-5H-J",
    # what they said about their own future
    "f_kids_any": "Q12-172", "f_kids": "Q12-174", "f_kid_m": "Q12-175A", "f_kid_y": "Q12-175B", "f_kid_wait": "Q12-175AA", "f_kid_unit": "Q12-175BB",
    "f_wed": "Q3-56CA", "f_wed_in2": "Q3-56CB", "f_live": "Q3-56BA", "f_live_in2": "Q3-56BB",
    "f_wed_ever": "Q3-53@1994-1998 Q3-57@1994-1998 Q3-68", "f_wed_age": "Q3-54A@1994-1998 Q3-69A",
    "f_grade": "Q4-76", "f_seek": "Q6-89A", "f_promoted": "QES-PROMOPOS53.#",
}
MIDDLE = {1: 2500, 2: 7500, 3: 17500, 4: 37500, 5: 75000, 6: 175000, 7: 300000}      # who would not name an amount chose a range
# Schooling since 2014 is told in 14 steps: the least and the most years each can stand for
STEPS = {1: (8, 8), 2: (8, 11), 3: (12, 12), 4: (12, 13), 5: (12, 14), 6: (12, 15), 7: (14, 15), 8: (16, 17), 9: (16, 18), 10: (17, 19),
         11: (18, 20), 12: (20, 20), 13: (16, 19), 14: (19, 20)}
# The ways to know household income, the one to prefer first (see ways_to_income). event_income_way keeps the number of the one used, only to decide
# what can be scored. The mother comes first: she answers in every round, also in 2016-20, and her answers fit each other better over the years
# (figures four to six years apart correlate .78, the young adults' own .63).
ORDER = ("mother", "told", "band", "parts")
WAYS = {"told": 1, "mother": 2, "band": 3, "parts": 4}


def table() -> pd.DataFrame:
    """The columns that CHILD and ASK name, among those the keeper was given (wantya.csv) and the dates of the interviews, which it adds itself:
    rnum, qname, role, year (0 for facts of birth), order of preference and number of the job, child ..."""
    book = pd.read_parquet(f"{OPEN}/cdbya.parquet", columns=["rnum", "qname", "year"])
    given = pd.read_csv(f"{OPEN}/wantya.csv", usecols=["rnum"], dtype=str).rnum
    book = book[book.rnum.isin(given) | book.qname.str.fullmatch(r"YAINTV\d{4}|(SYMBOL!)?CURDATE~[MY]|Q-1C_[MY]")]
    year, out = pd.to_numeric(book.year, errors="coerce").fillna(0).astype(int), []
    for letter, asked in (("C", CHILD), ("Y", ASK)):
        mine = book[book.rnum.str.startswith(letter)]
        for role, line in asked.items():
            for rank, ask in enumerate(line.split()):
                name, _, span = ask.partition("@")
                first, last = (int(v) for v in span.split("-")) if span else (0, 9999)
                rx = re.escape(name).replace(re.escape("#"), r"0*(\d+)").replace(re.escape("{}"), r"(?:19|20)?\d\d").replace(re.escape("~"), "[_~]")
                hit = mine.qname.str.extract(f"^{rx}$" if "#" in name else f"^({rx})$").dropna()
                hit = hit[year[hit.index].between(first, last)]
                slot = sum(hit[k].astype(int) * 100 ** (hit.shape[1] - 1 - k) for k in hit) if "#" in name else 0
                out.append(pd.DataFrame({"rnum": mine.rnum[hit.index], "qname": mine.qname[hit.index], "year": year[hit.index],
                                         "role": role, "rank": rank, "slot": slot}))
    return pd.concat(out, ignore_index=True).sort_values(["role", "year", "rank", "slot"], kind="stable")


class Round:
    """The answers of one round, of the people it met as young adults and nobody else. No answer: -1 refused, -2 not known, -3 not valid, -7 not asked."""

    def __init__(self, raw: pd.DataFrame, at: dict):
        self.raw, self.at = raw, at

    def one(self, role: str) -> pd.Series:
        """The first real answer among the questions of this role."""
        v = pd.Series(np.nan, self.raw.index)
        for c, _ in self.at.get(role, []):
            v = v.fillna(self.raw[c].where(self.raw[c] >= 0))
        return v

    def many(self, role: str) -> pd.DataFrame:
        """One column per job, member, child ..."""
        d = {}
        for c, slot in self.at.get(role, []):
            v = self.raw[c].where(self.raw[c] >= 0).astype(float)
            d[slot] = d[slot].fillna(v) if slot in d else v
        return pd.DataFrame(d, index=self.raw.index)

    def each(self, role: str) -> pd.DataFrame:
        """One column per question, in the order of ASK."""
        return pd.DataFrame({k: self.raw[c].where(self.raw[c] >= 0).astype(float) for k, (c, _) in enumerate(self.at.get(role, []))}, index=self.raw.index)

    def amount(self, role: str) -> pd.Series:
        """0 where the question did not apply (-7), missing where it was refused or not known. Losses become 0."""
        got = self.at.get(role)
        if not got:
            return pd.Series(0.0, self.raw.index)
        v = self.raw[got[0][0]].astype(float)
        for c, _ in got[1:]:
            v = v.where(v != -7, self.raw[c])
        return v.mask(v.isin([-1, -2, -3])).clip(lower=0)


class Answers:
    """The columns of one extract, by role and round. Stops if the file lacks a column of any round up to the last one it holds."""

    def __init__(self, folder: str):
        path = f"{folder}/nlsya_open.parquet"
        t, there = table(), set(pq.read_schema(path).names)
        self.rounds = sorted(y for y in t.year[t.role == "met"] if y <= t.year[t.rnum.isin(there)].max())
        t = t[t.year <= self.rounds[-1]]
        lacks = [k for k in (PID, MOTHER, "fam") if k not in there] + [f"{r.rnum} {r.qname} ({r.year})" for r in t[~t.rnum.isin(there)].itertuples()]
        if lacks:
            raise KeyError(f"{path} has columns of {self.rounds[-1]} but lacks {len(lacks)} that the rounds up to then need: " + ", ".join(lacks[:20]))
        self.raw = pd.read_parquet(path, columns=[PID, MOTHER, "fam", *dict.fromkeys(t.rnum)]).set_index(PID)
        self.at = {k: list(zip(g.rnum, g.slot)) for k, g in t.groupby(["role", "year"], sort=False)}
        met = pd.DataFrame({y: self.raw[self.at["met", y][0][0]] == 1 for y in self.rounds})
        self.met, self.first = met, met.idxmax(axis=1).where(met.any(axis=1))      # first round as a young adult

    def round(self, y: int) -> Round:
        return Round(self.raw[self.met[y]], {role: v for (role, year), v in self.at.items() if year == y})

    def birth(self, role: str) -> pd.Series:
        """A fact of birth."""
        v = self.raw[self.at[role, 0][0][0]].astype(float)
        return v.where(v >= 0)

    def child(self, role: str) -> pd.Series:
        """The last answer from childhood or adolescence that was there by the first interview as a young adult."""
        v = pd.Series(np.nan, self.raw.index)
        for (r, y), got in sorted(self.at.items(), key=lambda k: k[0][1]):
            if r == role:
                for c, _ in got:
                    v = v.mask((self.raw[c] >= 0) & (y <= self.first), self.raw[c])
        return v


def mothers(folder: str, last: int) -> tuple[pd.DataFrame, pd.Series]:
    """From the mothers' own file, for two things only: the income of her household by interview, as nlsy79.py takes it, and whether she belongs to the
    nationally representative part of the sample. Stops if a round up to `last`, the children's last one, is not there."""
    path = f"{folder}/nlsy79_open.parquet"
    t = nlsy79.table(pd.read_csv(f"{OPEN}/want79.csv", dtype=str))
    t = t[t.role.isin(["month", "year", "money_year", "income", "cross"])]
    there = t.rnum.isin(pq.read_schema(path).names)
    if not (there | (t.year > last)).all():
        raise KeyError(f"{path} lacks the mothers' answers of {sorted(set(t.year[~there & (t.year <= last)]))}, but the children were met until {last}")
    t = t[there]
    raw = pd.read_parquet(path, columns=["R0000100", *t.rnum]).set_index("R0000100")
    r = {y: Round(raw, {role: list(zip(k.rnum, k.slot)) for role, k in g.groupby("role", sort=False)}) for y, g in t.groupby("year")}
    out = []
    for y in nlsy79.ROUNDS:
        if y in r and "month" in r[y].at:
            g, said = r[y].one, full_year(r[y].one("year"))
            before = g("money_year").where(lambda v: v > 1970).fillna(y - 1)
            income = money(g("income"), before)
            top = nlsy79.TOP_LATER["use"] if y > 2016 and income.max() > nlsy79.TOP_LATER["over"] else nlsy79.TOP_INCOME.get(y)
            out.append(pd.DataFrame({"mother": raw.index, "seen": date(said.where(said.between(y - 1, y + 2), y), g("month")).to_numpy(),
                                     "income": income.clip(upper=top).to_numpy()})[(raw[r[y].at["month"][0][0]] != -5).to_numpy()])
    return pd.concat(out).dropna().sort_values("seen", ignore_index=True), r[1979].one("cross") > 0


def dollars(v, most: float):
    """Some amounts were typed in dollars and some in cents, and twice the codebook is wrong about which. If the middle one is above `most`, which is
    half way between what is usual in dollars and the same in cents, they are cents."""
    middle = v.stack().median() if isinstance(v, pd.DataFrame) else v[v > 0].median()
    return v / 100 if middle > most else v


def pay_per_hour(r: Round, y: int, hours: pd.DataFrame) -> pd.DataFrame:
    """Usual pay per hour of each job with overtime, tips and commissions, in dollars of the day.

    Until 2014 people paid by the hour told their rate and any extra pay apart, the others one amount with everything in it. Since 2016 all tell one
    amount without extra pay, in the unit they choose, and extra pay in a unit of its own; the hours at an extra rate are no longer asked. Done to the
    answers of 2010-14, that changes the pay of one person in nine, of most of them by less than a fifth.
    """
    m = lambda role: r.many(role).reindex(columns=hours.columns)
    late, unit, extra_unit, h = y >= 2016, m("unit"), m("extra_unit"), hours.where(hours > 0)
    times = {1: h, 2: (h / 8).clip(1, 5), 3: 1, 4: 1 / 2, 5: 12 / 52, 6: 1 / 52, 7: 1, 8: 24 / 52}      # in a week. 7 = other, taken as a week's
    most = {2: 700, 3: 1800, 4: 3700, 5: 7500, 6: 110_000, 8: 3700}
    week = dollars(m("told").where(unit == 1) if late else m("rate"), 90) * h
    if late:
        for u in most:
            week = week.fillna(dollars(m("told").where(unit == u), most[u]) * times[u])
    extra = pd.DataFrame(0., h.index, h.columns)
    for u, top in ((1, 70), (2, 250), (3, 550), (4, 1100), (5, 1500), (6, 13_000), (7, 550), (8, 1100)):
        v = dollars(m("told_extra").where(extra_unit == u) if late else m(f"extra_{u}"), top)
        if u == 1:                                                     # hours at that rate, if not told: the medians of 2000-14
            v = v * m("extra_hours").fillna((.75 * h).where(v < .7 * week / h, h.clip(upper=7)))
        extra = extra.where(extra_unit != u, v * (1 if u == 1 else times[u]))
    extra = extra.where(m("extra") == 1, 0)
    if late:
        return (week + extra.fillna(0)) / h
    week = week + extra
    for role, u in (("week_all", 3), ("a_week", 3), ("two_weeks", 4), ("a_month", 5), ("a_year", 6), ("a_year_guess", 6)):
        week = week.fillna(dollars(m(role), most[u]) * times[u])
    return week / h


def job_list(r: Round, y: int, when: pd.Series) -> dict:
    """The round's list of jobs since the last interview, one column per job. Odd jobs were listed until 1998 and are left out, as later rounds do."""
    listed = r.many("job").notna()
    fit = lambda d: d.reindex(columns=listed.columns)
    listed &= ~fit(r.many("odd")).eq(2)
    held = fit(r.many("job_now")).eq(1) & listed
    hours = fit(r.many("hours")).where(lambda v: v <= 168)
    start, end = (fit(date(r.many(k + "_y"), r.many(k + "_m"))) for k in ("job", "job_end"))
    start = start.where(start.le(when + .1, axis=0))
    lost = fit(r.many("off_weeks"))                                     # weeks without pay since the last interview, from 2000 to 2014
    if y < 2000:
        gone = date(r.many("off_end_y"), r.many("off_end_m")) - date(r.many("off_y"), r.many("off_m"))
        gone.columns = gone.columns // 100
        lost = fit(gone.clip(lower=0).T.groupby(level=0).sum(min_count=1).T * 52.18) if len(gone.columns) else lost
    return dict(listed=listed, held=held, hours=hours, start=start, end=end, lost=lost)


def kinds(y: int) -> dict:
    """Codes of the list of household members. Some numbers were given a new meaning over the years."""
    since = lambda first, *codes: set(codes) if y >= first else set()
    parents = {4, 5, 37, 38, 47} | since(2002, 75, 76)
    others = {*range(6, 20), *range(22, 33), *range(39, 45), 48, 49, *range(57, 61), *range(62, 67)} | since(2002, 77, 78) | ({79, 80} if y == 2002 else set())
    return dict(mother={5, 47}, parents=parents, spouse={1} | since(2016, 87, 88), children={2, 3, 20, 21} | since(2010, 83, 84), relatives=parents | others)


def ways_to_income(r: Round, y: int, d: pd.DataFrame, hers: pd.Series, relatives: pd.Series) -> pd.DataFrame:
    """Household income of last year in 2024 dollars, each way it can be known. d has before (the calendar year asked about), earnings, _sp and married.

    told    the total for everyone in the household related to them, asked in 2000-14 of people who live with parents or other relatives
    mother  for people who live with their mother, what she told the NLSY79 at her latest interview, if that is at most three years old
    band    a range instead of an amount: its middle
    parts   for people without parents or other relatives at home, who are never asked for a total: own and spouse's pay and business, unemployment
            pay, food stamps, welfare, child support and other income. An unmarried partner's pay is left out, as in nlsy79.py
    """
    g, usd, of_year = r.one, r.amount, lambda v: money(v, d.before)
    months = lambda k: usd(f"{k}_paid") * usd(f"{k}_time")             # so much a month, jobless pay so much a week, for so many months
    aid = months("cash") + months("stamps") + months("welfare") + 52 / 12 * months("jobless")
    if y < 2000:                                                       # amounts were not asked: only people without any aid can be added up
        aid = aid.mask(pd.concat([g(k) for k in ("cash", "stamps", "welfare", "jobless")], axis=1).eq(1).any(axis=1))
    parts = d.earnings + of_year(aid + usd("support") + usd("sp_support") + dollars(usd("other"), 50_000))
    parts += (d._sp + of_year(52 / 12 * months("sp_jobless"))).where(d.married == 1, 0)
    return pd.DataFrame({"told": of_year(g("total")), "mother": hers, "band": of_year(g("total_band").map(MIDDLE)), "parts": parts.where(~relatives)})


def unions(r: Round, y: int, when: pd.Series) -> pd.DataFrame:
    """Dated changes in marriage and living together that a round tells of: pid, date, partner and married from then on (blank = as before)."""
    past = lambda k: date(r.many(k + "_y").where(lambda v: v > 1960), r.many(k + "_m")).where(lambda v: v.le(when + .1, axis=0))
    out = []
    for who in ("now", "last", "prev", "first") if y < 2000 else ("old", "new"):
        moved, wed = past(who), r.many(who + "_as_wed")                # moved in together, and whether they were married when they did
        wed = wed.reindex(columns=moved.columns).eq(1).astype(float)
        for k, partner, married in ((moved, 1., None), (past(who + "_wed"), 1., 1.), (past(who + "_end"), 0., 0.), (past(who + "_back"), 1., np.nan)):
            for c in k:
                v = k[c].dropna()
                out.append(pd.DataFrame({"pid": v.index, "date": v.to_numpy(), "partner": partner,
                                         "married": wed[c][v.index].to_numpy() if married is None else married}))
    return pd.concat([o for o in out if len(o)] or out).sort_values(["pid", "date"], ignore_index=True)


def births(r: Round, when: pd.Series) -> pd.DataFrame:
    """Birth dates of the children a round tells of, by number of the pregnancy: when it began, 38 weeks and what the child came early or late. Women only."""
    begin = date(r.many("begin_y").where(lambda v: v > 1960), r.many("begin_m"))
    fit = lambda k: r.many(k).reindex(columns=begin.columns)
    shift = fit("early_weeks").where(lambda v: v <= 20).fillna(0) * fit("early").map(lambda v: {1.: -1, 2.: 1}.get(v, 0))
    born = begin + (38 + shift) / 52.18
    return born.where(begin.le(when + .1, axis=0)).clip(upper=when, axis=0)


def one_round(a: Answers, y: int, mother: pd.DataFrame) -> pd.DataFrame:
    """Everything a round says about the people it met. Columns starting with _ are finished in load()."""
    r = a.round(y)
    g, m, usd, asks = r.one, r.many, r.amount, r.at.__contains__
    d = pd.DataFrame({"year": y}, index=r.raw.index)
    said = full_year(g("year"))
    d["when"] = when = date(said.where(said.between(y - 1, y + 2), y), g("month"))
    now = when.astype(int)
    before = pd.Series(y - 1, d.index) if y < 2014 else now - 1        # last year: until 2012 read out as the year before the round, then before the interview

    # work now
    jobs = job_list(r, y, when)
    held, hours = jobs["held"], jobs["hours"]
    on, soldier = held.any(axis=1), g("military") == 1                 # soldiers are not asked about their hours and pay
    work = d["work"] = (on | soldier).astype(float)
    d["hours"] = hours.where(held).sum(axis=1).where(on & ~(held & hours.isna()).any(axis=1) & ~soldier).clip(upper=100).mask(work == 0, 0)
    size = hours.fillna(0).where(held, jobs["end"].fillna(0) / 1e4 - 1).where(jobs["listed"], -9)
    job = size.idxmax(axis=1).where(jobs["listed"].any(axis=1), -1)    # the current job with most hours; without one, the last
    ofjob = lambda k: pick(m(k), job)
    pay = money(pick(pay_per_hour(r, y, hours), job), now)
    d["pay"] = pay.where(pay.between(2, 500) & on)
    d["tenure"] = (when - pick(jobs["start"], job)).clip(0, 50).where(on)
    d["jobs"] = jobs["listed"].sum(axis=1).astype(float)
    d["jobsat"] = ((4 - ofjob("liking")) / 3).where(on)
    if asks("looked"):
        look = r.each("looked").eq(1).any(axis=1)
        d["looking"] = look.astype(float).where(work == 0, 0)
    kind = ofjob("class").where(on)
    d["x_selfemp"] = flag(kind == 4, kind.notna()).mask(work == 0, 0)
    union, joined = ofjob("covered").where(on), ofjob("member").where(on)
    d["x_union"] = flag((union == 1) | (joined == 1), union.notna() | joined.notna()).mask((work == 0) & asks("member"), 0)
    occupation = m("occ_job")
    if asks("occ_main"):
        occupation[1] = g("occ_main")
    d["_occ"] = pick(occupation, job).where(lambda v: v.between(1, 9989)) * (10 if y == 2002 else 1)
    d["_soldier"] = soldier

    # home
    d = d.copy()                                                       # one block again: pandas slows down after many inserts
    member, code, place = m("member_of"), kinds(y), g("place")
    away = (place <= 6) | place.isin([25, 26, 28])                     # barracks, dormitory, hospital, jail, care, shelter: the list shows the usual home
    parent = member.isin(code["parents"]).any(axis=1)
    d["athome"] = ((parent | place.isin([19, 20, 21, 23])) & ~away).astype(float)
    d["household"] = member.gt(0).sum(axis=1) + 1.
    family = member.isin(code["relatives"] | code["spouse"] | code["children"]).sum(axis=1) + 1
    d["region"], d["urban"] = g("region").where(lambda v: v.between(1, 4)), g("urban").where(lambda v: v <= 1)
    d["owner"] = (g("owner") == 1).astype(float).where(~g("owner").isna() | (r.raw[r.at["owner"][0][0]] == -7))      # not asked: someone else's home
    here = date(g("here_y"), g("here_m")).where(lambda v: v > 1960)
    d["_here"] = here.mask(g("always_here") == (1 if y < 2000 else 2), 1960) if asks("here_y") else np.nan      # in this town since
    homes = g("addresses")                                             # since the last interview, 2004-12; one address can mean moved or not
    d["_moved"] = g("moved").replace(2, 0) if asks("moved") else flag(homes > 1, homes.notna() & (homes != 1))

    # family
    marital = g("marital")
    d["married"], d["event_everwed"] = flag(marital == 1, marital.notna()), flag(marital.isin([1, 2, 3, 6]), marital.isin([0, 1, 2, 3, 6]))
    d["partner"] = d.married.mask((g("cohabits") == 1) | (marital == 7), 1)      # 7, living with a partner, is a code that nobody had up to 2014
    d["_split"], d["_father"] = marital == 3, g("father")
    turns = unions(r, y, when)
    d["_wed"] = turns[turns.married == 1].groupby("pid").date.max().reindex(d.index)
    if y < 2000:                                                       # weddings so far; from 2000 those since the last interview
        d["_weddings"] = sum((g(k + "_as_wed").eq(1) | g(k + "_wed_y").notna()).astype(int) for k in ("now", "last", "prev", "first"))
    else:
        as_wed = m("new_as_wed").eq(1)
        d["_weddings"] = (as_wed | m("new_wed").eq(1).reindex(columns=as_wed.columns, fill_value=False)).sum(axis=1) + (g("old_wed") == 1)
    d["_kids_first"], d["_kids_new"] = g("kids_first").fillna(0), g("kids_new").fillna(0)
    d["_birth"] = births(r, when).max(axis=1)
    own = m("kid").apply(lambda v: v.between(1, 12))                   # own children in the household, by number of birth
    d["_child_age"] = m("kid_age").reindex(columns=own.columns).where(own).min(axis=1)

    # money
    wages = usd("wages")
    wages = wages.fillna(g("wages_band").map(MIDDLE))
    paid = wages + usd("army") + usd("firm")
    d["earnings"], d["before"] = money(paid, before), before
    d["_no_wages"] = (r.raw[r.at["wages"][0][0]] == -7) & (paid == 0)
    d["_sp"] = money(usd("sp_wages") + usd("sp_army") + usd("sp_firm"), before)
    child = pd.DataFrame({"pid": d.index, "mother": a.raw[MOTHER][d.index], "when": when}).sort_values("when")
    said = pd.merge_asof(child, mother, left_on="when", right_on="seen", by="mother").set_index("pid").reindex(d.index)      # her latest interview by then
    with_her = member.isin(code["mother"]).any(axis=1) | place.isin([19, 20, 23])
    hers = said.income.where(with_her & (when - said.seen <= 3))
    ways = ways_to_income(r, y, d, hers, relatives=member.isin(code["relatives"]).any(axis=1))
    d["income"], d["event_income_way"] = np.nan, np.nan
    for k in ORDER:
        new = d.income.isna() & ways[k].notna()
        d["income"], d["event_income_way"] = d.income.mask(new, ways[k]), d.event_income_way.mask(new, WAYS[k])
    d["x_poor"] = (d.income / (15200 + 5250 * (family.clip(1, 15) - 1))).clip(upper=30)      # as in nlsy79.py
    aid = pd.concat([g(k) for k in ("cash", "stamps", "welfare")], axis=1)
    d["x_welfare"] = flag(aid.eq(1).any(axis=1), aid.notna().any(axis=1))
    d["x_strain"] = g("strain").map({1: 1.6, 2: 2.5, 3: 3.4, 4: 4.1, 5: 5})      # difficulty paying bills, put on the scale of nlsy97.py by equal shares of people

    # school
    d["student"] = flag(g("enrolled").between(1, 4), g("enrolled").notna())
    level, current, ever = g("level"), g("grade_now"), g("grade_ever")
    low, high = (level.map({k: v[i] for k, v in STEPS.items()}) for i in (0, 1))
    school = current.between(1, 12)                                    # still in school: all grades before this one
    low, high = low.mask(school & asks("level"), current - 1), high.mask(school & asks("level"), current - 1)
    low = low.mask((level == 2) & ~school & ever.between(9, 12), ever - 1)
    d["_low"], d["_high"] = (g("grade").where(lambda v: v <= 20) if not asks("level") else k for k in (low, high))
    d["_attended"] = (g("attended") == 1) | (g("enrolled") > 0) if asks("attended") else True
    kind = {1: 3, 2: 4, 4: 4, 5: 5, 6: 6, 7: 6}                        # the latest degree, and any others ticked on a list
    more = m("degrees")
    d["_degree"] = pd.concat([g("which").map({1: 2, 2: 1, 3: 2}), g("degree").map(kind), *(more[k].map({1: kind.get(k, np.nan)}) for k in more),
                              g("diploma").where(g("diploma") == 0)], axis=1).max(axis=1)
    d["_diploma"] = g("which").isin([1, 3])
    d["x_grades"] = g("marks").map(dict(zip(range(1, 13), (8, 7.5, 6.7, 6, 5.3, 4.7, 4, 3.3, 2.7, 2, 1.5, 1))))      # 8 mostly A ... 1 below D, as in nlsy97.py

    # health and habits
    d = d.copy()
    limits = r.each("limits")
    d["limits"] = limits.max(axis=1).where(limits.notna().any(axis=1)) if asks("limits") else np.nan
    d["health"] = g("health").where(lambda v: v.between(1, 5))
    blue = r.each("blue")
    d["mood"] = 100 * (1 - blue.where(blue <= 3).sum(axis=1, min_count=7) / 21)
    if asks("happy"):
        d["happy"] = flag(g("happy") == 3, g("happy").notna())         # most or all of the time in the past week; nlsy97.py: in the past month
    inches = g("inches")
    inches = inches / (100 if inches.median() > 12 else 1)
    d["_inches"] = (12 * g("feet") + inches.fillna(0)).where(lambda v: v.between(48, 84))
    d["_pounds"] = g("pounds").where(lambda v: v.between(70, 600))
    cover = pd.concat([g("insured"), g("medicaid")], axis=1)
    d["x_insured"] = flag(cover.eq(1).any(axis=1), g("insured").notna())
    never = r.each("smoked").isin([0, 7]).any(axis=1) | g("last_smoke").notna()
    d["x_smoke"] = flag(g("smokes") == 5, g("smokes").notna() | never)
    days = g("days_drank").replace(95, 0).where(lambda v: v <= 31) if asks("days_drank") else pd.Series(np.nan, d.index)
    d["x_drink"] = days.clip(upper=30).fillna(g("drinks").map({1: 0, 2: .1, 3: .3, 4: .7, 5: 1.5, 6: 3, 7: 6, 8: 18, 9: 30}))      # from 2000 on told per year
    d["x_church"] = (7 - g("church")).map({1: 0, 2: 1.5, 3: 3, 4: 4, 5: 5, 6: 6})
    d["x_arrest"] = g("convicted").mask(place == 5, 1)
    d["_trained"] = g("trained") if asks("trained") else np.nan

    # attitudes
    def share(role, good):
        """Statements answered 1 to 4, good ones (by their place) as they are and the others turned round: 0-1, missing if one was not answered."""
        v = r.each(role)
        return sum(v[i] - 1 if i in good else 4 - v[i] for i in v) / (3 * len(v.columns))
    d["x_locus"], d["x_esteem"], d["x_daring"] = share("control", (3, 5)), share("esteem", (0, 1, 3, 5, 6)), share("daring", range(6))
    bet, risk = m("bet").reindex(columns=[1, 2, 3]), pd.Series(np.nan, d.index)
    d["x_risk"] = 10 * risk.mask(bet[3] == 1, .1).mask(bet[3] == 2, .35).mask(bet[2] == 1, .65).mask(bet[2] == 2, .9)      # as in nlsy79.py
    trait = m("trait").reindex(columns=range(1, 11))
    trait = trait.where((trait >= 1) & (trait <= 7))
    for k, up, down in (("outgoing", 1, 6), ("agreeable", 7, 2), ("diligent", 3, 8), ("calm", 9, 4), ("open", 5, 10)):
        d["x_" + k] = (trait[up] + 8 - trait[down]) / 2
    act = r.each("act")                                                # damaged something, took something, hurt someone in the past year
    act = pd.concat([act[0], act[[1, 2]].max(axis=1), act[3]], axis=1) if asks("act") else r.each("act_young") - 1      # then: never, once ...
    d["x_trouble"] = 10 * (act > 0).astype(float).where(act.notna()).mean(axis=1) if len(act.columns) else np.nan
    d["x_wants_school"] = g("f_grade").where(lambda v: v.between(1, 18))
    d["x_dating"] = flag(g("dating") == 1, g("dating").notna()).mask(d.partner == 1, 0)

    # what they said about their own future; own_<what> is about five years ahead
    d = d.copy()
    more = g("f_kids").fillna(pd.Series(0., d.index).where(g("f_kids_any") == 2)).where(lambda v: v <= 15)
    wait = (g("f_kid_m") / 12).add(g("f_kid_y"), fill_value=0) if asks("f_kid_y") else g("f_kid_wait") / 100 / g("f_kid_unit").map({1: 12, 2: 1})
    wait = wait.where(lambda v: v <= 40)
    d["_more"] = more
    d["own_newchild"] = flag(wait <= 5, wait.notna()).mask(more == 0, 0).where(more.notna())
    d["own_nextchild_years"] = wait.where(more > 0).clip(upper=30)
    on_way = (wait <= .75) | (g("pregnant") == 1)                      # nine months is the survey's own rule
    d["x_expecting"] = flag(on_way, on_way | more.notna() | g("pregnant").notna())
    for k, any_, chance in (("own_wed2", "f_wed", "f_wed_in2"), ("own_partner_in2", "f_live", "f_live_in2")):
        d[k] = (g(chance).where(lambda v: v <= 100) / 100).mask(g(any_) == 0, 0) if asks(any_) else np.nan
    never = r.each("f_wed_ever").eq(0).any(axis=1) | (g("f_wed") == 0)
    d["own_wed_age"] = g("f_wed_age").where(lambda v: v.between(16, 60)).mask(never, 45)      # an age only from people with plans; 45 stands for never
    d["own_seek_in1"] = g("f_seek").map({0: 0, 1: 1, 3: .5}) if asks("f_seek") else np.nan
    d["own_promoted_in2"] = ofjob("f_promoted").where(on) if asks("f_promoted") else np.nan
    return d.reset_index(names="pid")


def work_history(a: Answers, w: pd.DataFrame) -> pd.DataFrame:
    """One row per job and round: held from begin to end, `full` = share of that time not on unpaid leave, usual hours. Each round tells of the time
    since the last interview; at the first one the list reaches back as far as the person went (until 1998 a year or so)."""
    out = []
    for y in a.rounds:
        r, when = a.round(y), w[w.year == y].set_index("pid")
        j = job_list(r, y, when["when"])
        t = pd.DataFrame({k: v.stack(future_stack=True) for k, v in j.items()})
        t = t[t.listed].rename_axis(["pid", "slot"]).reset_index()
        t = t.merge(when[["when", "last", "_soldier"]], left_on="pid", right_index=True)
        out.append(t.assign(year=y))
    t = pd.concat(out, ignore_index=True)
    end = t["when"].where(t.held, np.minimum(t.end.fillna(t["when"]), t["when"]))
    begin = np.minimum(t.start.fillna(t["last"]).fillna(t["when"] - 1), end)
    a0 = np.maximum(begin, t["last"].fillna(-np.inf))
    b = np.maximum(end, a0 + 1 / 52.18)                                # dates have months only: a job within one month counts as a week
    full = (1 - t.lost.fillna(0) / 52.18 / (b - a0)).clip(0, 1)
    return pd.DataFrame({"pid": t.pid, "year": t.year, "begin": a0, "end": b, "full": full, "hours": t.hours, "since": t["last"].fillna(t["when"] - 1)})


def hours_and_weeks(t: pd.DataFrame, w: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Hours worked in the last calendar year, and the share of weeks with a job since the last interview (at the first one, in the last year)."""
    key = pd.MultiIndex.from_frame(w[["pid", "year"]])
    j = t.merge(w[["pid", "year", "before"]].rename(columns={"year": "asked"}), on="pid")
    j = j[j.year <= j.asked]                                           # spells of all rounds so far: together they cover the time without overlap
    part = (np.minimum(j.end, j.before + 1) - np.maximum(j.begin, j.before)).clip(lower=0) * j.full
    j = j.assign(worked=part * 52.18 * j.hours, unknown=(part > 0) & j.hours.isna())
    s = j.groupby(["pid", "asked"])[["worked", "unknown"]].sum().reindex(key)
    hours = np.where(s.unknown > 0, np.nan, s.worked.fillna(0)).clip(max=5840)

    # months since the last interview, each filled by the jobs held in it
    low, high = np.maximum(t.begin, t.since).to_numpy() * 12, t.end.to_numpy() * 12
    first = np.floor(low + 1e-9).astype(int)
    n = np.maximum(np.ceil(high - 1e-9).astype(int) - first, 0)
    row = np.repeat(np.arange(len(t)), n)
    m = first[row] + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    part = np.clip(np.minimum(high[row], m + 1) - np.maximum(low[row], m), 0, 1) * t.full.to_numpy()[row]
    busy = pd.Series(part).groupby([t.pid.to_numpy()[row], t.year.to_numpy()[row], m]).sum().clip(upper=1)      # two jobs in one month: not twice
    busy = busy.groupby(level=[0, 1]).sum().reindex(key).fillna(0).to_numpy()
    return hours, np.clip(busy / np.maximum((w["when"] - w["last"].fillna(w["when"] - 1)) * 12, 1), 0, 1).to_numpy()


def schooling(w: pd.DataFrame) -> pd.Series:
    """Years of school completed. Until 2012 grades, told by people who had been in school since the last interview; it never falls. A regular diploma
    stands for at least twelve, a GED does not.

    Since 2014 everybody names one of 14 steps instead. Who has not been in school since the last interview keeps the years known before. For the others
    the step gives the least it can mean, "some college" at least one year of it. If the years known before lie within the step, nobody can say whether a
    year was added since: then the known years stay if they had grown over the last four years, which settles any forecast made four or more years
    earlier, and are missing if not.
    """
    out, told = np.full(len(w), np.nan), {}                            # told: what was known of each person, round by round
    for i, (pid, y, low, high, went, diploma) in enumerate(zip(w.pid, w.year, w._low, w._high, w._attended, w._diploma)):
        past = told.setdefault(pid, [])
        k = past[-1][1] if past else np.nan
        low = 13 if (low, high) == (12, 15) else low
        low = np.fmax(low, 12) if diploma else low
        v = np.fmax(k, low)
        if y >= 2014 and not np.isnan(k):
            earlier = [s for z, s in past if z <= y - 4]
            unsure = went and not (low > k or high <= k)
            v = k if not went else np.nan if unsure and not (earlier and k > earlier[-1]) else np.fmax(k, low)
            if unsure and np.isnan(low):
                v = np.nan
        out[i] = v
        if not np.isnan(v):
            past.append((y, v))
    return pd.Series(out, w.index)


def occupation_rank(w: pd.DataFrame, folder: str) -> np.ndarray:
    """0-100: where the current or last occupation stands in pay, worked out for each round from open people in the six years before it, or in that
    round where a new coding of occupations began (1994 and 2002). The open extract's table is kept, so an exam uses open people only."""
    path, here = f"{OPEN}/nlsya_occ.parquet", os.path.realpath(folder) == os.path.realpath(OPEN)
    assert here or os.path.exists(path), "load the open folder first: the table of occupations has to come from open people"
    if here:
        s = pd.DataFrame({"occ": w._occ, "year": w.year, "age": w.age, "p": np.log(w.pay)}).dropna()
        young = pd.cut(s.age, [0, 18, 20, 22, 25, 28, 99])             # against others of the same age: pay still rises fast
        s["p"] -= s.groupby(["year", young], observed=True).p.transform("median")
        out = []
        for y in ROUNDS:
            t = s[(s.year >= 2002) == (y >= 2002)]
            t = t[t.year < max(y, t.year.min() + 1)]
            t = t[t.year > t.year.max() - 6]
            block = t.groupby(t.occ // (1000 if y >= 2002 else 100)).p.transform("mean")
            q = t.assign(b=block).groupby("occ").agg(n=("p", "size"), p=("p", "mean"), b=("b", "first"))
            q["p"] = (q.p * q.n + q.b * 20) / (q.n + 20)                 # few people: lean on related occupations
            q = q.sort_values("p")
            out.append(pd.DataFrame({"year": y, "_occ": q.index, "x_occ_pay": 100 * (q.n.cumsum() - q.n / 2) / q.n.sum()}))
        rank = pd.concat(out, ignore_index=True)
        rank.to_parquet(path, index=False)
    else:
        rank = pd.read_parquet(path)
    return w[["year", "_occ"]].merge(rank, "left", ["year", "_occ"]).x_occ_pay.to_numpy()


def load(folder: str = OPEN) -> tuple[pd.DataFrame, pd.DataFrame]:
    a = Answers(folder)
    mother, cross = mothers(folder, a.rounds[-1])
    w = pd.concat([one_round(a, y, mother) for y in a.rounds], ignore_index=True)
    born = date(a.birth("born_y"), a.birth("born_m"))
    w["age"] = w.when - w.pid.map(born)
    w = w[w.age.between(14, 70)].sort_values(["pid", "year"], ignore_index=True)      # since 2016 children of 12 and 13 answer too
    by = lambda s: s.groupby(w.pid, sort=False)
    carry = lambda s: by(s).ffill()
    start, last = by(w.year).cumcount() == 0, by(w["when"]).shift()
    w["last"] = last                                                   # date of the interview before

    school = {1: 10, 2: 12, 3: 13, 4: 14, 5: 16, 6: 18, 7: 20, 8: 20, 9: 20}
    lived, husband = a.child("father_home"), a.child("husband").where(lambda v: v <= 20)
    father = w[start].set_index("pid")._father.map(school).reindex(a.raw.index)
    people = pd.DataFrame({
        "pid": a.raw.index, "fam": a.raw["fam"].astype(int), "survey": "nlsya", "woman": (a.birth("woman") == 2).astype(float), "born": born,
        "mother_school": a.child("mother").where(lambda v: v <= 20), "father_school": husband.where(lived == 1).fillna(father),
        "both_parents": lived.where(lambda v: v <= 1), "siblings": np.maximum(a.child("home_kids"), a.birth("order")).where(lambda v: v <= 25) - 1,
        "sample": a.raw[MOTHER].map(cross).astype(float)}).reset_index(drop=True)

    # work since the last interview and last year
    t = work_history(a, w)
    w["hoursyear"], w["weeks"] = hours_and_weeks(t, w)
    soldier = w._soldier | (by(w._soldier.astype(float)).shift() == 1)
    w[["hoursyear", "weeks"]] = w[["hoursyear", "weeks"]].mask(soldier)      # their service is not on the list of jobs
    w["earnings"] = w.earnings.mask(w._no_wages & (w.hoursyear > 0))   # not asked for wages, but worked that year: not known, no zero

    # answers skipped because nothing had changed, and counts that grow
    w["school"] = schooling(w)
    degree = by(carry(w._degree)).cummax()
    w["degree"] = by(degree.mask((w.school >= 13) & ~(degree >= 1), 2).mask((w.school < 12) & degree.isna(), 0)).cummax()
    w["kids"] = by(w._kids_first.where(start, 0) + w._kids_new).cumsum().clip(upper=20)
    fresh = by(w.kids).diff().fillna(w.kids) > 0
    birth = w._birth.fillna((w.when - w._child_age - .5).where(fresh)).fillna(((w.when + last) / 2).where(fresh))      # men: by the child's age, or halfway
    w["youngest"] = (w.when - carry(by(birth).cummax())).clip(lower=0).where(w.kids > 0)
    w["event_everwed"] = by(w.event_everwed).cummax()
    before, since = by(w._weddings.where(w.year < 2000, 0)).cummax(), by(w._weddings.where(w.year >= 2000, 0)).cumsum()
    w["x_marriages"] = np.maximum(by(before + since).cummax(), w.event_everwed)
    w["x_ever_div"] = np.maximum(by(w._split.astype(float)).cummax(), (w.x_marriages > 1).astype(float))
    new = (w.married == 1) & (by(w.married).shift() != 1)              # first interview of a marriage
    wed = carry(by(w._wed.fillna(((w.when + last) / 2).where(new))).cummax())
    w["x_years_wed"] = (w.when - wed).clip(lower=0).where(w.married == 1).mask(w.married == 0, 0)
    w["x_wants_kids"] = w.kids + w._more
    w["x_spouse_earn"] = w._sp.where(w.partner == 1).mask(w.partner == 0, 0)
    w["x_bmi"] = (703 * w._pounds / carry(w._inches) ** 2).where(lambda v: v.between(12, 75))
    came = flag(w._here > last, w._here.notna())                       # to this town since the last interview
    w["x_moved"] = w._moved.fillna(came).mask((came == 1) | (by(w.athome).shift().notna() & (w.athome != by(w.athome).shift())), 1).where(~start)
    ever = w._trained.where(w.year < 2000)                             # until 1998 asked as "ever": new only if it had been no before
    w["x_train"] = w._trained.mask((w.year < 2000) & (ever == 1) & (by(ever).cummax().groupby(w.pid).shift() == 1))
    w["x_parents_poor"] = w.pid.map(w[start & (w.athome == 1)].set_index("pid").income)
    w["x_mother_age"] = w.pid.map(a.birth("mother_age")).where(lambda v: v.between(12, 50))
    w["x_expecting"] = w.x_expecting.mask(w.x_expecting.isna() & (carry(w.x_expecting) == 1), 0)
    for k in ("maths", "reading", "words", "home_score", "behaviour"):     # percentiles from childhood, the last before 15
        w["x_" + k] = w.pid.map((a.child(k) / (10 if k == "behaviour" else 1)).where(lambda v: v <= 100))
    w["x_occ_pay"] = occupation_rank(w, folder)
    keep = [c for c in w if not c.startswith("_") and c not in ("last", "before")]
    w = w[keep].dropna(subset=["when", "age"]).dropna(axis=1, how="all").reset_index(drop=True).copy()
    check(people, w)
    return people, w


def truth(folder: str = OPEN, waves: pd.DataFrame | None = None) -> pd.DataFrame:
    """What was so exactly 60 months after each interview: one row per person and round. Months are compared, not days.

    newchild  a child was born in those 60 months. Women gave the month in which each pregnancy began; for men it follows from the child's age
    married   married in that month; separated counts as not
    partner   married or living with a partner in that month
    firstwed  married within the 60 months; only for people who had never married
    student   in regular school in that month
    work20    more than 20 hours of paid work a week, or on active service, in that month
    wed2      married within 24 months of the interview; only for people not married then
    known     the round whose interview first reached that month. If none did, all are missing, even when a birth or wedding is on record: keeping
              those and dropping the rest would show too many. So is whatever cannot be placed before or after that month
    """
    w = (load(folder)[1] if waves is None else waves).sort_values(["pid", "when"], ignore_index=True)
    a = Answers(folder)
    month = lambda v: np.floor(12 * np.asarray(v, float) + 1e-6)
    pid, t, n = w.pid.to_numpy(), month(w["when"]), len(w)
    key = lambda p, m: np.asarray(p, float) * 1e6 + np.asarray(m, float)
    own = key(pid, t)

    def around(m):
        """The last interview in or before month m and the first in or after it: row numbers, -1 if there is none."""
        i, j = np.searchsorted(own, key(pid, m), "right") - 1, np.searchsorted(own, key(pid, m), "left")
        return i, np.where((j < n) & (pid[np.minimum(j, n - 1)] == pid), j, -1)

    then = t + 60
    i, j = around(then)
    ok = j >= 0
    value = lambda c, k: np.where(k >= 0, w[c].to_numpy(float)[k], np.nan)
    out = pd.DataFrame({"pid": pid, "year": w.year})

    # partners: start from the interview before that month and apply the dated changes one by one
    when = {y: g.set_index("pid")["when"] for y, g in w.groupby("year")}
    turns = pd.concat([unions(a.round(y), y, when[y].reindex(a.round(y).raw.index)) for y in a.rounds], ignore_index=True)
    turns["m"] = month(turns.date)

    def state(c, k, m):
        """How things stood in month m, from the answer at interview k and what happened after it."""
        e = turns.dropna(subset=[c]).sort_values(["pid", "m", c], kind="stable")
        ek, to = key(e.pid, e.m), e[c].to_numpy(float)
        at = np.searchsorted(ek, key(pid, m), "right") - 1
        return np.where((at >= 0) & (ek[at.clip(0)] >= key(pid, t[k])), to[at.clip(0)], value(c, k))

    for c in ("married", "partner"):
        near = np.where(then - t[i] <= t[j] - then, value(c, i), value(c, j))      # dates that do not lead to the next answer: the nearest interview
        out[c] = np.where(ok, np.where(state(c, i, t[j]) == value(c, j), state(c, i, then), near), np.nan)

    # first and next weddings
    wed = turns[turns.married == 1]
    wk = np.sort(key(wed.pid, wed.m))
    weddings = lambda lo, hi: np.searchsorted(wk, key(pid, hi), "right") - np.searchsorted(wk, key(pid, lo), "right")      # after month lo, up to month hi
    ever, soon = value("event_everwed", j), t + 24
    first = np.where(value("event_everwed", i) == 1, 1, np.where(ever == 0, 0, np.where(weddings(t[i] - 1, t[j]) > 0, weddings(t[i] - 1, then) > 0, np.nan)))
    out["firstwed"] = np.where(ok & (w.event_everwed == 0), np.where(np.isnan(ever), np.nan, first), np.nan)
    i2, j2 = around(soon)
    dated = weddings(t - 1, soon) > 0                                  # in the month of the interview: after it, as they were not married then
    later = np.where((value("married", j2) == 1) & (weddings(soon, t[j2]) == 0), np.nan, 0)      # married by the next interview, date unknown
    out["wed2"] = np.where((j2 >= 0) & (w.married == 0), np.where(dated | ((i2 > np.arange(n)) & (value("married", i2) == 1)), 1, later), np.nan)

    # children, school and work: what the interview that first reached the month said about the time since the one before
    born, ages, school, jobs = {}, {}, {}, {}
    for y in a.rounds:
        r, at = a.round(y), when[y].reindex(a.round(y).raw.index)
        for p, v in births(r, at).stack().dropna().groupby(level=0):
            born[p, y] = month(v)
        mine = r.many("kid").apply(lambda v: v.between(1, 12))
        for p, v in r.many("kid_age").reindex(columns=mine.columns).where(mine).stack().dropna().groupby(level=0):
            ages[p, y] = np.sort(v.to_numpy())
        dates = pd.DataFrame({k: month(date(r.one(k + "_y"), r.one(k + "_m"))) for k in ("left", "begun", "college", "break", "back")}, index=r.raw.index)
        school.update({(p, y): v for p, v in zip(dates.index, dates.to_numpy())})
        went = (r.one("attended") == 1) if y >= 2000 else pd.Series(True, r.raw.index)
        school.update({(p, y, "went"): v for p, v in went.items()})
    spells = work_history(a, w.assign(last=w.groupby("pid")["when"].shift(), _soldier=False))
    for (p, y), g in spells.groupby(["pid", "year"]):
        jobs[p, y] = np.c_[month(g.begin), month(g.end), g.hours]
    soldier = {(p, y) for y in a.rounds for p in a.round(y).raw.index[a.round(y).one("military") == 1]}
    kids, student, year = w.kids.to_numpy(float), w.student.to_numpy(float), w.year.to_numpy()

    def new_child(k, a_, b_, m):
        if kids[a_] > kids[k] or kids[b_] == kids[k]:
            return float(kids[a_] > kids[k])
        fresh, p, y = int(kids[b_] - kids[a_]), pid[k], year[b_]
        d = born.get((p, y), np.array([]))
        if (d <= m).any() or len(d) >= fresh:
            return float((d <= m).any())
        oldest = ages.get((p, y), np.array([]))[:fresh][-1:]            # the youngest at home are the new ones; of these, the first born
        if len(oldest) and t[b_] - 12 * oldest[0] <= m:
            return 1.
        return 0. if len(ages.get((p, y), [])) >= fresh and t[b_] - 12 * (oldest[0] + 1) > m else np.nan

    def in_school(a_, b_, m):
        if m == t[a_] or m == t[b_]:
            return student[a_] if m == t[a_] else student[b_]
        left, begun, college, stop, back = school[pid[b_], year[b_]]
        if stop <= m < back:
            return 0.
        since = [v for v in (college, begun, back) if t[a_] <= v <= t[b_]]
        if student[a_] == 1:
            return 1. if student[b_] == 1 else np.nan if np.isnan(left) else float(m <= left)
        if student[b_] == 0 and not school[pid[b_], year[b_], "went"]:
            return 0.
        if student[b_] == 0 and m > left:
            return 0.
        return float(m >= min(since)) if since else np.nan

    def at_work(a_, b_, m):
        g = jobs.get((pid[b_], year[b_]), np.empty((0, 3)))
        h = g[(g[:, 0] <= m) & (g[:, 1] >= m), 2]
        served = [(pid[k], year[k]) in soldier for k in (a_, b_)]
        if np.nansum(h) > 20 or all(served):
            return 1.
        return np.nan if np.isnan(h).any() or any(served) else 0.

    rows = [(new_child(k, i[k], j[k], then[k]), in_school(i[k], j[k], then[k]), at_work(i[k], j[k], then[k])) if ok[k] else (np.nan,) * 3 for k in range(n)]
    out[["newchild", "student", "work20"]] = np.array(rows, float).reshape(-1, 3)
    out["known"] = np.where(ok, year[j], np.nan)
    return out[["pid", "year", "newchild", "firstwed", "married", "partner", "student", "work20", "wed2", "known"]]


def fieldwork(folder: str = OPEN) -> pd.DataFrame:
    """Who was met as a young adult in each round, and the weight that makes the round stand for the children of the women who were 14 to 21 and living
    in the United States at the end of 1978."""
    a = Answers(folder)
    weight = {y: a.round(y).one("weight").reindex(a.raw.index).to_numpy() / 100 for y in a.rounds}
    return pd.concat([pd.DataFrame({"pid": a.raw.index, "year": y, "met": a.met[y].to_numpy(), "weight": weight[y]}) for y in a.rounds], ignore_index=True)


# CHECKED on 25 December 2026, open people.
# Interviews: 76.6 to 78.3% of the number the survey's guide prints for each round; 78.0% of the children are open.
# Manning and others (Population Research and Policy Review, 2014) followed the young adults of 2008 to 2010. Of those certain to live with a partner
# within two years 38% did, here 39% (18 to 24 years old, never with a partner before). No chance at all: 40%, here 43%.
# Against NLSY97 people born in the same years (1980-84), met in the same years, whose mothers were as old at their birth; weighted:
#                             at 20-22       23-25       26-28                                  at 20-22       23-25       26-28
#   works, %                 70.2  72.8   77.1  77.8   73.7  74.9    married, %                 10.8  14.1   22.4  25.5   34.4  33.0
#   hours last year          1212  1248   1508  1555   1568  1613    with a partner, %          27.3  32.7   44.1  47.6   55.0  55.1
#   pay an hour, median      15.6  16.1   18.7  19.4   21.6  21.9    has a child, %             23.1  27.2   36.9  41.7   51.7  53.0
#   earnings last year       19.1  18.2   31.3  30.7   38.1  39.3    lives with a parent, %     48.2  42.5   26.8  26.0   19.5  18.7
#   bachelor or more, %       1.9   3.8   15.0  16.0   19.1  19.5    fair or poor health, %      8.8   7.8   11.0   9.3   12.5   9.9
#   in school, %             35.1  27.2   18.5  13.4   13.9  10.4    household income, median   45.3  60.1   48.4  67.3   57.0  73.1
# Household income is lower because nlsy97.py counts an unmarried partner's pay (married people: 54.6 and 53.7, 79.0 and 78.0, 94.5 and 93.5).
# In school: more here in every month of the year, with the same years of school and degrees. Moved and weeks look back two years here, one there.
# The total a young adult told against the mother's own figure, by round 2000-14: median ratio 1.0, four in ten within a third of it, seven in ten
# within a factor of two, rank correlation .58 to .75. Two figures of hers four to six years apart: rank correlation .78; two of theirs .63.
# Impossible changes: married before and never married later in 0.4% of interviews, a grade told that is lower than before in 4.6% (kept as it was).
# Birth dates of the women's children give the child's age in whole years in 90%. truth(): an interview left out and worked out from those around it
# is right in 98% for married, in 93% for partner.
