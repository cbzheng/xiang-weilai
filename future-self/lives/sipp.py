"""The Census Bureau's Survey of Income and Program Participation (SIPP), panels of 2014, 2018, 2020 and 2021, as the shared tables of panel.py. Each panel
meets the same people four times, a year apart, and asks about every month of the calendar year before.

    load(folder)       (people, waves) from sipp_open.parquet, which the keeper makes (official_sipp.py): one row per person and month, raw codes
    fieldwork(folder)  one row per person and wave in that file: met or not, how, and the weights

One wave is one interview: year is the year of the interview, `when` the spring of it, as the month is not published. Work, hours, pay and enrolment are as
of the last week of December before the interview, the rest as of the interview. Names, units and definitions are those of nlsya.py and nlsy97.py.

What counts as an answer: only what this person, or somebody else in the household for them, has said (TOLD). The survey fills every gap with other people's
answers or a model; those are blank here, and an interview it made up as a whole is none. Left out altogether: people whose number may stand for two.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from .panel import check, to_2024
from .where import OPEN

TOLD = (1, 3, 6)                                                        # status flags: as said, follows from other answers, said as a range
MIXED = (0, 7, 9)                                                       # flags of sums that do not say: their parts decide
LEAST = .8                                                              # a sum counts if at least this share of it was said
LINES = range(1, 8)                                                     # up to seven jobs in a year
UNITS = ["HOURLY", "ANNSAL", "WKLY", "BWKLY", "MTHLY", "SMTHLY", "OTHER"]      # a rate of pay is told by the hour, year, week, two weeks, month, half month or other
# Level of school: the least and the most years it can stand for, and the years written down when nothing more is known
STEPS = {31: (0, 0, 0), 32: (1, 4, 3), 33: (5, 6, 6), 34: (7, 8, 8), 35: (9, 9, 9), 36: (10, 10, 10), 37: (11, 11, 11), 38: (11, 12, 11), 39: (12, 12, 12),
         40: (12, 12, 12), 41: (13, 15, 13), 42: (14, 15, 14), 43: (16, 17, 16), 44: (17, 19, 18), 45: (19, 20, 19), 46: (19, 20, 20)}
DEGREE = {**{k: 0 for k in range(31, 39)}, 39: 2, 40: 2, 41: 2, 42: 3, 43: 4, 44: 5, 45: 6, 46: 6}
GED = (8, 10, 10)                                                       # as in nlsy97.py a GED does not count as twelve years
# Parts of income besides pay. A year's amounts are spread over its months by the survey
PROPERTY = [f"{who}{what}INC" for what in ("CHK", "ICHK", "SAV", "MM", "CD", "GOVS", "MCBD", "MF", "ST") for who in ("TJS", "TJO", "TO")] + \
           ["TJSRPNETINC", "TJORPNETINC", "TORPNETINC", "TANNINC", "TTRINC", "TOINVINC"]
MONTHLY = ["TTANF_AMT", "TSSI_AMT", "TGA_AMT", "TVA2AMT", "TSSSAMT", "TSSCAMT", "TUC1AMT", "TUC2AMT", "TUC3AMT", "TWCAMT", "TVA1AMT", "TVA3AMT", "TVA4AMT", "TVA5AMT",
           *(f"TRET{i}AMT" for i in range(1, 9)), *(f"TDIS{i}AMT" for i in range(1, 11)), "TCSAMT", "TALIAMT", "TFCCAMT"]
YEARLY = ["TLMPAMT", "TDEFERAMT", "TMINC_AMT", "TIRA_INC_AMT", "TTHR_INC_AMT", "TPENLUMPAMT"]


class File:
    """sipp_open.parquet, one column at a time: it is too wide to be held at once. Rows are people by month, an interview is a person and a wave."""

    def __init__(self, folder: str):
        self.file = pq.ParquetFile(f"{folder}/sipp_open.parquet")
        pid, wave, self.month = (self.whole(c) for c in ("pid", "SWAVE", "MONTHCODE"))
        self.key, self.first, self.at = np.unique(pid * 10 + wave, return_index=True, return_inverse=True)      # at: the interview of each row
        self.december = np.full(len(self.key), -1)
        december = np.where(self.month == 12)[0]
        self.december[self.at[december]] = december

    def __contains__(self, c):
        return c in self.file.schema_arrow.names

    def __getitem__(self, c) -> np.ndarray:
        """One number per row, missing where blank."""
        return self.file.read(columns=[c], use_threads=False)[c].to_numpy().astype(np.float64)

    def whole(self, c) -> np.ndarray:
        return self.file.read(columns=[c], use_threads=False)[c].to_numpy().astype(np.int64)

    def once(self, c) -> np.ndarray:
        """What does not change within an interview, one number per interview."""
        return self[c][self.first]

    def last(self, v) -> np.ndarray:
        """December's value of a column, or of numbers by row; missing for people without that month."""
        v = self[v] if isinstance(v, str) else v
        return np.where(self.december >= 0, v[self.december], np.nan)

    def year(self, v) -> np.ndarray:
        """The sum over the months, blanks as nothing."""
        return np.bincount(self.at, np.nan_to_num(v), len(self.key))


def told(flag) -> np.ndarray:
    return np.isin(flag, TOLD)


def flag_of(c: str) -> str:
    return "A" + c[1:]


def flag(yes, known) -> np.ndarray:
    return np.where(known, np.asarray(yes, float), np.nan)


class Roster:
    """Finds the interview of someone in the same sample unit and wave by their number."""

    def __init__(self, fam, wave, pnum):
        self.where = lambda number: fam * 10_000 + wave * 1000 + np.where(np.isnan(number), 0, number).astype(np.int64)
        self.seat = self.where(pnum.astype(float))
        self.order = np.argsort(self.seat)

    def find(self, number) -> np.ndarray:
        """Row numbers of the interviews, -1 if there is no such person."""
        want = self.where(number)
        i = self.order[np.minimum(np.searchsorted(self.seat, want, sorter=self.order), len(self.order) - 1)]
        return np.where((self.seat[i] == want) & (number > 100) & (number < 500), i, -1)


def of(v, i) -> np.ndarray:
    """The values of the people at rows i, missing where there is nobody."""
    return np.where(i >= 0, v[i], np.nan)


# ---- how much of the income was said ----

def rates_said(f: File, n: int) -> np.ndarray:
    """By row: nothing about the pay of job n was filled in."""
    names = [f"AJB{n}_{u}{k}" for u in UNITS for k in (1, 2, 3)] + [f"AJB{n}_{x}" for x in ("GAMT1", "PRFTB", "CXAMT", "TXAMT", "OXAMT", "BXAMT", "PAYHR1", "PAYHR2", "PAYHR3")]
    ok = np.ones(len(f.at), bool)
    for c in names:
        if c in f:
            v = f[c]
            ok &= told(v) | np.isin(v, (0, 9)) | np.isnan(v)
    return ok


def income_parts(f: File, type_z: np.ndarray) -> dict:
    """By row, in absolute amounts: pay (said and all) and all income (said and all). What a made-up interview says was said by nobody."""
    n = len(f.at)
    out = {k: np.zeros(n) for k in ("pay_said", "pay", "said", "all")}
    signed = np.zeros(n)

    def put(v, ok, pay=False):
        v = np.nan_to_num(v)
        signed[:] += v
        size = np.abs(v)
        for total, some in (("all", "said"), ("pay", "pay_said"))[:1 + pay]:
            out[total] += size
            out[some] += np.where(ok, size, 0)
    for j in LINES:
        v, a = f[f"TJB{j}_MSUM"], f[f"AJB{j}_MSUM"]
        put(v, told(a) | (np.isin(a, MIXED) & rates_said(f, j)), pay=True)
    size, some = np.zeros(len(f.key)), np.zeros(len(f.key))             # property: which share of the year's amounts was said
    for c in PROPERTY:
        v = np.abs(np.nan_to_num(f.once(c)))
        size, some = size + v, some + np.where(told(f.once(flag_of(c))), v, 0)
    share = np.where(size > 0, some / np.maximum(size, 1e-9), 1)[f.at]
    v = np.nan_to_num(f["TPPRPINC"])
    signed += v
    out["all"] += np.abs(v)
    out["said"] += np.abs(v) * share
    for c in MONTHLY + YEARLY:
        put(f[c] / (12 if c in YEARLY else 1), told(f[flag_of(c)]))
    out["all"] += np.abs(np.nan_to_num(f["TPTOTINC"]) - signed).round()      # survivors' benefits and life insurance, not in the file: nobody knows who said them
    z = type_z[f.at]
    out["said"], out["pay_said"] = np.where(z, 0, out["said"]), np.where(z, 0, out["pay_said"])
    return out


def together(f: File, parts: dict, fam: np.ndarray, *by: str) -> tuple[np.ndarray, np.ndarray]:
    """Said and all income of the year of everybody someone lived with, month by month: by household (ERESIDENCEID), or family too (RFAMNUM)."""
    code = fam[f.at] * 100 + (f.key[f.at] % 10) * 20 + f.month
    for c, size in zip(by, (1_000_000, 100)):
        code = code * size + np.nan_to_num(f[c]).astype(np.int64)
    _, group = np.unique(code, return_inverse=True)
    return tuple(f.year(np.bincount(group, parts[k])[group]) for k in ("said", "all"))


# ---- work in December ----

def december_work(f: File) -> dict:
    """One value per interview: work, looking, hours of all jobs, pay per hour and kind of the main job, the one with the most hours."""
    last_week = f.last("RWKSPERM")
    week = lambda name: np.where(last_week == 5, f.last(name + "5"), f.last(name + "4"))
    status, how = week("RWKESR"), week("AWKESR")
    n = len(f.key)
    hours, hours_said, best = np.zeros(n), np.ones(n, bool), np.zeros(n)
    pay, pay_said, kind = np.full(n, np.nan), np.zeros(n, bool), np.full(n, np.nan)
    for j in LINES:
        job = f"JB{j}_"
        arrangement = f.last(f"E{job}JBORSE")
        held = (arrangement > 0) & (f.last(f"E{job}EMONTH") >= 12) & (f.last(f"E{job}ENDWK") >= 52)
        usual, said = np.full(n, np.nan), np.zeros(n, bool)             # usual hours: as last changed
        for k in (1, 2, 3):
            if f"T{job}JOBHRS{k}" in f:
                v = f.last(f"T{job}JOBHRS{k}")
                usual, said = np.where(np.isnan(v), usual, v), np.where(np.isnan(v), said, told(f.last(f"A{job}JOBHRS{k}")))
        worked = week(f"T{job}WKHRS")
        own = np.where(worked > 0, worked, usual)                       # nothing worked that week: away without pay
        hours += np.where(held, np.nan_to_num(own), 0)
        hours_said &= ~held | (said & (own > 0))
        # pay: the wage of that week, and what commission, tips, overtime and bonus came to over the year for each hour worked
        wage, base = week(f"T{job}WKSUM") / np.where(worked > 0, worked, np.nan), np.zeros(n, bool)
        for k in (1, 2, 3):
            if f"E{job}PAYHR{k}" in f:
                unit = f.last(f"E{job}PAYHR{k}")
                ok = np.zeros(n, bool)
                for u in UNITS:
                    if f"A{job}{u}{k}" in f:
                        ok |= told(f.last(f"A{job}{u}{k}"))
                if k == 1 and f"A{job}GAMT1" in f:
                    ok |= told(f.last(f"A{job}GAMT1"))
                base = np.where(np.isnan(unit), base, ok)
        extra, extra_said, year_hours = np.zeros(n), np.zeros(n), np.zeros(n)
        if f"T{job}CXAMT" in f:
            for x in ("CX", "TX", "OX", "BX"):
                if f"T{job}{x}AMT" in f:
                    v = f[f"T{job}{x}AMT"]
                    extra += f.year(v)
                    extra_said += f.year(np.where(told(f[f"A{job}{x}AMT"]), v, 0))
            for k in range(1, 6):
                year_hours += f.year(f[f"T{job}WKHRS{k}"])
        more, more_said = (v / np.maximum(year_hours, 1) for v in (extra, extra_said))
        rate = wage + more
        ok = (np.where(base & said, wage, 0) + more_said) >= LEAST * rate
        main = held & (np.nan_to_num(own) > best)
        best = np.where(main, own, best)
        pay, pay_said, kind = np.where(main, rate, pay), np.where(main, ok, pay_said), np.where(main, arrangement, kind)
    known = told(how) | np.isin(how, MIXED)
    work = flag(status <= 3, known & (status > 0))
    return dict(work=work, looking=flag(status == 4, known & (status > 0)), hours=np.where(work == 1, np.where(hours_said & (hours > 0), np.minimum(hours, 100), np.nan), np.where(work == 0, 0, np.nan)),
                _pay=np.where((work == 1) & pay_said, pay, np.nan), x_selfemp=np.where(work == 1, flag(kind == 2, kind > 0), np.where(work == 0, 0, np.nan)))


# ---- school and children: what changed since the interview before ----

def by_wave(w: pd.DataFrame) -> np.ndarray:
    """Row numbers of each person's interviews of waves 1 to 4, -1 where there is none."""
    person = np.unique(w.pid, return_inverse=True)[1]
    out = np.full((person.max() + 1, 5), -1)
    out[person, w.wave] = np.arange(len(w))
    return out[:, 1:]


def schooling(w: pd.DataFrame) -> np.ndarray:
    """Years of school completed. Columns read: _level, _ged, _grade (enrolled in December in this grade), _went (in regular school at any time in the year:
    1, 0 or unknown). A level leaves open how many years were completed; the grade someone is in tells it.

    Whoever was not in school since the interview before keeps the years known then. For the others a year was added for certain if even the least the new
    level or grade can mean is more than before, or if a higher degree was reached; none was added for certain if the most it can mean is no more. In between
    nobody can say, and the years are missing.
    """
    step = lambda k: np.where(w._ged == 1, GED[k], w._level.map({a: v[k] for a, v in STEPS.items()}))
    low, high, usual = (step(k).astype(float) for k in (0, 1, 2))
    done = np.where(w._grade <= 17, w._grade - 1, np.nan)               # in the 2nd year of college: one year completed
    exact = (done >= low) & (done <= high) | (done > high) | (np.isnan(low) & ~np.isnan(done))
    low, high, usual = (np.where(exact, done, v) for v in (low, high, usual))
    late = w._grade == 18                                               # the second year or a later one after a first degree
    low, high, usual = np.where(late, np.fmax(low, 17), low), np.where(late, np.fmax(high, 19), high), np.where(late, np.fmax(usual, 17), usual)
    degree = np.nan_to_num(w._degree.to_numpy(float), nan=-1)

    out, row = np.full(len(w), np.nan), by_wave(w)
    n = len(row)
    years, least, most, best, went = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan), np.full(n, -1.), np.zeros(n, bool)
    for i in row.T:
        here = i >= 0
        went |= ~here | (w._went.to_numpy()[i] != 0)                    # in school since the last known years, or nobody can say
        lo, hi, use, d = (np.where(here, v[i], np.nan) for v in (low, high, usual, degree))
        new = np.isnan(years) & ~np.isnan(lo)
        old = here & ~np.isnan(years)
        rise = old & went & ((lo > most) | ((d >= 3) & (d > best) & (best >= 0)))
        same = old & (~went | (hi <= least)) & ~rise
        years = np.where(new, use, np.where(rise, np.fmax(use, years + 1), years))
        least, most = np.where(new, lo, np.where(rise, np.fmax(lo, least + 1), least)), np.where(new, hi, np.where(rise, np.fmax(hi, least + 1), most))
        least = np.where(new & (np.where(here, w._ged.to_numpy()[i], 0) == 1), use, least)      # nobody goes back from there to the grades of high school
        tighter = same & (np.fmax(lo, least) <= np.fmin(hi, most))      # the same years, now known better
        least, most = np.where(tighter, np.fmax(lo, least), least), np.where(tighter, np.fmin(hi, most), most)
        best = np.where(here, np.fmax(best, d), best)
        known = new | rise | same
        out[i[known]] = years[known]
        went &= ~known
    return out


def load(folder: str = OPEN) -> tuple[pd.DataFrame, pd.DataFrame]:
    f = File(folder)
    fam, wave, pnum = f.whole("fam")[f.first], f.key % 10, f.whole("PNUM")[f.first]
    panel = f.whole("SPANEL")[f.first]
    year = panel + wave - 1
    who, how = Roster(fam, wave, pnum), f.once("EINTTYPE")
    said = lambda c, a=None: np.where(told(f.once(a or flag_of(c))), f.once(c), np.nan)
    there = np.isin(f.once("THHLDSTATUS"), (1, 2))
    w = pd.DataFrame({"pid": f.key // 10, "wave": wave, "year": year, "when": year + .25, "event_proxy": (how == 2).astype(float)})
    met = there & (how != 3) & (f.once("linked") == 1) & (f.once("TAGE") >= 15)

    # partner and parents, by their numbers
    marital, number = said("EMS"), f.once("EPNSPOUSE")
    mate = who.find(np.where(number < 500, number, np.nan))
    other = who.find(f.once("EPNCOHAB"))
    mate = np.where(mate >= 0, mate, other)
    w["married"] = flag(marital <= 2, marital > 0)
    w["partner"] = flag((marital <= 2) | (f.once("EPNCOHAB") > 100), marital > 0)
    w["event_everwed"] = flag(marital <= 5, marital > 0)
    parent = (f.once("EPNPAR1") < 500) | (f.once("EPNPAR2") < 500)
    w["athome"] = flag(parent, told(f.once("APNPAR1")) | told(f.once("APNPAR2")))
    place = f.once("SHHADID").astype(np.int64)
    _, home = np.unique(fam * 10_000 + wave * 1000 + place, return_inverse=True)
    w["household"] = np.bincount(home, there)[home]
    w["region"] = said("RREGION_INTV")

    # children
    w["kids"] = said("TCEB")
    born = np.stack([f.once(f"TCBYR_{k}") for k in range(1, 8)], 1)
    known = np.stack([told(f.once(f"ACBYR_{k}")) for k in range(1, 8)], 1)
    youngest = np.where(np.isnan(born), -np.inf, born).max(1)
    w["youngest"] = np.where((w.kids > 0) & np.isfinite(youngest) & (known | np.isnan(born)).all(1), np.maximum(w["when"] - youngest - .5, .1), np.nan)

    # home
    tenure, share = said("ETENURE"), f.once("TVAL_HOME")
    head = np.isin(f.once("ERELRPE"), (1, 2))
    owns = (share > 0) | (of(share, mate) > 0)
    nobody = ~(np.nan_to_num(f.once("THVAL_HOME")) > 0)                  # no value, so no word on whose it is: the householder's
    w["owner"] = flag((tenure == 1) & np.where(nobody, head | (of(head, mate) == 1), owns), tenure > 0)

    # health
    w["health"] = 6 - said("EHLTSTAT")
    w["limits"] = flag(said("EDISABL") == 1, said("EDISABL") > 0)

    # work and pay
    w = w.assign(**december_work(f))
    before = year - 1
    price = to_2024(np.ones(len(w)), before)
    w["pay"] = (w.pop("_pay") * price).where(lambda v: v.between(2, 500))
    months = np.bincount(f.at, minlength=len(f.key))
    weeks = f.year(f["RWKSPERM"])
    w["weeks"] = np.where(months == 12, f.year(f["RMWKWJB"]) / np.maximum(weeks, 1), np.nan)
    hours = sum(np.nan_to_num(f[f"TWKHRS{k}"]) for k in range(1, 6))
    w["hoursyear"] = np.where(months == 12, f.year(hours), np.nan)

    # money
    parts = income_parts(f, how == 3)
    pay_said, pay_all = f.year(parts["pay_said"]), f.year(parts["pay"])
    enough = lambda some, whole: some >= LEAST * whole
    w["earnings"] = np.where((months == 12) & enough(pay_said, pay_all), np.maximum(f.year(f["TPEARN"]), 0) * price, np.nan)
    for name, total, by in (("income", "TFTOTINC", ("ERESIDENCEID", "RFAMNUM")), ("event_income_household", "THTOTINC", ("ERESIDENCEID",))):
        w[name] = np.where((months == 12) & enough(*together(f, parts, fam, *by)), np.maximum(f.year(f[total]), 0) * price, np.nan)
    w["x_spouse_earn"] = np.where(w.partner == 0, 0, of(w.earnings.to_numpy(), mate))

    # school
    enrolled, grade = f["RENROLL"], f["EEDGRADE"]
    enrolled_said = told(f["AENROLL"])
    regular = np.where(enrolled == 1, np.where(grade == 20, 0., 1.), 0.)
    w["student"] = flag(f.last(regular) == 1, (f.last(enrolled) > 0) & (f.last(enrolled_said) == 1))
    w["_went"] = np.where((months == 12) & (f.year(~enrolled_said) == 0), (f.year(regular) > 0).astype(float), np.nan)
    w["_grade"] = np.where((w.student == 1) & told(f.last("AEDGRADE")) & (f.last(grade) <= 18), f.last(grade), np.nan)
    w["_level"] = said("EEDUC")
    w["_ged"] = ((f.once("RGED") == 2) & w._level.isin([39, 40])).astype(float)      # with less than a year of college
    w["_degree"] = w._level.map(DEGREE).mask(w._ged == 1, 1)

    # who
    month, born_year = said("EDOB_BMONTH"), said("TDOB_BYEAR")
    age = said("TAGE")
    w["_born"] = np.where(np.isnan(born_year), w["when"] - age - .5, born_year + (np.where(np.isnan(month), 6.5, month) - .5) / 12)
    w["_woman"] = said("ESEX") - 1
    w["_abroad"] = said("EBORNUS") - 1
    w["fam"], w["weight4"] = fam, f.once("weight4")
    w = w[met].reset_index(drop=True)
    w["school"] = schooling(w)
    w["degree"] = w.groupby("pid")._degree.cummax()
    first = w.groupby("pid")
    people = pd.DataFrame({"fam": first.fam.first(), "survey": "sipp", "woman": first._woman.first(), "born": first._born.first(), "abroad": first._abroad.first(),
                           "weight4": first.weight4.first()}).reset_index()
    w["age"] = w["when"] - w.pid.map(people.set_index("pid").born)
    w = w[[c for c in w if not c.startswith("_") and c not in ("fam", "weight4", "wave")]].dropna(subset=["age"]).reset_index(drop=True).copy()
    people = people[people.pid.isin(w.pid)].reset_index(drop=True)
    check(people, w)
    return people, w
