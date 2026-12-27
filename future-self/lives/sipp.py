"""The Census Bureau's Survey of Income and Program Participation (SIPP), panels of 2014, 2018, 2020 and 2021, as the shared tables of panel.py. Each panel
meets the same people four times, a year apart, and asks about every month of the calendar year before.

    load(folder)       (people, waves) from sipp_open.parquet, which the keeper makes (official_sipp.py): one row per person and month, raw codes
    fieldwork(folder)  one row per person and wave in that file: met or not, how, and the weights

Instead of a folder both take anything that reads like a pyarrow ParquetFile, so that locked people need not be written out.

One wave is one interview: year is the year of the interview, `when` the spring of it, as the month is not published. Names and units are those of nlsya.py
and nlsy97.py. Checked against published figures, the CPS and the older surveys: see the end of the file.

What counts as an answer: only what this person, or somebody else in the household for them (event_proxy = 1), has said. The survey fills every gap with
other people's answers or a model; those are blank here, and an interview it made up as a whole is none. Left out altogether: people whose number may stand
for two (linked = 0). Amounts that were cut or replaced at the top are left as they are.

work        a job in the last week of December before the interview; absent without pay counts as working
hours       usual hours of all jobs held then
pay         job with the most hours, December's pay by the hour, with the year's tips, commissions, overtime and bonuses spread over its hours. Not for one's
            own business. Told after taxes by a tenth; the same people tell only 3% more when asked before taxes a year later, so it is left as it is
earnings    of the calendar year before, own business included; like income it counts if at least LEAST of it was said
income      of the family, month by month whoever belonged to it, over the calendar year before; without food stamps. Someone who left home in that year has
            the parents' income for the months before only if the parents are in the survey. event_income_household: of the whole household
student     enrolled in December, trade schools left out
school      years completed by December: the grade someone is in, else the highest level. Some college without a degree counts 12 or 13 years, in the older
            surveys, where grades are counted, 14 on average. Blank where nobody can say whether a year was added: see schooling
partner     the spouse, or an unmarried partner who lives there
kids        the count at the first interview and the children born since: see children
owner       the home is owned and this person or their partner is on the deed
athome      a parent lives there, step and adoptive parents included. Students away at college are often counted where they study, so that at 18 to 21 6 to 10
            points fewer live with a parent than in the CPS; from 22 on they agree, with nlsya.py within 3 points
health      better when somebody else answers: 6.1% fair or poor at 20 to 35 against 7.8% told by the person, for the same mix of people
region      1 to 4 as elsewhere, blank abroad
Not there: a person's own forecasts, mood, tests, parents' schooling, and whether a child is on the way.

Whoever moves out is seldom found again: of the young who leave their parents a third are met at a later interview, of those who stay five in six. So the
interviews after the first show too few who leave home, part or find a partner. movers.py has weights for that.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from .panel import check, to_2024
from .where import OPEN

# Status flags. 0 not asked, because another answer settles it; 1 said; 3 follows from other answers; 6 said as a range. 2, 4, 5 and 8 were filled in with
# other people's answers or a model. Sums have 9: their parts decide
SAID, FILLED = (0, 1, 3, 6), (2, 4, 5, 8)
LEAST = .8                                                              # a sum counts if at least this share of it was said
LINES, FIRST = range(1, 8), (1, 2, 3)                                   # up to seven jobs in a year; the keeper took all details of the first three
RATES = ["HOURLY", "ANNSAL", "WKLY", "BWKLY", "MTHLY", "SMTHLY", "OTHER"]      # pay is told by the hour, year, week, two weeks, month, half month or otherwise
EXTRA = ["CXAMT", "TXAMT", "OXAMT", "BXAMT"]                            # commission, tips, overtime, bonus of the month
# Level of school: the least and the most years it can stand for, and the years written down when nothing more is known
STEPS = {31: (0, 0, 0), 32: (1, 4, 3), 33: (5, 6, 6), 34: (7, 8, 8), 35: (9, 9, 9), 36: (10, 10, 10), 37: (11, 11, 11), 38: (11, 12, 11), 39: (12, 12, 12),
         40: (12, 12, 12), 41: (13, 15, 13), 42: (14, 15, 14), 43: (16, 17, 16), 44: (17, 19, 18), 45: (19, 20, 19), 46: (19, 20, 20)}
GED = (8, 10, 10)                                                       # as in nlsy97.py a GED does not count as twelve years
DEGREE = {**{k: 0 for k in range(31, 39)}, 39: 2, 40: 2, 41: 2, 42: 3, 43: 4, 44: 5, 45: 6, 46: 6}
# Parts of income besides pay, each with a flag of its own. The survey spreads a year's amounts over the months
PROPERTY = [f"{who}{what}INC" for what in ("CHK", "ICHK", "SAV", "MM", "CD", "GOVS", "MCBD", "MF", "ST") for who in ("TJS", "TJO", "TO")] + \
           ["TJSRPNETINC", "TJORPNETINC", "TORPNETINC", "TANNINC", "TTRINC", "TOINVINC"]
MONTHLY = ["TTANF_AMT", "TSSI_AMT", "TGA_AMT", "TVA2AMT", "TSSSAMT", "TSSCAMT", "TUC1AMT", "TUC2AMT", "TUC3AMT", "TWCAMT", "TVA1AMT", "TVA3AMT", "TVA4AMT", "TVA5AMT",
           *(f"TRET{i}AMT" for i in range(1, 9)), *(f"TDIS{i}AMT" for i in range(1, 11)), "TCSAMT", "TALIAMT", "TFCCAMT"]
YEARLY = ["TLMPAMT", "TDEFERAMT", "TMINC_AMT", "TIRA_INC_AMT", "TTHR_INC_AMT", "TPENLUMPAMT", "TDRAW_AMT"]


class File:
    """sipp_open.parquet, one column at a time: it is too wide to be held at once. Rows are people by month, an interview is a person and a wave."""

    def __init__(self, folder):
        self.file = folder if hasattr(folder, "read") else pq.ParquetFile(f"{folder}/sipp_open.parquet")
        self.names = set(self.file.schema_arrow.names)
        pid, wave, self.month = (self.whole(c) for c in ("pid", "SWAVE", "MONTHCODE"))
        self.key, self.first, self.at = np.unique(pid * 10 + wave, return_index=True, return_inverse=True)      # at: the interview of each row
        self.december = np.full(len(self.key), -1)
        december = np.where(self.month == 12)[0]
        self.december[self.at[december]] = december

    def __contains__(self, c):
        return c in self.names

    def column(self, c):
        return self.file.read(columns=[c], use_threads=False)[c]

    def __getitem__(self, c) -> np.ndarray:
        """One number per row, missing where blank."""
        return self.column(c).to_numpy().astype(np.float64)

    def whole(self, c) -> np.ndarray:
        return self.column(c).to_numpy().astype(np.int64)

    def codes(self, c) -> np.ndarray:
        """A column of texts as numbers, 0 where blank."""
        return self.column(c).combine_chunks().dictionary_encode().indices.fill_null(-1).to_numpy(zero_copy_only=False).astype(np.int64) + 1

    def once(self, c) -> np.ndarray:
        """What does not change within an interview: one number per interview."""
        return self[c][self.first]

    def said(self, c) -> np.ndarray:
        """The same, missing where the survey filled it in."""
        return np.where(said(self.once("A" + c[1:])), self.once(c), np.nan)

    def last(self, v) -> np.ndarray:
        """December's value of a column, or of numbers by row; missing for people without that month."""
        v = self[v] if isinstance(v, str) else v
        return np.where(self.december >= 0, v[self.december], np.nan)

    def year(self, v) -> np.ndarray:
        """The sum over the months, blanks as nothing."""
        return np.bincount(self.at, np.nan_to_num(v), len(self.key))


def said(flag) -> np.ndarray:
    return np.isin(flag, SAID)


def filled(flag) -> np.ndarray:
    return np.isin(flag, FILLED)


def when_known(yes, known) -> np.ndarray:
    return np.where(known, np.asarray(yes, float), np.nan)


def seat(fam, wave, number) -> np.ndarray:
    """One number for a person and wave, from the number within the sample unit; -1 if that is no person's."""
    return np.where((number > 100) & (number < 500), fam * 10_000 + wave * 1000 + np.nan_to_num(number).astype(np.int64), -1)


def find(seats, want) -> np.ndarray:
    """Row numbers of the interviews on these seats, -1 where there is none."""
    order = np.argsort(seats)
    i = order[np.minimum(np.searchsorted(seats, want, sorter=order), len(order) - 1)]
    return np.where((seats[i] == want) & (want >= 0), i, -1)


def of(v, i, none=np.nan) -> np.ndarray:
    """The values of the people at rows i."""
    return np.where(i >= 0, np.asarray(v)[i], none)


# ---- how much of the income was said ----

def pay_said(f: File, j: int) -> np.ndarray:
    """By row: nothing about the pay of job j was filled in; the hours matter to people paid by the hour."""
    ok = np.ones(len(f.at), bool)
    for c in [f"AJB{j}_{u}{k}" for u in ("PAYHR", *RATES) for k in FIRST] + [f"AJB{j}_{x}" for x in ("GAMT1", *EXTRA)]:
        if c in f:
            ok &= ~filled(f[c])
    by_hour = f[f"EJB{j}_PAYHR1"] == 2
    for k in FIRST:
        if f"AJB{j}_JOBHRS{k}" in f:
            ok &= ~(by_hour & filled(f[f"AJB{j}_JOBHRS{k}"]))
    return ok


def income_parts(f: File, made_up: np.ndarray) -> dict:
    """By row, in absolute amounts: pay_said and pay, said and all (of all income). Nobody said what is in a made-up interview."""
    n = len(f.at)
    out, signed = {k: np.zeros(n) for k in ("pay_said", "pay", "said", "all")}, np.zeros(n)

    def put(v, ok, pay=False):
        v = np.nan_to_num(v)
        signed[:] += v
        for whole, some in (("all", "said"), ("pay", "pay_said"))[:1 + pay]:
            out[whole] += np.abs(v)
            out[some] += np.where(ok, np.abs(v), 0)
    for j in LINES:
        put(f[f"TJB{j}_MSUM"], pay_said(f, j), pay=True)
    put(np.nan_to_num(f["TPEARN"]) - signed, ~np.any([filled(f[f"AJB{j}_PRFTB"]) for j in FIRST], axis=0), pay=True)      # the rest of all pay: profits of one's own business
    size, some = np.zeros(len(f.key)), np.zeros(len(f.key))             # property: which share of the year's amounts was said
    for c in PROPERTY:
        v = np.abs(np.nan_to_num(f.once(c)))
        size, some = size + v, some + np.where(said(f.once("A" + c[1:])), v, 0)
    share = np.where(size > 0, some / np.maximum(size, 1e-9), 1)[f.at]
    v = np.nan_to_num(f["TPPRPINC"])
    signed += v
    out["all"] += np.abs(v)
    out["said"] += np.abs(v) * share
    for c in MONTHLY + YEARLY:
        put(f[c] / (12 if c in YEARLY else 1), said(f["A" + c[1:]]))
    rest = np.abs(np.nan_to_num(f["TPTOTINC"]) - signed)                # survivors' benefits and life insurance, which were not taken: nobody can tell who said them
    out["all"] += np.where(rest > 50, rest, 0)                          # smaller gaps come from months of unequal length
    for k in ("said", "pay_said"):
        out[k] = np.where(made_up[f.at], 0, out[k])
    return out


def together(f: File, parts: dict, fam: np.ndarray, family: bool) -> np.ndarray:
    """The share of the year's income that was said, over everybody someone lived with month by month: their family, or the whole household."""
    code = ((fam[f.at] * 10 + f.key[f.at] % 10) * 100 + f.month) * 10_000 + f.codes("ERESIDENCEID")
    if family:
        code = code * 100 + np.nan_to_num(f["RFAMNUM"]).astype(np.int64)
    _, group = np.unique(code, return_inverse=True)
    some, whole = (f.year(np.bincount(group, parts[k])[group]) for k in ("said", "all"))
    return np.where(whole > 0, some / np.maximum(whole, 1e-9), 1)


# ---- work in the last week of December ----

def december_work(f: File) -> dict:
    """work, looking, hours of all jobs and _pay per hour of the main one, the job with the most hours."""
    five, n = f.last("RWKSPERM") == 5, len(f.key)
    week = lambda c: np.where(five, f.last(c + "5"), f.last(c + "4"))
    status = week("RWKESR")
    have, real, hours, hours_said, most, pay = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n), np.ones(n, bool), np.zeros(n), np.full(n, np.nan)
    for j in LINES:
        job = f"JB{j}_"
        held = (f.last(f"E{job}EMONTH") >= 12) & (f.last(f"E{job}ENDWK") >= 52)
        have |= held
        real |= held & ~np.any([filled(f.last(f"A{job}{x}")) for x in ("JBORSE", "BMONTH", "EMONTH", "ENDWK")], axis=0)
        usual, usual_said, wage_said = np.full(n, np.nan), np.zeros(n, bool), np.zeros(n, bool)
        for k in FIRST:                                                 # hours and pay may change twice in a year: the last ones hold in December
            if f"T{job}JOBHRS{k}" in f:
                v = f.last(f"T{job}JOBHRS{k}")
                usual, usual_said = np.where(np.isnan(v), usual, v), np.where(np.isnan(v), usual_said, said(f.last(f"A{job}JOBHRS{k}")))
            if f"E{job}PAYHR{k}" in f:
                how = [f.last(c) for c in (f"A{job}{u}{k}" for u in ("PAYHR", *RATES, *(["GAMT"] if k == 1 else []))) if c in f]
                wage_said = np.where(np.isnan(f.last(f"E{job}PAYHR{k}")), wage_said, ~np.any([filled(a) for a in how], axis=0))
        hours += np.where(held, np.nan_to_num(usual), 0)
        hours_said &= ~held | (usual_said & (usual > 0))
        # commission, tips, overtime and bonus come and go: what they came to over the year for each hour worked
        extra, extra_said, year_hours = np.zeros(n), np.zeros(n), np.zeros(n)
        for x in EXTRA if j in FIRST else []:
            v = f[f"T{job}{x}"]
            extra += f.year(v)
            extra_said += f.year(np.where(said(f[f"A{job}{x}"]), v, 0))
        for k in range(1, 6):
            year_hours += f.year(f[f"T{job}WKHRS{k}"])
        worked = week(f"T{job}WKHRS")
        wage = week(f"T{job}WKSUM") / np.where(worked > 0, worked, np.nan)      # nobody has a wage in a week away without pay
        rate = wage + extra / np.maximum(year_hours, 1)
        ok = np.where(wage_said & usual_said, wage, 0) + extra_said / np.maximum(year_hours, 1) >= LEAST * rate
        main = held & (np.nan_to_num(usual) > most)
        most, pay = np.where(main, usual, most), np.where(main, np.where(ok, rate, np.nan), pay)
    work = np.where(status <= 3, when_known(True, real | ~have), when_known(False, status > 3))
    return dict(work=work, looking=np.where(np.isnan(work), np.nan, status == 4), hours=np.where(work == 1, np.where(hours_said & (hours > 0), np.minimum(hours, 100), np.nan), work),
                _pay=np.where(work == 1, pay, np.nan))


# ---- children and school: what has changed since the interview before ----

def by_wave(w: pd.DataFrame) -> np.ndarray:
    """Row numbers of each person's interviews of waves 1 to 4, -1 where there is none."""
    person = np.unique(w.pid, return_inverse=True)[1]
    out = np.full((person.max() + 1, 5), -1)
    out[person, w.wave] = np.arange(len(w))
    return out[:, 1:]


def children(w: pd.DataFrame, born: np.ndarray, sure: np.ndarray) -> np.ndarray:
    """The count of the first interview and the children born since. born: birth years told at each interview, sure: none of them was filled in.

    The count itself (_count) also goes up when a child is told that had been left out before. So a new child needs a birth year since the last interview as
    well, or a baby of theirs that joined the household (_baby: the wave in which the last one did). If only the year says so, nobody can tell: dates near a
    birth are shifted for some people, on purpose.
    """
    out, row, count, year = np.full(len(w), np.nan), by_wave(w), w._count.to_numpy(float), w.year.to_numpy()
    kids, then = np.full(len(row), np.nan), np.full(len(row), -1)       # what is known so far, and from which interview
    for i in row.T:
        here = (i >= 0) & ~np.isnan(of(count, i))
        start = here & np.isnan(kids)
        old = here & ~start
        y0 = of(year, then, 9999)
        now, before = np.nan_to_num(born[i]), np.nan_to_num(born[then])
        that_year = (now == y0[:, None]).sum(1)                         # born in the year of the interview before: some had been told then
        dated = (now > y0[:, None]).sum(1) + np.maximum(that_year - (before == y0[:, None]).sum(1), 0)
        more, dates_said = of(count, i) - of(count, then), sure[i] & (sure[then] | (that_year == 0))
        baby = of(w._baby, i, 0) > of(w.wave, then, 9)
        yes, no = baby | (dates_said & (dated > 0) & (more > 0)), np.where(dates_said, dated == 0, more <= 0)
        new, got = np.where(yes, np.maximum(np.minimum(dated, more), 1), 0), old & (yes | no)
        kids = np.where(start, of(count, i), np.where(got, kids + new, kids))
        then = np.where(start | got, i, then)
        out[i[start | got]] = kids[start | got]
    return out


def schooling(w: pd.DataFrame) -> np.ndarray:
    """Years of school completed by December. Read from _level, _ged, _grade (the grade someone is in in December), _went (in regular school at any time of the
    year: 1, 0 or unknown) and _degree. A level leaves open how many years were completed; the grade says it.

    Whoever was not in school since the interview before keeps the years known then. For the others a year was added for certain if even the least the new
    level or grade can mean is more than before, or if a higher degree was reached; none was added for certain if the most it can mean is no more. In between
    nobody can say, and the years are missing.
    """
    low, high, usual = (np.where(w._ged == 1, GED[k], w._level.map({a: v[k] for a, v in STEPS.items()})).astype(float) for k in (0, 1, 2))
    grade = w._grade.where(~((w._level >= 43) & (w._grade <= 16) & (w.age >= 25))).to_numpy(float)      # in college again after a degree
    done = np.where(grade <= 17, grade - 1, np.nan)                     # in the second year of college: one year completed
    low, high, usual = (np.where(np.isnan(done), v, done) for v in (low, high, usual))
    later = grade == 18                                                 # the second year after a first degree, or a later one
    low, high, usual = np.where(later, np.fmax(low, 17), low), np.where(later, np.fmax(high, 19), high), np.where(later, np.fmax(usual, 17), usual)
    degree, ged, went_at = w._degree.fillna(-1).to_numpy(float), w._ged.to_numpy(float), w._went.to_numpy(float)

    out, row = np.full(len(w), np.nan), by_wave(w)
    n = len(row)
    years, least, most, best, went = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan), np.full(n, -1.), np.zeros(n, bool)
    for i in row.T:
        here = i >= 0
        went |= of(went_at, i) != 0                                     # in school since the last known years, or nobody can say
        lo, hi, use, d = (of(v, i) for v in (low, high, usual, degree))
        start = np.isnan(years) & ~np.isnan(lo)
        old = here & ~np.isnan(years)
        rise = old & went & ((lo > most) | ((d >= 3) & (d > best) & (best >= 0)))
        same = old & ~rise & (~went | (hi <= least))
        years = np.where(start, use, np.where(rise, np.fmax(use, years + 1), years))
        tight = same & (np.fmax(lo, least) <= np.fmin(hi, most))        # the same years, now known better
        least, most = np.where(start, np.where(of(ged, i) == 1, use, lo), np.where(rise, np.fmax(lo, least + 1), np.where(tight, np.fmax(lo, least), least))), \
            np.where(start, hi, np.where(rise, np.fmax(hi, least + 1), np.where(tight, np.fmin(hi, most), most)))
        best, known = np.where(here, np.fmax(best, d), best), start | rise | same
        out[i[known]] = years[known]
        went &= ~known
    return out


# ---- the tables ----

def interviews(f: File) -> pd.DataFrame:
    """One row per person and wave in the file: who they are, whether and how they were met."""
    panel, wave, how = f.whole("SPANEL")[f.first], f.key % 10, f.once("EINTTYPE")
    met = np.isin(f.once("THHLDSTATUS"), (1, 2)) & (how != 3) & (f.once("TAGE") >= 15)      # in the household on the day, and somebody answered
    return pd.DataFrame({"pid": f.key // 10, "fam": f.whole("fam")[f.first], "wave": wave, "year": panel + wave - 1, "met": met, "how": how, "linked": f.whole("linked")[f.first]})


def load(folder=OPEN) -> tuple[pd.DataFrame, pd.DataFrame]:
    f = File(folder)
    w = interviews(f)
    w["when"], w["event_proxy"] = w.year + .25, (w.how == 2).astype(float)
    fam, wave, year = (w[c].to_numpy() for c in ("fam", "wave", "year"))
    seats, there = seat(fam, wave, f.once("PNUM")), np.isin(f.once("THHLDSTATUS"), (1, 2))
    known_age, sex = f.said("TAGE"), f.said("ESEX")
    birth = np.where(np.isnan(f.said("TDOB_BYEAR")), w.when - known_age - .5, f.said("TDOB_BYEAR") + (np.nan_to_num(f.said("EDOB_BMONTH"), nan=6.5) - .5) / 12)

    # partner, parents, home
    marital, partner = f.said("EMS"), f.once("EPNCOHAB")
    mate = find(seats, seat(fam, wave, np.where(partner > 0, partner, f.once("EPNSPOUSE"))))
    w["married"], w["event_everwed"] = when_known(marital <= 2, marital > 0), when_known(marital <= 5, marital > 0)
    w["partner"] = when_known((marital <= 2) | (partner > 0), marital > 0)
    parents = [f.once("EPNPAR1"), f.once("EPNPAR2")]
    w["athome"] = when_known((parents[0] < 500) | (parents[1] < 500), ~filled(f.once("APNPAR1")))
    home = np.unique((fam * 10 + wave) * 10_000 + f.codes("SHHADID")[f.first], return_inverse=True)[1]
    w["household"] = np.bincount(home, there)[home]
    w["region"] = np.where(f.once("RREGION_INTV") <= 4, f.once("RREGION_INTV"), np.nan)
    tenure, share, head = f.said("ETENURE"), f.once("TVAL_HOME") > 0, np.isin(f.once("ERELRPE"), (1, 2))
    valued = f.once("THVAL_HOME") > 0                                   # the value of a home stands with the people on its deed; bought since December it has none yet
    whose = np.where(valued, share | of(share, mate, False), head | of(head, mate, False))
    w["owner"] = when_known((tenure == 1) & whose, tenure > 0)

    # health
    w["health"] = 6 - f.said("EHLTSTAT")
    w["limits"] = when_known(f.said("EDISABL") == 1, f.said("EDISABL") > 0)

    # work and pay
    w = w.assign(**december_work(f))
    price = to_2024(np.ones(len(w)), year - 1)
    w["pay"] = (w._pay * price).where(lambda v: v.between(2, 500))
    whole = np.bincount(f.at, minlength=len(f.key)) == 12               # in the file for all of the year
    w["weeks"] = np.where(whole, f.year(f["RMWKWJB"]) / np.maximum(f.year(f["RWKSPERM"]), 1), np.nan)
    w["hoursyear"] = np.where(whole & ~(w.work.isna() | w.hours.isna()), sum(f.year(f[f"TWKHRS{k}"]) for k in range(1, 6)), np.nan)

    # money of the year before
    parts = income_parts(f, w.how.to_numpy() == 3)
    some, every = f.year(parts["pay_said"]), f.year(parts["pay"])
    usd = lambda c, ok: np.where(whole & ok, np.maximum(f.year(f[c]), 0) * price, np.nan)
    w["earnings"] = usd("TPEARN", some >= LEAST * every)
    w["income"], w["event_income_household"] = usd("TFTOTINC", together(f, parts, fam, True) >= LEAST), usd("THTOTINC", together(f, parts, fam, False) >= LEAST)
    del parts

    # school in December. The screening question has flag 4 for many who went on from the year before; what counts is whether the months were said
    enrolled, grade = f["RENROLL"] == 1, f["EEDGRADE"]
    regular, asked = enrolled & (grade != 20), f.once("EED_SCRNR")      # 20: a trade school
    known = (f.year(filled(f["AEDMONTH"])) == 0) & ((asked == 1) | ((asked == 2) & said(f.once("AED_SCRNR"))))
    w["student"] = when_known(f.last(regular) == 1, known)
    w["_went"] = when_known(f.year(regular) > 0, known & whole)
    w["_grade"] = np.where((w.student == 1) & said(f.last("AEDGRADE")) & (f.last(grade) <= 18), f.last(grade), np.nan)
    w["_level"] = f.said("EEDUC")
    w["_ged"] = ((f.once("RGED") == 2) & w._level.isin([39, 40])).astype(float)      # with less than a year of college
    w["_degree"] = w._level.map(DEGREE).mask(w._ged == 1, 1)

    # children, and the babies on the list of the household: own children with a number of a later wave, born in that year or the one before
    w["_count"] = f.said("TCEB")
    born = np.stack([f.once(f"TCBYR_{k}") for k in range(1, 8)], 1)
    sure = ~np.stack([filled(f.once(f"ACBYR_{k}")) for k in range(1, 8)], 1).any(1)
    came = f.once("PNUM") // 100
    newborn = there & (came >= 2) & (np.floor(birth) >= year - wave + came - 1)
    baby, last_birth = np.zeros(len(w)), np.full(len(w), -np.inf)
    for number, kind in zip(parents, ("EPAR1TYP", "EPAR2TYP")):
        i = find(seats, np.where(there & (f.once(kind) == 1), seat(fam, wave, number), -1))      # biological children
        q = i >= 0
        np.maximum.at(last_birth, i[q], birth[q])
        np.maximum.at(baby, i[q & newborn], came[q & newborn])
    w["_baby"] = baby
    latest = np.where(np.isnan(born), -np.inf, born).max(1)
    latest = np.where(np.floor(last_birth) == latest, last_birth, latest + .5)       # at home: the month is known too
    w["_youngest"] = np.where(sure & np.isfinite(latest), np.maximum(w.when - latest, .1), np.nan)

    w["_born"], w["_woman"], w["_abroad"], w["_weight4"] = birth, sex - 1, f.said("EBORNUS") - 1, f.once("weight4")
    keep = (w.met & (w.linked == 1)).to_numpy()
    w, born, sure = w[keep].reset_index(drop=True), born[keep], sure[keep]
    first = w.groupby("pid")
    people = pd.DataFrame({"fam": first.fam.first(), "survey": "sipp", "woman": first._woman.first(), "born": first._born.first(), "abroad": first._abroad.first(),
                           "weight4": first._weight4.first()}).reset_index()
    w["age"] = w.when - w.pid.map(people.set_index("pid").born)
    w["kids"] = children(w, born, sure)
    w["youngest"] = w._youngest.where(w.kids > 0)
    w["school"] = schooling(w)
    w["degree"] = w.groupby("pid")._degree.cummax()
    w = w[[c for c in w if not c.startswith("_") and c not in ("fam", "wave", "met", "how", "linked")]].dropna(subset=["age"])
    w = w[w.age >= 14].reset_index(drop=True).copy()
    people = people[people.pid.isin(w.pid)].reset_index(drop=True)
    check(people, w)
    return people, w


def fieldwork(folder=OPEN) -> pd.DataFrame:
    """One row per person and wave in the file, children and people not met included. how: 1 answered, 2 somebody else in the household did, 3 the survey made
    the interview up. weight: how many people in the country someone stands for in December, all panels of that year together; weight4: the same for those
    followed over all four waves. fair: `weight` for the people of load(), who also stand for those around them who are not in it because their interview was
    made up: these are often grown children at home. arrived: year of arrival in the US, the last one of a band; the bands differ from year to year."""
    f = File(folder)
    w = interviews(f)
    w = w.assign(age=f.once("TAGE"), abroad=f.said("EBORNUS") - 1, arrived=f.said("TYRENTRY"), weight=f.last("WPFINWGT"), weight4=f.once("weight4"))
    here = np.isin(f.once("THHLDSTATUS"), (1, 2)) & (w.age >= 15)
    parent = (f.once("EPNPAR1") < 500) | (f.once("EPNPAR2") < 500)
    couple = (f.once("EPNCOHAB") > 0) | (f.once("EPNSPOUSE") > 0)
    place = np.select([parent, couple, np.isin(f.once("ERELRPE"), (1, 2))], [0, 1, 2], 3)      # with a parent, with a partner, head of the household, other
    like = [w.year, w.wave, f.once("ESEX"), np.searchsorted([15, 18, 20, 22, 25, 30, 36, 45, 65], w.age, side="right"), place]
    all_, met = np.where(here, np.nan_to_num(w.weight), 0), np.where(w.met & (w.linked == 1), np.nan_to_num(w.weight), 0)
    total, told = (pd.Series(v).groupby(like).transform("sum").to_numpy() for v in (all_, met))
    return w.assign(fair=met * np.minimum(total / np.maximum(told, 1e-9), 4))


# CHECKED on 27 December 2026, open people, weighted. The CPS is that of the same month: December for work, school and pay, March for the rest.
# Size: 113,035 people with 272,655 interviews; 13,289 of 16 to 35 at the first interview also have a fourth, 10,135 of them count here. Those who were met
#   four times are fewer among the young who live with a parent (30%) than among owners (44%).
# First interviews of 2014, 2018, 2019, 2020, 2021 and 2024 minus the CPS, 25 to 35, points: work +.5, student +.9, partner +1.3, married +.3, with a parent
#   +.5, bachelor's or more +1.8, fair or poor health +1.3, hours +.2, pay +6%, family income -13% (-9% with everything that was filled in). At 16 to 24:
#   work -1.8, student +2.4, partner +.2, with a parent -3.5, hours -.9, pay +1%, income -29%. The distance is the same in all panels, but not for owners (3
#   too few, in 2020 and 2024 7 to 9) and health (as in the CPS in 2014, 1 to 3 points worse since).
# Fourth interviews of 2017 and 2021 beside first ones of 2018 and 2021, 19 to 24: 12 points too many with a parent, 7 too few with a partner, family income
#   .4 too high in logs. Work, school, marriage, children, health, hours and pay show no difference beyond chance.
# Children: women of 20 to 35 tell of 1.00 of the births of the last five years by the official rates (.92 to 1.02 by panel; .80 in 2024, whose sample has too few
#   mothers of small children), men of 85 to 94% as many as women. A new child between two interviews: 77 a year per 1000 women at 20 to 24 (official 77),
#   109 at 25 to 29 (104), 105 at 30 to 34 (102), in 2014 to 2016. A third of the rises of the survey's own count are corrections and no births.
# Income: 80% of the interviews at 16 to 39 count; 87% if half of it had to be said, 46% if all of it (since 2018 11%). The rule leaves the median of those of
#   20 to 24 9% and of the others 1 to 5% below that of everybody.
# School, first to fourth interview: unknown for 5% at 16 to 19, 14% at 20 to 24, 20% at 25 to 29 and 24% at 30 to 35.
