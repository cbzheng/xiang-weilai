"""NLSY79, official files: people born 1957-64, met in 30 rounds from 1979 to 2022, as the shared tables of panel.py.

    load(folder)       (people, waves) from nlsy79_open.parquet
    truth(folder)      what was so exactly 60 months after each interview, from dated records
    fieldwork(folder)  one row per person and round: met or not and why, and the weight

ASK says which question feeds which column, by the question names of the survey's codebook. A name comes back round after
round, so few years need spelling out: a round uses the first name on the line that it asked and that got an answer.
want79.csv turns names and rounds into column numbers (rnum); the keeper extracts those columns.

Known at the interview: every value is taken from its own round's file. Answers that a round skipped because nothing had
changed are carried forward. Not used: cross-round summaries, HGCREV before 1994 (corrected with hindsight), race.
Three health interviews, at about 40, 50 and 60, exist only as cross-round columns with the year they were held; the keeper
puts them in nlsy79_dated.parquet, blank where that year is after the cut, and they count in that year only.

work        a job or active service in the week of the interview, from the weekly record (DOI_EMPLOYED); 1979 from the
            Current Population Survey questions (ESR)
hours       all jobs held at the interview together; more than 100 a week is set to 100
pay         main job, usual pay per hour with tips and overtime; under $2 or over $500 in 2024 dollars is taken as an error. In 2022 the
            survey replaces the highest answers by their average, before that it gives them as told
earnings    wages, military pay (asked until 2016) and own business or farm last calendar year; losses count as 0
income      R and relatives by blood or marriage in the household; not an unmarried partner
hoursyear, weeks   civilian work only, so missing for anyone in the armed forces at the time
school      grows only through answers of people who attended since the last interview. In 2008-14 everybody was asked again, and
            a fifth of the others named a higher grade than before. Taken out of the questionnaire during the 2020 round, so only
            part of the people have it then (student too), and not asked in 2022
married     not separated. BLS tables count separated people as married, which gives 3 to 4 points more
owner       R or spouse owns the home. Not asked in 1991 and 2002. In 2018 the only question on it is one that in 2016 went to
            people who had missed the round before: see one_round
limits      health limits the kind or amount of work, or rules it out. BLS tables leave out the last group (2 to 3 points)
mood        the same seven CES-D questions every time, asked of all in 1992, 1994, 2020 and 2022, else at about 40, 50 and 60. From
            2018 on the answers to choose from read differently: the lowest was "rarely, none of the time, 1 day" and is now "none
            at all or less than 1 day"
Amounts at the top are averages of the top 2% (NLS hides the real ones) and are left as they are, but for TOP_INCOME.
"""
from __future__ import annotations
import os
import re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from .panel import to_2024, check

OPEN = "/home/user/lifework/data/open"
ROUNDS = [*range(1979, 1995), *range(1996, 2023, 2)]
# In these rounds a few extreme answers pull the average that stands for the top 2% up to $2-3 million. The round before is used, in 2024 dollars.
TOP_INCOME = {1989: 276_000, 1992: 384_000, 1996: 412_000}
# The rounds after 2016 were sealed before anyone saw them, so for them it is a rule: above $2 million, the value of 2016.
TOP_LATER = {"over": 2_000_000, "use": 1_221_000}

# {} = two digits of the year, # = number of the job, person, child, marriage or gap, @ = only these years
ASK = {
    # who
    "fam": "HHID", "woman": "SAMPLE_SEX", "born_y": "Q1-3_A~Y", "born_m": "Q1-3_A~M", "mother": "HGC-MOTHER", "father": "HGC-FATHER",
    "afqt": "AFQT-3", "at14": "FAM-7", "siblings": "FAM-28A", "birthplace": "FAM-2A@1979", "mom_y": "FAM-MOM_Y", "mom_age": "FAM-MOM_AGE",
    "cross": "C_SAMPWEIGHT@1979", "home_income": "HHS-TNFI_TRUNC",
    # when, and who was lost
    "month": "CURDATE~M", "year": "CURDATE~Y", "money_year": "PAST_CALENDAR_YEAR", "lost": "RNI", "weight": "SAMPWEIGHT",
    # work now
    "works": "DOI_EMPLOYED", "esr": "ESR_COL", "situation": "RETIRE_EXP_P2_1A Q7-38",
    "gap_y": "Q7-11.#~Y@2000-2022", "gap_m": "Q7-11.#~M@2000-2022", "gap_look": "Q7-12.#@2000-2022",
    "job_now": "QES-23.#", "job_main": "QES-52.#@1980-1992",
    "hours_main": "CPS-HOURS_WORKED_WEEK_ALL CPS-QES-52A", "hours_job": "HOURS_WORKED_WEEK_ALL.#", "hours_usual": "QES-52A.#",
    "pay_main": "CPSHRP", "pay_job": "HRP# HRP_TRUNC#", "tenure_job": "TENURE#",
    "class_main": "CPS-QES-56C", "class_job": "COWALL-EMP.#@1994-2022", "union_job": "QES-88C.# QES-88B.#", "member_job": "QES-88A.#",
    "occ_main": "CPSOCC70", "occ_job": "OCCALL-EMP.#@1994-2022", "liking": "CPS-QES-89 QES-89.01",
    # work since
    "hoursyear": "HRSWK-PCY", "weeks_worked": "WKSWK-SLI", "weeks_gone": "WKSSINCELI", "weeks_lost": "WKSUNACCT-SLI", "forces": "MILWK-PCY", "jobs": "QES-B",
    # money
    "wages": "Q13-5_TRUNC_REVISED Q13-5_TRUNC Q13-5", "wages_young": "INCOME-24", "military": "Q13-3_TRUNC Q13-3",
    "business": "Q13-9_TRUNC_REVISED Q13-9_TRUNC Q13-9", "income": "TNFI_TRUNC", "family": "FAMSIZE",
    "sp_wages": "Q13-18_TRUNC_REVISED Q13-18_TRUNC Q13-18", "sp_military": "Q13-16_TRUNC Q13-16",
    "sp_business": "Q13-24_TRUNC_REVISED Q13-24_TRUNC Q13-24", "wealth": "TNFW_TRUNC", "sell_all": "Q13-141",
    "help": "Q13F-43A Q13A-43A Q13-43A Q13F-6B Q13A-6B Q13SSI-43A INCOME-8 INCOME-9 "
            "Q13RECIP-4~000001 Q13RECIP-4~000002 Q13RECIP-4~000003",
    # school
    "enrolled": "Q3-1B", "attended": "Q3-1", "grade": "Q3-4", "diploma": "Q3-8", "which": "Q3-8A", "top_degree": "Q3-10B",
    "new_degree": "TRN-8A_# DEGREE-1A_#",
    # family
    "marital": "MARSTAT-KEY", "cohabits": "HH5-5", "member": "HHI_FINAL_RELCODE.#",
    "kids": "NUMKID{}@1982-2022", "kids_any": "Q9-72@1979 Q9-69@1980-1981", "kids_new": "FER-2A@1979-1981",
    "child_y": "C#DOB{}_Y C#DOB{}~Y", "child_m": "C#DOB{}_M C#DOB{}~M",
    "wed_y": "YRBG#M{}", "wed_m": "MOBG#M{}", "wed_end": "YREN#M{}", "wed_end_m": "MOEN#M{}", "weddings": "MAR-2",
    "change": "Q2-5A1_#@1980-1992 MARST-CHNG#-TYPE", "change_y": "Q2-5B1_#_Y@1979-1992 Q2-5A1_#_Y@1985-1989 Q2-5B2_#_Y@1986 MARST-CHNG#-DATE~Y",
    "change_m": "Q2-5B1_#_M@1979-1992 Q2-5A1_#_M@1982-1985 MARST-CHNG#-DATE~M",
    # home
    "owner": "Q13-117 NFA_1 FORECLOSURE-2 RETIRE_HOUSEVALUE_1", "stayed_owner": "CIR-ELIG_1", "rent_own": "CIR-ELIG_2",
    "place": "HH1-1", "place_other": "HHI1-1X", "region": "REGION", "urban": "URBAN-RURAL", "moved": "MIGR-1 ADDRESS",
    # health and habits
    "cannot": "Q11-3", "kind": "Q11-4", "amount": "Q11-5", "cesd": "CESD_SCORE_7_ITEM",
    "held40": "H40-SOURCEYR", "health40": "H40-SF12-2", "cesd40": "H40-CESD_SCORE_7_ITEM",
    "held50": "H50-SOURCEYR", "health50": "H50SF12-2", "cesd50": "H50-CESD_SCORE_7_ITEM",
    "held60": "H60-SOURCEYR", "health60": "H60SF12-2", "cesd60": "H60-CESD_SCORE_7_ITEM",
    "pounds": "Q11-9", "tall": "HEALTH-HEIGHT", "feet": "FFER-51A Q11-10_A Q11-H60-10_A", "inches": "FFER-51B Q11-10_B Q11-H60-10_B",
    "insured": "Q11-79", "insured_home": "HEALTH-28", "smokes": "DS-5", "smoked100": "DS-2", "smoked_daily": "DS-3A", "not_daily": "DS-3",
    "tried": "DRUG-1", "last_cigarette": "DRUG-2", "packs": "DS-7@1984", "days_drank": "Q12-5", "drank": "Q12-3", "ever_drank": "ALCH-1",
    "church": "R_REL-3", "charged": "POLICE-2", "trained": "Q8-18",
    # attitudes
    "rotter": "ROTTER_SCORE", "mastery": "PEARLIN_SCORE", "esteem": "ROSENBERG_ESTEEM_SCORE",
    "risk": "RISK_4@2010-2014", "bet2": "RISK-INCOME-2", "bet3": "RISK-INCOME-3", "trait": "TIPI10~#", "offence": "DELIN-#",
    # what they said about their own future
    "f_married": "EXP-7", "f_wed_age": "EXP-8", "f_student": "EXP-9", "f_work": "EXP-10", "f_married1": "MAR-1B",
    "f_grade": "SCHOOL-31 SCHOOL-30", "f_35": "EXP-1", "f_35_work": "EXP-2", "f_35_odds": "EXP-3",
    "f_kids": "FER-3 MFER-3 MFER-7 FFER-3 Q9-61A Q9-61D", "f_kid_m": "FER-4_M MFER-4_M MFER-8_M FFER-4_M Q9-61CA Q9-61FA",
    "f_kid_y": "FER-4_Y MFER-4_Y MFER-8_Y FFER-4_Y Q9-61CB Q9-61FB", "pregnant": "FFER-26 FFER-138 FFER-13", "due": "FFER-12_Y", "f_stay": "CPS-51", "f_seek": "CPS-38 Q5-89A", "f_wed": "Q10-73",
    "f_promoted": "QES-PROMOPOS53.01", "f_moving": "Q14-6A", "f_work_again": "RETIRE_EXP_P2_1B", "f_retire_age": "RETIRE_EXP_P2_3A",
    "f_idle62": "RETIRE_EXP_P2_3D RETIRE_EXP_P1_5", "f_idle65": "RETIRE_EXP_P2_3C RETIRE_EXP_P1_4", "f_idle67": "RETIRE_EXP_P2_3B RETIRE_EXP_P1_3",
    "f_full62": "RETIRE_EXP_P2_E1", "f_full65": "RETIRE_EXP_P2_E2", "f_full67": "RETIRE_EXP_P2_E2B",
    "f_limits": "RETIRE_EXP_P2_E3",
}


def table(book: pd.DataFrame) -> pd.DataFrame:
    """Rows of a codebook (rnum, qname, year) that ASK names, with role, order of preference and number of the job, child ..."""
    year = pd.to_numeric(book.year.replace({"78SCRN": "1978", "XRND": "0"}), errors="coerce")
    out = []
    for role, line in ASK.items():
        for rank, ask in enumerate(line.split()):
            name, _, span = ask.partition("@")
            first, last = (span.split("-") * 2)[:2] if span else (0, 9999)
            rx = re.escape(name).replace(re.escape("#"), r"0*(\d+)").replace(re.escape("{}"), r"\d\d")
            hit = book.qname.str.extract(f"^{rx}$" if "#" in name else f"^({rx})$")[0]
            hit = hit[hit.notna() & year.between(int(first), int(last))]
            out.append(pd.DataFrame({"rnum": book.rnum[hit.index], "qname": book.qname[hit.index], "year": year[hit.index].astype(int),
                                     "role": role, "rank": rank, "slot": hit.astype(int) if "#" in name else 0}))
    return pd.concat(out, ignore_index=True).sort_values(["role", "year", "rank", "slot"], kind="stable")


class Answers:
    """The columns of one extract, asked for by role and round. The survey's codes -1 to -5 mean no answer."""

    def __init__(self, folder: str):
        t = table(pd.read_csv(f"{OPEN}/want79.csv", dtype=str))
        parts, need = [f"{folder}/nlsy79_open.parquet", f"{folder}/nlsy79_dated.parquet"], {"R0000100", "fam", *t.rnum}
        raw = pd.concat([pd.read_parquet(f, columns=[c for c in pq.read_schema(f).names if c in need])
                         .set_index("R0000100") for f in parts if os.path.exists(f)], axis=1)
        self.raw = raw.loc[:, ~raw.columns.duplicated()]
        t = t[t.rnum.isin(self.raw.columns)]
        self.at = {k: list(zip(g.rnum, g.slot)) for k, g in t.groupby(["role", "year"], sort=False)}

    def one(self, role: str, y: int = 0) -> pd.Series:
        """The first real answer among the questions of this role."""
        v = pd.Series(np.nan, self.raw.index)
        for c, _ in self.at.get((role, y), []):
            v = v.fillna(self.raw[c].where(self.raw[c] >= 0))
        return v

    def many(self, role: str, y: int = 0) -> pd.DataFrame:
        """One column per job, member, child ..."""
        d = pd.DataFrame(index=self.raw.index)
        for c, slot in self.at.get((role, y), []):
            v = self.raw[c].where(self.raw[c] >= 0).astype(float)
            d[slot] = d[slot].fillna(v) if slot in d else v
        return d

    def amount(self, role: str, y: int) -> pd.Series:
        """0 where the question did not apply (-4), missing where it was refused or not known. Losses become 0."""
        got = self.at.get((role, y))
        if not got:
            return pd.Series(0.0, self.raw.index)
        v = self.raw[got[0][0]].astype(float)
        return v.mask(v.isin([-1, -2, -3, -5])).clip(lower=0)


def full_year(y):
    """Some rounds give years in two digits."""
    return y.mask(y < 100, y + 1900).mask(y <= 22, y + 2000)


def date(y, m):
    """Decimal year. Unknown months count as the middle of the year."""
    m = m.reindex(columns=y.columns) if isinstance(y, pd.DataFrame) else m
    return full_year(y) + (m.where((m >= 1) & (m <= 12), 6.5) - .5) / 12


def money(v: pd.Series, year) -> pd.Series:
    return pd.Series(to_2024(v, year), v.index)


def flag(yes, known) -> pd.Series:
    """1 yes, 0 no, missing where the question was not answered."""
    return yes.astype(float).where(known)


def pid_count(of, pid) -> np.ndarray:
    """How many rows of `of` each person has."""
    return pd.Series(pid).map(pd.Series(of).value_counts()).fillna(0).to_numpy()


def pick(d: pd.DataFrame, slot: pd.Series) -> pd.Series:
    """From one column per job, each person's column number `slot`."""
    if not len(d.columns):
        return pd.Series(np.nan, slot.index)
    at = d.columns.get_indexer(slot)
    return pd.Series(np.where(at >= 0, d.to_numpy(float)[np.arange(len(d)), at], np.nan), slot.index)


def one_round(a: Answers, y: int) -> pd.DataFrame:
    """Everything a round says about the people it met. Columns starting with _ are finished in load()."""
    g, m, usd, asks = (lambda r: a.one(r, y)), (lambda r: a.many(r, y)), (lambda r: a.amount(r, y)), (lambda r: (r, y) in a.at)
    month = a.at.get(("month", y))
    if not month:
        return pd.DataFrame()
    d = pd.DataFrame(index=a.raw.index[a.raw[month[0][0]] != -5])
    d["year"] = y
    said = full_year(g("year"))
    when = date(said.where(said.between(y - 1, y + 2), y), g("month"))    # fieldwork often ran into the next year, twice from the year before
    d["when"] = when
    now, before = when.fillna(y).astype(int), g("money_year").where(lambda v: v > 1970).fillna(y - 1)

    # work now
    work = g("works").fillna(g("esr").map({1: 1, 4: 1, 2: 0, 3: 0}))
    held, main = m("job_now") == 1, m("job_main") == 1
    job = main.idxmax(axis=1).where(main.any(axis=1), 1) if len(main.columns) else pd.Series(1, a.raw.index)
    if len(held.columns):                                              # the main job, or else another one held now
        job = job.where(pick(held.astype(float), job) == 1, held.idxmax(axis=1).where(held.any(axis=1), job)).astype(int)
    is_main = pick(main.astype(float), job).eq(1) | ~main.any(axis=1) if len(main.columns) else job == 1
    on = pick(held.astype(float), job).eq(1) & (work == 1)
    ofjob = lambda r, first=None: (g(first).where(is_main) if first else pd.Series(np.nan, a.raw.index)).fillna(pick(m(r), job))
    hours = pd.concat([m("hours_job"), m("hours_usual")]).groupby(level=0).max().reindex(a.raw.index)      # with and without hours at home; 1993 has zeros in the first
    for j in hours:
        hours[j] = hours[j].mask((job == j) & is_main & g("hours_main").notna(), g("hours_main"))
    d["work"] = work
    d["hours"] = hours.where(held.reindex(columns=hours.columns, fill_value=False)).sum(axis=1, min_count=1).clip(upper=100).where(work == 1).mask(work == 0, 0)
    pay = money(ofjob("pay_job", "pay_main") / 100, now)
    d["pay"] = pay.where(pay.between(2, 500) & on)
    d["tenure"] = (ofjob("tenure_job") / 52.18).clip(0, 50).where(on)
    d["jobsat"] = ((4 - g("liking")) / 3).where(work == 1)
    ends, look = date(m("gap_y"), m("gap_m")), g("esr").map({1: 0, 2: 1, 3: 0, 4: 0})
    look = look.fillna(flag(g("situation").isin([2, 3]), g("situation").notna()))
    if len(ends.columns):                                              # no such question: was any of the latest gap spent looking?
        last = pick(m("gap_look"), ends.fillna(0).idxmax(axis=1))
        look = look.fillna(flag(last >= 2, last.notna()))
    d["looking"] = look.where(work == 0).mask(work == 1, 0)
    kind = ofjob("class_job", "class_main")
    d["x_selfemp"] = flag(kind == (3 if y < 1994 else 4), kind.notna())
    union, joined = ofjob("union_job"), ofjob("member_job")
    d["x_union"] = flag((union == 1) | (joined == 1), union.notna() | joined.notna())
    d["_occ"] = ofjob("occ_job", "occ_main").where(lambda v: v.between(1, 9989)) * (10 if y == 2002 else 1)

    # work since the last interview and last year
    soldier = (g("esr") == 4) | (g("forces") > 0)                      # the survey counts weeks in the forces as out of work: missing instead
    d["hoursyear"] = g("hoursyear").clip(upper=5840).mask(soldier)     # 16 hours a day all year
    known = g("weeks_gone") * (1 - g("weeks_lost").fillna(0) / 100)
    d["weeks"] = (g("weeks_worked") / known.where(known > g("weeks_gone") / 2)).clip(0, 1).mask(soldier)
    d["jobs"] = usd("jobs") if y > 1979 else m("job_now").notna().sum(axis=1)

    # money
    wages = usd("wages").where(lambda v: v > 0, usd("wages_young").where(usd("wages") == 0))
    paid = wages + usd("military") + usd("business")
    if y > 2016 and asks("wages"):                                     # until 2016 all were asked for wages. Skipped later by someone who worked that year: not known, no zero
        paid = paid.mask((paid == 0) & (a.raw[a.at["wages", y][0][0]] == -4) & (g("hoursyear") > 0))
    d["earnings"] = money(paid, before)
    income = money(g("income"), before)
    d["income"] = income.clip(upper=TOP_LATER["use"] if y > 2016 and income.max() > TOP_LATER["over"] else TOP_INCOME.get(y))
    d["x_poor"] = (d.income / (15200 + 5250 * (g("family").clip(1, 15) - 1))).clip(upper=30)      # federal poverty line in 2024 dollars, within 5% for a family of four in any year
    d["_sp"] = money(usd("sp_wages") + usd("sp_military") + usd("sp_business"), before)
    worth = a.at.get(("wealth", y))
    worth = a.raw[worth[0][0]].astype(float).where(lambda v: ~v.between(-5, -1) & (v > -1e8)) if worth else pd.Series(np.nan, a.raw.index)      # one person at minus a billion
    d["wealth"] = money(worth, now)
    d["x_debt"] = flag(worth < 0, worth.notna()).fillna(flag(g("sell_all") == 3, g("sell_all").notna()))
    got = a.raw[[c for c, _ in a.at.get(("help", y), [])]]              # from 2018 on without disability aid (SSI), which became a question of its own
    d["x_welfare"] = flag(got.eq(1).any(axis=1), got.ge(0).any(axis=1))

    # school
    d["student"] = g("enrolled").where(g("enrolled").notna(), g("attended").where(g("attended") == 0))
    d["_asked"] = g("attended").notna() | (y == 1979)
    d["_grade"] = g("grade").where(lambda v: (v <= 20) & ((g("attended") == 1) | (y == 1979)))      # 2008-14 asked everybody again: other answers, not more school
    d["_degree"] = pd.concat([g("top_degree").map({0: 0, 1: 2, 2: 3, 3: 4, 4: 4, 5: 5, 6: 6, 7: 6}), g("which").map({1: 2, 2: 1, 3: 2}),
                              m("new_degree").replace({1: 3, 2: 4, 3: 5}).where(m("new_degree") <= 3), g("diploma").where(g("diploma") == 0)], axis=1).max(axis=1)

    # family and home
    marital, member = g("marital"), m("member")
    d["married"], d["event_everwed"] = flag(marital.isin([1, 5]), marital.notna()), flag(marital > 0, marital.notna())
    d["partner"] = d.married.mask(member.eq(33).any(axis=1) | (g("cohabits") == 1), 1)
    d["household"] = member.gt(0).sum(axis=1) + 1
    place = g("place")
    away = (place <= (4 if y == 1979 else 6)) | g("place_other").isin([4, 7, 9, 10])      # dormitory, barracks, hospital, jail: the list shows the usual home
    parent = member.isin([4, 5, 37, 38, 47]).any(axis=1) | place.isin([17, 18, 19] if y < 1994 else [19])
    d["athome"] = (parent & ~away).astype(float)
    d["_kids"] = g("kids") if y > 1981 else g("kids_new").where(g("kids_any") == 1).mask(g("kids_any") == 0, 0)
    past = lambda v: v.where(v.le(when + .1, axis=0))
    d["_birth"] = past(date(m("child_y"), m("child_m"))).max(axis=1)
    begun = date(m("wed_y"), m("wed_m")) if y > 1981 else date(m("change_y"), m("change_m"))
    if y in (1980, 1981):                                              # changes since the last interview: keep weddings
        begun = begun.where(m("change").isin([1, 4 if y == 1980 else 5]).reindex(columns=begun.columns, fill_value=False))
    if y == 1979:                                                      # 1 first wedding, 2 its end, 3 latest wedding
        begun = begun.drop(columns=2, errors="ignore")
    begun = past(begun)
    d["_wed"] = begun.max(axis=1)
    d["_weddings"] = begun.notna().sum(axis=1).astype(float) if y > 1979 else g("weddings").fillna(0)
    d["_split"] = (marital == 3) | (m("wed_end").notna().any(axis=1) & (marital != 6))
    owner = g("owner") if y != 2006 else pd.Series(np.nan, a.raw.index).mask(g("rent_own").isin([0, 1]), 0).mask((g("rent_own") == 2) | (g("stayed_owner") == 1), 1)
    skipped = a.raw[[c for c, _ in a.at.get(("owner", y), [])]].eq(-4).any(axis=1)      # not asked: someone else's home (nine in ten did not own when asked elsewhere in 2012)
    d["owner"] = owner.mask(owner.isna() & (skipped | ((asks("owner") or y == 2006) & (parent | away))), 0)
    if y > 2016 and skipped[d.index].mean() > .25:                     # not asked no longer means someone else's home: the question went to a special few
        d["owner"] = np.nan
    d["region"] = g("region").where(lambda v: v.between(1, 4))
    d["urban"] = g("urban").where(lambda v: v <= 1)
    d["_moved"] = g("moved").where(lambda v: v <= 1)

    # health and habits
    d = d.copy()                                                       # one block again: pandas slows down after many inserts
    limits = pd.concat([g("cannot"), g("kind"), g("amount")], axis=1)
    d["limits"] = limits.max(axis=1).where(limits.eq(1).any(axis=1) | (g("kind").notna() & g("amount").notna()))
    mood, health = g("cesd"), pd.Series(np.nan, a.raw.index)
    for k in (40, 50, 60):
        here = a.one(f"held{k}") == y
        health = health.mask(here, 6 - a.one(f"health{k}"))
        mood = mood.where(~here | mood.notna(), a.one(f"cesd{k}"))
    d["health"], d["mood"] = health.where(health.between(1, 5)), 100 * (1 - mood.clip(0, 21) / 21)
    tall = g("tall")
    d["_inches"] = (tall // 100 * 12 + tall % 100 if y == 1981 else tall).fillna(g("feet") * 12 + g("inches").fillna(0)).where(lambda v: v.between(48, 84))
    d["_pounds"] = g("pounds").where(lambda v: v.between(70, 600))
    d["x_insured"] = flag(g("insured") == 1, g("insured").notna() | g("insured_home").notna())
    if y == 1984:
        d["x_smoke"] = flag(g("packs").between(2, 6), g("tried").notna() | g("last_cigarette").notna())
    else:
        d["x_smoke"] = flag(g("smokes") == 1, g("smokes").notna() | (g("smoked100") == 0) | (g("smoked_daily") == 0) | (g("not_daily") == 2))
    days = g("days_drank") if y != 1992 else g("days_drank").map({0: 0, 1: 30, 2: 24, 3: 15, 4: 6, 5: 2})      # asked as so many days a week
    if asks("days_drank"):
        d["x_drink"] = days.clip(upper=30).mask(days.isna() & ((g("drank") == 0) | (g("ever_drank") == 0)), 0)
    d["x_church"] = (g("church") if y < 2000 else 7 - g("church")).map({1: 0, 2: 1.5, 3: 3, 4: 4, 5: 5, 6: 6})
    jail = place.eq(3 if y == 1979 else 5) | (g("place_other") == 7)
    d["x_arrest"] = g("charged").mask(jail, 1)
    d["x_train"] = g("trained") if y not in (1980, 1981) else flag(g("trained").notna(), a.raw[a.at["trained", y][0][0]].isin([-4, 0, 1]))     # there, asked only of those with training

    # attitudes and personality; the names and scales of nlsy97.py where both asked
    d["x_locus"] = ((16 - g("rotter")) / 12).fillna((g("mastery") - 7) / 21).clip(0, 1)
    d["x_esteem"] = g("esteem") / 30
    no, yes = (0, 1) if y < 2010 else (1, 2)                          # would take the better paid but uncertain job? first a middling loss, then a larger or smaller one
    bet = pd.Series(np.nan, a.raw.index).mask(g("bet3") == no, .1).mask(g("bet3") == yes, .35).mask(g("bet2") == no, .65).mask(g("bet2") == yes, .9)
    d["x_risk"] = g("risk").where(lambda v: v <= 10).fillna(10 * bet)
    trait = m("trait").reindex(columns=range(1, 11))
    trait = trait.where((trait >= 1) & (trait <= 7))
    for k, up, down in (("outgoing", 1, 6), ("agreeable", 7, 2), ("diligent", 3, 8), ("calm", 9, 4), ("open", 5, 10)):
        d["x_" + k] = (trait[up] + 8 - trait[down]) / 2
    act = m("offence").reindex(columns=range(1, 22))                   # kinds of offence in the past year: ran away, damage, small and big theft, attack, stolen goods, drugs
    act = pd.concat([act[[1, 4, 7, 8, 11, 19]], act[[14, 15]].max(axis=1)], axis=1)
    d["x_trouble"] = 10 * (act > 0).astype(float).where(act.notna()).mean(axis=1)
    d["_mom"] = (g("mom_y").where(lambda v: v < 60) + 1900.5).fillna(when - g("mom_age").where(lambda v: v.between(30, 90)))
    d["x_wants_school"] = g("f_grade").where(lambda v: v <= 18)

    # what they said about their own future; own_<what> is about five years ahead
    pct = lambda r: g(r).where(lambda v: v <= 100) / 100
    d["own_married"], d["own_student"], d["own_work"], d["own_married_in1"] = g("f_married"), g("f_student"), g("f_work"), g("f_married1")
    more = g("f_kids").where(lambda v: v <= 15)
    wait = (g("f_kid_m") / 12).add(g("f_kid_y"), fill_value=0)
    d["_more"] = more
    d["own_newchild"] = flag(wait <= 5, wait.notna()).mask(more == 0, 0).where(more.notna())
    d["own_nextchild_years"] = wait.where(more > 0).clip(upper=30)
    on_way = (wait <= .75) | (g("pregnant") == 1) | g("due").notna()   # nine months is the survey's own rule
    d["x_expecting"] = flag(on_way, on_way | more.notna() | g("pregnant").notna())
    d["own_wed_age"] = g("f_wed_age").map({1: 18.5, 2: 22, 3: 27, 4: 32, 5: 45})                          # 45 stands for never
    dream = g("f_35")
    long = y in (1979, 1982)                                           # 1 this job, 2 some job, 3 family; else 1 work, 2 family
    d["own_work_at35"] = flag(dream.isin([1, 2] if long else [1]), dream.notna()).mask(g("f_35_work") == 1, 1)
    d["own_family_at35"] = flag(dream == (3 if long else 2), dream.notna())
    d["own_job_at35"] = (4 - g("f_35_odds")) / 3
    d["own_seek_in1"] = g("f_seek").map({0: 0, 1: 1, 2: 0 if y == 1979 else .5, 3: .5})
    d["own_job_years"] = g("f_stay").map({1: .5, 2: 1.5, 3: 4, 4: 7.5, 5: 12})                            # how much longer they mean to stay
    d["own_wants_wed"] = (3 - g("f_wed")) / 2
    d["own_promoted_in2"], d["own_move_in2"], d["own_work_again"] = g("f_promoted").where(lambda v: v <= 1), g("f_moving"), g("f_work_again")
    d["own_retire_age"] = g("f_retire_age").replace(995, 90).where(lambda v: v.between(30, 100))           # 90 stands for never
    none = pd.Series(False, a.raw.index)
    for k in (62, 65, 67):                                             # to 2012: any paid work. From 2014: full time; who said 0 was not asked about the next age
        d[f"own_work_at{k}"] = 1 - pct(f"f_idle{k}")
        d[f"own_fulltime_at{k}"] = pct(f"f_full{k}").mask(lambda v: v.isna() & none & asks(f"f_full{k}"), 0)
        none = d[f"own_fulltime_at{k}"].reindex(a.raw.index) == 0
    d["own_limits_in10"] = pct("f_limits")
    return d.reset_index(names="pid")


def occupation_rank(w: pd.DataFrame, folder: str) -> np.ndarray:
    """0-100: where the occupation stands in pay. For round y it is worked out from people in the six years up to the round before, or in that round
    where a new coding of occupations began (1979 and 2002). The open extract's table is kept, so an exam uses open people only."""
    path, here = f"{OPEN}/nlsy79_occ.parquet", os.path.realpath(folder) == os.path.realpath(OPEN)
    assert here or os.path.exists(path), "load the open folder first: the table of occupations has to come from open people"
    if here:
        s = pd.DataFrame({"occ": w._occ, "year": w.year, "p": np.log(w.pay)}).dropna()
        s["p"] -= s.groupby("year").p.transform("median")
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
    first = lambda r: a.one(r, 1979)
    grade = lambda r: first(r).where(lambda v: v <= 20)
    people = pd.DataFrame({
        "pid": a.raw.index, "fam": (a.raw["fam"] if "fam" in a.raw else first("fam")).astype(int), "survey": "nlsy79", "woman": (first("woman") == 2).astype(float),
        "born": date(a.one("born_y", 1981).fillna(first("born_y")), a.one("born_m", 1981).fillna(first("born_m"))),       # asked again and checked in 1981
        "mother_school": grade("mother"), "father_school": grade("father"),
        "ability": a.one("afqt", 1981) / 1000, "ability_year": 1981,       # tested in 1980
        "both_parents": flag(first("at14") == 11, first("at14").notna()), "siblings": first("siblings").where(lambda v: v <= 25),
        "abroad": flag(first("birthplace") == 2, first("birthplace").notna()),
        "sample": (first("cross") > 0).astype(float)}).reset_index(drop=True)

    rounds = [one_round(a, y) for y in ROUNDS]
    w = pd.concat([r.dropna(axis=1, how="all") for r in rounds if len(r)], ignore_index=True)
    w = w.reindex(columns=list(dict.fromkeys(c for r in rounds for c in r))).copy()     # also what nobody answered
    w = w.merge(people[["pid", "born"]], on="pid").sort_values(["pid", "year"], ignore_index=True)
    by = lambda s: s.groupby(w.pid, sort=False)
    carry = lambda s: by(s).ffill()
    told = pd.Series(date(first("born_y"), first("born_m")), a.raw.index)
    w["age"] = w.when - w.born.where(w.year >= 1981, w.pid.map(told).fillna(w.born))      # the corrected birth date only from when it was given

    # answers skipped because nothing had changed, and counts that grow
    w["school"] = by(carry(w._grade)).cummax().where(w._asked)
    degree = by(carry(w._degree)).cummax()
    degree = degree.mask((w.school >= 13) & ~(degree >= 1), 2).mask((w.school < 12) & degree.isna(), 0)
    w["degree"] = degree.mask((w.year < 1988) & (w.school >= 16) & ~(degree >= 4), 4).where(w._asked)      # degrees were first asked in full in 1988
    early = w.year <= 1981
    w["kids"] = by(w._kids.where(early)).cumsum().where(early, w._kids).clip(upper=20)
    birth = carry(by(w._birth.where(early)).cummax()).where(early, w._birth)
    w["youngest"] = (w.when - birth).clip(lower=0).where(w.kids > 0)
    wed = carry(by(w._wed.where(early)).cummax()).where(early, w._wed)
    w["x_years_wed"] = (w.when - wed).clip(lower=0).where(w.married == 1).mask(w.married == 0, 0)
    w["event_everwed"] = by(w.event_everwed).cummax()
    w["x_marriages"] = np.maximum(by(by(w._weddings.where(early)).cumsum().where(early, w._weddings)).cummax(), w.event_everwed)
    w["x_ever_div"] = by(w._split.astype(float)).cummax()
    w["x_wants_kids"] = w.kids + w._more
    w["x_spouse_earn"] = w._sp.where(w.partner == 1).mask(w.partner == 0, 0)
    w["x_bmi"] = (703 * w._pounds / carry(w._inches) ** 2).where(lambda v: v.between(12, 75))
    # 1984-98 have no question on moving: a change of region, town or country, or parents' home stands in for it (urban was redrawn in 1998)
    same = pd.concat([w[c].eq(by(w[c]).shift()) | w[c].isna() | by(w[c]).shift().isna() | ((c == "urban") & (w.year == 1998)) for c in ("region", "urban", "athome")], axis=1).all(axis=1)
    w["x_moved"] = w._moved.where(~w.year.between(1984, 1998), 1 - same.astype(float)).where(by(w.year).cumcount() > 0)
    start = a.one("home_income", 1978)
    w["x_parents_poor"] = w.pid.map(money(start, 1978)).fillna(w.income.where((w.year == 1979) & (w.athome == 1)))
    w["x_occ_pay"] = occupation_rank(w, folder)
    w["x_expecting"] = w.x_expecting.mask(w.x_expecting.isna() & (carry(w.x_expecting) == 1), 0)     # not asked every year: the one told last time is over
    w["x_mother_age"] = (w.born - w._mom).where(lambda v: v.between(12, 50))
    w = w.drop(columns=["born", *[c for c in w if c.startswith("_")]]).dropna(subset=["when", "age"])
    w = w[w.age.between(13, 70)].dropna(axis=1, how="all").reset_index(drop=True).copy()
    check(people, w)
    return people, w


def truth(folder: str = OPEN, waves: pd.DataFrame | None = None) -> pd.DataFrame:
    """What was so exactly 60 months after each interview, from dated records. Months are compared, not days.

    newchild  1 if a child was born in those 60 months
    married   1 if married in that month. Separated counts as not married, as in `married`. A change without a date: the nearest interview
    known     the round whose interview first reached that month. If none did, all are missing, even when a birth is on record:
              keeping early births and dropping the rest would show too many
    """
    w = (load(folder)[1] if waves is None else waves)[["pid", "year", "when", "married", "kids"]].sort_values(["pid", "when"], ignore_index=True)
    a = Answers(folder)
    month = lambda v: np.floor(12 * v + 1e-6)
    key = lambda pid, m: np.asarray(pid, float) * 1e6 + np.asarray(m, float)
    long = lambda d: d.stack().dropna().rename_axis(["pid", "n"]).rename("m").reset_index()
    pid, t = w.pid.to_numpy(), month(w["when"]).to_numpy()
    then, last = t + 60, w.groupby("pid").year.max().reindex(a.raw.index)

    def visit(v, side):
        """The first interview of v in or after that month ("left") or the last in or before it ("right"): row number, -1 if none."""
        k = key(v.pid, month(v["when"]))
        i = np.searchsorted(k, key(pid, then), side) - (side == "right")
        return np.where((i >= 0) & (i < len(k)) & (v.pid.to_numpy()[i.clip(0, len(k) - 1)] == pid), i, -1)

    out, reached = w[["pid", "year"]].copy(), visit(w, "left")
    ok = reached >= 0

    # births, from the last record each person gave
    born = pd.concat([long(date(a.many("child_y", y), a.many("child_m", y))[last == y]) for y in ROUNDS if y > 1981])
    b = np.sort(key(born.pid, month(born.m)))
    upto = lambda m, side="right": np.searchsorted(b, key(pid, m), side)
    here = upto(t) - upto(t, "left")                                   # born in the month of the interview: after it, if not counted then
    here = np.fmin(np.fmax(upto(t) - upto(0) - w.kids.to_numpy(), 0), here)
    got = upto(then) - upto(t) + np.nan_to_num(here) > 0
    kids = w.kids.to_numpy()
    undated = pid_count(born.pid, pid) < w.groupby("pid").kids.transform("last").to_numpy()
    unsure = ~got & undated & ~(kids[reached] == kids)
    out["newchild"] = np.where(ok & ~unsure, got, np.nan)

    # marriages: start from the interview before that month and apply the dated changes one by one
    v = w.dropna(subset=["married"]).reset_index(drop=True)
    i, j = visit(v, "right"), visit(v, "left")
    kept = (i >= 0) & (j >= 0)
    vm, vt = v.married.to_numpy(), month(v["when"]).to_numpy()
    turns = []
    for y in ROUNDS:
        if y > 1981:
            for role, to in (("wed", 1), ("wed_end", 0)):
                turns.append(long(date(a.many("wed_y" if to else role, y), a.many(f"{role}_m", y))[last == y]).assign(to=to))
        kind = a.many("change", y)
        if len(kind.columns):
            d = long(date(a.many("change_y", y), a.many("change_m", y)))
            to = long(kind.replace({1: 1, 2: 0, 3: 0, 4: 1, 5: 0} if y == 1980 else {1: 1, 2: 0, 3: 0, 4: 1, 5: 1, 6: 0}))
            turns.append(d.merge(to.rename(columns={"m": "to"}), on=["pid", "n"]))
    e = pd.concat(turns)
    e = e.assign(k=key(e.pid, month(e.m))).sort_values(["k", "to"])
    ek, et = e.k.to_numpy(), e.to.to_numpy(float)

    def state(m):
        at = np.searchsorted(ek, key(pid, m), "right") - 1
        return np.where((at >= 0) & (ek[at.clip(0)] >= key(pid, vt[i])), et[at.clip(0)], vm[i])

    near = np.where(then - vt[i] <= vt[j] - then, vm[i], vm[j])
    out["married"] = np.where(kept, np.where(state(vt[j]) == vm[j], state(then), near), np.nan)
    out["known"] = np.where(ok, w.year.to_numpy()[reached], np.nan)
    return out


def fieldwork(folder: str = OPEN) -> pd.DataFrame:
    """Who was met in each round, why not, and the weight that makes the round stand for the country.
    reason is the survey's code; 68 stands for every part of the sample that the survey stopped following. Deaths are left blank, as this
    project uses nothing about them."""
    a = Answers(folder)
    return pd.concat([pd.DataFrame({"pid": a.raw.index, "year": y, "met": (a.raw[a.at["month", y][0][0]] != -5).to_numpy(),
                                    "reason": a.one("lost", y).replace({65: np.nan, 69: 68, 70: 68, 75: 68}).to_numpy(), "weight": a.one("weight", y).to_numpy() / 100})
                      for y in ROUNDS if ("month", y) in a.at], ignore_index=True)
