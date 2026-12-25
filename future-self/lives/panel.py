"""The one shape every survey is turned into, so the same model code runs on all of them.

Two tables:
  people  one row per person
  waves   one row per person and interview

A column a survey never asked is simply absent or all-missing. Missing is NaN, never a code.
Money is in 2024 units of the survey's own currency.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

PEOPLE = {
    "pid": "person number, unique within the survey",
    "fam": "original household number; sealing and all resampling are by this",
    "survey": "nlsy79 | nlsy97 | soep",
    "woman": "1 woman, 0 man",
    "born": "birth date as a decimal year",
    "mother_school": "mother's years of schooling",
    "father_school": "father's years of schooling",
    "ability": "percentile on the survey's aptitude test (AFQT, ASVAB), known only once `ability_year` has passed",
    "ability_year": "year the test result was known",
    "both_parents": "1 lived with both parents in the teens, as reported at the first interview",
    "siblings": "brothers and sisters, as reported at the first interview",
    "abroad": "1 born outside the country",
    "sample": "1 belongs to the nationally representative part of the sample",
}
# Race and ethnicity are not loaded: no model here may use them.

WAVES = {
    "pid": "person number",
    "year": "survey round, as a calendar year",
    "when": "interview date as a decimal year (year + 0.5 if unknown)",
    "age": "when - born",
    # work
    "work": "1 working for pay at the interview, 0 not",
    "looking": "1 not working and looking for work",
    "hours": "usual weekly hours, 0 when not working",
    "hoursyear": "hours worked last calendar year",
    "jobs": "jobs held since the last interview",
    "tenure": "years with the current employer",
    "pay": "hourly pay, 2024 money, missing when not working",
    "weeks": "share of weeks worked since the last interview, 0-1",
    "earnings": "pay from work last calendar year, 2024 money",
    "income": "household income last calendar year, 2024 money",
    "wealth": "household net worth, 2024 money",
    "jobsat": "satisfaction with job, 0-1",
    # school
    "school": "years of schooling completed",
    "student": "1 enrolled now",
    "degree": "highest degree: 0 none, 1 GED, 2 high school, 3 associate, 4 bachelor, 5 master, 6 doctorate or professional",
    # family and home
    "married": "1 married now",
    "partner": "1 married or living with a partner",
    "kids": "children ever had",
    "youngest": "age of the youngest child",
    "owner": "1 lives in a home they or their household own",
    "athome": "1 lives with a parent",
    "household": "people in the household",
    "region": "part of the country, 1 to 4",
    "urban": "1 lives in an urban area",
    # wellbeing
    "limits": "1 health limits the work they can do",
    "health": "self-rated health, 1 poor to 5 excellent",
    "mood": "0 worst to 100 best",
    "happy": "1 felt happy most or all of the time in the past month",
    "satisfaction": "satisfaction with life, 0-10",
}

# A person's own forecast of their life about five years later, same units as the outcome
# (a chance 0-1 for yes/no outcomes). Column name: own_<outcome>.
OWN = ["satisfaction", "married", "student", "work", "newchild", "school", "kids"]
# Forecasts with other horizons are kept too, as inputs: own_<what>_<horizon>, e.g. own_degree_by30.

# More inputs, same names in both surveys where the question is alike. Known at that interview, never from later ones.
# They are inputs only, never outcomes; the last answer is carried forward.
EXTRA = {
    "x_occ_pay": "typical pay rank (0-100) of the current or last occupation, worked out from earlier years of open people only",
    "x_selfemp": "1 works for themselves", "x_union": "1 covered by a union contract", "x_insured": "1 has health insurance",
    "x_train": "1 took job training since the last interview", "x_welfare": "1 the household got food stamps or cash welfare last year",
    "x_poor": "household income over the poverty line, as a ratio", "x_spouse_earn": "spouse or partner's pay last year, 2024 money",
    "x_local_unemp": "local unemployment rate, percent", "x_moved": "1 lives in a different county or address than at the last interview",
    "x_smoke": "1 smokes daily", "x_drink": "days drinking in the past month", "x_bmi": "body mass index", "x_church": "religious attendance, 0 never to 6 weekly or more",
    "x_arrest": "1 arrested since the last interview (or ever, at the first)", "x_locus": "sense of control over life (higher = more)",
    "x_esteem": "self-esteem score", "x_risk": "willingness to take risks", "x_wants_school": "years of schooling they would like or expect",
    "x_wants_kids": "children they expect to have in all", "x_ever_div": "1 ever divorced", "x_marriages": "number of marriages so far",
    "x_years_wed": "years in the current marriage", "x_debt": "1 owes more than they own", "x_parents_poor": "household income of the parents' home at the start, 2024 money",
}

# event_<name>: 1 once it has happened by this interview (for example event_everwed). Used only to score, never as an input.

# US consumer prices (CPI-U, yearly average, 1982-84 = 100), Bureau of Labor Statistics.
CPI = {1978: 65.2, 1979: 72.6, 1980: 82.4, 1981: 90.9, 1982: 96.5, 1983: 99.6, 1984: 103.9, 1985: 107.6,
       1986: 109.6, 1987: 113.6, 1988: 118.3, 1989: 124.0, 1990: 130.7, 1991: 136.2, 1992: 140.3,
       1993: 144.5, 1994: 148.2, 1995: 152.4, 1996: 156.9, 1997: 160.5, 1998: 163.0, 1999: 166.6,
       2000: 172.2, 2001: 177.1, 2002: 179.9, 2003: 184.0, 2004: 188.9, 2005: 195.3, 2006: 201.6,
       2007: 207.342, 2008: 215.303, 2009: 214.537, 2010: 218.056, 2011: 224.939, 2012: 229.594,
       2013: 232.957, 2014: 236.736, 2015: 237.017, 2016: 240.007, 2017: 245.120, 2018: 251.107,
       2019: 255.657, 2020: 258.811, 2021: 270.970, 2022: 292.655, 2023: 304.702, 2024: 313.689}


def to_2024(amount, year):
    """Money of `year` in 2024 dollars."""
    y = pd.Series(year).astype(int).map(CPI).to_numpy(float)
    return np.asarray(amount, float) * CPI[2024] / y


def check(people: pd.DataFrame, waves: pd.DataFrame) -> None:
    """Fail loudly if a loader broke the shape."""
    for c in ("pid", "fam", "survey", "woman", "born"):
        assert c in people, f"people lacks {c}"
    for c in ("pid", "year", "when", "age"):
        assert c in waves, f"waves lacks {c}"
    assert people.pid.is_unique, "a person appears twice"
    assert not waves.duplicated(["pid", "year"]).any(), "a person has two rows for one round"
    assert waves.pid.isin(people.pid).all(), "a wave belongs to nobody"
    unknown = [c for c in waves if c not in WAVES and c not in EXTRA and not c.startswith(("own_", "event_"))]
    assert not unknown, f"columns outside the shared shape: {unknown}"
    for c, lo, hi in [("age", 11, 110), ("work", 0, 1), ("hours", 0, 168), ("weeks", 0, 1), ("school", 0, 25),
                      ("student", 0, 1), ("married", 0, 1), ("partner", 0, 1), ("kids", 0, 25), ("owner", 0, 1),
                      ("health", 1, 5), ("hoursyear", 0, 8784), ("degree", 0, 6), ("athome", 0, 1), ("looking", 0, 1), ("limits", 0, 1), ("urban", 0, 1), ("tenure", 0, 60), ("mood", 0, 100), ("satisfaction", 0, 10), ("jobsat", 0, 1)]:
        if c in waves:
            v = waves[c].dropna()
            assert v.between(lo, hi).all(), f"{c} outside {lo}-{hi}: {v.min()} to {v.max()}"
    for c in ("pay", "earnings", "wealth", "income"):
        if c in waves and c != "wealth":
            assert (waves[c].dropna() >= 0).all(), f"negative {c}"
