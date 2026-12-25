"""German SOEP (Socio-Economic Panel, SOEP-Core) into the shared shape of panel.py.

    people, waves = load("/path/to/soepdata")       the folder that holds ppathl.dta, pl.dta, pgen.dta ... (.csv works too)
    python -m lives.soep /path/to/soepdata          the same, then prints counts per year, never a person's row

Names, years and codes are those of release v42 (1984-2025), read from the data holder's own description,
github.com/paneldata/soep-core, in December 2026. No person's data was seen when this was written.
Everything runs on this machine. Nothing here opens a connection.

What PROTOCOL.md asks for, and what that means in SOEP:
  nothing later than the interview  SOEP repairs some ready-made variables with later interviews: marital status (pgfamstd),
                                    imputed pay and income, and the number of births (sumkids runs up to today). Used here
                                    are the answers as given; imputed amounts are dropped; births are counted by date.
  whole families                    fam is the original household number, which people keep when they move out.
"""
from __future__ import annotations
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from .panel import check

# People who said how satisfied they expect to be in five years, per round, in the full v42 data (published counts).
# 1990: East Germany only. 2012: families samples only. Not asked in any other year. The 2023 answers cannot be scored before 2027.
# Wording, confirmed for 2009-2023; for 1990-2008 only the label is public:
#   Wie zufrieden sind Sie gegenwärtig, alles in allem, mit Ihrem Leben?   How satisfied are you with your life, all things considered?
#   Und was glauben Sie, wie wird es wohl in fünf Jahren sein?             And how do you think you will feel in five years?
# In 2008, 2013, 2018 and 2023 the same question about one year from now stands between the two (plh0166; also 1984-1987).
# It is not loaded, because the shared shape is about five years.
FORECASTS = {1990: 4408, 1991: 13348, 1992: 13122, 1993: 12966, 1994: 13202, 1995: 13553, 1996: 13363, 1997: 13133, 1998: 14485,
             1999: 13884, 2000: 24016, 2001: 21793, 2002: 23200, 2003: 22060, 2004: 21464, 2008: 19007, 2009: 20228, 2011: 18065,
             2012: 7078, 2013: 23292, 2018: 24772, 2023: 18375}

# Every negative code means that there is no answer.
MISSING = {-1: "no answer or don't know", -2: "does not apply", -3: "implausible", -4: "two answers ticked",
           -5: "not in this version of the questionnaire", -6: "version with other filters", -7: "withheld in this edition",
           -8: "not asked this year", -9: "interview broken off"}

KIDS = [f"{i:02d}" for i in range(1, 20)]

# file -> variable -> what it holds (every year from 1984 to 2025 unless years are given)
BOOK = {
    "ppathl": {     # one row per person and year, also without an interview. Needed.
        "pid": "person number",
        "syear": "survey year",
        "cid": "original household number, fixed for life",
        "hid": "household number in that year",
        "sex": "1 man, 2 woman",
        "gebjahr": "birth year",
        "gebmonat": "birth month",
        "partner": "partner in the same household: 0 none, 1 spouse, 2 partner, 3 probably spouse, 4 probably partner, 5 unclear",
        "sampreg": "lives in 1 West, 2 East Germany (borders of 1989)",
        "piyear": "calendar year of the personal interview; a round can run into the next January",
    },
    "pl": {         # one row per person interviewed. Needed.
        "pid": "person number",
        "syear": "survey year",
        "hid": "household number in that year",
        "imonth": "month of the interview",
        "iday": "day of the interview",
        "plh0182": "Current Life Satisfaction / Lebenszufriedenheit gegenwaertig, 0 completely dissatisfied to 10 completely satisfied",
        "plh0183": "Satisfaction With Life Five Years From Now / Lebenszufriedenheit in 5 Jahren, same scale; years: FORECASTS",
        "plh0173": "satisfaction with work, 0 to 10, those who work",
        "ple0008": "current health: 1 very good, 2 good, 3 satisfactory, 4 poor, 5 bad; 1992 and since 1994",
        "plg0012_h": "in school or training now: 1 yes, 2 no",
        "pld0131_h": "marital status as answered: 1 married, 2 registered partnership, 3 never married, 4 divorced, 5 widowed",
        "pld0129": "married: 1 yes, 2 no; asked instead in the guest worker sample until 1995",
        "plj0626": "marital status: 1 never married, 2 married, 3 registered partnership, 4 divorced, 5 partnership ended, 6 widowed, "
                   "7 partner died; asked instead in the migrant and refugee samples, 2016 to 2020",
        "plc0013_h": "gross pay last month in euros as answered (marks converted)",
        "plh0184": "angry in the last four weeks, 1 very rarely to 5 very often; since 2007",
        "plh0185": "worried, same",
        "plh0186": "happy, same",
        "plh0187": "sad, same",
    },
    "pgen": {       # ready-made person variables
        "pid": "person number",
        "syear": "survey year",
        "imonth": "month of the interview, gaps filled from the field records",
        "pgemplst": "1 full-time, 2 part-time, 3 apprentice, 4 marginal or irregular, 5 not employed, 6 sheltered workshop, 7 short-time work",
        "pgtatzeit": "actual hours a week, up to 80",
        "pgvebzeit": "agreed hours a week, up to 80",
        "pgbilzeit": "years of education, 7 to 18; not repaired backwards, so it can fall when someone answers differently",
    },
    "pequiv": {     # internationally comparable file, everyone in the household
        "pid": "person number",
        "syear": "survey year",
        "i11110": "own pay from work in the last calendar year, euros",
        "i11210": "share of i11110 that is imputed; negative when nothing is",
        "l11101": "federal state, 1 Schleswig-Holstein to 16 Thuringia; not in the international edition",
        "l11101_ew": "21 West, 22 East",
    },
    "hgen": {       # one row per household and year
        "hid": "household number in that year",
        "syear": "survey year",
        "hghinc": "household income after tax per month in euros, as answered",
        "hgowner": "1 owner, 2 main tenant, 3 sub-tenant, 4 tenant, 5 home or shared accommodation",
    },
    "biobirth": {   # one row per person
        "pid": "person number",
        "bioinfo": "where the births are known from; negative when nobody was asked",
        "sumkids": "children born up to today",
        **{f"kidgeb{i}": "birth year of the child" for i in KIDS},
        **{f"kidmon{i}": "birth month of the child" for i in KIDS},
    },
    "bioparen": {   # one row per person
        "pid": "person number",
        "msedu": "mother's school certificate: 1 none, 2 lower secondary, 3 intermediate, 4 Abitur, 5 other, 6 don't know, "
                 "7 for a university of applied sciences, 8 primary abroad, 9 secondary abroad",
        "fsedu": "father's, same",
        "mprofedu": "mother's training: 1, 2 and 10 apprenticeship, 3 technical school, 4 civil service, 5 university of applied sciences, "
                    "6 university, 7 other, 8 none, 9 don't know, 11 higher education of either kind, 12 health school, 13 technical college or master",
        "fprofedu": "father's, same",
    },
}
NEEDED = ("ppathl", "pl")
BY_EDITION = ("l11101", "l11101_ew")     # an edition may hold only one of these

# Years of schooling by certificate and training: the table SOEP itself uses for pgbilzeit. 11 mixes 3 and 5 years.
CERTIFICATE = {1: 7, 2: 9, 3: 10, 4: 13, 5: 10, 7: 12, 8: 7, 9: 10}
TRAINING = {1: 1.5, 2: 1.5, 3: 2, 4: 1.5, 5: 3, 6: 5, 7: 1.5, 8: 0, 10: 1.5, 11: 4, 12: 2, 13: 2}

# Consumer prices, 2020 = 100, from pequiv.y11101 (which belongs to the year before the survey year).
# 2025 is 2024 plus the official 2.2%. Until 1999 East Germany had its own index; before 1991 there is none.
CPI = {1984: 55.8, 1985: 56.9, 1986: 56.9, 1987: 57.0, 1988: 57.7, 1989: 59.4, 1990: 60.9, 1991: 63.2, 1992: 65.7, 1993: 68.0,
       1994: 69.9, 1995: 71.0, 1996: 71.9, 1997: 73.3, 1998: 73.9, 1999: 74.4, 2000: 75.5, 2001: 77.0, 2002: 78.1, 2003: 78.9,
       2004: 80.2, 2005: 81.5, 2006: 82.8, 2007: 84.7, 2008: 86.9, 2009: 87.2, 2010: 88.1, 2011: 90.0, 2012: 91.7, 2013: 93.1,
       2014: 94.0, 2015: 94.5, 2016: 95.0, 2017: 96.4, 2018: 98.1, 2019: 99.5, 2020: 100.0, 2021: 103.1, 2022: 110.2, 2023: 116.7,
       2024: 119.3, 2025: 121.9}
CPI_EAST = {1991: 53.6, 1992: 60.8, 1993: 67.2, 1994: 69.7, 1995: 71.0, 1996: 72.3, 1997: 74.0, 1998: 74.8, 1999: 75.0,
            **{y: v for y, v in CPI.items() if y >= 2000}}


def load(folder) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(people, waves) from the long files in `folder` or below it. Only ppathl and pl must be there."""
    t = {}
    for name, book in BOOK.items():
        file = _find(folder, name)
        if file:
            t[name] = _read(file, list(book))
        elif name in NEEDED:
            raise FileNotFoundError(f"no {name}.dta or {name}.csv in {folder}")
        else:
            warnings.warn(f"no {name}.dta or {name}.csv in {folder}: what it holds will be missing")
            t[name] = pd.DataFrame({c: pd.Series(dtype=float) for c in book})

    path = t["ppathl"]
    if not t["pl"].pid.isin(path.pid).all():
        raise ValueError("pl holds people who are not in ppathl: the two files are not from the same release")
    w = t["pl"].merge(path[["pid", "syear", "partner", "sampreg", "piyear"]], "left", ["pid", "syear"], validate="1:1")
    w = w.merge(t["pgen"].rename(columns={"imonth": "month"}), "left", ["pid", "syear"], validate="1:1")
    w = w.merge(t["pequiv"], "left", ["pid", "syear"], validate="1:1").merge(t["hgen"], "left", ["hid", "syear"], validate="m:1")
    w = w.sort_values(["pid", "syear"], ignore_index=True)

    people = path[path.pid.isin(w.pid)].groupby("pid")[["sex", "gebjahr", "gebmonat"]].first()
    parents = t["bioparen"].set_index("pid").reindex(people.index)
    people = pd.DataFrame({
        "fam": _families(path).reindex(people.index).astype("int64"),
        "survey": "soep",
        "woman": people.sex - 1,
        "born": people.gebjahr + (people.gebmonat.fillna(6.5) - .5) / 12,
        "mother_school": parents.msedu.map(CERTIFICATE) + parents.mprofedu.map(TRAINING),
        "father_school": parents.fsedu.map(CERTIFICATE) + parents.fprofedu.map(TRAINING),
    })

    # Kept inside the year of the round, so that a round that ran into January is never dated after the next one.
    when = w.piyear.fillna(w.syear) + (w.imonth.fillna(w.month) - 1) / 12 + (w.iday.fillna(15.5) - .5) / 365
    when = when.fillna(w.syear + .5).clip(w.syear, w.syear + .99)
    born = w.pid.map(people.born)
    impossible = ~(when - born).between(11, 110)
    people.loc[people.index.isin(w.pid[impossible]), "born"] = np.nan

    kids, youngest = _kids(t["biobirth"], w.pid, when)
    east = w.sampreg == 2
    work = w.pgemplst.map({1: 1, 2: 1, 3: 1, 4: 1, 5: 0, 6: 1, 7: 1}).astype(float)
    hours = w.pgtatzeit.where(w.pgtatzeit > 0, w.pgvebzeit).where(lambda h: h > 0)
    pay = _real(w.plc0013_h, w.syear, east) / (hours * 52 / 12)
    married = w.pld0131_h.map({1: 1, 2: 1, 3: 0, 4: 0, 5: 0}).fillna(w.pld0129.map({1: 1, 2: 0})).fillna(
        w.plj0626.map({1: 0, 2: 1, 3: 1, 4: 0, 5: 0, 6: 0, 7: 0})).astype(float)
    waves = pd.DataFrame({
        "pid": w.pid.astype("int64"),
        "year": w.syear.astype(int),
        "when": when,
        "age": when - w.pid.map(people.born),
        "work": work,
        "hours": hours.where(work == 1).where(work != 0, 0),
        "pay": pay.where((work == 1) & pay.between(2, 500)),
        "earnings": _real(w.i11110, w.syear - 1, east).where(~(w.i11210 > 0)),
        "income": _real(w.hghinc, w.syear, east) * 12,      # SOEP's yearly figure is partly imputed for four people in ten
        "jobsat": w.plh0173 / 10,
        "school": w.pgbilzeit,
        "student": w.plg0012_h.map({1: 1., 2: 0.}),
        "married": married,
        "partner": (w.partner.between(1, 4) | (married == 1)).astype(float).where(w.partner.between(0, 4) | (married == 1)),
        "kids": kids,
        "youngest": youngest,
        "owner": (w.hgowner == 1).astype(float).where(w.hgowner.notna()),
        "x_state": w.l11101.fillna(w.l11101_ew),                 # federal state; `region` in panel.py is a part of the US
        "health": 6 - w.ple0008,
        "mood": (w.plh0186 - w.plh0184 - w.plh0185 - w.plh0187 + 14) / 16 * 100,      # four feelings, each 1 to 5
        "satisfaction": w.plh0182,
        "own_satisfaction": w.plh0183,
    })
    people = people.rename_axis("pid").reset_index().astype({"pid": "int64"})
    check(people, waves)
    return people, waves


def _find(folder, name: str) -> Path | None:
    """The file with this name closest to the top of the folder; Stata before csv."""
    if not Path(folder).is_dir():
        raise FileNotFoundError(f"{folder} is not a folder")
    hits = [p for p in Path(folder).rglob("*") if p.stem.lower() == name and p.suffix.lower() in (".dta", ".csv")]
    return min(hits, key=lambda p: (len(p.parts), p.suffix.lower() == ".csv")) if hits else None


def _read(file: Path, want: list[str]) -> pd.DataFrame:
    """The wanted columns as numbers. Read in pieces, because pl alone has about 6,000 columns."""
    stata = file.suffix.lower() == ".dta"
    if stata:
        with pd.read_stata(file, iterator=True) as r:
            names = list(r.variable_labels())
    else:
        with open(file, encoding="utf-8-sig", errors="replace") as f:
            head = f.readline().strip()
        sep = max(",;\t", key=head.count)
        names = [c.strip('" ') for c in head.split(sep)]
    real = {c.lower(): c for c in names}
    if gone := [c for c in want if c not in real and c not in BY_EDITION]:
        raise ValueError(f"{file.name} has no {', '.join(gone)}. The names in BOOK are those of SOEP-Core v42.")
    cols = {real[c]: c for c in want if c in real}
    if stata:
        pieces = pd.read_stata(file, columns=list(cols), convert_categoricals=False, chunksize=20_000)
    else:
        pieces = pd.read_csv(file, usecols=list(cols), sep=sep, chunksize=200_000, encoding="utf-8-sig", encoding_errors="replace", low_memory=False)
    with pieces:
        t = pd.concat([_numbers(p.rename(columns=cols), file.name) for p in pieces], ignore_index=True)
    return t.reindex(columns=want)


def _numbers(t: pd.DataFrame, file: str) -> pd.DataFrame:
    """Codes as numbers, and every missing code as missing. Stata writes csv files with labels such as "[-1] No answer"
    in place of the codes; the code is then taken from the label."""
    out = {}
    for c in t:
        v = t[c]
        if not pd.api.types.is_numeric_dtype(v):
            text = v.astype("string").str.strip().replace({"": pd.NA, ".": pd.NA})
            v = pd.to_numeric(text.str.extract(r"^\[?(-?\d+(?:[.,]\d+)?)", expand=False).str.replace(",", "."))
            if (lost := text[v.isna()].dropna()).size:
                raise ValueError(f"{file}, {c}: no code in '{lost.iloc[0]}'. Write the csv file with codes, not labels.")
        v = v.astype(float)
        out[c] = v.where(v >= 0)
    return pd.DataFrame(out)


def _real(amount: pd.Series, year: pd.Series, east: pd.Series) -> pd.Series:
    """Euros of `year` in euros of 2024."""
    if year.max() > max(CPI):
        raise ValueError(f"no consumer prices for {year.max():.0f}: add them to CPI in lives/soep.py")
    return amount * CPI[2024] / year.map(CPI_EAST).where(east, year.map(CPI))


def _families(path: pd.DataFrame) -> pd.Series:
    """Original household number by person. A few times in SOEP, people from two original households moved in together.
    Those two then count as one family, under the smaller number: otherwise one half of a couple could be sealed and not the other."""
    t = path[["pid", "cid", "hid", "syear"]].dropna()
    together = pd.DataFrame({"a": t.cid, "b": t.groupby(["hid", "syear"]).cid.transform("min")})
    moved = pd.DataFrame({"a": t.cid, "b": t.groupby("pid").cid.transform("min")})       # should not happen: cid is fixed
    head = {}

    def top(x):
        while x in head:
            x = head[x]
        return x
    for a, b in pd.concat([together, moved]).query("a != b").drop_duplicates().itertuples(index=False):
        a, b = sorted((top(a), top(b)))
        if a != b:
            head[b] = a
    if len(head) > max(10, t.cid.nunique() / 100):       # SOEP describes a handful a year
        warnings.warn(f"{len(head)} original households were joined to others; cid or hid may not mean what is assumed here")
    return path.dropna(subset=["cid"]).groupby("pid").cid.min().map(top)


def _kids(births: pd.DataFrame, pid: pd.Series, when: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Children born up to each interview, and the age of the youngest. sumkids counts up to today, so it only serves
    to notice children without a birth year; then nothing is said."""
    b = births.set_index("pid").reindex(pid)
    month = b[[f"kidmon{i}" for i in KIDS]].fillna(6.5).to_numpy()
    born = b[[f"kidgeb{i}" for i in KIDS]].to_numpy() + (month - .5) / 12
    known = (b.bioinfo.notna() & (b.sumkids == (~np.isnan(born)).sum(1))).to_numpy()
    already = born <= when.to_numpy()[:, None]
    last = np.where(already, born, -np.inf).max(1)
    kids = np.where(known, already.sum(1), np.nan)
    return pd.Series(kids, pid.index), pd.Series(np.where(known & already.any(1), when - last, np.nan), pid.index)


def main(folder) -> None:
    people, waves = load(folder)
    print(f"{len(people):,} people, {people.fam.nunique():,} families, {len(waves):,} interviews. The full v42 data have 883,409 interviews.")
    said = waves.set_index(["pid", "year"]).satisfaction
    later = said.reindex(pd.MultiIndex.from_arrays([waves.pid, waves.year + 5])).notna().to_numpy()
    t = waves.assign(again=waves.own_satisfaction.notna() & later).groupby("year").agg(**{
        "interviews": ("pid", "size"), "life satisfaction": ("satisfaction", "count"), "five-year forecasts": ("own_satisfaction", "count"),
        "and answered again five years later": ("again", "sum")})
    t["forecasts in the full data"] = pd.Series(FORECASTS)
    print(t.fillna(0).astype(int).to_string())
    print("\nShare of interviews where each thing is known:")
    print(waves.drop(columns=["pid", "year"]).notna().mean().round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
