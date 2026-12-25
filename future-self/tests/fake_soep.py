"""Made-up SOEP files with the real file names, column names and missing codes. Only for finding bugs:
nobody in them exists, and no score computed from them means anything.

    python tests/fake_soep.py FOLDER            Stata files, as SOEP sends them
    python tests/fake_soep.py FOLDER csv        the same as csv
    python tests/fake_soep.py FOLDER dta 2000   more families, to try the whole pipeline on
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ASKED_FIVE = [*range(1990, 2005), 2008, 2009, 2011, 2012, 2013, 2018, 2023]
ASKED_ONE = [1984, 1985, 1986, 1987, 2008, 2013, 2018, 2023]

# Missing codes that the real columns carry, besides the ones set below by rule (not asked that year, does not work, ...).
CODES = {
    "ppathl": {"sex": [-3, -1], "gebmonat": [-5, -2, -1], "partner": [-2], "sampreg": [-2, -1]},
    "pl": {"plh0182": [-9, -5, -4, -2, -1], "plh0183": [-9, -5, -4, -1], "plh0166": [-9, -5, -4, -2, -1], "plh0173": [-5, -4, -1],
           "ple0008": [-4, -2, -1], "plg0012_h": [-4, -3, -2, -1], "pld0131_h": [-9, -5, -4, -2, -1], "plc0013_h": [-5, -3, -1],
           "plh0184": [-5, -4, -2, -1], "plh0185": [-5, -4, -2, -1], "plh0186": [-5, -4, -2, -1], "plh0187": [-5, -4, -2, -1],
           "imonth": [-3, -2], "iday": [-2]},
    "pgen": {"pgemplst": [-6, -4, -2, -1], "pgtatzeit": [-5, -3, -1], "pgvebzeit": [-5, -3, -1], "pgbilzeit": [-2, -1], "imonth": [-3, -2, -1]},
    "pequiv": {"i11110": [-5, -2], "l11101": [-1], "l11101_ew": [-1]},
    "hgen": {"hghinc": [-3, -2, -1], "hgowner": [-5, -1]},
    "biobirth": {"bioinfo": [-2]},
    "bioparen": {"msedu": [-5, -2, -1], "fsedu": [-5, -4, -2, -1], "mprofedu": [-8, -2, -1], "fprofedu": [-8, -2, -1]},
}
LABELS = {-9: "Missing due to a terminated interview", -8: "Question not part of the survey program this year",
          -7: "Only available in less restricted edition", -6: "Version of questionnaire with modified filtering",
          -5: "Not included in this version of the questionnaire", -4: "Inadmissible multiple response", -3: "Implausible value",
          -2: "Does not apply", -1: "No answer / Don't know", 0: "0 Completely dissatisfied", 10: "10 Completely satisfied"}
LABELLED = ["plh0182", "plh0183", "plh0166", "plh0173", "ple0008", "plg0012_h", "pld0131_h", "pgemplst", "partner", "sex", "hgowner"]


class Files:
    """Rows collected file by file."""
    def __init__(self):
        self.rows = {k: [] for k in ("ppathl", "pl", "pgen", "pequiv", "hgen", "biobirth", "bioparen")}

    def add(self, file, **row):
        self.rows[file].append(row)

    def person(self, pid, cid, births=(), msedu=2, fsedu=2, mprofedu=10, fprofedu=10, bioinfo=1, unknown_births=0):
        """What is known once per person. births: (year, month) of each child up to today; month may be a missing code."""
        kids = {f"kid{what}{i:02d}": -2 for i in range(1, 20) for what in ("pnr", "geb", "sex", "mon")}
        for i, (y, m) in enumerate(births, 1):
            kids |= {f"kidgeb{i:02d}": y, f"kidmon{i:02d}": m, f"kidsex{i:02d}": 1}
        for i in range(len(births) + 1, len(births) + unknown_births + 1):
            kids |= {f"kidgeb{i:02d}": -1, f"kidmon{i:02d}": -1, f"kidsex{i:02d}": -1}
        self.add("biobirth", cid=cid, pid=pid, biovalid=31, bioinfo=bioinfo, sumkids=len(births) + unknown_births, **kids)
        self.add("bioparen", pid=pid, cid=cid, bioyear=2000, fsedu=fsedu, msedu=msedu, fprofedu=fprofedu, mprofedu=mprofedu)

    def household(self, hid, year, cid, hghinc=2500, hgowner=1):
        self.add("hgen", cid=cid, hid=hid, syear=year, hghinc=hghinc, hgi1hinc=max(hghinc, 0), hgfhinc=0, hgowner=hgowner, hgnuts1=10)

    def year(self, pid, year, cid, hid, sex, born, month=6, east=False, partner=0, interview=None):
        """One person in one year. interview: the answers that differ from the ones below; None = no interview."""
        a = interview or {}
        works = a.get("pgemplst", 1) != 5
        self.add("ppathl", cid=cid, hid=hid, pid=pid, syear=year, parid=-2, partner=partner, sex=sex, gebjahr=born, gebmonat=month,
                 psample=3 if east else 1, sampreg=2 if east else 1, netto=10 if interview is not None else 30, casemat=-2,
                 piyear=a.get("piyear", year) if interview is not None else np.nan)
        self.add("pequiv", cid=cid, hid=hid, pid=pid, syear=year, d11101=year - born, p11101=a.get("plh0182", -2), m11126=a.get("ple0008", -2),
                 i11102=30000, i11202=.3, i11110=a.get("i11110", 25000 if works and interview is not None else 0), i11210=a.get("i11210", -2),
                 l11101=a.get("l11101", 14 if east else 5), l11101_ew=22 if east else 21)
        if interview is None:
            return
        one = lambda c, v, asked=True, does=True: a.get(c, v if asked and does else -2 if asked else -8)
        self.add("pl", cid=cid, hid=hid, pid=pid, syear=year, intid=77, inputdataset="made up", iyear=a.get("piyear", year),
                 imonth=a.get("imonth", 3), iday=a.get("iday", 15),
                 plh0182=a.get("plh0182", 7), plh0183=one("plh0183", 8, year in ASKED_FIVE), plh0166=one("plh0166", 7, year in ASKED_ONE),
                 plh0173=one("plh0173", 6, does=works), ple0008=one("ple0008", 2, year == 1992 or year >= 1994), plg0012_h=a.get("plg0012_h", 2),
                 pld0131_h=a.get("pld0131_h", 1 if partner == 1 else 3), pld0129=a.get("pld0129", -5 if year <= 1995 and year != 1985 else -8),
                 plj0626=a.get("plj0626", -5 if 2016 <= year <= 2020 else -8), plc0013_h=one("plc0013_h", 2600, does=works),
                 **{c: one(c, v, year >= 2007) for c, v in [("plh0184", 2), ("plh0185", 1), ("plh0186", 4), ("plh0187", 2)]})
        self.add("pgen", cid=cid, hid=hid, pid=pid, syear=year, pgpartz=partner, pgfamstd=a.get("pgfamstd", 1), pglabgro=2600 if works else -2,
                 pgimpgro=0 if works else -2, pgemplst=a.get("pgemplst", 1), pgtatzeit=one("pgtatzeit", 40., does=works),
                 pgvebzeit=one("pgvebzeit", 38.5, does=works), pgbilzeit=a.get("pgbilzeit", 11.5), imonth=a.get("imonth2", 3), iyear=year)


def by_hand(f: Files) -> None:
    """People made for one test each. Their numbers carry no noise."""
    # 100101: everything about her is known, so the tests can compute each value by hand.
    f.person(100101, 1001, births=[(1985, 7), (1994, 2)], msedu=2, mprofedu=10, fsedu=4, fprofedu=6)
    for y in range(1991, 2001):
        f.household(1001, y, 1001, hghinc=3000, hgowner=2)
        said = {1992: dict(plh0183=8, plh0182=7, plc0013_h=2600, i11110=30000),
                1995: dict(piyear=1996, imonth=1, iday=20),             # this round ran into January 1996, past the next one
                1996: dict(i11110=99999, i11210=.8, imonth=1, iday=10),  # pay of last year partly imputed
                1997: dict(plh0182=3, pgemplst=5, pld0131_h=4)}.get(y, {})
        f.year(100101, y, 1001, 1001, sex=2, born=1960, partner=1 if y < 1997 else 0, interview=said)

    # 1002: the daughter leaves home in 2004 and gets a new household number.
    f.person(100201, 1002, births=[(1980, 5)])
    f.person(100203, 1002)
    for y in range(2000, 2010):
        f.household(1002, y, 1002)
        f.year(100201, y, 1002, 1002, sex=2, born=1955, interview={})
        if y >= 2004:
            f.household(900001, y, 1002, hgowner=2)
        f.year(100203, y, 1002, 900001 if y >= 2004 else 1002, sex=2, born=1980, month=5, interview={})

    # 1003 and 1004: a son and a daughter of two original households share a home from 2010 on.
    for cid, sex in ((1003, 1), (1004, 2)):
        f.person(cid * 100 + 1, cid, births=[(1985, 1)])
        f.person(cid * 100 + 3, cid)
        for y in range(2006, 2014):
            f.household(cid, y, cid)
            f.year(cid * 100 + 1, y, cid, cid, sex=1, born=1958, interview={})
            f.year(cid * 100 + 3, y, cid, 900002 if y >= 2010 else cid, sex=sex, born=1985, month=1, partner=2 if y >= 2010 else 0, interview={})
    for y in range(2010, 2014):
        f.household(900002, y, 1003, hgowner=3)

    # 100501: nine interviews, each with one missing code in place of every answer.
    f.person(100501, 1005, bioinfo=-2, msedu=-5, fsedu=6, mprofedu=9, fprofedu=-8)
    for code in range(-9, 0):
        y = 2016 + code
        f.household(1005, y, 1005, hghinc=code, hgowner=code)
        f.year(100501, y, 1005, 1005, sex=1, born=1970, partner=-2, interview=dict.fromkeys(
            ["plh0182", "plh0183", "plh0166", "plh0173", "ple0008", "plg0012_h", "pld0131_h", "pld0129", "plj0626", "plc0013_h", "plh0184", "plh0185", "plh0186", "plh0187",
             "imonth", "iday", "imonth2", "pgemplst", "pgtatzeit", "pgvebzeit", "pgbilzeit", "i11110", "i11210", "l11101"], code))

    # 100601: East Germany. In 1990 pay was in GDR marks and there is no price index; later a price index of its own.
    # One child without a birth year.
    f.person(100601, 1006, births=[(1980, 4)], unknown_births=1)
    for y in range(1990, 1996):
        f.household(1006, y, 1006, hghinc=1000)
        f.year(100601, y, 1006, 1006, sex=2, born=1950, east=True, interview=dict(plc0013_h=1040, plh0183=9))

    # 100701 is in the guest worker sample, 100801 in a refugee sample: both were asked about marriage in their own way.
    f.person(100701, 1007)
    f.person(100801, 1008)
    for y, answer in ((1986, 1), (1987, 2)):
        f.household(1007, y, 1007)
        f.year(100701, y, 1007, 1007, sex=1, born=1940, interview=dict(pld0131_h=-2, pld0129=answer))
    for y, answer in ((2016, 1), (2017, 2), (2018, 4)):
        f.household(1008, y, 1008)
        f.year(100801, y, 1008, 1008, sex=2, born=1990, interview=dict(pld0131_h=-5, plj0626=answer))


def by_chance(f: Files, families: int, seed: int) -> None:
    """Families whose satisfaction drifts slowly and who expect a little more than they get."""
    r = np.random.default_rng(seed)
    scale = lambda v, lo, hi: int(np.clip(round(v), lo, hi))
    home = 910_000
    for k in range(families):
        cid, east = 2000 + k, r.random() < .25
        first, last = int(r.choice([1990, 1994, 2000] if east else [1984, 1984, 1995, 2000, 2006])), int(r.integers(2004, 2026))
        mother, father = int(r.integers(1930, 1972)), int(r.integers(1928, 1970))
        births = sorted({int(mother + r.integers(19, 38)) for _ in range(r.integers(0, 4))})
        months = [int(r.integers(1, 13)) if r.random() > .1 else -1 for _ in births]
        crew = [(1, 2, mother, 1), (2, 1, father, 1)] + [(3 + i, int(r.integers(1, 3)), b, 0) for i, b in enumerate(births)]
        own_home, homes = r.random() < .5, set()
        for n, sex, born, partner in crew:
            pid = cid * 100 + n
            f.person(pid, cid, births=list(zip(births, months)) if n < 3 else (), msedu=int(r.integers(1, 10)), fsedu=int(r.integers(1, 10)),
                     mprofedu=int(r.integers(1, 14)), fprofedu=int(r.integers(1, 14)))
            leaves, level, optimism = born + int(r.integers(19, 30)), r.normal(7, 1.2), r.normal(.4, .5)
            home += 1
            works, month = r.random() < .7, int(r.integers(1, 13)) if r.random() > .1 else -1
            for y in range(max(first, born), min(last, born + 92) + 1):
                hid = home if n > 2 and y >= leaves else cid
                if (hid, y) not in homes:
                    homes.add((hid, y))
                    f.household(hid, y, cid, hghinc=int(r.lognormal(7.7, .5)), hgowner=1 if own_home and hid == cid else int(r.integers(2, 6)))
                if y - born < 17 or r.random() < .07:
                    f.year(pid, y, cid, hid, sex, born, month, east, partner)
                    continue
                level += .15 * (7 - level) + r.normal(0, .5)
                works = works if r.random() < .9 else not works
                kind = int(r.choice([1, 1, 1, 2, 2, 3, 4])) if works and y - born < 66 else 5
                studies = r.random() < (.6 if y - born < 22 else .02)
                f.year(pid, y, cid, hid, sex, born, month, east, partner, interview=dict(
                    plh0182=scale(level + r.normal(0, .8), 0, 10), plg0012_h=1 if studies else 2, pgemplst=kind, pgbilzeit=float(r.choice([9, 10.5, 11.5, 13, 18])),
                    ple0008=scale(2.6 + (y - born - 45) / 40 + r.normal(0, .7), 1, 5) if y == 1992 or y >= 1994 else -8,
                    imonth=int(r.integers(1, 10)), iday=int(r.integers(1, 29)),
                    **({"plh0183": scale(level + optimism + r.normal(0, 1), 0, 10)} if y in ASKED_FIVE and (east or y != 1990) else {"plh0183": -5} if y == 1990 else {}),
                    **({"plc0013_h": int(r.lognormal(7.6, .5)), "pgtatzeit": float(r.choice([15, 20, 38.5, 40, 45])), "i11210": float(r.choice([-2, -2, -2, .4]))} if kind != 5 else {})))


def spoil(t: pd.DataFrame, codes: dict, r, share: float) -> None:
    """Missing codes at random."""
    for c, these in codes.items():
        hit = r.random(len(t)) < share
        t.loc[hit, c] = r.choice(these, hit.sum())


def make(folder, kind: str = "dta", families: int = 60, seed: int = 1, edition: str = "eu") -> dict[str, pd.DataFrame]:
    """Write the files below `folder` and return what was written. kind: dta, csv, or labels (csv the way Stata exports it).
    edition: in the international one the federal state is left out ("international") or blank ("blank")."""
    chance, hand = Files(), Files()
    by_chance(chance, families, seed)
    by_hand(hand)
    r = np.random.default_rng(seed + 1)
    out = Path(folder) / "soepdata"
    out.mkdir(parents=True, exist_ok=True)
    made = {}
    for name in chance.rows:
        t = pd.DataFrame(chance.rows[name])
        spoil(t, CODES[name], r, .001 if name == "ppathl" else .03)
        t = pd.concat([t, pd.DataFrame(hand.rows[name])], ignore_index=True)
        if name == "pequiv" and edition == "international":
            t = t.drop(columns="l11101")
        if name == "pequiv" and edition == "blank":
            t["l11101"] = -7
        t = t.sample(frac=1, random_state=seed, ignore_index=True)       # nothing may depend on the order of the rows
        labels = {c: {int(v): f"[{int(v)}] {LABELS.get(int(v), int(v))}" for v in sorted(t[c].unique())} for c in LABELLED if c in t}
        if kind == "dta":
            t.to_stata(out / f"{name}.dta", write_index=False, version=118, value_labels=labels)
        elif kind == "labels":
            t.assign(**{c: t[c].map(m) for c, m in labels.items()}).to_csv(out / f"{name}.csv", index=False)
        else:
            t.to_csv(out / f"{name}.csv", index=False)
            for beside in ("values", "variables"):      # SOEP puts the labels into files of their own
                (out / f"{name}_{beside}.csv").write_text("variable,label_de,label\n")
        made[name] = t
    return made


if __name__ == "__main__":
    make(sys.argv[1], *sys.argv[2:3], **{"families": int(n) for n in sys.argv[3:4]})
