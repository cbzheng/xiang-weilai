"""The official NLSY files: a codebook that anyone may read, and the split of the listed columns.

79 and 97 are the two youth surveys. ya is the survey of the children of the NLSY79 women, as children and, from 15 on, as
young adults. A child is open if its mother is among the open people of 79, so mothers and children are never split.

Only the keeper opens these files, because they hold every person and every year. Two steps, from the folder
future-self, with SEAL_KEY set (see seal.py):

    python -m lives.official codebook 79    cdb79.parquet: names, titles, wording and answer labels of all columns
    python -m lives.official seal 79        takes the columns listed in want79.csv, splits them and seals the rest

The codebook table says nothing about answers after the cut year or about sealed people. Its labels come from the
survey's own read program, which has no counts. Two columns look at the data, at open families up to the cut year only:
  asked   someone gave an answer
  filled  it holds answers for people who were not interviewed in that round, so it was built from other rounds or
          records and may know more than that round did. In ya, the young adults' own columns (Y) go by their interview,
          the others by any interview or test of the child or its mother in that round

want79.csv has rnum and, if needed, keep and asof. Columns without a single year (XRND, transcripts, COVID) are sealed,
except these three kinds:
  keep = 1         a fact fixed at the first interview. The keeper reads these first, then adds --checked
  a dated record   one column per week or month (HISTORY). Open as it stood at the person's last interview up to the cut
  asof = R1234567  asked once, in a round that differs by person; that column holds the year. Open if it is up to the cut
Whatever a person had not said by then is -4 (not asked; in ya -7) in the open file, for those who came back later and
those who did not. The survey itself codes it so.

The table inside each zip is 7 to 8 GB. It is read person by person and never held whole.
"""
from __future__ import annotations
import io
import json
import re
import sys
import zipfile
from itertools import chain
from pathlib import Path
import numpy as np
import pandas as pd
from . import seal as S

RAW = S.WORK / "sealed" / "raw"
OPEN = S.WORK / "data" / "open"
FILES = {
    "79": {"survey": "nlsy79", "zip": "nlsy79_all_1979-2022.zip", "pid": "R0000100", "fam": "R0000149", "cut": 2016,
           "people": 12686, "first": 1979, "month": "CURDATE~M", "none": "12345"},
    "97": {"survey": "nlsy97", "zip": "nlsy97_all_1997-2023.zip", "pid": "R0000100", "fam": "R1193000", "cut": 2017,
           "people": 8984, "first": 1997, "month": "CV_INTERVIEW_CMONTH", "none": "12345"},
    # fam: the mother's number, from which seal_listed gets the household. none: the codes for no answer, without the minus
    "ya": {"survey": "nlsya", "zip": "nlscya_all_1979-2020.zip", "pid": "C0000100", "fam": "C0000200", "cut": 2014,
           "people": 11551, "first": 1979, "none": "123457"},
}
SITE = "https://nlsinfo.org/cohort-data/"
HISTORY = {"EMP_STATUS": "week", "EMP_HOURS": "week", "MAR_STATUS": "month", "SCH_STATUS": "month",
           "SCH_COLLEGE_STATUS": "month"}


# ---- reading the zip ----

def member(z: zipfile.ZipFile, ending: str) -> str:
    return next(n for n in z.namelist() if n.endswith(ending))


def text_lines(z: zipfile.ZipFile, ending: str):
    with z.open(member(z, ending)) as h:
        yield from (line.rstrip("\n") for line in io.TextIOWrapper(h, encoding="utf-8", errors="replace"))


def people_lines(z: zipfile.ZipFile):
    """Lines of the big table as bytes, header first. One person is about a megabyte, so read in large blocks."""
    with z.open(member(z, ".csv")) as h:
        rest = b""
        while block := h.read(1 << 24):
            *whole, rest = (rest + block).split(b"\n")
            yield from whole
        if rest:
            yield rest


def cells(line: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Where each cell of a line starts and ends."""
    comma = np.flatnonzero(np.frombuffer(line, np.uint8) == ord(","))
    return np.append(0, comma + 1), np.append(comma, len(line))


# ---- the codebook ----

HEAD = re.compile(r"([A-Z]\d{5})\.(\d{2})\s+\[(.*)\]\s+Survey Year: (\S+)\s*$")
RULE = re.compile(r"\s*-{5,}\s*$")
# Notes that describe the answers themselves: top-code limits, averages, numbers of cases, even case numbers
TELLS = re.compile(r"top.?cod|truncat|recoded to|average (value|for|of)|(that|group) average|(low|high|larg)est value|"
                   r"frequenc|\bcases?\b|sum of|mean of|out of range|is positive for|disclosure|sample of|values were|"
                   r"\bid \d{4}|no respondents|"
                   r"values? (higher|greater|more|larger|lower|less|above|over|below|exceed)|"
                   r"\d\d (nlsy\d\d )*(respondents|people|persons|youths|individuals|children|mothers|interviews|rs)\b", re.I)
NUMBER = re.compile(r"(?<![\w.-])(?:\$\s?)?\d[\d,]*(?:\.\d+)?(?![\d%])(?! ?percent)", re.I)


def quiet(text: str) -> str:
    """The wording, with every number but a percentage turned into # in sentences that describe answers."""
    sentences = re.split(r"(?<=[.!?]) ", " ".join(text.split()))
    return " ".join(NUMBER.sub("#", s) if TELLS.search(s) else s for s in sentences)


def entries(z: zipfile.ZipFile):
    """One dict per reference number. Everything from the code list on (counts, minimum, mean ...) is left behind."""
    entry = []
    for line in chain(text_lines(z, ".cdb"), ["-" * 60]):  # the last entry has no closing line
        if not line.startswith("-" * 60):
            entry.append(line)
            continue
        if not any(entry):
            continue
        head = HEAD.match(entry[0])
        stop = next(i for i, l in enumerate(entry) if l.startswith("Refusal("))
        rules = [i for i in range(stop) if RULE.match(entry[i])]
        if rules and re.fullmatch(r"\s+\d+\s*", entry[rules[-1] + 1]):  # the code list is the block above its total
            stop = rules[-1]
            while entry[stop - 1].strip():
                stop -= 1
        body = [l.strip() for l in entry[3:stop]] + [""]
        blank = body.index("")
        text, universe, where = [], [], "text"
        for l in body[blank:]:
            if l.startswith("UNIVERSE:"):
                where, l = "universe", l[9:].strip()
            elif not l:
                where = "text"
            (universe if where == "universe" else text).append(l)
        yield {"rnum": head[1] + head[2], "qname": head[3], "year": head[4], "title": " ".join(" ".join(body[:blank]).split()),
               "qtext": quiet(" ".join(text)), "universe": quiet(" ".join(universe)), "level": entry[1].split()[0].lower()}
        entry = []


def answer_labels(z: zipfile.ZipFile) -> dict:
    """{rnum: ({code: label}, whether plain numbers are answers too)} from the read program, which has no counts."""
    out, call = {}, []
    for line in text_lines(z, ".R"):
        if call or re.match(r"\s*data\$\w+ <- factor\(", line):
            call.append(line)
            if line.rstrip().endswith("))"):
                rnum, levels, labels = re.search(r"data\$(\w+) <- .*?levels=c\((.*?)\)\s*,\s*labels=c\((.*)\)\)",
                                                 " ".join(call)).groups()
                named, plain = {}, False
                for level, label in zip(levels.split(","), re.findall(r'"((?:[^"\\]|\\.)*)"', labels), strict=True):
                    m = re.fullmatch(r"(-?[\d.]+(?: TO -?[\d.]+)?)(?:: *(.*))?", label)  # "1979" or "1: January"
                    code, says = (m[1], m[2]) if m else (f"{float(level):.10f}".rstrip("0").rstrip("."), label)
                    if says and not re.fullmatch(r"<? ?-?[\d,.]+\+?", says):  # "50000+" says nothing new
                        named[code] = says.replace('\\"', '"')
                    else:
                        plain = True
                out[rnum] = named, plain
                call = []
    return out


def rounds_missed(no: str, t: pd.DataFrame):
    """A function of one person's cells and family that marks the columns of rounds in which the person was not interviewed."""
    f, year = FILES[no], years(t)
    if no != "ya":
        month = t.index[(t.qname == f["month"]) & (year <= f["cut"])]  # -5 there: not interviewed in that round
        return lambda cell, fam: year.isin([year[i] for i in month if cell(i) == b"-5"]).to_numpy()
    own = t.rnum.str.startswith("Y")  # the young adults' own columns
    young, tested = (t.index[t.qname.str.fullmatch(name) & (year <= f["cut"])] for name in (r"YAINTV\d{4}", r"[CM]SAGE\d{4}"))
    mothers = pd.read_parquet(OPEN / "nlsy79_interviews.parquet").groupby("pid").year.agg(set)

    def missed(cell, mother):
        here = {year[i] for i in young if cell(i) == b"1"}
        some = here | mothers[mother] | {year[i] for i in tested if not cell(i).startswith(b"-")}
        return (~year.isin(some) | own & ~year.isin(here)).to_numpy()
    return missed


def codebook(no: str) -> pd.DataFrame:
    """Write the codebook table and return who is who: pid, fam, and whether the family is sealed."""
    f = FILES[no]
    if no == "ya":  # the draw was made for the mothers
        mothers = set(pd.read_parquet(OPEN / "nlsy79_people.parquet").pid)
        is_sealed = lambda mother: mother not in mothers
    else:
        key = S.read_key()
        is_sealed = lambda fam: S.family_is_sealed(f["survey"], fam, key)
    with zipfile.ZipFile(RAW / f["zip"]) as z:
        t = pd.DataFrame(entries(z))
        labels = answer_labels(z)
        t.insert(5, "codes", [json.dumps(labels[r][0], ensure_ascii=False) if r in labels else "{}" for r in t.rnum])
        t["number"] = [labels[r][1] if r in labels else True for r in t.rnum]

        year = years(t)
        up_to_cut = (year <= f["cut"]).to_numpy()
        away = rounds_missed(no, t)
        people, seen, filled = [], np.zeros(len(t), bool), np.zeros(len(t), bool)
        for line in people_lines(z):
            if line.startswith(b'"'):
                names = line.decode().replace('"', "").split(",")
                S.must(names == list(t.rnum), "the codebook and the data list different columns")
                continue
            a, b = cells(line)
            S.must(len(a) == len(names), "a person has the wrong number of cells")
            pid, fam = (int(line[a[i]:b[i]]) for i in map(names.index, (f["pid"], f["fam"])))
            hidden = is_sealed(fam)
            people.append((pid, fam, hidden))
            if not hidden:
                missed = away(lambda i: line[a[i]:b[i]], fam)
                todo = np.flatnonzero(up_to_cut & (~seen | (missed & ~filled)))
                gave = answered(line, a[todo], b[todo], f["none"])
                seen[todo] |= gave
                filled[todo] |= gave & missed[todo]
        t["asked"] = pd.array(np.where(up_to_cut, seen, None), dtype="boolean")
        t["filled"] = pd.array(np.where(up_to_cut, filled, None), dtype="boolean")
    t.to_parquet(OPEN / f"cdb{no}.parquet", index=False)
    return pd.DataFrame(people, columns=["pid", "fam", "sealed"])


def years(t: pd.DataFrame) -> pd.Series:
    """Survey year as a number; missing for columns that span rounds. The 1978 screener came before the first interview."""
    return pd.to_numeric(t.year.replace("78SCRN", "1978"), errors="coerce")


def answered(line: bytes, a: np.ndarray, b: np.ndarray, none: str) -> np.ndarray:
    """False where a cell is empty or one of the survey's codes for no answer."""
    c = np.frombuffer(line + b"  ", np.uint8)
    return (b > a) & ~((b - a == 2) & (c[a] == ord("-")) & np.isin(c[a + 1], np.frombuffer(none.encode(), np.uint8)))


# ---- the listed columns ----

def take(z: zipfile.ZipFile, cols: list, people: int) -> pd.DataFrame:
    """The listed columns for everyone. Whole numbers stay whole; a column with decimals or empty cells becomes float."""
    table = np.empty((len(cols), people), np.int64)  # one row per column of the file, which makes later steps fast
    n, odd = 0, {}
    for line in people_lines(z):
        if line.startswith(b'"'):
            place = {n: i for i, n in enumerate(line.decode().replace('"', "").split(","))}
            at = np.array([place[c] for c in cols])
            continue
        a, b = cells(line)
        S.must(len(a) == len(place), "a person has the wrong number of cells")
        cell = [line[i:j] for i, j in zip(a[at].tolist(), b[at].tolist())]
        for k, c in enumerate(cell):
            if b"." in c or not c:
                odd.setdefault(k, {})[n] = float(c or "nan")
                cell[k] = b"0"
        table[:, n] = np.array(cell).astype(np.int64)
        n += 1
    S.must(n == people, f"{n} people in the file instead of {people}")
    wide = pd.DataFrame(table.T, columns=cols, copy=False)
    for k, exact in odd.items():
        v = wide[cols[k]].astype(float)
        v.iloc[list(exact)] = list(exact.values())
        wide[cols[k]] = v
    return wide


def check_counts(z: zipfile.ZipFile, wide: pd.DataFrame, none: str) -> None:
    """Every column taken must have the answers, refusals, minimum and maximum that the codebook prints for it.

    Skipped (-4) and not interviewed (-5) are left out: the codebook and the data do not always agree on which is which.
    """
    entry, checked = [], 0
    for line in chain(text_lines(z, ".cdb"), ["-" * 60]):
        if not line.startswith("-" * 60):
            entry.append(line)
            continue
        head = HEAD.match(entry[0]) if any(entry) else None
        if head and head[1] + head[2] in wide:
            name = head[1] + head[2]
            v = wide[name].to_numpy()
            tail = "\n".join(entry[next(i for i, l in enumerate(entry) if l.startswith("Refusal(")):])
            printed = {int(c): int(n) for c, n in re.findall(r"\((-[1-3])\) +(\d+)", tail)}
            found = {c: int((v == c).sum()) for c in (-1, -2, -3)}
            S.must(all(found[c] == printed.get(c, 0) for c in found), f"{name}: other codes than the codebook")
            real = v[~np.isin(v, [-int(c) for c in none]) & ~np.isnan(v)]
            S.must(len(real) + sum(found.values()) == int(re.search(r"TOTAL =+> +(\d+)", tail)[1]),
                   f"{name}: another number of answers")
            if len(real) and (m := re.search(r"Min: +(-?[\d.]+) +Max: +(-?[\d.]+)", tail)):
                S.must(np.allclose([real.min(), real.max()], [float(m[1]), float(m[2])]), f"{name}: another range")
            checked += 1
        entry = []
    S.must(checked == wide.shape[1], "a column is not in the codebook")


def period_end(qname: str):
    """The day after the week or month that a history column covers; None for any other column. Weeks end on Saturday."""
    m = re.fullmatch(r"(\w+)_(\d{4})\.(\d\d)", qname)
    if not m or m[1] not in HISTORY:
        return None
    if HISTORY[m[1]] == "month":
        return (np.datetime64(f"{m[2]}-{m[3]}", "M") + np.timedelta64(1, "M")).astype("datetime64[D]")
    saturday = np.busday_offset(f"{m[2]}-01-01", 0, roll="forward", weekmask="Sat")
    return saturday + np.timedelta64(7 * int(m[3]) - 6, "D")


def told_by_cut(wide: pd.DataFrame, qname: pd.Series, asof: pd.Series, met: pd.DataFrame, pid: str, cut: int,
                not_yet: int = -4) -> pd.DataFrame:
    """Cross-round columns as they stood at the cut, for the people in `wide`.

    The day of an interview is not public, so a week or month counts as told if it ended before the interview's month began.
    A column is left out when nobody had told anything of it.
    """
    last = met[met.year <= cut].groupby("pid").when.max().reindex(wide[pid]).to_numpy()
    month = pd.Series(np.floor((last - 1980) * 12)).astype("Int64")  # 0 = January 1980
    january = np.datetime64("1980-01", "M")
    began = np.array([january + np.timedelta64(m, "M") if pd.notna(m) else np.datetime64("NaT", "M") for m in month],
                     "datetime64[M]").astype("datetime64[D]")
    out = {pid: wide[pid].to_numpy()}
    for c in wide:
        end = period_end(qname[c])
        known = end <= began if end is not None else wide[asof[c]].between(1, cut).to_numpy() if c in asof else None
        if known is not None and known.any():
            out[c] = np.where(known, wide[c], not_yet)
    return pd.DataFrame(out)


def date_columns(no: str, book: pd.DataFrame) -> list:
    """One (round, interviewed?, month, year) per round, as reference numbers; None where the survey has no such column."""
    if no == "ya":
        own = book[book.rnum.str.startswith("Y")]
        kinds = [book[book.qname.str.fullmatch(r"YAINTV\d{4}")],
                 *(own[own.qname.str.fullmatch(rf"(Q-1C_|(SYMBOL!)?CURDATE~){k}")] for k in "MY")]
    else:
        single = book[book.year.str.isdigit()]
        kinds = [single[:0], *(single[single.qname == q] for q in (FILES[no]["month"], "CURDATE~Y"))]
    flag, month, year = (k.set_index("year").rnum for k in kinds)
    S.must(flag.index.is_unique and month.index.is_unique and year.index.is_unique, "two interview dates in one round")
    S.must(no != "ya" or set(flag.index) == set(month.index) == set(year.index), "a round without an interview date")
    return [(int(y), flag.get(y), month[y], year.get(y)) for y in month.index]


def interviews(no: str, wide: pd.DataFrame, dates: list) -> pd.DataFrame:
    """Who was interviewed in which round, and when. The day is not public: the middle of the month stands for it."""
    f, met = FILES[no], []
    for y, flag, month, year in dates:
        m = wide[month]
        there = wide[flag] == 1 if flag else m != -5
        start = wide[year].where(wide[year] > 0) if year else pd.Series(y, wide.index)
        start = start.where(start > 99, start + 1900)  # the 1993 round wrote 93
        when = 1980 + (m - .5) / 12 if f.get("month", "").endswith("CMONTH") else start + (m - .5) / 12  # month 1: January 1980
        met.append(pd.DataFrame({"pid": wide[f["pid"]], "year": y, "when": when.where(m > 0), "day_known": False})[there])
    return pd.concat(met, ignore_index=True)


def households(no: str, wide: pd.DataFrame) -> pd.Series:
    """Household numbers. A child has its mother's, from the file of the mothers."""
    fam = wide[FILES[no]["fam"]]
    if no != "ya":
        return fam
    m = FILES["79"]
    with zipfile.ZipFile(RAW / m["zip"]) as z:
        home = take(z, [m["pid"], m["fam"]], m["people"]).set_index(m["pid"])[m["fam"]]
    S.must(fam.isin(home.index).all(), "a mother is not in the file of the mothers")
    return fam.map(home)


def seal_listed(no: str, key: bytes, checked: bool, again: bool) -> dict:
    f = FILES[no]
    book = pd.read_parquet(OPEN / f"cdb{no}.parquet", columns=["rnum", "qname", "year", "title", "qtext"])
    book = book.set_index("rnum", drop=False)
    listed = OPEN / f"want{no}.csv"
    want = pd.read_csv(listed, dtype=str)
    want["rnum"] = want.rnum.str.strip().str.replace(".", "")
    dates = date_columns(no, book)
    cols = list(dict.fromkeys([f["pid"], f["fam"], *(c for d in dates for c in d[1:] if c), *want.rnum]))
    S.must(set(cols) <= set(book.index), f"not in the codebook: {sorted(set(cols) - set(book.index))[:9]}")

    book = book.loc[cols]
    columns = book[["rnum", "title", "year", "qname"]].reset_index(drop=True)
    columns = columns.rename(columns={"title": "label", "year": "survey_year"})
    columns["year"] = years(book).to_numpy()
    fixed = [f["pid"], f["fam"], *(want.rnum[want.keep.eq("1")] if "keep" in want else [])]
    keep = columns.rnum.isin(fixed) & columns.year.isna()
    if keep.any() and not checked:
        print(book.loc[columns.rnum[keep], ["qname", "title", "qtext"]].to_string(max_colwidth=300))
        raise SystemExit("Are these all fixed at the first interview? If so, run again with --checked.")
    columns.loc[keep, "year"] = f["first"]

    with zipfile.ZipFile(RAW / f["zip"]) as z:
        wide = take(z, cols, f["people"])
        check_counts(z, wide, f["none"])
    met = interviews(no, wide, dates)

    fam = households(no, wide)
    draw = "nlsy79" if no == "ya" else f["survey"]
    open_people = ~fam.map(lambda h: S.family_is_sealed(draw, h, key))
    if no == "ya":
        mothers = pd.read_parquet(OPEN / "nlsy79_people.parquet").pid
        S.must((open_people == wide[f["fam"]].isin(mothers)).all(), "a child and its mother are on different sides")
    dated = want.dropna(subset=["asof"]).set_index("rnum")["asof"] if "asof" in want else pd.Series(dtype=str)
    crossing = columns.rnum[columns.year.isna()]
    told = told_by_cut(wide.loc[open_people, [f["pid"], *crossing]], book.qname, dated, met, f["pid"], f["cut"],
                       -7 if no == "ya" else -4)
    source = {"from": [SITE + f["zip"]], "sha256": {p.name: S.sha256(p.read_bytes()) for p in (RAW / f["zip"], listed)}}
    people = pd.DataFrame({"pid": wide[f["pid"]], "fam": fam})
    return S.seal(f["survey"], draw, f["cut"], wide, columns, people, met, f["pid"], source, key, told, again)


if __name__ == "__main__":
    step, no, *more = sys.argv[1:]
    if step == "codebook":
        who = codebook(no)
        fams = who.drop_duplicates("fam")
        print(f"{FILES[no]['survey']}: people {(~who.sealed).sum()} open, {who.sealed.sum()} sealed; "
              f"{'mothers' if no == 'ya' else 'families'} {(~fams.sealed).sum()} open, {fams.sealed.sum()} sealed")
    if step == "seal":
        print(json.dumps(seal_listed(no, S.read_key(), "--checked" in more, "--again" in more), indent=1))
