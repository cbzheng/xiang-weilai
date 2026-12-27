"""The Census Bureau's Survey of Income and Program Participation (SIPP), panels of 2014, 2018, 2020, 2021 and 2022: the listed columns, split into an
open and a sealed part (PROTOCOL.md, item 80).

Only the keeper opens these files, because they hold every person and every year. From the folder future-self, with SEAL_KEY set (see seal.py):

    python -m lives.official_sipp fetch            downloads the files named in the manifest, 1.6 GB, into sealed/raw/sipp; no key needed
    python -m lives.official_sipp look             is every listed column where the list says; do the numbers of people agree with the users' guide; does a
                                                   person's number mean the same person in every wave. Writes nothing
    python -m lives.official_sipp seal [--again] [counts.json]     takes the columns of lives/columns/wantsipp.csv, splits them, locks the sealed part and
                                                   adds the data set to the manifest. Compares every column with the survey's own check files, for which
                                                   it needs openpyxl and xlrd
    python -m lives.official_sipp counts counts.json               the counts alone, once it is sealed
    python -m lives.official_sipp fresh [--again] [counts.json]    first interviews of four more panels (item 83), in files of their own: 2019 and 2024 open
                                                   in sipp_fresh_open.parquet, 2023 and 2025 locked in sipp_fresh_sealed.enc. After seal

2014 has one file per wave. Since 2018 a file holds one calendar year of interviews with all panels then running, so the second interview of the panel of
2018 is in the file of 2019. Rows are people by month. Other panels in these files are left alone. A file is 3 to 6 GB and is read as a stream.

Sealed: the panel of 2022, and with it every interview of 2025 that is taken here, and a third of the sample units of the panels of 2018, 2020 and 2021,
drawn with the keeper's key. All of 2014 is open. Whoever moves in with a member of a sample unit gets its number, so people who ever shared a household
stay on one side.

data/open/sipp_open.parquet has one row per person and month, in the survey's own names and raw codes, blank where a file does not have the column. The rows
come in the order of the files and are to be sorted by pid, SWAVE and MONTHCODE. Added:

    pid      3,000,001 and up: people in the order of panel, sample unit and person number, open and sealed people numbered together
    fam      3,000,001 and up: sample units in the same order
    linked   0 if the number may stand for two people: at some interview another sex, or an age more than two years off. 1 for everybody else
    weight4  the survey's weight for those followed over all four waves, blank for the others

sealed/sipp_sealed.enc has the same columns for the sealed people. Every column is encrypted by itself, so a few can be read without the rest:

    unlock(path, key, ["pid", "SWAVE", "MONTHCODE", "TAGE"])
"""
from __future__ import annotations
import datetime
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import subprocess
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.parquet as pq
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from . import seal as S

RAW, OPEN, LOCKED = S.WORK / "sealed" / "raw" / "sipp", S.WORK / "data" / "open", S.WORK / "sealed"
LIST = Path(__file__).with_name("columns") / "wantsipp.csv"
SITE = "https://www2.census.gov/programs-surveys/sipp/data/datasets/"
# panel: the file of each of its four waves
WAVES = {2014: ["pu2014w1", "pu2014w2", "pu2014w3", "pu2014w4"], 2018: ["pu2018", "pu2019", "pu2020", "pu2021"],
         2020: ["pu2020", "pu2021", "pu2022", "pu2023"], 2021: ["pu2021", "pu2022", "pu2023", "pu2024"], 2022: ["pu2022", "pu2023", "pu2024", "pu2025"]}
FILES = sorted({f for w in WAVES.values() for f in w}, key=lambda f: (f[2:6], f))
WEIGHTS = {2014: ("lgtwgt2014pnl4", "FINPNL4"), 2018: ("lgtwgt2021yr4", "FINYR4"), 2020: ("lgtwgt2023yr4", "FINYR4"), 2021: ("lgtwgt2024yr4", "FINYR4"),
           2022: ("lgtwgt2025yr4", "FINYR4")}
# people per wave in the 2025 users' guide, figure 1-2 (page 15); it has no such table for 2014
GUIDE = {2018: [63915, 35927, 33624, 30441], 2020: [18948, 11827, 8963, 6977], 2021: [14604, 7976, 6310, 5728], 2022: [24131, 14119, 11858, 10277]}
# The files of 2014 to 2021 were corrected on 24 July 2025 (Social Security had been counted with Medicare on top, and totals with it; see the release notes).
# The check files of 2014 are still those of August 2020, so they differ in these columns and in no other. Seen in all four waves.
CORRECTED = {"TSSSAMT", "TPSCININC", "TPTOTINC", "THTOTINC", "AHTOTINC", "THTOTINCT2", "AHTOTINCT2", "TFTOTINC", "AFTOTINC", "TFTOTINCT2", "AFTOTINCT2", "THCYINCPOV", "TFCYINCPOV"}
DRAWN, WHOLE = (2018, 2020, 2021), (2022,)
# First interviews of four more panels, and nothing else of them (item 83): file, side, and people in the users' guide
FRESH = {2019: ("pu2019", "open", 14285), 2023: ("pu2023", "sealed", 12857), 2024: ("pu2024", "open", 11632), 2025: ("pu2025", "sealed", 9490)}
FIRST = 3_000_001
ALWAYS = ["SPANEL", "SWAVE", "PNUM", "MONTHCODE"]
ADDED = {"pid": pa.int32(), "fam": pa.int32(), "linked": pa.int8(), "weight4": pa.float64()}
MAGIC = b"future-self sealed columns v1\n"


# ---- the draw ----

def unit_is_sealed(panel: int, ssuid: str, key: bytes) -> bool:
    """The number of the sample unit goes in as the file writes it, 12 or 14 digits."""
    if panel not in DRAWN:
        return panel in WHOLE
    digest = hmac.new(key, f"sipp|{panel}|{ssuid}".encode(), hashlib.sha256).digest()
    return 3 * int.from_bytes(digest, "big") < 2**256


# ---- reading the files ----

def place(name: str) -> Path:
    """The zip of a file. All but one have _csv in the name."""
    return next(p for p in (RAW / f"{name}_csv.zip", RAW / f"{name}.zip") if p.exists())


def names(name: str) -> dict:
    """{name in capitals: name as in the file}. The files of 2014 mix both."""
    with zipfile.ZipFile(place(name)) as z, z.open(z.namelist()[0]) as h:
        return {c.upper(): c for c in h.readline().decode().rstrip("\r\n").split("|")}


def kinds(name: str) -> dict:
    """{name in capitals: type}, from the survey's own schema file."""
    types = {"string": pa.string(), "integer": pa.int32(), "float": pa.float64()}
    return {c["name"].upper(): types[c["dtype"]] for c in json.loads((RAW / f"{name}_schema.json").read_text())}


def batches(name: str, cols: list):
    """The listed columns of a whole file, piece by piece. A cell that does not fit its column's type stops the run."""
    have, kind = names(name), kinds(name)
    with zipfile.ZipFile(place(name)) as z, z.open(z.namelist()[0]) as h:
        yield from (b.rename_columns(cols) for b in csv.open_csv(
            h, read_options=csv.ReadOptions(use_threads=False, block_size=1 << 25), parse_options=csv.ParseOptions(delimiter="|", quote_char=False),
            convert_options=csv.ConvertOptions(include_columns=[have[c] for c in cols], column_types={have[c]: kind[c] for c in cols}, null_values=[""],
                                               strings_can_be_null=True)))


class Count:
    """What the survey's check files print about each column of a whole file: answers, blanks, lowest, mean and highest."""
    def __init__(self):
        self.of, self.whole = {}, set()

    def add(self, b: pa.RecordBatch):
        for c, v in zip(b.schema.names, b.columns):
            if not pa.types.is_string(v.type):
                self.whole |= {c} if pa.types.is_integer(v.type) else set()
                n, miss, lo, hi, total = self.of.get(c, (0, 0, np.inf, -np.inf, 0.))
                r = pc.min_max(v).as_py()
                got = len(v) - v.null_count
                self.of[c] = (n + got, miss + v.null_count, *((min(lo, r["min"]), max(hi, r["max"]), total + pc.sum(pc.cast(v, pa.float64())).as_py()) if got else (lo, hi, total)))

    def against(self, name: str) -> tuple[int, list]:
        """How many columns were compared with the survey's check file, and the names of those that differ. Shows no figure."""
        want, bad = printed(name), []
        for c, (n, miss, lo, hi, total) in self.of.items():
            if c in want:
                w = want[c]
                near = lambda a, b, by=1e-9 if c in self.whole else 1e-4: abs(a - b) <= by * max(1., abs(b))          # decimals and means are printed to a few digits
                if (n, miss) != (w[0], w[1]) or n and not (near(lo, w[2]) and near(total / n, w[3], 1e-4) and near(hi, w[4])):
                    bad.append(c)
        return len(set(want) & set(self.of)), bad


def printed(name: str) -> dict:
    """{column: (answers, blanks, lowest, mean, highest)} from the survey's check file, for the keeper only. Needs openpyxl, and xlrd for 2014."""
    new, old = RAW / f"{name}_validate.xlsx", RAW / f"validate_{name}.xls"
    if new.exists():
        import openpyxl
        rows = openpyxl.load_workbook(new, read_only=True).worksheets[0].iter_rows(values_only=True)
    else:
        import xlrd
        s = xlrd.open_workbook(old).sheet_by_index(0)
        rows = (s.row_values(i) for i in range(s.nrows))
    rows = iter(rows)
    head = [" ".join(str(c).split()) for c in next(rows)]
    at = [head.index(c) for c in ("Variable", "N", "N Miss", "Minimum", "Mean", "Maximum")]
    number = lambda v: float(v) if v not in (None, "", ".") else np.nan
    return {str(r[at[0]]).strip().upper(): tuple(number(r[i]) for i in at[1:]) for r in rows if r[at[0]]}


# ---- who is who ----

def only(b: pa.RecordBatch, name: str, fresh: bool = False) -> pa.RecordBatch:
    """The rows that are taken from a file: all waves of the panels in WAVES, or the first interviews of the one panel in FRESH that this file belongs to."""
    if fresh:
        return b.filter(pc.and_(pc.equal(b["SPANEL"], next(p for p, (f, _, _) in FRESH.items() if f == name)), pc.equal(b["SWAVE"], 1)))
    return b.filter(pc.is_in(b["SPANEL"], value_set=pa.array(list(WAVES), pa.int32())))


def everyone(fresh: bool = False) -> pd.DataFrame:
    """One row per person and wave: panel, ssuid, pnum, wave, months, sex, age, kind (1 told it themselves, 2 somebody else did, 3 made up by the survey)."""
    cols, out = ["SPANEL", "SSUID", "PNUM", "SWAVE", "MONTHCODE", "ESEX", "TAGE", "EINTTYPE"], []
    for f in [f for f, _, _ in FRESH.values()] if fresh else FILES:
        t = pa.Table.from_batches([only(b, f, fresh) for b in batches(f, cols)]).to_pandas()
        S.must(not t.duplicated(cols[:5]).any(), f"{f}: a person has the same month twice")
        g = t.groupby(cols[:4], sort=False)
        w = g.agg(months=("MONTHCODE", "size"), sex=("ESEX", "first"), age=("TAGE", "first"), kind=("EINTTYPE", "first"), sexes=("ESEX", "nunique"), ages=("TAGE", "nunique")).reset_index()
        S.must((w.sexes == 1).all() and (w.ages == 1).all(), f"{f}: sex or age changes within an interview")
        S.must(fresh or all(WAVES[p][s - 1] == f for p, s in w[["SPANEL", "SWAVE"]].drop_duplicates().itertuples(index=False)), f"{f}: a wave in another file than expected")
        out.append(w.drop(columns=["sexes", "ages"]))
    return pd.concat(out, ignore_index=True).rename(columns=dict(SPANEL="panel", SSUID="ssuid", PNUM="pnum", SWAVE="wave"))


def numbered(met: pd.DataFrame, key: bytes) -> pd.DataFrame:
    """One row per person: panel, ssuid, pnum, pid, fam, sealed, linked, weight4. The order is fixed by the survey's own numbers, whatever the draw."""
    k = ["panel", "ssuid", "pnum"]
    who = met[k].drop_duplicates().sort_values(k, ignore_index=True)
    who["pid"], who["fam"] = FIRST + np.arange(len(who)), FIRST + who.groupby(k[:2], sort=False).ngroup().to_numpy()
    unit = who[k[:2]].drop_duplicates()
    drawn = {(p, s): unit_is_sealed(p, s, key) for p, s in unit.itertuples(index=False)}
    who["sealed"] = [drawn[p, s] for p, s in zip(who.panel, who.ssuid)]
    g = met.assign(off=met.age - met.wave).groupby(k)
    fits = (g.sex.nunique() == 1) & (g.off.max() - g.off.min() <= 2)
    who["linked"] = fits.reindex(pd.MultiIndex.from_frame(who[k])).to_numpy().astype(int)
    who["weight4"] = np.nan
    for panel, (f, col) in WEIGHTS.items():
        w = pa.Table.from_batches(list(batches(f, ["SPANEL", "SSUID", "PNUM", col]))).to_pandas()
        S.must((w.SPANEL == panel).all() and not w.duplicated(["SSUID", "PNUM"]).any(), f"{f}: another panel, or a person twice")
        w = w[w[col] > 0].set_index(["SSUID", "PNUM"])[col]
        here = who.panel == panel
        got = w.reindex(pd.MultiIndex.from_frame(who.loc[here, ["ssuid", "pnum"]]))
        S.must(got.notna().sum() == len(w), f"{f}: a weight for someone without an interview")
        who.loc[here, "weight4"] = got.to_numpy()
    return who


def tables(met: pd.DataFrame, who: pd.DataFrame) -> dict:
    """Units, people and interviews by panel, open and sealed. Counts only."""
    side = {"open": who[~who.sealed], "sealed": who[who.sealed]}
    m = met.merge(who[["panel", "ssuid", "pnum", "sealed"]], on=["panel", "ssuid", "pnum"], validate="m:1")
    return {"units": {str(p): {s: int(t.fam[t.panel == p].nunique()) for s, t in side.items()} for p in WAVES},
            "people": {str(p): {s: int((t.panel == p).sum()) for s, t in side.items()} for p in WAVES},
            "interviews": {str(p): {str(w): {s: int(((m.panel == p) & (m.wave == w) & (m.sealed == (s == "sealed"))).sum()) for s in side} for w in (1, 2, 3, 4)} for p in WAVES}}


YOUNG = {"people": "16 to 35 at their interview of wave 1",
         "fourth": "of these, also have an interview in wave 4",
         "spoken": "of these, somebody was asked both times: neither interview was made up as a whole by the survey (EINTTYPE 3)",
         "themselves": "of these, they answered both times themselves, nobody else for them",
         "usable": "as spoken, and the number holds together (linked)",
         "joined_later": "not among people: without an interview in wave 1, and 16 to 35 at their first in a later wave"}


def young(met: pd.DataFrame, who: pd.DataFrame) -> pd.DataFrame:
    """How many young people there are to learn from and to be examined, by panel and side. The columns are explained in YOUNG."""
    k = ["panel", "ssuid", "pnum"]
    w = met.merge(who, on=k, validate="m:1")
    one = w[(w.wave == 1) & w.age.between(16, 35)].set_index("pid")
    four = w[w.wave == 4].set_index("pid").reindex(one.index)
    side = lambda t: np.where(t.sealed, "sealed", "open")
    t = pd.DataFrame(dict(panel=one.panel, side=side(one), people=True, fourth=four.wave.notna(), spoken=(one.kind < 3) & (four.kind < 3), themselves=(one.kind == 1) & (four.kind == 1)))
    t["usable"] = t.spoken & (one.linked == 1)
    first = w[~w.pid.isin(w.pid[w.wave == 1])].sort_values("wave").drop_duplicates("pid")
    first = first[first.age.between(16, 35)]
    out = t.groupby(["panel", "side"]).sum()
    out["joined_later"] = first.assign(side=side(first)).groupby(["panel", "side"]).size()
    return out.fillna(0).astype(int)


def torn(met: pd.DataFrame) -> dict:
    """Of those with two interviews or more, the percentage by panel whose number may stand for two people, and why. young: either of the two, among
    those who were 16 to 35 at their first interview."""
    g = met.assign(off=met.age - met.wave).sort_values("wave").groupby(["panel", "ssuid", "pnum"])
    p = pd.DataFrame(dict(n=g.size(), another_sex=g.sex.nunique() > 1, age_off=g.off.max() - g.off.min() > 2, first=g.age.first())).reset_index()
    p = p[p.n > 1].assign(either=lambda d: d.another_sex | d.age_off)
    pct = lambda v: round(100 * float(v.mean()), 2) if len(v) else None
    return {str(q): dict(people=len(d), another_sex=pct(d.another_sex), age_off=pct(d.age_off), either=pct(d.either), young=pct(d.either[d["first"].between(16, 35)])) for q, d in p.groupby("panel")}


# ---- the listed columns ----

def listed() -> tuple[list, dict]:
    """The columns wanted, each once, and for each file which of them it should have. wantsipp.csv: name, role, files, level."""
    t = pd.read_csv(LIST, dtype=str, keep_default_na=False)
    t["name"] = t.name.str.strip().str.upper()
    return list(dict.fromkeys([*ALWAYS, *t.name])), t


def kind_of(cols: list) -> dict:
    """One type for each column in all files: whole numbers, unless one file has decimals or text."""
    out = {}
    for f in FILES:
        k = kinds(f)
        for c in cols:
            if c in k:
                out[c] = k[c] if c not in out or out[c] == k[c] else pa.float64() if pa.string() not in (out[c], k[c]) else pa.string()
    return out


def look() -> tuple[pd.DataFrame, dict]:
    """Which listed columns each file lacks."""
    cols, _ = listed()
    have = {f: set(names(f)) for f in FILES}
    for f in FILES:
        S.must(have[f] == set(kinds(f)), f"{f}: the schema lists other columns than the data")
    t = pd.DataFrame({f: [c in have[f] for c in cols] for f in FILES}, index=cols)
    return t, {c: [f for f in FILES if not t.loc[c, f]] for c in cols if not t.loc[c].all()}


def portions(name: str, cols: list, who: pd.DataFrame, schema: pa.Schema, count: Count | None = None, fresh: bool = False, most: int = 50_000):
    """One file in portions: the panels kept, all listed columns in their final types, and who each row is. The files come sorted by sample unit, person
    and month, and must; within a portion the rows are put in the order of pid and month."""
    have, last = names(name), {}
    need = list(dict.fromkeys(["SPANEL", "SSUID", "PNUM", "SWAVE", "MONTHCODE", *(c for c in cols if c in have)]))
    add = {"pid": who.pid.to_numpy(), "fam": who.fam.to_numpy(), "linked": who.linked.to_numpy(), "weight4": who.weight4.to_numpy()}
    people = pd.MultiIndex.from_frame(who[["panel", "ssuid", "pnum"]])

    def finish(parts):
        t = pa.Table.from_batches(parts)
        row = people.get_indexer(pd.MultiIndex.from_arrays([t[c].to_pandas() for c in ("SPANEL", "SSUID", "PNUM")]))
        S.must((row >= 0).all(), f"{name}: a row of nobody")
        out = [pa.array(add[f.name][row], f.type, from_pandas=True) if f.name in add else t[f.name].cast(f.type) if f.name in have else pa.nulls(len(t), f.type) for f in schema]
        t = pa.table(out, schema=schema)
        order = np.lexsort((t["MONTHCODE"].to_numpy(), t["pid"].to_numpy()))
        t = t.take(pa.array(order))
        at = pd.DataFrame(dict(panel=t["SPANEL"].to_numpy(), key=t["pid"].to_numpy().astype(np.int64) * 100 + t["MONTHCODE"].to_numpy())).groupby("panel").key.agg(["min", "max"])
        S.must(all(lo > last.get(q, 0) for q, lo in at["min"].items()), f"{name}: not sorted by sample unit, person and month")
        last.update(at["max"])
        return t

    parts, n = [], 0
    for b in batches(name, need):
        if count is not None:
            count.add(b)
        parts.append(only(b, name, fresh))
        n += parts[-1].num_rows
        if n >= most:
            yield finish(parts)
            parts, n = [], 0
    if n:
        yield finish(parts)


# ---- the locked file: every column encrypted by itself ----

def mark(v) -> str:
    """A fingerprint of a column's contents, blanks included."""
    v = v.combine_chunks() if isinstance(v, pa.ChunkedArray) else v
    if pa.types.is_string(v.type):
        return S.sha256("\x1f".join("" if x is None else x for x in v.to_pylist()).encode())
    return S.sha256(v.cast(pa.float64()).to_numpy(zero_copy_only=False).tobytes())


class Locker:
    """Writes tables of one shape, column by column. The list of pieces comes last and is encrypted too."""
    def __init__(self, path: Path, schema: pa.Schema, key: bytes):
        self.salt, self.schema, self.rows, self.pieces = secrets.token_bytes(16), schema, [], []
        self.box = AESGCM(S.file_key(key, self.salt))
        self.out = open(path, "wb")
        self.out.write(MAGIC + self.salt)

    def put(self, data: bytes, what: str) -> tuple[int, int]:
        """Numbers used once: the count of pieces so far. The key belongs to this file alone."""
        at = self.out.tell()
        n = self.out.write(self.box.encrypt((len(self.pieces) + 1).to_bytes(12, "big"), data, MAGIC + self.salt + what.encode()))
        return at, n

    def add(self, t: pa.Table):
        S.must(t.schema.equals(self.schema), "a table of another shape")
        for c in t.schema.names:
            if t[c].null_count < len(t):
                buf = io.BytesIO()
                pq.write_table(t.select([c]), buf, compression="zstd", store_schema=False)
                self.pieces.append([c, len(self.rows), *self.put(buf.getvalue(), f"{c}|{len(self.rows)}")])
        self.rows.append(len(t))

    def close(self):
        index = dict(columns=[[f.name, str(f.type)] for f in self.schema], rows=self.rows, pieces=self.pieces)
        at, n = self.put(json.dumps(index).encode(), "index")
        self.out.write(at.to_bytes(8, "big") + len(self.pieces).to_bytes(8, "big"))
        self.out.close()


def unlock(path, key: bytes, columns: list | None = None, table: bool = False):
    """The sealed people's rows, these columns only (all if None). table: as an Arrow table instead of a data frame. For the exam."""
    with open(path, "rb") as h:
        S.must(h.read(len(MAGIC)) == MAGIC, f"{path} is not such a file")
        salt = h.read(16)
        box = AESGCM(S.file_key(key, salt))
        end = h.seek(-16, os.SEEK_END)
        at, n = int.from_bytes(h.read(8), "big"), int.from_bytes(h.read(8), "big")
        h.seek(at)
        index = json.loads(box.decrypt((n + 1).to_bytes(12, "big"), h.read(end - at), MAGIC + salt + b"index"))
        types = {c: pa.type_for_alias(k) for c, k in index["columns"]}
        columns = list(types) if columns is None else columns
        S.must(set(columns) <= set(types), f"not in the file: {sorted(set(columns) - set(types))[:9]}")
        where = {(c, k): (i, a, m) for i, (c, k, a, m) in enumerate(index["pieces"])}
        out = {}
        for c in columns:
            parts = []
            for k, rows in enumerate(index["rows"]):
                if (c, k) in where:
                    i, a, m = where[c, k]
                    h.seek(a)
                    parts.append(pq.read_table(io.BytesIO(box.decrypt((i + 1).to_bytes(12, "big"), h.read(m), MAGIC + salt + f"{c}|{k}".encode())))[c].combine_chunks().cast(types[c]))
                else:
                    parts.append(pa.nulls(rows, types[c]))
            out[c] = pa.chunked_array(parts, types[c])
    t = pa.table(out)
    return t if table else t.to_pandas()


def addresses() -> dict:
    """Where the files of the manifest are: the check files and the lists of columns lie beside the data."""
    source = json.loads(S.MANIFEST.read_text())["datasets"]["sipp"]["source"]
    stem = lambda n: re.sub(r"^validate_|_csv\.zip$|_schema\.json$|_validate\.xlsx$|\.zip$|\.xls$", "", n)
    folder = {stem(u.rsplit("/", 1)[1]): u.rsplit("/", 1)[0] for u in source["from"]}
    return {n: f"{folder[stem(n)]}/{n}" for n in source["sha256"] if n != LIST.name}


def fetch() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for n, u in addresses().items():
        if not (RAW / n).exists():
            subprocess.run(["curl", "-sSf", "-o", f"{RAW / n}.part", u], check=True)
            os.replace(f"{RAW / n}.part", RAW / n)
            print("got", n, flush=True)


# ---- doing it ----

def write(who: pd.DataFrame, cols: list, schema: pa.Schema, key: bytes, shown: Path, hidden: Path, fresh: bool = False) -> tuple:
    """Both files as drafts, read again and compared with what went in. Returns the drafts and who is where in each (pid, fam, panel, wave)."""
    OPEN.mkdir(parents=True, exist_ok=True)
    drafts = [p.with_name(p.name + ".part") for p in (shown, hidden)]
    writer, locker = pq.ParquetWriter(drafts[0], schema, compression="zstd"), Locker(drafts[1], schema, key)
    marks, waiting, shut = {"open": [], "sealed": []}, {"open": [], "sealed": []}, who.pid[who.sealed].to_numpy()

    def put(side, t=None, least=100_000):
        """Rows wait until there are enough for a piece."""
        waiting[side] += [t] if t is not None else []
        n = sum(map(len, waiting[side]))
        if n >= max(least, 1):
            t = pa.concat_tables(waiting[side]).combine_chunks()
            waiting[side] = []
            marks[side].append((n, {c: mark(t[c]) for c in schema.names}))
            writer.write_table(t, row_group_size=n) if side == "open" else locker.add(t)

    for f in [f for f, _, _ in FRESH.values()] if fresh else FILES:
        count = Count()
        for t in portions(f, cols, who, schema, count, fresh):
            hidden_row = np.isin(t["pid"].to_numpy(), shut)
            for side, q in (("open", ~hidden_row), ("sealed", hidden_row)):
                if q.any():
                    put(side, t.filter(pa.array(q)))
        compared, bad = count.against(f)
        old = {c for c in bad if f.startswith("pu2014") and c in CORRECTED}
        bad = [c for c in bad if c not in old]
        S.must(not bad, f"{f}: other counts than the survey's check file in {len(bad)} columns: {bad[:20]}")
        print(f, "done;", compared - len(old), "columns agree with the survey's check file" + (f"; {len(old)} were corrected after it was made" if old else ""), flush=True)
    for side in marks:
        put(side, least=0)
    writer.close()
    locker.close()

    # Read both files again, column by column: the same contents, nobody on the wrong side
    book_of = pq.ParquetFile(drafts[0])
    for name, get in (("open", lambda c: book_of.read(columns=[c])[c]), ("sealed", lambda c: unlock(drafts[1], key, [c], table=True)[c])):
        for c in schema.names:
            v, at = get(c), 0
            for n, m in marks[name]:
                S.must(mark(v.slice(at, n)) == m[c], f"{name}: {c} did not come back as written")
                at += n
            S.must(at == len(v), f"{name}: another number of rows")
    o = pq.read_table(drafts[0], columns=["pid", "fam", "SPANEL", "SWAVE"]).to_pandas()
    s = unlock(drafts[1], key, ["pid", "fam", "SPANEL", "SWAVE"])
    S.must(not set(o.pid) & set(shut) and set(s.pid) == set(shut) and set(o.pid) == set(who.pid) - set(shut), "a person is on the wrong side")
    S.must(not set(o.fam) & set(s.fam), "a sample unit is on both sides")
    return drafts, o, s


def seal(key: bytes, again: bool = False, report: str | None = None) -> dict:
    """report: a file for the counts, with those of the young, for the log."""
    book = json.loads(S.MANIFEST.read_text())
    S.must(book["key_sha256"] == S.sha256(key), "the manifest was made with another key")
    before = book["datasets"].get("sipp")
    S.must(again or not before, "sipp is already sealed")
    _, lacking = look()
    cols, _ = listed()
    S.must(not [c for c, f in lacking.items() if len(f) == len(FILES)], f"in no file: {[c for c, f in lacking.items() if len(f) == len(FILES)]}")
    met = everyone()
    for p, n in GUIDE.items():
        S.must([int(((met.panel == p) & (met.wave == w)).sum()) for w in (1, 2, 3, 4)] == n, f"panel {p}: other numbers of people than in the users' guide")
    who = numbered(met, key)
    kind = kind_of(cols)
    schema = pa.schema([*ADDED.items(), *((c, kind[c]) for c in cols)])

    shown, hidden = OPEN / "sipp_open.parquet", LOCKED / "sipp_sealed.enc"
    drafts, o, s = write(who, cols, schema, key, shown, hidden)
    S.must(not o.SPANEL.isin(WHOLE).any() and not any(WAVES[p][w - 1] == "pu2025" for p, w in o[["SPANEL", "SWAVE"]].drop_duplicates().itertuples(index=False)),
           "something of 2022's panel or of 2025 is open")
    n = tables(met, who)
    S.must(sum(v["open"] for v in n["people"].values()) == o.pid.nunique() and len(o) + len(s) == met.months.sum(), "people or months are missing")
    for a, b in zip(drafts, (shown, hidden)):
        os.replace(a, b)

    raw = sorted([p for p in RAW.iterdir() if p.suffix in (".zip", ".json", ".xls", ".xlsx")], key=lambda p: p.name)
    entry = {
        "sealed_on": datetime.date.today().isoformat(),
        "survey": "sipp",
        "source": {"from": [SITE + (f"2014/w{p.name[7]}/" if p.name.startswith("pu2014") else "2014/w4/" if "2014" in p.name else p.name.lstrip("lgtwpu")[:4] + "/") + p.name for p in raw if p.suffix == ".zip"],
                   "sha256": {p.name: sha256_of(p) for p in [*raw, LIST]}},
        "draw": "All of the panel of 2014 is open and all of the panel of 2022 is sealed, its last interview of 2025 included. In the panels of 2018, 2020 and 2021 a sample unit is sealed when "
                "HMAC-SHA256(key, 'sipp|<panel>|<ssuid>') / 2^256 < 1/3, with the number of the sample unit as the file writes it. Other panels in these files were not taken",
        "numbers": f"people and sample units are numbered from {FIRST} on, open and sealed together, in the order of panel, sample unit and person number",
        **n,
        "columns": {"listed": len(cols), "in every file": len(cols) - len(lacking)},
        "sha256": {p.name: sha256_of(p) for p in (shown, hidden)},
    }
    if before:
        entry["replaces"] = before.get("replaces", []) + [{"sealed_on": before["sealed_on"], "sha256": before["sha256"][hidden.name]}]
        entry |= {"fresh": before["fresh"]} if "fresh" in before else {}     # files of their own, and the numbers do not depend on the run
    book = json.loads(S.MANIFEST.read_text())                                # read again: only this entry is touched
    book["datasets"]["sipp"] = entry
    S.MANIFEST.write_text(json.dumps(book, indent=2) + "\n")
    if report:
        Path(report).write_text(json.dumps(counts(met, who, entry), indent=1) + "\n")
    return entry


def seal_fresh(key: bytes, again: bool = False, report: str | None = None) -> dict:
    """The first interviews of the panels in FRESH, in files of their own: the same columns and types as the first two, pid and fam going on after their last
    numbers, linked 1 and weight4 blank for everybody. The first two files are not touched. Adds to the manifest's entry."""
    book = json.loads(S.MANIFEST.read_text())
    S.must(book["key_sha256"] == S.sha256(key), "the manifest was made with another key")
    entry = book["datasets"]["sipp"]
    S.must(again or "fresh" not in entry, "the fresh samples are already sealed")
    S.must(sha256_of(LIST) == entry["source"]["sha256"][LIST.name], "the list of columns is another one than for the first two files")
    first = [OPEN / "sipp_open.parquet", LOCKED / "sipp_sealed.enc"]
    S.must(all(sha256_of(p) == entry["sha256"][p.name] for p in first), "the first two files are not those of the manifest")
    schema = pq.ParquetFile(first[0]).schema_arrow.remove_metadata()
    cols = [c for c in schema.names if c not in ADDED]
    before = pd.concat([pq.read_table(first[0], columns=["pid", "fam", "SPANEL", "SSUID"]).to_pandas(), unlock(first[1], key, ["pid", "fam", "SPANEL", "SSUID"])]).drop_duplicates()
    last = {c: int(before[c].max()) for c in ("pid", "fam")}
    S.must(last == {c: FIRST - 1 + sum(sum(v.values()) for v in entry[n].values()) for c, n in (("pid", "people"), ("fam", "units"))}, "the numbers given so far have gaps")

    met, k = everyone(fresh=True), ["panel", "ssuid", "pnum"]
    S.must({p: int((met.panel == p).sum()) for p in FRESH} == {p: n for p, (_, _, n) in FRESH.items()} and (met.wave == 1).all(), "other numbers of people than in the users' guide")
    who = met[k].sort_values(k, ignore_index=True)
    who["pid"], who["fam"] = last["pid"] + 1 + np.arange(len(who)), last["fam"] + 1 + who.groupby(k[:2], sort=False).ngroup().to_numpy()
    who["sealed"], who["linked"], who["weight4"] = who.panel.map({p: side == "sealed" for p, (_, side, _) in FRESH.items()}), 1, np.nan
    units = pd.concat([before[["SPANEL", "SSUID"]].drop_duplicates().set_axis(["panel", "ssuid"], axis=1), who[["panel", "ssuid"]].drop_duplicates()])
    S.must(units.ssuid.is_unique, "a sample unit is in two panels")
    shown, hidden = OPEN / "sipp_fresh_open.parquet", LOCKED / "sipp_fresh_sealed.enc"
    drafts, o, s = write(who, cols, schema, key, shown, hidden, fresh=True)
    S.must(set(o.SPANEL) == {p for p, (_, side, _) in FRESH.items() if side == "open"} and set(s.SPANEL) == {p for p, (_, side, _) in FRESH.items() if side == "sealed"}
           and (o.SWAVE == 1).all() and (s.SWAVE == 1).all(), "a panel or a wave is where it should not be")
    S.must(len(o) + len(s) == met.months.sum() and not set(before.pid) & (set(o.pid) | set(s.pid)), "months are missing or a number is given twice")
    for a, b in zip(drafts, (shown, hidden)):
        os.replace(a, b)

    by = lambda t: {str(p): int(n) for p, n in t.items()}
    book = json.loads(S.MANIFEST.read_text())                                # read again: only this part is touched
    book["datasets"]["sipp"]["fresh"] = {
        "sealed_on": datetime.date.today().isoformat(),
        "what": "first interviews (wave 1) of four more panels and nothing else of them, for judging averages (PROTOCOL.md, item 83); the same raw files and columns as above",
        "panels": {side: [p for p, v in FRESH.items() if v[1] == side] for side in ("open", "sealed")},
        "units": by(who.groupby("panel").fam.nunique()), "people": by(who.groupby("panel").size()), "interviews": by(met.groupby("panel").size()),
        "numbers": f"people from {last['pid'] + 1} on and sample units from {last['fam'] + 1} on, in the order of panel, sample unit and person number",
        "sha256": {p.name: sha256_of(p) for p in (shown, hidden)},
    }
    S.MANIFEST.write_text(json.dumps(book, indent=2) + "\n")
    if report:
        y = met[met.age.between(16, 40)]
        Path(report).write_text(json.dumps(dict(
            about="First interviews of four more SIPP panels, split by the keeper (PROTOCOL.md, item 83). Counts only. Written by lives/official_sipp.py.", **book["datasets"]["sipp"]["fresh"],
            months=by(met.groupby("panel").months.sum()),
            aged_16_to_40=dict(what="first interviews of people of 16 to 40; real: not made up as a whole by the survey (EINTTYPE 3); themselves: of these, answered by the person", **{
                str(p): dict(side=FRESH[p][1], interviews=len(d), real=int((d.kind < 3).sum()), themselves=int((d.kind == 1).sum())) for p, d in y.groupby("panel")})), indent=1) + "\n")
    return book["datasets"]["sipp"]["fresh"]


def counts(met: pd.DataFrame, who: pd.DataFrame, entry: dict) -> dict:
    """What the log needs: the manifest's numbers, those of the young, and how often a person's number does not hold together."""
    y, side = young(met, who), {False: "open", True: "sealed"}
    months = met.merge(who[["panel", "ssuid", "pnum", "sealed"]], on=["panel", "ssuid", "pnum"]).groupby("sealed").months.sum()
    return dict(about="The split of SIPP by the keeper (PROTOCOL.md, item 80). Counts only. Written by lives/official_sipp.py.", **{k: entry[k] for k in ("units", "people", "interviews")},
                months={side[k]: int(v) for k, v in months.items()}, young=dict(what=YOUNG, **{str(p): {q: {c: int(v) for c, v in y.loc[(p, q)].items()} for q in side.values() if (p, q) in y.index} for p in WAVES}),
                number_may_stand_for_two=dict(what=" ".join(torn.__doc__.split()), **torn(met)), columns=entry["columns"], sha256=entry["sha256"])


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


if __name__ == "__main__":
    pa.set_cpu_count(1)
    step, *more = sys.argv[1:]
    if step == "fetch":
        fetch()
    if step == "look":
        t, lacking = look()
        print(len(t), "columns; not in every file:", json.dumps(lacking))
        met = everyone()
        print("people per panel and wave as in the users' guide:", {p: [int(((met.panel == p) & (met.wave == w)).sum()) for w in (1, 2, 3, 4)] == n for p, n in GUIDE.items()})
        print("whose number may stand for two people:", json.dumps(torn(met), indent=1))
    if step == "fresh":
        print(json.dumps(seal_fresh(S.read_key(), "--again" in more, next((m for m in more if not m.startswith("--")), None)), indent=1))
    if step == "counts":
        met = everyone()
        Path(more[0]).write_text(json.dumps(counts(met, numbered(met, S.read_key()), json.loads(S.MANIFEST.read_text())["datasets"]["sipp"]), indent=1) + "\n")
    if step == "seal":
        print(json.dumps({k: v for k, v in seal(S.read_key(), "--again" in more, next((m for m in more if not m.startswith("--")), None)).items() if k != "source"}, indent=1))
