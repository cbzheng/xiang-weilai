"""Splits a survey into an open part and a sealed part. Run once per data set, by the keeper, before any modelling.

Sealed:
  - everything about a random fifth of families;
  - for everyone, the columns asked after the cut year and those whose year is unknown. Cross-round summaries (XRND)
    are among these, because they hold later information.

The draw is a keyed hash of the household number: brothers and sisters are never split, and a family sealed in one
file of a survey is sealed in every other file of it. The key comes from the environment variable SEAL_KEY (64 hex
digits) and is never printed or written. results/seal_manifest.json holds its SHA-256, so once the key is published,
after the final exam, anyone can repeat the draw.

    SEAL_KEY=... python lives/seal.py yowie YOWIE/data-raw/NLSY79 NLSYLINKS/outside-data/nlsy-79 --cut 2012
    SEAL_KEY=... python lives/seal.py csv nlsy97 WIDE.csv COLUMNS.csv --survey nlsy97 --pid R0000100 --fam R1193000 --cut YEAR

WIDE.csv has one row per person and one column per reference number. COLUMNS.csv has rnum, year and, if there is one,
label. Leave the year empty when it is unknown or the column spans rounds.
"""
from __future__ import annotations
import argparse
import datetime
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

SHARE = 0.2
WORK = Path("/home/user/lifework")  # data lives here, outside the repository
MANIFEST = Path(__file__).resolve().parents[1] / "results" / "seal_manifest.json"
MAGIC = b"future-self sealed file v1\n"
ABOUT = {
    "about": "What was set aside before any modelling (see PROTOCOL.md). No person, household or answer is in this file.",
    "families": f"sealed when HMAC-SHA256(key, '<survey>|<household number>') / 2^256 < {SHARE}",
    "columns": "sealed for everyone when asked after the cut year, or when the year is unknown or spans rounds",
    "key": "32 random bytes that only the keeper has; key_sha256 is the SHA-256 of those bytes, not of their hex text",
}


# ---- the draw ----

def read_key() -> bytes:
    """The keeper's 32 bytes."""
    text = os.environ.get("SEAL_KEY", "")
    must(re.fullmatch(r"[0-9a-f]{64}", text), "SEAL_KEY must be set to 64 hex digits")
    return bytes.fromhex(text)


def family_is_sealed(survey: str, household: int, key: bytes) -> bool:
    digest = hmac.new(key, f"{survey}|{int(household)}".encode(), hashlib.sha256).digest()
    return int.from_bytes(digest, "big") / 2**256 < SHARE


# ---- the split ----

def split(survey, cut, wide, columns, people, interviews, pid, key) -> tuple[dict, dict]:
    """The tables modellers may use, and the tables the keeper holds back.

    wide        one row per person, one column per reference number, raw codes
    columns     rnum, label, year; no year = unknown or spans rounds
    people      pid, fam
    interviews  pid, year, when; one row per person and round (may be empty)
    pid         reference number of the column with the person number
    """
    must(wide[pid].is_unique and people.pid.is_unique, "a person appears twice")
    must(set(wide[pid]) == set(people.pid), "the people table and the data hold different people")
    must((people.fam > 0).all(), "someone has no household number")

    year = columns.set_index("rnum").year.reindex(wide.columns)
    early, late = list(year.index[year <= cut]), list(year.index[~(year <= cut)])
    must(pid in early, "the person number itself has no year at or before the cut")

    fams = [f for f in people.fam.unique() if family_is_sealed(survey, f, key)]
    hidden = people.fam.isin(fams)
    row = wide[pid].isin(people.pid[hidden])
    held = interviews.pid.isin(people.pid[hidden]) | (interviews.year > cut)
    opened = {
        "open": wide.loc[~row, early],
        "columns": columns[columns.rnum.isin(early)].astype({"year": int}),
        "people": people[~hidden],
        "interviews": interviews[~held],
    }
    sealed = {
        "sealed_people": wide[row],
        "late": wide.loc[~row, [pid, *late]],
        "columns": columns,
        "people": people[hidden],
        "interviews": interviews[held],
    }
    return tuple({k: t.reset_index(drop=True) for k, t in part.items()} for part in (opened, sealed))


def rejoin(opened: dict, sealed: dict, pid: str) -> pd.DataFrame:
    """The wide table as it was before the split."""
    both = opened["open"].merge(sealed["late"], on=pid, validate="1:1")
    return pd.concat([both, sealed["sealed_people"]])[list(sealed["sealed_people"])].sort_values(pid, ignore_index=True)


def check(opened, sealed, survey, cut, wide, columns, people, interviews, pid, key) -> None:
    """Stop unless the open tables hold nothing sealed, and the two parts add up to the original."""
    fam = people.set_index("pid").fam
    drawn = fam.map(lambda f: family_is_sealed(survey, f, key))
    for name, t in opened.items():
        for c in {"pid", pid} & set(t):
            must(not drawn[t[c]].any(), f"{name}: holds people from sealed families")
    must(drawn[sealed["sealed_people"][pid]].all(), "an open person was sealed")
    must(not set(opened["people"].fam) & set(sealed["people"].fam), "a family is in both parts")

    known = columns.set_index("rnum")
    for c in opened["open"]:
        must(known.year[c] <= cut and "XRND" not in str(known.label[c]), f"{c}: not known to be from {cut} or earlier")
    must(list(opened["columns"].rnum) == list(opened["open"]), "the column list and the open data disagree")
    must(not (opened["interviews"].year > cut).any(), "an open interview is later than the cut")

    same(rejoin(opened, sealed, pid), wide.sort_values(pid, ignore_index=True))
    for name, whole, by in (("people", people, ["pid"]), ("interviews", interviews, ["pid", "year"])):
        parts = pd.concat([opened[name], sealed[name]])
        same(parts.sort_values(by, ignore_index=True), whole.sort_values(by, ignore_index=True))

    n = people.fam.nunique()
    share = sealed["people"].fam.nunique() / n
    must(abs(share - SHARE) < 5 * (SHARE * (1 - SHARE) / n) ** 0.5, f"{share:.3f} of families are sealed, not about {SHARE}")


# ---- the locked file ----

def file_key(key: bytes, salt: bytes) -> bytes:
    return HKDF(hashes.SHA256(), 32, salt, MAGIC).derive(key)


def lock(tables: dict, path: Path, key: bytes) -> None:
    """Parquet tables in one zip, encrypted with AES-256-GCM. Nothing readable touches the disk."""
    box = io.BytesIO()
    with zipfile.ZipFile(box, "w") as z:
        for name, t in tables.items():
            z.writestr(f"{name}.parquet", t.to_parquet(index=False))
    salt, nonce = secrets.token_bytes(16), secrets.token_bytes(12)
    path.write_bytes(MAGIC + salt + nonce + AESGCM(file_key(key, salt)).encrypt(nonce, box.getvalue(), MAGIC + salt))


def unlock(path: Path, key: bytes) -> dict:
    """The tables back, in memory. For the final exam."""
    raw, n = Path(path).read_bytes(), len(MAGIC)
    must(raw.startswith(MAGIC), f"{path} is not a sealed file")
    salt, nonce, body = raw[n:n + 16], raw[n + 16:n + 28], raw[n + 28:]
    with zipfile.ZipFile(io.BytesIO(AESGCM(file_key(key, salt)).decrypt(nonce, body, MAGIC + salt))) as z:
        return {Path(f).stem: pd.read_parquet(io.BytesIO(z.read(f))) for f in z.namelist()}


# ---- doing it ----

def seal(name, survey, cut, wide, columns, people, interviews, pid, source, key, work=WORK, manifest=MANIFEST) -> dict:
    """Split, check, write the open files, lock the rest away, and add the data set to the manifest."""
    book = json.loads(manifest.read_text()) if manifest.exists() else {**ABOUT, "key_sha256": sha256(key), "datasets": {}}
    must(book["key_sha256"] == sha256(key), "the manifest was made with another key")
    must(name not in book["datasets"], f"{name} is already sealed")

    opened, sealed = split(survey, cut, wide, columns, people, interviews, pid, key)
    check(opened, sealed, survey, cut, wide, columns, people, interviews, pid, key)

    for folder in (work / "data" / "open", work / "sealed"):
        folder.mkdir(parents=True, exist_ok=True)
    locked = work / "sealed" / f"{name}_sealed.enc"
    lock(sealed, locked, key)
    for k, t in unlock(locked, key).items():
        same(t, sealed[k])
    files = [locked]
    for k, t in opened.items():
        if len(t):
            path = work / "data" / "open" / f"{name}_{k}.{'csv' if k == 'columns' else 'parquet'}"
            t.to_csv(path, index=False) if k == "columns" else t.to_parquet(path, index=False)
            same(pd.read_csv(path, keep_default_na=False) if k == "columns" else pd.read_parquet(path), t)
            files.append(path)

    held = sealed["interviews"]
    rounds = pd.DataFrame({
        "open": opened["interviews"].year.value_counts(),
        "sealed": held.year.value_counts(),
        "of which sealed families": held.year[held.pid.isin(sealed["people"].pid)].value_counts(),
    }).fillna(0).astype(int).sort_index()
    year = columns.set_index("rnum").year.reindex(wide.columns)
    book["datasets"][name] = {
        "sealed_on": datetime.date.today().isoformat(),
        "survey": survey,
        "source": source,
        "cut_year": cut,
        "families": {"open": opened["people"].fam.nunique(), "sealed": sealed["people"].fam.nunique()},
        "people": {"open": len(opened["people"]), "sealed": len(sealed["people"])},
        "columns": {"open": len(opened["columns"]), "after the cut": int((year > cut).sum()),
                    "no single year": int(year.isna().sum())},
        "interviews": {str(int(y)): r for y, r in rounds.to_dict("index").items()},
        "sha256": {p.name: sha256(p.read_bytes()) for p in files},
    }
    manifest.write_text(json.dumps(book, indent=2) + "\n")
    return book["datasets"][name]


# ---- the surveys ----

YOWIE = "https://github.com/numbats/yowie/tree/ae7c4316ae9f2b2f337e67aafde4b2108aee8642/data-raw/NLSY79"
LINKS = "https://github.com/nlsy-links/nlsylinks/tree/37176584b865639d00d85cdc133f156ed887f72f/outside-data/nlsy-79"


def year_of(label: str) -> float:
    """Survey year named at the end of an NLSY label. Missing if there is none, as in the XRND columns."""
    if m := re.search(r"\b(19[789]\d|20\d\d)$", label):
        return int(m[1])
    if m := re.search(r"\b\d\d/\d\d/(\d\d) SRVY YR$|\b(79|[89]\d)(?: INT)?$", label):
        return 1900 + int(m[1] or m[2])
    return np.nan


def yowie(raw: Path, links: Path) -> dict:
    """The NLSY79 extract in the `yowie` package; household numbers and interview dates come from `nlsylinks`."""
    script = (raw / "NLSY79.R").read_text(encoding="latin-1")

    def strings(start):
        block = re.search(re.escape(start) + r"""c\(((?:\s*(?:"[^"]*"|'[^']*'),?)+)\s*\)""", script)[1]
        return [a or b for a, b in re.findall(r""""([^"]*)"|'([^']*)'""", block)]

    columns = pd.DataFrame({"rnum": strings("names(new_data) <- "), "label": strings("varlabels <- ")})
    columns["year"] = columns.label.map(year_of)
    columns["qname"] = strings("names(data) <- ")  # question name: tells apart columns that share a label
    named = columns.qname.str.extract(r"_(\d{4})$")[0].astype(float)
    must((named.isna() | (named == columns.year)).all(), "a label and a question name give different years")

    wide = pd.read_csv(raw / "NLSY79.dat", sep=" ", header=None)
    must(wide.shape[1] == len(columns), "the data and the labels have different numbers of columns")
    wide.columns = list(columns.rnum)

    people = pd.read_csv(links / "subject-details.csv")
    people = people[people.Generation == 1]
    people = pd.DataFrame({"pid": people.SubjectTag // 100, "fam": people.ExtendedID})

    dates = pd.read_csv(links / "survey-79.csv", parse_dates=["SurveyDate"])
    dates = dates[dates.SubjectTag.isin(people.pid * 100) & (dates.SurveySource > 0)]
    day = dates.SurveyDate.dt
    dates = pd.DataFrame({"pid": dates.SubjectTag // 100, "year": dates.SurveyYear,
                          "when": day.year + (day.day_of_year - 1) / np.where(day.is_leap_year, 366, 365)})
    # The dates stop at 2010. From the answers: someone was interviewed unless every column of the round is -5.
    answered = [pd.DataFrame({"pid": wide.R0000100[(wide[list(c)] != -5).any(axis=1)], "year": int(y)})
                for y, c in columns.groupby("year").rnum]
    interviews = pd.concat(answered).merge(dates, how="outer", on=["pid", "year"])

    files = [raw / "NLSY79.dat", raw / "NLSY79.R", links / "subject-details.csv", links / "survey-79.csv"]
    return {"wide": wide, "columns": columns, "people": people, "interviews": interviews, "pid": "R0000100",
            "source": {"from": [YOWIE, LINKS], "sha256": {f.name: sha256(f.read_bytes()) for f in files}}}


def wide_csv(wide: Path, columns: Path, pid: str, fam: str, interviews: Path | None) -> dict:
    """An official NLSY extract."""
    files = [f for f in (wide, columns, interviews) if f]
    wide, columns = pd.read_csv(wide), pd.read_csv(columns, keep_default_na=False)
    columns["year"] = pd.to_numeric(columns.year, errors="coerce")  # anything but a year counts as unknown
    if "label" not in columns:
        columns["label"] = ""
    none = pd.DataFrame({"pid": [], "year": [], "when": []}, dtype=float)
    return {"wide": wide, "columns": columns, "people": pd.DataFrame({"pid": wide[pid], "fam": wide[fam]}),
            "interviews": pd.read_csv(interviews) if interviews else none, "pid": pid,
            "source": {"sha256": {f.name: sha256(f.read_bytes()) for f in files}}}


# ---- small things ----

def must(ok, why: str) -> None:
    if not ok:
        raise SystemExit(f"stopped: {why}")


def same(a: pd.DataFrame, b: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(a, b, check_dtype=False, check_names=False, check_exact=True)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    kinds = p.add_subparsers(dest="kind", required=True)
    y = kinds.add_parser("yowie")
    y.add_argument("raw", type=Path)
    y.add_argument("links", type=Path)
    c = kinds.add_parser("csv")
    c.add_argument("name")
    c.add_argument("wide", type=Path)
    c.add_argument("columns", type=Path)
    c.add_argument("--survey", required=True, help="nlsy79 or nlsy97; the same for every file of that survey")
    c.add_argument("--pid", required=True)
    c.add_argument("--fam", required=True)
    c.add_argument("--interviews", type=Path, help="csv with pid, year, when")
    for k in (y, c):
        k.add_argument("--cut", type=int, required=True, help="last open survey year")
        k.add_argument("--work", type=Path, default=WORK)
        k.add_argument("--manifest", type=Path, default=MANIFEST)
    a = p.parse_args()

    key = read_key()
    if a.kind == "yowie":
        name, survey, data = "yowie", "nlsy79", yowie(a.raw, a.links)
    else:
        name, survey, data = a.name, a.survey, wide_csv(a.wide, a.columns, a.pid, a.fam, a.interviews)
    print(json.dumps(seal(name, survey, a.cut, **data, key=key, work=a.work, manifest=a.manifest), indent=1))


if __name__ == "__main__":
    main()
