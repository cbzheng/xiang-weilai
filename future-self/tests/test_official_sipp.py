"""The keeper's split of the SIPP on made-up files. Nobody in them exists. Who should be sealed is worked out here, not taken from the module."""
import hashlib
import hmac
import json
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lives import official_sipp as M, seal

KEY = bytes(range(32))
PANELS = {2014: 12, 2018: 14, 2020: 14, 2021: 14, 2022: 14, 2019: 14, 2023: 14, 2024: 14, 2025: 14}              # digits in the number of a sample unit
FILE = {**{(2014, w): f"pu2014w{w}" for w in (1, 2, 3, 4)}, **{(p, w): f"pu{p + w - 1}" for p in PANELS if p != 2014 for w in (1, 2, 3, 4) if p + w - 1 <= 2025 and (p != 2019 or w == 1)}}
KIND = dict(SSUID="string", PNUM="integer", SPANEL="integer", SWAVE="integer", MONTHCODE="integer", ESEX="integer", TAGE="integer", EINTTYPE="integer", TPAY="float", EJOB="integer", EOLD="integer",
            EMIX="integer", XLEFT="integer")
LIST = ["TAGE", "ESEX", "TPAY", "EJOB", "EOLD", "EMIX", "PNUM", "SSUID"]                                                     # EOLD is in the files of 2014 only; XLEFT is not listed


def drawn(panel, ssuid):
    if panel in (2014, 2022):
        return panel == 2022
    return int.from_bytes(hmac.new(KEY, f"sipp|{panel}|{ssuid}".encode(), hashlib.sha256).digest(), "big") / 2**256 < 1 / 3


def made_up():
    """30 sample units of two or three people in every panel. Some leave, one comes back, one joins in wave 2; two numbers stand for other people later on."""
    g, rows = np.random.default_rng(4), []
    for panel, digits in PANELS.items():
        for u in range(30):
            ssuid = str(g.integers(10**(digits - 3), 10**(digits - 2)))[:digits - 2] + str(panel)[2:]
            ssuid = ssuid if u % 5 else "00" + ssuid[2:]                                                      # leading zeros must survive
            for n in range(2 + u % 2):
                sex, age, stays = int(g.integers(1, 3)), int(g.integers(0, 80)), [1, 2, 3, 4] if u % 3 else [1, 3] if u % 2 else [1]
                pnum = 101 + n
                if n == 2:
                    pnum, stays = 201, [w for w in stays if w > 1]
                for w in stays:
                    if (panel, w) not in FILE:
                        continue
                    s = 3 - sex if (u, n, w) == (4, 0, 4) else sex                                             # another sex in wave 4
                    old = age + w - 1 + (g.integers(0, 2) if u % 2 else 0) + (9 if (u, n, w) == (7, 1, 4) else 0)       # another age in wave 4
                    kind = int(g.integers(1, 4))
                    for m in range(1, 13 if u != 2 else 5):
                        rows.append(dict(SSUID=ssuid, PNUM=pnum, SPANEL=panel, SWAVE=w, MONTHCODE=m, ESEX=s, TAGE=int(old), EINTTYPE=kind, TPAY=round(float(g.uniform(0, 9e4)), 2) if g.random() < .7 else None,
                                         EJOB=int(g.integers(1, 3)) if g.random() < .8 else None, EOLD=int(g.integers(0, 5)), EMIX=int(g.integers(0, 9)), XLEFT=1))
    return pd.DataFrame(rows)


def cell(v, kind):
    return "" if v is None or v != v else str(v) if kind == "string" else str(int(v)) if kind == "integer" else repr(float(v))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """The survey's files as the Census Bureau writes them, a list of columns and a manifest that already holds something."""
    home = tmp_path_factory.mktemp("keeper")
    raw = home / "sealed" / "raw" / "sipp"
    raw.mkdir(parents=True)
    t = made_up()
    t["file"] = [FILE[p, w] for p, w in zip(t.SPANEL, t.SWAVE)]
    truth = {}
    for f, d in t.groupby("file"):
        cols = [c for c in KIND if c != "EOLD" or f.startswith("pu2014")]
        kind = {**KIND, "EMIX": "float" if f == "pu2021" else "integer"}                                      # one file calls it a decimal number
        written = [c.lower() if f.startswith("pu2014") and c in ("SPANEL", "SWAVE") else c for c in cols]
        d = d.sort_values(["SSUID", "PNUM", "MONTHCODE"])                                                        # as the survey sorts them: the panels in a file are mixed
        lines = ["|".join(written)] + ["|".join(cell(v, kind[c]) for v, c in zip(r, cols)) for r in d[cols].itertuples(index=False)]
        with zipfile.ZipFile(raw / f"{f}_csv.zip", "w") as z:
            z.writestr(f"{f}.csv", "\n".join(lines) + "\n")
        (raw / f"{f}_schema.json").write_text(json.dumps([dict(name=w, dtype=kind[c]) for w, c in zip(written, cols)]))
        v = {c: pd.to_numeric(d[c]) for c in cols if c != "SSUID"}
        truth[f] = {c: (x.notna().sum(), x.isna().sum(), x.min(), x.mean(), x.max()) for c, x in v.items()}
    who = t.groupby(["SPANEL", "SSUID", "PNUM"]).SWAVE.nunique()
    stayed, weight = who[who == 4].reset_index(), {}
    for panel, (f, col) in M.WEIGHTS.items():
        d = stayed[stayed.SPANEL == panel]
        value = [1000.5 + i for i in range(len(d))]
        weight |= {(panel, s, n): v for s, n, v in zip(d.SSUID, d.PNUM, value)}
        lines = [f"ssuid|pnum|spanel|{col.lower()}"] + [f"{s}|{n}|{panel}|{v}" for s, n, v in zip(d.SSUID, d.PNUM, value)]
        with zipfile.ZipFile(raw / (f"{f}.zip" if panel == 2014 else f"{f}_csv.zip"), "w") as z:
            z.writestr(f"{f}.csv", "\n".join(lines) + "\n")
        (raw / f"{f}_schema.json").write_text(json.dumps([dict(name=n, dtype=k) for n, k in (("ssuid", "string"), ("pnum", "integer"), ("spanel", "integer"), (col.lower(), "float"))]))
    listed = home / "wantsipp.csv"
    listed.write_text("name,role,files,level\n" + "".join(f"{c},r,all,person\n" for c in LIST))
    manifest = home / "seal_manifest.json"
    manifest.write_text(json.dumps({"about": "x", "key": "the text", "key_sha256": hashlib.sha256(KEY).hexdigest(), "datasets": {"nlsy79": {"people": 1}}}))
    kept = t[t.SPANEL.isin(M.WAVES)].copy()
    guide = {p: [int(kept[(kept.SPANEL == p) & (kept.SWAVE == w)].groupby(["SSUID", "PNUM"]).ngroups) for w in (1, 2, 3, 4)] for p in M.GUIDE}
    return dict(home=home, raw=raw, all=t, kept=kept, truth=truth, weight=weight, listed=listed, manifest=manifest, guide=guide)


@pytest.fixture
def ready(world, monkeypatch):
    for name, value in dict(RAW=world["raw"], OPEN=world["home"] / "data" / "open", LOCKED=world["home"] / "sealed", LIST=world["listed"], GUIDE=world["guide"], printed=lambda f: world["truth"][f]).items():
        monkeypatch.setattr(M, name, value)
    monkeypatch.setattr(seal, "MANIFEST", world["manifest"])
    return world


@pytest.fixture
def done(ready):
    if not (M.OPEN / "sipp_open.parquet").exists():
        M.seal(KEY, report=str(ready["home"] / "counts.json"))
    return ready


def test_every_row_is_on_its_side_with_its_raw_codes(done):
    k = done["kept"].sort_values(["SPANEL", "SSUID", "PNUM", "SWAVE", "MONTHCODE"], ignore_index=True)
    people = k[["SPANEL", "SSUID", "PNUM"]].drop_duplicates(ignore_index=True)
    people["pid"] = 3_000_001 + np.arange(len(people))
    people["fam"] = 3_000_001 + pd.factorize(pd.MultiIndex.from_frame(people[["SPANEL", "SSUID"]]))[0]
    k = k.merge(people)
    k["shut"] = [drawn(p, s) for p, s in zip(k.SPANEL, k.SSUID)]
    share = k[k.SPANEL.isin([2018, 2020, 2021])].drop_duplicates(["SPANEL", "SSUID"]).shut.mean()
    assert .15 < share < .55
    o, s = pd.read_parquet(M.OPEN / "sipp_open.parquet"), M.unlock(M.LOCKED / "sipp_sealed.enc", KEY)
    assert list(o) == list(s) == ["pid", "fam", "linked", "weight4", "SPANEL", "SWAVE", "PNUM", "MONTHCODE", "TAGE", "ESEX", "TPAY", "EJOB", "EOLD", "EMIX", "SSUID"]
    for got, want in ((o, k[~k.shut]), (s, k[k.shut])):
        order = ["pid", "SWAVE", "MONTHCODE"]
        got, want = got.sort_values(order, ignore_index=True), want.sort_values(order, ignore_index=True)
        assert len(got) == len(want) > 0
        for c in [*order, "fam", "SPANEL", "PNUM", "TAGE", "ESEX", "TPAY", "EJOB", "EMIX"]:
            np.testing.assert_array_equal(got[c].to_numpy(float), want[c].to_numpy(float), err_msg=c)
        np.testing.assert_array_equal(got.EOLD.to_numpy(float), np.where(want.SPANEL == 2014, want.EOLD, np.nan))
        assert (got.SSUID.to_numpy(str) == want.SSUID.to_numpy(str)).all()
        np.testing.assert_array_equal(got.weight4.to_numpy(float), [done["weight"].get(i, np.nan) for i in zip(want.SPANEL, want.SSUID, want.PNUM)])
    assert set(o.SPANEL) == {2014, 2018, 2020, 2021} and set(s.SPANEL) == {2018, 2020, 2021, 2022} and not set(o.fam) & set(s.fam)


def test_people_whose_number_does_not_hold_together_are_marked(done):
    t = pd.concat([pd.read_parquet(M.OPEN / "sipp_open.parquet", columns=["pid", "linked", "SWAVE", "TAGE", "ESEX"]), M.unlock(M.LOCKED / "sipp_sealed.enc", KEY, ["pid", "linked", "SWAVE", "TAGE", "ESEX"])])
    g = t.assign(off=t.TAGE - t.SWAVE).groupby("pid")
    torn = (g.ESEX.nunique() > 1) | (g.off.max() - g.off.min() > 2)
    assert (g.linked.first() == (~torn).astype(int)).all() and torn.sum() >= 2 * 5
    assert (g.linked.nunique() == 1).all()


def test_a_few_columns_can_be_read_without_the_rest(done, monkeypatch):
    path, read = M.LOCKED / "sipp_sealed.enc", []
    whole = M.unlock(path, KEY)
    real = M.pq.read_table
    monkeypatch.setattr(M.pq, "read_table", lambda f, **k: read.append(1) or real(f, **k))
    some = M.unlock(path, KEY, ["TAGE", "pid"])
    k = done["kept"]
    k = k[[drawn(p, s) for p, s in zip(k.SPANEL, k.SSUID)]]
    assert list(some) == ["TAGE", "pid"] and some.equals(whole[["TAGE", "pid"]]) and len(some) == len(k) and len(read) == 2                       # one piece for each column asked for
    with pytest.raises(Exception):
        M.unlock(path, bytes(32), ["pid"])
    with pytest.raises(SystemExit):
        M.unlock(path, KEY, ["XLEFT"])
    data = path.read_bytes()
    assert b"PAR1" not in data and b"TAGE" not in data


def test_the_manifest_counts_people_and_touches_nothing_else(done):
    book = json.loads(done["manifest"].read_text())
    assert book["key"] == "the text" and book["datasets"]["nlsy79"] == {"people": 1} and list(book) == ["about", "key", "key_sha256", "datasets"]
    e, k = book["datasets"]["sipp"], done["kept"].drop_duplicates(["SPANEL", "SSUID", "PNUM", "SWAVE"])
    shut = np.array([drawn(p, s) for p, s in zip(k.SPANEL, k.SSUID)])
    for p in M.WAVES:
        for side, q in (("open", ~shut), ("sealed", shut)):
            d = k[q & (k.SPANEL == p).to_numpy()]
            assert e["units"][str(p)][side] == d.SSUID.nunique() and e["people"][str(p)][side] == d.groupby(["SSUID", "PNUM"]).ngroups
            assert [e["interviews"][str(p)][str(w)][side] for w in (1, 2, 3, 4)] == [int((d.SWAVE == w).sum()) for w in (1, 2, 3, 4)]
    assert e["people"]["2014"]["sealed"] == 0 and e["people"]["2022"]["open"] == 0
    assert e["sha256"]["sipp_open.parquet"] == hashlib.sha256((M.OPEN / "sipp_open.parquet").read_bytes()).hexdigest() and "wantsipp.csv" in e["source"]["sha256"]
    assert {u.split("datasets/")[1] for u in e["source"]["from"]} >= {"2014/w3/pu2014w3_csv.zip", "2014/w4/lgtwgt2014pnl4.zip", "2019/pu2019_csv.zip", "2023/lgtwgt2023yr4_csv.zip"}
    text = json.dumps(book)
    assert not any(s in text for s in done["all"].SSUID.unique()) and KEY.hex() not in text


def test_the_young_are_counted_by_side(done):
    said = json.loads((done["home"] / "counts.json").read_text())
    k = done["kept"].drop_duplicates(["SPANEL", "SSUID", "PNUM", "SWAVE"]).sort_values("SWAVE")
    seen = 0
    for (panel, shut), d in k.groupby([k.SPANEL, np.array([drawn(p, s) for p, s in zip(k.SPANEL, k.SSUID)])]):
        want = dict.fromkeys(("people", "fourth", "spoken", "themselves", "usable", "joined_later"), 0)
        for _, one in d.groupby(["SSUID", "PNUM"]):
            w = {r.SWAVE: r for r in one.itertuples()}
            if not 16 <= one.TAGE.iloc[0] <= 35:
                continue
            if 1 not in w:
                want["joined_later"] += 1
                continue
            off = one.TAGE - one.SWAVE
            real = 4 in w and max(w[1].EINTTYPE, w[4].EINTTYPE) < 3
            for name, yes in dict(people=True, fourth=4 in w, spoken=real, themselves=4 in w and w[1].EINTTYPE == w[4].EINTTYPE == 1, usable=real and one.ESEX.nunique() == 1 and off.max() - off.min() <= 2).items():
                want[name] += yes
        if want["people"] or want["joined_later"]:
            assert said["young"][str(panel)]["sealed" if shut else "open"] == want
            seen += want["people"]
    assert seen > 40 and said["people"] == json.loads(done["manifest"].read_text())["datasets"]["sipp"]["people"]
    assert all(v["another_sex"] > 0 and v["age_off"] > 0 for p, v in said["number_may_stand_for_two"].items() if p != "what") and set(said["young"]["what"]) == set(M.YOUNG)


def test_first_interviews_of_four_more_panels_go_into_files_of_their_own(done, monkeypatch):
    side = {2019: "open", 2023: "sealed", 2024: "open", 2025: "sealed"}
    t = done["all"]
    d = t[t.SPANEL.isin(side) & (t.SWAVE == 1)].sort_values(["SPANEL", "SSUID", "PNUM", "MONTHCODE"], ignore_index=True)
    people = d[["SPANEL", "SSUID", "PNUM"]].drop_duplicates()
    fresh = {p: (f"pu{p}", s, int((people.SPANEL == p).sum())) for p, s in side.items()}
    files, old = [M.OPEN / "sipp_open.parquet", M.LOCKED / "sipp_sealed.enc"], json.loads(done["manifest"].read_text())
    monkeypatch.setattr(M, "FRESH", {**fresh, 2024: ("pu2024", "open", 1)})
    with pytest.raises(SystemExit, match="users' guide"):
        M.seal_fresh(KEY)
    monkeypatch.setattr(M, "FRESH", fresh)
    before = [f.read_bytes() for f in files]
    M.seal_fresh(KEY, report=str(done["home"] / "fresh.json"))
    assert before == [f.read_bytes() for f in files]
    o, s = pd.read_parquet(M.OPEN / "sipp_fresh_open.parquet"), M.unlock(M.LOCKED / "sipp_fresh_sealed.enc", KEY)
    first = pd.read_parquet(files[0])
    assert list(o) == list(s) == list(first) and (pd.read_parquet(files[0]).dtypes == first.dtypes).all()
    last = max(first.pid.max(), M.unlock(files[1], KEY, ["pid"]).pid.max()), max(first.fam.max(), M.unlock(files[1], KEY, ["fam"]).fam.max())
    d["pid"] = last[0] + 1 + pd.factorize(pd.MultiIndex.from_frame(d[["SPANEL", "SSUID", "PNUM"]]))[0]
    d["fam"] = last[1] + 1 + pd.factorize(pd.MultiIndex.from_frame(d[["SPANEL", "SSUID"]]))[0]
    for got, name in ((o, "open"), (s, "sealed")):
        want = d[d.SPANEL.map(side) == name].sort_values(["pid", "MONTHCODE"], ignore_index=True)
        got = got.sort_values(["pid", "MONTHCODE"], ignore_index=True)
        assert len(got) == len(want) > 0 and (got.linked == 1).all() and got.weight4.isna().all() and (got.SWAVE == 1).all() and got.EOLD.isna().all()
        for c in ["pid", "fam", "SPANEL", "PNUM", "MONTHCODE", "TAGE", "ESEX", "TPAY", "EJOB", "EMIX"]:
            np.testing.assert_array_equal(got[c].to_numpy(float), want[c].to_numpy(float), err_msg=c)
        assert (got.SSUID.to_numpy(str) == want.SSUID.to_numpy(str)).all()
    book = json.loads(done["manifest"].read_text())
    new = book["datasets"]["sipp"].pop("fresh")
    assert book == old and new["people"] == {str(p): n for p, (_, _, n) in fresh.items()} and new["panels"] == {"open": [2019, 2024], "sealed": [2023, 2025]}
    assert new["sha256"]["sipp_fresh_open.parquet"] == hashlib.sha256((M.OPEN / "sipp_fresh_open.parquet").read_bytes()).hexdigest()
    said, one = json.loads((done["home"] / "fresh.json").read_text())["aged_16_to_40"], d.drop_duplicates("pid")
    for p, name in side.items():
        q = one[(one.SPANEL == p) & one.TAGE.between(16, 40)]
        assert said[str(p)] == dict(side=name, interviews=len(q), real=int((q.EINTTYPE < 3).sum()), themselves=int((q.EINTTYPE == 1).sum()))
    with pytest.raises(SystemExit, match="already"):
        M.seal_fresh(KEY)
    M.seal(KEY, again=True)                                                                                    # a new run of the first split keeps the addition
    assert json.loads(done["manifest"].read_text())["datasets"]["sipp"]["fresh"] == new


def test_it_stops_when_something_is_off(ready, monkeypatch):
    other = {f: {c: (v[0], v[1], v[2], v[3] * 1.001, v[4]) if c == "TPAY" else v for c, v in d.items()} for f, d in ready["truth"].items()}
    before = ready["manifest"].read_text()
    monkeypatch.setattr(M, "printed", lambda f: other[f])
    with pytest.raises(SystemExit, match="TPAY"):
        M.seal(KEY, again=True)
    monkeypatch.setattr(M, "printed", lambda f: ready["truth"][f])
    monkeypatch.setattr(M, "GUIDE", {**ready["guide"], 2020: [1, 1, 1, 1]})
    with pytest.raises(SystemExit, match="2020"):
        M.seal(KEY, again=True)
    with pytest.raises(SystemExit, match="another key"):
        M.seal(bytes(32), again=True)
    assert ready["manifest"].read_text() == before
