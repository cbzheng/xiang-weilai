"""What was locked away and never opened, or opened and never looked at, on the day the key was published (27 December 2026). Counts only.

    python keeper/never_opened.py <folder of the third exam> <report.json>

The older surveys from results/seal_manifest.json; SIPP from the locked files, whose key stands in the manifest under `key` (or in SEAL_KEY), and the exam's rows.
"In a figure": this person's interview was a forecast's starting point or what it was held against. Everything else in the locked files of SIPP was read by the
loader at the most: for the household a judged person lived in, for the weights, and for births and schooling between two interviews."""
import json, os, sys
import numpy as np, pandas as pd
from paths import DATA, HOME, RESULTS
from lives import sipp, today

F, REPORT = sys.argv[1].rstrip("/"), sys.argv[2]
manifest = json.load(open(f"{RESULTS}/seal_manifest.json"))
key, book = bytes.fromhex(os.environ.pop("SEAL_KEY", None) or manifest["key"]), manifest["datasets"]
out = dict(about="What was locked away and never opened, or opened and never looked at, when the key was published on 27 December 2026. Counts only. Written by keeper/never_opened.py.")

older = {}
for name, cut, what in (("nlsy79", 2016, "NLSY79"), ("nlsy97", 2017, "NLSY97"), ("nlsya", 2014, "children of the NLSY79 women")):
    late = {y: v["sealed"] - v["of which sealed families"] for y, v in book[name]["interviews"].items() if int(y) > cut}
    older[what] = dict(open_families=book[name]["families"]["open"], people=book[name]["people"]["open"], interviews_after_the_cut=late, never_opened=name != "nlsya")
out["interviews_of_the_open_families_after_the_cut"] = older                # the second exam opened those of the children, up to 2020
out["yowie"] = dict(never_opened=True, sealed_people=book["yowie"]["people"]["sealed"], note="An older extract of the NLSY79 (1979 to 2018), retired on the first day. The official file holds the same people.")

E = today.now(F)
field = sipp.fieldwork(today.Locked(f"{HOME}/sealed/sipp_sealed.enc", key))
field["panel"] = field.year - field.wave + 1
age = field[field.wave == 1].set_index("pid").age.reindex(field.pid).to_numpy(float)
field["at_first"] = np.select([np.isnan(age), age < 16, age < 36], ["without a first interview", "under 16", "16 to 35"], "36 and older")
wave = field.set_index(["pid", "year"]).wave
young, new = (E.age >= 16) & (E.age < 36), E.o["seen"].to_numpy()[E.a] == 0
three, one = E.judged & young, new & (E.rounds == 1) & young                # three years ahead; one year ahead
used = pd.concat([pd.DataFrame(dict(pid=E.pid[q], year=y[q], as_=s, ahead=n)) for q, n in ((three, "three years"), (one, "one year")) for y, s in ((E.ya, "start"), (E.yb, "outcome"))])
used["wave"] = wave.reindex(pd.MultiIndex.from_arrays([used.pid, used.year])).to_numpy()
seen = used.drop_duplicates(["pid", "wave"]).groupby("wave").size()
met = field.groupby("wave").size()
people = field.drop_duplicates("pid")
judged = set(used.pid)
out["SIPP, panels of 2018, 2020, 2021 (a third) and 2022 (all)"] = dict(
    people=int(len(people)), people_in_a_figure=len(judged), people_in_no_figure=int(len(people) - len(judged)),
    of_these_by_age_at_the_first_interview={str(k): int(v) for k, v in people[~people.pid.isin(judged)].at_first.value_counts().items()},
    interviews={int(w): dict(locked=int(met[w]), in_a_figure=int(seen.get(w, 0)), in_no_figure=int(met[w] - seen.get(w, 0))) for w in met.index},
    starting_points_and_outcomes={f"{n} ahead": {f"interview {int(a)} to {int(b)}": int(c) for (a, b), c in g.pivot(index="pid", columns="as_", values="wave").groupby(["start", "outcome"]).size().items() if c >= 60 or n == "three years"} for n, g in used.groupby("ahead")},
    columns=dict(locked=book["sipp"]["columns"]["listed"]))
fresh = today.Locked(f"{HOME}/sealed/sipp_fresh_sealed.enc", key, today.FRESH)
first, w = sipp.fieldwork(fresh), today.first_met(fresh)
late = w[(w.age - 5 >= 16) & (w.age - 5 < 36) & ~((w.abroad == 1) & (w.arrived > w.year - 5))]
out["SIPP, first interviews of 2023 and 2025"] = {str(y): dict(locked=int((first.year == y).sum()), in_a_figure=int((late.year == y).sum()), in_no_figure=int((first.year == y).sum() - (late.year == y).sum())) for y in (2023, 2025)}
json.dump(out, open(REPORT, "w"), indent=1)
os.chmod(REPORT, 0o644)
print(json.dumps(out, indent=1))
