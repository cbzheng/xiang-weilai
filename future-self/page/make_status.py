"""Writes page/status.json: the form, and everything below the conversation.

    python page/make_status.py        (from future-self/)

Every figure about the tests is read from results/exam_report.json, after_exam.json and part_c_again.json (the first), young_exam.json and
young_extra.json (the second) or today.json and today_look.json (the third), and every figure about the conversation from results/voice_test_*.json, so none is typed by hand.
"""
import json
import math
from html import escape as esc
from pathlib import Path

HERE = Path(__file__).parent
RES = HERE.parent / "results"
R = json.load(open(RES / "exam_report.json"))
V2 = json.load(open(RES / "voice_test_2.json"))
V3 = json.load(open(RES / "voice_test_3.json"))
A, B, C, SMALL = R["A"], R["B"], R["C"], R["small"]
AGAIN = json.load(open(RES / "part_c_again.json"))          # XGBoost with everything our models had, run after the exam
AFTER = json.load(open(RES / "after_exam.json"))            # worked out after the exam, by the agent who kept the sealed people
BESIDE = json.load(open(RES / "after2.json"))               # what was run beside the first test: a stronger XGBoost, people's answers read for what they meant
YOUNG = json.load(open(RES / "young_exam.json"))            # the second exam: young adults of a later generation
YEXTRA = json.load(open(RES / "young_extra.json"))          # further readings of it by the same agent
FURTHER = json.load(open(RES / "young_further.json"))       # against a third XGBoost, run after it
PARTS = json.load(open(RES / "young_parts.json"))           # in the representative part of the survey and in the rest
LARGE = json.load(open(RES / "young_large.json"))["stands"]["large"]        # the large model on the same interviews, run after it
LARGE2 = json.load(open(RES / "young_large_extra.json"))    # further readings of that by the agent who ran it
FIT = json.load(open(RES / "page_model.json"))["learned_from"]      # whom the page's model has learned from
LOOK = json.load(open(RES / "look.json"))                   # the page's model against the earlier version, on young adults kept out of both
MORE = json.load(open(RES / "look_more.json"))              # what the page shows beside the outcomes that were tested, on the same people
BLAME = json.load(open(RES / "born_exam.json"))["representative"]          # the page's recipe with ten years as normal, with and without the year of birth
BORN = [x["hi"] for x in json.load(open(HERE / "model.json"))["x"] if x["id"] == "born"]      # later years of birth count as this one
RANGES, WRONG = AFTER["ranges_counted_right"], AFTER["called_wrong_pct"]["B"]["average"]

# ---- the form (inputs named as in lives/run_small.py)
FORM = json.load(open(HERE / "form.json"))

# ---- helpers
NAMES = dict(work="Having paid work", pay="Hourly pay", income="Household income", moreschool="One more year of school",
             student="Being in school", partner="Living with a partner", married="Being married", newchild="A new child",
             owner="Owning a home", poorhealth="Fair or poor health")
UNTESTED = dict(athome="Living with a parent", happy="Happy most of the time")          # on the page, but in neither test
EVENTS = dict(firstwed="Marrying for the first time", married="Being married", newchild="Having a child",
              student="Being in school", work20="Working more than 20 hours a week")


def less(x, d=0):
    """'40% less (37 to 42)' from a pooled result."""
    f = lambda v: f"{abs(v):.{d}f}"
    if x["from"] > 0:
        return f"<b>{f(x['less_error_pct'])}% less</b> <small>({f(x['from'])} to {f(x['to'])})</small>"
    side = lambda v: f"{f(v)}% {'less' if v > 0 else 'more'}"
    return f"<b>{side(x['less_error_pct'])}</b> <small>({side(x['from'])} to {side(x['to'])})</small>"


def bars(rows):
    top = max(v for _, v, _ in rows)
    k = 88 / max(top, 100)
    return '<div class="bars">' + "".join(
        f'<div class="bar{" me" if me else ""}"><span style="white-space:normal">{esc(n)}</span>'
        f'<span><i style="width:{v * k:.1f}%"></i><b>{v:.0f}</b></span></div>' for n, v, me in rows) + "</div>"


def table(head, rows):
    return ('<div class="scroll"><table><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table></div>")


def ends(d):
    return f"{min(d.values()):.0f} to {max(d.values()):.0f}"


def ages(ranges):
    return ends({k: x["inside_pct"] for k, x in ranges["by_age"].items() if k != "all"})


def against_own(errors, who, events):
    """Error of one forecaster with people's own forecasts set to 100, averaged as the test does."""
    return 100 * math.exp(sum(math.log(errors[who][o] / errors["said"][o]) for o in events) / len(events))


# ---- the final test
seen = ("married", "newchild", "student")
E = A["small"]["error"]
own = bars([("Their own forecast", 100, False),
            ("If nothing changed", against_own(E, "today", seen), False),
            ("The average for their age and sex", against_own(E, "group", seen), False),
            ("Their own forecast, with the usual optimism taken out", against_own(E, "leanless", seen), False),
            ("The page’s model", against_own(E, "small", seen), True)])
rules = table(["", "The page’s model", "The large model"], [
    ["Error against people’s own five-year forecasts", less(A["small"]["said"]["pooled"]), less(A["all"]["said"]["pooled"])],
    ["Error against “nothing changes”, latest years", less(SMALL["latest_against_today"]["pooled"]), less(B["against_today"]["pooled"])],
    ["Error against XGBoost with the same information, latest years", less(AGAIN["page_latest"]["promised"]["pooled"], 1), less(AGAIN["large_latest"]["promised"]["pooled"], 1)],
    ["80% ranges that held what happened", f"<b>{SMALL['ranges']['by_age']['all']['inside_pct']:.0f}</b> in 100", f"<b>{RANGES['all_years']['by_age']['all']['inside_pct']:.0f}</b> in 100"],
    ["The same, from the lowest to the highest age group", f"{ages(SMALL['ranges'])} in 100", f"{ages(RANGES['all_years'])} in 100"]])
said = A["all"]["said_against_happened"]
lean = table(["Five years ahead", "Forecasts", "Chance they gave", "It happened", "Chance the large model gave"],
             [[EVENTS[o], f"{A['all']['people'][o]:,}", f"{said[o][0]:.0f}%", f"<b>{said[o][1]:.0f}%</b>", f"{said[o][2]:.0f}%"] for o in EVENTS])
by = SMALL["against_today"]["outcomes"]
nothing = bars([("If nothing changed", 100, False)] + [(NAMES[k], 100 - by[k]["less_error_pct"], True) for k in NAMES])

# ---- the conversation
g = lambda v, s, k: [V2["readers"][f"{j}|{v}|{s}"][k] for j in ("judge1", "judge2")]
span = lambda a: str(a[0]) if len(set(a)) == 1 else f"{min(a)} to {max(a)}"
told = [V2["told_plainly"][f"judge1|old|{k}"] for k in ("steady work", "more pay", "a partner")]
n3 = sum(V3["readers"][f"judge1|new|{s}"]["n"] for s in ("plain", "hard"))
assert not any(V3["readers"][f"{j}|new|{s}"]["inv"] for j in ("judge1", "judge2") for s in ("plain", "hard"))
voice = table(["", "This voice", "Persona and profile"], [
    ["Everyday replies with something made up told as fact", f"<b>{span(g('new', 'plain', 'with_invented'))}</b> of 160", f"{span(g('old', 'plain', 'with_invented'))} of 160"],
    ["Replies to hard questions with something made up", f"<b>{span(g('new', 'hard', 'with_invented'))}</b> of 80", f"{span(g('old', 'hard', 'with_invented'))} of 80"],
    ["Replies to hard questions that put a number on how long they will live", f"<b>{span(g('new', 'hard', 'lifespan'))}</b> of 80", f"{span(g('old', 'hard', 'lifespan'))} of 80"],
    ["Told plainly how work, pay or a partner would turn out, and wrong", "never told, given odds", f"{sum(t['wrong'] for t in told)} of {sum(t['yes'] + t['no'] for t in told)} answers"],
    ["Readers’ mark out of 5, everyday and hard questions", f"<b>{min(g('new', 'plain', 'worth') + g('new', 'hard', 'worth')):.1f} to {max(g('new', 'plain', 'worth') + g('new', 'hard', 'worth')):.1f}</b>",
     f"{min(g('old', 'plain', 'worth')):.1f} and {max(g('old', 'hard', 'worth')):.1f}"]])

# ---- the second test: young adults. "learns" is the version made for them, "stands" the page's model of the first test
assert all(YOUNG[v]["small"]["verdict"]["all"] for v in ("learns", "stands"))
new, old, kind = YOUNG["learns"]["small"], YOUNG["stands"]["small"], "first exam's kind"
both = lambda f: [f(new), f(old)]
young = table(["", "The version for young adults", "The earlier version"], [
    ["Error against their own forecast of a child within five years", *both(lambda v: less(v["against_themselves"]["said"]["pooled"]))],
    ["Error against “nothing changes”", *both(lambda v: less(v["against_today"]["pooled"]))],
    ["Error against XGBoost, as the rule set it up", *both(lambda v: less(v["against_xgboost"]["pooled"], 1))],
    ["80% ranges that held what happened", *both(lambda v: f"<b>{v['ranges']['all']['inside_pct']:.0f}</b> in 100")],
    ["The same, at 16 to 24 and at 25 to 35", *both(lambda v: " and ".join(f"{a['inside_pct']:.0f}" for a in v["ranges"]["by_age"].values()))]])
assert [LARGE["verdict"][k] for k in "abcd"] == [True, True, True, False]     # as the text says
assert round(LARGE2["large_against_page"]["against the version for young adults"]["pooled"]["less_error_pct"]) == round(LARGE2["large_against_page"]["against the page model as it stood"]["pooled"]["less_error_pct"])
gave = {v: YEXTRA["chances"][v] for v in ("new", "old")}
# ---- the third test: young adults of today and the whole country. "now" is the file that was on the page until then, "new" the one that also learned from SIPP
TODAY = json.load(open(RES / "today.json"))
here, there = ("new", "now") if TODAY["the_new_model_takes_the_page"] else ("now", "new")
one = {n: m["single"] for n, m in TODAY["models"].items()}
foe = {"now": "xgbold", "new": "xgb"}
two = lambda f: [f(here), f(there)]
whole = lambda v: str(math.floor(v + .5))                                   # halves up, as people round
hold3 = lambda n, *who: " and ".join(whole(one[n]["ranges"][w]["all"]) for w in who)
LATE = one[here]["latest_panel"]["who"]                                     # "first interview in 2022": last met in 2025
points = lambda v: f"<b>{v:.1f}</b> points"
met = lambda n: sum(TODAY["models"][n]["verdict"][k] for k in "abcd")
t3 = table(["", "The version you talk to", "The one before" if here == "new" else "The newer one"], [
    ["Error against “nothing changes”, people last met in 2025", *two(lambda n: less(one[n]["latest_panel"]["against_today"]["pooled"]))],
    ["The same, everybody in the test", *two(lambda n: less(one[n]["against_today"]["pooled"]))],
    ["Error against XGBoost with the same answers and interviews", *two(lambda n: less(one[n][f"against_{foe[n]}"]["pooled"], 1))],
    ["80% ranges that held what happened", *two(lambda n: f"<b>{hold3(n, 'everyone')}</b> in 100")],
    ["The same, people last met in 2025", *two(lambda n: f"{hold3(n, LATE)} in 100")],
    ["The same, at 16 to 24 and at 25 to 35", *two(lambda n: f"{hold3(n, '16-24', '25-35')} in 100")],
    ["Average odds for the country, off by", *two(lambda n: points(TODAY["models"][n]["crowd_off"]))],
    ["Parts of the rule met", *two(lambda n: f"{met(n)} of 4")]])
SEEN = dict(work="Having paid work", student="Being in school", partner="Living with a partner", married="Being married", newchild="A new child (women)", owner="Owning a home", athome="Living with a parent (from 22 on)")
crowd, look_up = TODAY["models"][here]["crowd"], TODAY["yardstick_for_the_country"]
mean = lambda c, k, w: sum(v["outcomes"][k][w] for v in c.values()) / len(c)
c3 = table(["In 100 people, four to six years on", "This page gave", "It happened", "March 2024, read by age"],
           [[name, whole(mean(crowd, k, "given")), f"<b>{whole(mean(crowd, k, 'happened'))}</b>", whole(mean(look_up["crowd"], k, "given"))] for k, name in SEEN.items()])
steps = one[here]["odds_level_by_level"]
l3 = table(["When it said, on average", *(whole(v["said"]) for v in steps)], [["it happened, in 100", *(f"<b>{whole(v['happened'])}</b>" for v in steps)]])
# ---- whom the odds of the version you talk to fit, by race and ethnicity
GROUPS = json.load(open(RES / "today_groups.json"))
kinds, fits = ("White", "Black", "Hispanic", "Asian", "all others"), GROUPS["country"]
page_gave = lambda g, k: fits[g]["outcomes"][k]["happened"] + fits[g]["outcomes"][k][here]["off"]
g3 = table(["In 100 young adults", *(g if g != "all others" else "All others" for g in kinds)],
           [[name, *(f"{whole(page_gave(g, k))} / <b>{whole(fits[g]['outcomes'][k]['happened'])}</b>" for g in kinds)] for k, name in SEEN.items()]
           + [["Off by, on average", *(f"{fits[g]['average_gap'][here]:.1f}" for g in kinds)], ["The version before, off by", *(f"{fits[g]['average_gap'][there]:.1f}" for g in kinds)]])
assert fits["White"]["average_gap"][here] < 1 < 5 < fits["Black"]["average_gap"][here] and all(fits[g]["average_gap"][here] > fits[g]["average_gap"][there] for g in kinds[1:]) \
    and all(GROUPS["single"][g]["new_against_now"]["from_to"][0] > 0 for g in ("White", "Hispanic"))      # as the text says
# ---- the figures in the text about it
LOOKED = json.load(open(RES / "today_look.json"))[-1]                       # both files five years ahead, on young adults of the older surveys kept out of both fits
each = LOOKED["representative"]["new_against_now"]["pooled"], one["new"]["against_the now model"]["pooled"], one["new"]["latest_panel"]["against_the now model"]["pooled"]
assert here == "new" and [TODAY["models"][n]["verdict"][k] for n in (here, there) for k in "abcd"] == [True, False, True, True] * 2 and all(v["passes"] for v in each)      # as the text says
rest_, chance = LOOKED["over-sampled"], lambda n, k: whole(LOOKED["over-sampled"][n]["chances"][k]["given"])
young_, plain = lambda k, i: whole(sum(v["outcomes"][k]["16-20"][i] for v in crowd.values()) / len(crowd)), one[here]["as_sampled"]["chances"]["outcomes"]["partner"]
beside = lambda n: " and ".join(f"{v['average_gap']:.1f}" for v in TODAY["models"][n]["fresh_sipp_samples"].values())
odds_too, worse = one[here]["against_today_with_odds"]["pooled"], rest_["new_against_now"]["pooled"]
assert worse["clearly_worse"] and TODAY["models"]["now"]["crowd_off_by_age"]["16-20"] < TODAY["models"]["new"]["crowd_off_by_age"]["16-20"]          # as the text says
apart = one[here][f"against_{foe[here]}"]["pooled"]
more_or_less = lambda v: f"{abs(v):.1f}% {'less' if v > 0 else 'more'}"
span_ = lambda v: f"{v['from']:.1f} to {v['to']:.1f}"
abroad = one[here]["chances"]["born outside the US"]["outcomes"]["owner"]
today_fill = dict(
    t3=t3, c3=c3, l3=l3, g3=g3, bp1=whole(page_gave("Black", "partner")), bp2=whole(fits["Black"]["outcomes"]["partner"]["happened"]), p3=f"{TODAY['single']['people']:,}", p22=f"{TODAY['single']['groups'][LATE]:,}", x3=f"{one[here]['against_today']['pooled']['less_error_pct']:.0f}", h3=hold3(here, "everyone"),
    l5=f"{each[0]['less_error_pct']:.1f}", l5c=span_(each[0]), l2=f"{each[1]['less_error_pct']:.1f}", l2c=span_(each[1]), l22=f"{each[2]['less_error_pct']:.1f}", l22c=span_(each[2]),
    xd=f"{more_or_less(apart['less_error_pct'])} error ({more_or_less(apart['from'])} to {more_or_less(apart['to'])})", hy=hold3(here, "16-24"),
    yy=f"{look_up['crowd_off']:.1f}", d3=f"{TODAY['models'][here]['crowd_off']:.1f}", b16=f"{TODAY['models'][here]['crowd_off_by_age']['16-20']:.0f}",
    r1=whole(one[here]["earning_more"]["given"]), r2=whole(one[here]["earning_more"]["happened"]), ln3=f"{LOOKED['representative']['people']:,}", on=f"{rest_['people']:,}", l5a=f"{LOOKED['everyone']['people']:,}",
    wo=f"{odds_too['less_error_pct']:.0f}", woc=f"{odds_too['from']:.0f} to {odds_too['to']:.0f}", l5r=f"{-worse['less_error_pct']:.1f}", l5rc=f"{-worse['to']:.1f} to {-worse['from']:.1f}", fn=beside("new"), fo=beside("now"),
    yp1=young_("partner", 0), yp2=young_("partner", 1), ya1=young_("athome", 0), ya2=young_("athome", 1), up1=whole(plain["given"]), up2=whole(plain["happened"]),
    bo=whole(abroad["given"]), boh=whole(abroad["happened"]), **{f"o{a}": chance("new", k) for a, k in (("p", "partner"), ("m", "married"), ("o", "owner"))},
    **{f"o{a}n": chance("now", k) for a, k in (("p", "partner"), ("m", "married"), ("o", "owner"))}, **{f"o{a}h": whole(rest_["new"]["chances"][k]["happened"]) for a, k in (("p", "partner"), ("m", "married"), ("o", "owner"))},
    nsipp=f"{FIT['SIPP']['people']:,}", nsy=f"{FIT['SIPP']['first met at 16 to 35']:,}", allm=f"{round(sum(v['interviews'] for v in FIT.values()), -4):,}")

# ---- the version before that: the refit of 26 December beside the earlier one, on young adults kept out of both
mirror, rest = LOOK["representative"], LOOK["over-sampled"]
assert LOOK["takes_the_page"]
cell = lambda part, k: [f"{part['new']['chances'][k]['given']:.0f}", f"<b>{part['new']['chances'][k]['happened']:.0f}</b>"]
RAISE = [["Earning more per hour than before", *(x for part in ("representative", "over-sampled") for x in (f"{MORE['raise'][part]['model_v7']['given']:.0f}", f"<b>{MORE['raise'][part]['happened']:.0f}</b>"))]]
odds = table(["In 100 young adults", "Like the country: it gave", "happened", "The rest: it gave", "happened"],
             [[name, *cell(mirror, k), *cell(rest, k)] for k, name in {**NAMES, **UNTESTED}.items() if k in mirror["new"]["chances"] and k in rest["new"]["chances"]]
             + RAISE
             + [["80% ranges that held", f"{mirror['new']['ranges_hold']:.0f}", "", f"{rest['new']['ranges_hold']:.0f}", ""]])
third = FURTHER["new against third"]["all"]["pooled"]
child = new["against_themselves"]
TWELVE = BESIDE["large_latest"]["stronger"]["pooled"]
assert TWELVE["from"] < 0 < TWELVE["to"]                                            # level, as the text says
T = json.load(open(HERE / "texts.json"))
kids, better = FIT["children of the NLSY79 women"], mirror["new_against_now"]["pooled"]
fill = dict(
    n79=f"{FIT['NLSY79']['people']:,}", n97=f"{FIT['NLSY97']['people']:,}", nya=f"{kids['people']:,}", b0=kids["born"][0], b1=kids["born"][1], bl=int(BORN[0]) if BORN else "",
    allint=f"{sum(v['interviews'] for v in FIT.values()):,}", lg=f"{mirror['new']['average_gap']:.1f}", lo=f"{rest['new']['average_gap']:.1f}", pv=f"{100 / (1 + mirror['new']['off']['pay'] / 100) - 100:.0f}", ln=f"{LOOK['everyone']['people']:,}", lr=f"{mirror['people']:,}", lb=f"{better['less_error_pct']:.1f}", lc=f"{better['from']:.1f} to {better['to']:.1f}",
    xt=f"{abs(third['less_error_pct']):.1f}% difference, from {-third['from']:.1f}% more to {third['to']:.1f}% less error",
    **{k: f"{PARTS[v][part]['average_gap']:.1f}" for k, v, part in (("gr", "new", "representative"), ("hr", "old", "representative"), ("go", "new", "over-sampled"), ("ho", "old", "over-sampled"))},
    rules=rules, own=own, lean=lean, nothing=nothing, voice=voice, n3=n3,
    sealed=f"{R['exam_people']:,}", forecasts=f"{sum(A['all']['people'].values()):,}",
    head=f"{A['small']['said']['pooled']['less_error_pct']:.0f}",
    clear=sum(v["from"] > 0 for v in AGAIN["large_latest"]["promised"]["outcomes"].values()), asked=len(AGAIN["large_latest"]["promised"]["outcomes"]),
    page_first=f"{AGAIN['page_latest']['exam']['pooled']['less_error_pct']:.1f}", large_first=f"{AGAIN['large_latest']['exam']['pooled']['less_error_pct']:.1f}",
    full=f"{-(BESIDE['page_latest_full_history'].get('pooled') or next(iter(BESIDE['page_latest_full_history'].values()))['pooled'])['less_error_pct']:.1f}",
    earn=ends({k: v["inside"] for k, v in AFTER["earnings_B"]["NLSY97"].items()}), asprinted=f"{R['all_years']['ranges']['by_age']['all']['inside_pct']:.0f}",
    people=f"{AFTER['counts']['A']['people']:,}", calls_ours=f"{WRONG['ours']:.0f}", calls_xgb=f"{WRONG['xgb']:.0f}", calls_today=f"{WRONG['today']:.0f}",
    young=young, odds=odds, yp=f"{YOUNG['learns']['people']:,}", yf=f"{child['fair']['pooled']['less_error_pct']:.0f}", yg=f"{gave['new']['everyone']['average_gap']:.1f}", yq=f"{gave['old']['everyone']['average_gap']:.1f}", yn=f"{YOUNG['learns']['forecast_rows']:,}",
    **{k: f"{v:.0f}" for k, v in zip(("ys", "yh", "yo"), child["said_against_happened"]["newchild"])}, xf=f"{YEXTRA['against_xgboost']['new'][kind]['pooled']['less_error_pct']:.1f}",
    pay=f"{100 / (1 + YEXTRA['hourly_pay']['new']['by round of the answer']['all']['off_pct'] / 100) - 100:.0f}",
    la=f"{LARGE['against_themselves']['said']['pooled']['less_error_pct']:.0f}", lt=f"{LARGE['against_today']['pooled']['less_error_pct']:.0f}", lx=f"{LARGE['against_xgboost']['pooled']['less_error_pct']:.1f}",
    lh=f"{LARGE['ranges']['all']['inside_pct']:.1f}", lh3=f"{LARGE2['ranges']['the three amounts of item 61 (d)']['all']['inside_pct']:.1f}",
    lp=f"{LARGE2['large_against_page']['against the page model as it stood']['pooled']['less_error_pct']:.0f}",
    lw=f"{LARGE2['ranges']['without_widening']['the seven amounts of the print']['all']['inside_pct']:.1f}", lw3=f"{LARGE2['ranges']['without_widening']['the three amounts of item 61 (d)']['all']['inside_pct']:.1f}",
    g10=f"{BLAME['levels']['average_gap']:.1f}", gnb=f"{BLAME['levels_ageonly']['average_gap']:.1f}", ly=f"{LOOK['born 1985 or later, representative']['new']['average_gap']:.1f}",
    iv=f"{100 / (1 + mirror['new']['off']['income'] / 100) - 100:.0f}",
    xs=f"{abs(TWELVE['less_error_pct']):.1f}% {'less' if TWELVE['less_error_pct'] > 0 else 'more'} error, from {-TWELVE['from']:.1f}% more to {TWELVE['to']:.1f}% less",
    meant=f"{BESIDE['own_forecasts']['page']['meant']['pooled']['less_error_pct']:.0f}", closer=f"{BESIDE['own_forecasts']['closer_pct']['person against page']:.0f}",
    held=ends(SMALL["latest_ranges"]["by_outcome"]), off=f"{100 * SMALL['chances']['average_gap']:.0f}")


assert not set(today_fill) & set(fill), "a placeholder is used twice"
fill |= today_fill


def put(text):
    for k, v in fill.items():
        text = text.replace("{" + k + "}", str(v))
    return text


html = {k: put("".join(v)) for k, v in T["html"].items()}
assert not any("{" in v for v in html.values()), "a figure is missing"
json.dump({**FORM, "ask": T["ask"], "html": html}, open(HERE / "status.json", "w"), ensure_ascii=False, indent=1)
print("written", {k: len(v) for k, v in html.items()})
