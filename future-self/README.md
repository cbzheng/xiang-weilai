# A hundred of you, five years on

A future self people can talk to, backed by a model fitted to people who were followed for decades. It speaks as a hundred likely futures with odds, never as one prophecy. It is for the participants of the Future U project, young adults in the US, and first for the project's team to judge. It stands alone: nothing in the rest of this repository uses it, and it changes nothing there.

## How it works

1. **The life model** (`lives/`) learns from long-running surveys how people's lives moved over about five years, and gives a chance for each yes/no outcome and a range for each amount.
2. **A small version** of it is exported as plain numbers and runs in the browser from a short form. Nothing typed there leaves the page for this step.
3. **A hundred futures** are drawn from it (`talk/futures.js`). Their counts equal the model's chances, so every statement can be counted.
4. **The voice** (`talk/voice.js`) is written by a language model that never writes a figure: it writes codes such as `[[work]]`, and the page prints "88 of us". Each draft is read by `talk/check.js` before anyone sees it. A draft with a hand-written figure, an invented event, a name nobody gave, or a promise is sent back; after two failures a short fixed answer is used. When a child is on the way, no odds are given on it and nobody raises a loss.
5. **Distress and death** are handled by fixed text in `talk/care.js`, before the language model is asked. It never gives a date or age of death.

## Where it stands

**The goal is reached in three of its four parts.** On people it had never met, the model on the page makes 40% less error than "same as today" (11% less when that bet is given odds too), and what happened lies inside its 80% ranges 82 times in 100. An earlier version made 41% less error than people's own forecasts of marriage, children and school, mostly because people were too sure. But against a tuned XGBoost with the same answers it has no lead: on today's young adults it does as well at best, and probably a little worse. In practice the best methods taught by the same people ended within half a percent of each other, so that seems to be about as far as a form with some twenty questions goes.

**Its odds do not fit everybody.** The form does not ask about race or ethnicity. For the country's averages in 2025 and 2026 the odds were right for White young adults (off by 0.8 points) and far too high for Black young adults (5.3): of 100, they gave 45 a partner, 30 a marriage and 27 a home of their own, and 33, 23 and 19 had one. Whether to ask is a decision for the project's team; until then participants should not see these odds.

Three final tests have been held, each once, on interviews nobody had looked at, by a rule written down first. After each, a second agent recomputed the main figures or tried to prove the result wrong; before the third, one read the rule and the code and found six things to repair. What they found is in the log (`PROTOCOL.md`).

### The test on young adults of today, 27 December 2026

Every number in the model on the page is the one that was tested; only four sentences that the voice may quote were reworded (log items 80 to 92). Two versions took part: the one that stood on the page until then, which had learned from three older surveys, and a new one that also learned from the Census Bureau's Survey of Income and Program Participation (SIPP, 45,817 people interviewed up to four times between 2014 and 2024) and whose levels, that is how many people of an age have a job, a partner or a home, were set by the Current Population Survey (CPS) of March 2022 to 2024.

Judged were 3,195 locked people of SIPP aged 16 to 35, three years ahead, 1,272 of them last met in 2025; and, on average, everybody of that age in the CPS of March 2019 to 2022, forecast for March 2025 and 2026. To pass, a version needed four things: (a) less error than "same as today", for everybody and for those last met in 2025; (b) less error than XGBoost with the same answers, taught by the same people, both with the whole 95% interval on its side; (c) 80% ranges that hold 78 to 82% of the time, and 76 to 84% at 16 to 24, at 25 to 35 and for those last met in 2025; (d) average odds for the country within 3 points of what happened.

| | New version, now on the page | The one before |
|---|---|---|
| Error against "same as today" | 39.6% less (38.0 to 41.3) | 38.5% less (37.0 to 40.1) |
| The same, people last met in 2025 | 38.5% less (35.7 to 41.3) | 37.1% less (34.4 to 39.6) |
| Error against XGBoost with the same answers and interviews | **0.4% more** (0.8 more to 0.0) | 0.4% less (0.1 more to 0.9 less) |
| 80% ranges held; at 16 to 24, at 25 to 35, people last met in 2025 | 81.8%; 84.0, 80.3, 82.8 | 79.2%; 80.7, 78.2, 79.9 |
| Average odds for the country off by | 1.6 points | 1.8 points |

**Neither passes all four parts: both miss the one about XGBoost.** The new version took the page by the rule, because it makes 2.0% less error than the one before (1.4 to 2.6). What has to be said with it:

- **It was close.** At 16 to 24 its ranges are at the limit of 84%. Had it been any further behind its XGBoost, the old version would have stayed; of ten repeats with other random draws, one kept the old version (`results/today_after.json`).
- **For averages a plain table does better.** How many people of an age had a partner or a home in March 2024 tells what 2025 and 2026 brought to 1.0 point, the new version to 1.6. It gives a few too many partners, children and homes, partly because fewer people had a partner or a home after 2022 to 2024, the years its levels come from. Beside SIPP's own first interviews of 2023 and 2025, a much smaller sample, it is off by 2.1 and 2.5 points, the version before by 1.8 and 0.9.
- **For whom the odds fit.** Checked after the test, by race and ethnicity, on the same people and years (log items 91 and 93, `results/today_groups.json`). Averages for the country, four to six years ahead, off by, in points:

  | | White | Black | Hispanic | Asian | All others |
  |---|---|---|---|---|---|
  | New version, now on the page | 0.8 | 5.3 | 2.7 | 3.5 | 4.6 |
  | The one before | 3.2 | 3.4 | 2.5 | 2.4 | 2.4 |
  | March 2024 read by age within the group | 0.8 | 1.0 | 1.3 | 1.6 | 2.8 |

  For Black young adults the odds of a partner, marriage and a home are far too high (see above); for Hispanic and Asian young adults those of a home are too high and those of living with a parent too low, by 5 to 6 in 100. The new version's small lead on the country's averages comes from White young adults alone. Person by person, three years ahead, it makes less error than the one before for White people (2.0%, 1.3 to 2.8) and for Hispanic people (2.2%, 0.9 to 3.6); Black and Asian people in SIPP's locked part were too few to judge. Race and ethnicity are not an input of any model here.
- **Other groups.** For people born outside the US, XGBoost is clearly better (1.8% less error). At 16 to 20 it gave 29 in 100 a partner four to six years on, and 23 had one; it had 45 living with a parent, and 50 did. The version before was a little closer at that age.
- **Three years, not five.** SIPP follows nobody for longer. Four to six years ahead the new version was compared with the one before on 1,491 young adults of an older survey who are in neither fit. It makes 1.1% less error (0.5 to 1.7) on the 886 from the part of that survey that was drawn to mirror the country, and 1.3% more (0.5 to 2.1) on the 605 others, whom the survey took in on purpose: mostly from Black, Hispanic and poor families. Together there is no clear difference (`results/today_look.json`).
- **Nobody in these surveys was asked for a forecast of their own.** That comparison rests on the two earlier tests and on earlier versions.
- **Its odds hold level by level.** Over ten steps from 5 to 95 in 100 the largest miss was 4 points (25 said, 21 happened). Part of this is built in, because people are weighted to match the CPS: counted as they came, 54 in 100 were given a partner and 49 had one. Earning more an hour than three years before: 70 said, 71 happened. Two in three people leave SIPP before the fourth interview; one year ahead they were as easy to forecast as those who stayed.
- It learned with answers hidden at random, because people skip questions. With one in five left out it keeps its lead over the version before.
- Being happy most of the time is on the page and was in none of the three tests.

Figures: `results/today.json`, recomputed with separate code in `results/today_recount.json`. Anybody can work this test out again: the key to the locked files is published (`docs/run-again.md`).

### The test on young adults in the US, 26 December 2026

Until 27 December this was the closest test to the project's participants (`PROTOCOL.md`, log items 54 to 77). The children of the NLSY79 women were interviewed as young adults up to 2020. One family in five was locked away, and for everyone else every interview after 2014. They were opened once, after the code was frozen: 6,369 people aged 16 to 35, 13,683 forecasts from 2010, 2012 and 2014, two in three of them six years ahead and the rest four. The new version had also learned from the open part of this generation; the page's earlier version had not.

| On these interviews | New version | Page's earlier version |
|---|---|---|
| Error against their own forecast of a child within five years | 62% less (61 to 64) | 62% less (61 to 64) |
| Error against "same as today" | 49% less (48 to 50) | 49% less (48 to 50) |
| Error against XGBoost, as the rule set it up | 1.5% less (1.2 to 1.7) | 0.5% less (0.3 to 0.6) |
| 80% ranges held, overall (at 16 to 24, at 25 to 35) | 80.9% (81.0, 80.9) | 80.7% (80.8, 80.7) |

Both meet all four parts of the rule. What has to be said with it:

- **It is level with XGBoost, not ahead of it.** The rule's XGBoost for the new version turned out weak, probably because it was told the year of birth. One that learned from the same interviews without it is exactly level with the new version (0.0% difference, from 0.2% more to 0.2% less error; `results/young_further.json`).
- **The large model did not pass.** It reads a person's full history and was run on the same interviews afterwards. It made less error than their own forecast (63%), "same as today" (49%) and XGBoost (0.8%, 0.6 to 1.1). But its ranges held 82.4% over the seven amounts counted and 86.7% over the three the rule names, where 78 to 82% was allowed. They had been widened by 15%, by hand, for a generation nobody had been followed in yet; without that they would have held 79.9% and 82.6%. The page does not use this model. It made 2.8% less error than the page's earlier version and 2.7% less than the new one, without having learned from this generation, so a full history is worth something (`results/young_large.json`, `results/young_large_extra.json`).
- **The new version did no better than the earlier one overall.** Outcome by outcome its chances were off by 3.3 points on average, those of the earlier one by 2.8. It was closer on marriage and household income, further off on work, being in school and pay. It had taken the last three years as normal, which were slump years, and was told the year of birth, which made it too gloomy for people like the country (`results/nation_exam.json`, `results/born_exam.json`).
- **Whom the odds fit.** The surveys took in more Black, Hispanic and poor families than the country has, on purpose. In the part that mirrors the country the new version's chances were too gloomy and off by 4.7 points on average, those of the earlier one by 2.7. In the rest they were off by 3.4 and 4.5 (`results/young_parts.json`). In the representative part, 40.9% of women and 33.7% of men aged 25 to 34 were married in 2018, close to the Census (43 and 34% in 2022).
- A quarter of the forecasts are of families that were locked away completely. The earlier interviews of the others had helped to choose the new version.
- All are children of women who lived in the US in 1978. Children of later immigrants are missing, and the older ones among them were born to young mothers.
- The young adults were asked for a forecast of one thing only, children. When each answer is replaced by how often it came true for others, the lead over it falls from 62% to 19%.
- Both versions were too gloomy about work (73% and 76% given, 80% happened), and hourly pay came out about 12% higher than forecast. The questions about pay changed in 2016, but pay worked out from a year's earnings and hours rose too.

Figures: `results/young_exam.json`, `results/young_extra.json`.

### The version that stood on the page until 27 December

After the second test the version for young adults was fitted once more: on this generation's interviews up to 2020, with the last ten years as normal instead of three, and without the year of birth (log items 67 and 70 to 78). It took the page on 26 December because it did better than its predecessor on 1,491 young adults kept out of every fit (`results/look.json`), which is less than a test: it had learned from other people how these same years went. It is "the one before" in the third test, where it held up: three of the four parts met.

### The test on two older groups, 25 December 2026

Both models passed all four parts of the rule (log item 40). One family in five, 4,393 people, and every interview after 2016 (NLSY79) or 2017 (NLSY97) were set aside before any modelling. The people were opened once, after the code was frozen; the later interviews of everyone else have never been opened. The agent who kept the locked-away people has recomputed every main figure with their own code, and it agrees. A second reviewer tried to prove the result wrong and found no leak. But they found that XGBoost had not been given everything our models had, as the rules promise. That part was settled again on the same people, by a rule written down first and with our forecasts left as they were (items 49, 50, 53 and 58): both models still make less error, by about half a percent.

| On people never seen | Large model | Page's model |
|---|---|---|
| Error against people's own five-year forecasts | 39.9% less (37.4 to 42.0) | 41.1% less (38.7 to 43.4) |
| Error against "same as today", latest years | 36.1% less (35.0 to 37.3) | 33.6% less (32.3 to 35.0) |
| Error against XGBoost with the same information, latest years | 0.6% less (0.2 to 0.9) | 0.5% less (0.2 to 0.7) |
| 80% ranges held, overall (lowest to highest age group) | 80.0% (78.4 to 81.6%) | 79.3% (78.1 to 81.2%) |

Error is squared error; brackets hold the 95% interval. The latest years are forecasts made in 2012 to 2017 about 2018 to 2023, nearly all six years ahead. Own forecasts are of five kinds for the large model (a first marriage, being married, a child, school, working more than 20 hours a week) and three for the page's model (being married, a child, school). The first row rests on 10,596 forecasts by 1,685 people, the latest years on 2,948 people; 4,049 of the 4,393 are in at least one test.

The exam's own count for the large model's ranges was 79.4% (77.6 to 80.6%). It had counted 578 outcomes that met the end of a range exactly (nothing earned) as misses. Both counts pass.

Where it is weak:

- Most of the lead over people's own forecasts is about how sure they were, not about knowing them better. When each answer is replaced by how often such answers came true for others, which nobody could have known then, the lead falls to 9% for the large model (7 to 10) and 11% for the page's (9 to 13). People were even closer more often: in 53 of 100 forecasts than the large model, in 55 than the page's. They mostly gave a very low or a very high chance, and the models make less error because their misses are smaller.
- The lead over XGBoost is small, and of no practical use to one person. Looked at one by one, the large model led clearly on only 5 of 14 outcomes in the latest years. On self-rated health it may be a little worse. Against the average of twelve XGBoost fits it is level: 0.1% less error, from 0.2% more to 0.4% less (`results/after2.json`). So the lead holds against an ordinary XGBoost only. Against the XGBoost of the first run, which had less to go on, the leads were 1.2% and 0.3%. The page's model, which sees only the short form, makes 3.5% more error in the latest years than an XGBoost that reads the full history (2.8 to 4.2).
- As a plain yes or no the gain is small: in the latest years the large model was wrong 12.1% of the time, "same as today" 13.7% and XGBoost 12.2%. Most of the gain lies in the odds.
- From 2019 to 2023 the younger group earned more than forecast, even after inflation. For them the large model's ranges for yearly earnings held 73 to 75%, not 80%.
- People were asked for their own chances only about marriage, children, school and work, at ages 15 to 36, six in ten of them before 23. The one about work is put together from three stated chances; without it the large model makes 43% less error than they do (41 to 46). For pay, health and later life there is no forecast of their own to compare with.
- By mean absolute error, which rewards betting everything on the likelier side, "same as today" does better than the model on most yes/no outcomes. It does worse on every amount.

Every figure of this test is in `results/exam_report.json`, `results/part_c_again.json` (XGBoost with the same information) and `results/after_exam.json` (the recount) and `results/after2.json` (what was run beside it); what the exam printed is in `results/exam_printed.txt`.

## What is where

| Path | What |
|---|---|
| `PROTOCOL.md` | How it is judged, written before any modelling |
| `lives/panel.py` | The one shape every survey is turned into |
| `lives/soep.py`, `lives/yowie.py` | Loaders: German SOEP (tried on made-up data only, for a person to run by hand once DIW allows it); the retired first extract |
| `lives/pairs.py`, `lives/score.py` | Forecasting rows and scoring |
| `lives/bench.py` | The practice bench: open people only, a fifth of families kept for scoring, forecasts as of past years |
| `lives/run_trees.py`, `run_seq.py`, `blend.py` | The two members of the large model and how they are weighted |
| `lives/run_icl.py` | A third member that was tried and left out, because it added nothing |
| `lives/run_xgb.py` | The tuned XGBoost it has to beat |
| `lives/run_small.py` | The model behind the page |
| `lives/own.py`, `lives/exam.py`, `lives/after.py` | The test against people's own forecasts; the first exam; what was run after it |
| `lives/young.py` | The second exam, on young adults, and what was run after it |
| `lives/levels.py`, `lives/nation.py`, `lives/look.py` | Building the model that followed: which level to assume for the coming years, odds that fit the country's mix, and the look at young adults kept out of every fit |
| `lives/today.py`, `lives/open_today.py` | The third round: the model now on the page, its XGBoost, and the exam on young adults of today |
| `lives/sipp.py`, `lives/movers.py`, `lives/cps.py`, `lives/official_sipp.py` | SIPP and the CPS: loaders, weights that make up for the people a survey loses when they move, the keeper's extraction |
| `lives/nlsy79.py`, `lives/nlsy97.py`, `lives/nlsya.py`, `lives/official.py`, `lives/open_exam.py` | Loaders for the official files; the keeper's extraction and opening |
| `lives/model.py`, `lives/xgb.py`, `lives/small.py`, `lives/link.py` | The large model, the XGBoost it has to beat, the small in-page model, and how outcomes move together |
| `lives/seal.py`, `results/seal_manifest.json` | The sealed fifth of families and the latest years |
| `talk/` | The conversation, usable with any language model: `speak({facts, history, message, ask})` |
| `page/` | The page. `make_status.py` writes everything below the conversation from `texts.json` and the files in `results/` |
| `tests/` | `node --test tests/talk.test.mjs`, `pytest tests` |
| `keeper/`, `results/logs/` | The scripts of the agent who kept the sealed people, behind the figures worked out after the exams; the logs and fingerprints of the openings |
| `docs/` | Published markers, the questions in which people forecast their own lives, how to get SOEP, and how to fit it all again (`run-again.md`) |
| `lives/columns/`, `results/xgboost_settings.json`, `requirements.txt` | What that takes: which survey questions are used, the settings of the XGBoost opponents, the package versions |

## Connecting it to the study platform later

`talk/` has no dependencies and does not know about the page. Give `speak()` a function that takes a list of `{role, content}` turns and returns text, and it returns the checked reply. `futures.js` needs only `page/model.json`.

## Data

No person's record is in this repository or in the page. Sources: U.S. Census Bureau, Survey of Income and Program Participation, panels of 2014 to 2025, and Current Population Survey, Annual Social and Economic Supplement and monthly files of March 2014 to 2026. Bureau of Labor Statistics, U.S. Department of Labor, National Longitudinal Survey of Youth 1979 cohort, 1979-2022, its Child and Young Adult survey, 1986-2020, and 1997 cohort, 1997-2023, produced and distributed by the Center for Human Resource Research (CHRR), The Ohio State University. The files come from the surveys' own sites. A first draft used the NLSY79 extract in the R package `yowie` (D. Amaliah, D. Cook, E. Tanaka, K. Hyde and N. Tierney); nothing on the page rests on it now.
