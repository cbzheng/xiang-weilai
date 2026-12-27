# A hundred of you, five years on

A future self people can talk to, backed by a model fitted to people who were followed for decades. It speaks as a hundred likely futures with odds, never as one prophecy. It is for the participants of the Future U project, young adults in the US, and first for the project's team to judge. It stands alone: nothing in the rest of this repository uses it, and it changes nothing there.

## How it works

1. **The life model** (`lives/`) learns from long-running surveys how people's lives moved over about five years, and gives a chance for each yes/no outcome and a range for each amount.
2. **A small version** of it is exported as plain numbers and runs in the browser from a short form. Nothing typed there leaves the page for this step.
3. **A hundred futures** are drawn from it (`talk/futures.js`). Their counts equal the model's chances, so every statement can be counted.
4. **The voice** (`talk/voice.js`) is written by a language model that never writes a figure: it writes codes such as `[[work]]`, and the page prints "88 of us". Each draft is read by `talk/check.js` before anyone sees it. A draft with a hand-written figure, an invented event, a name nobody gave, or a promise is sent back; after two failures a short fixed answer is used. When a child is on the way, no odds are given on it and nobody raises a loss.
5. **Distress and death** are handled by fixed text in `talk/care.js`, before the language model is asked. It never gives a date or age of death.

## Where it stands

Two final tests are done, each on interviews nobody had looked at, by a rule written down first. Two earlier versions of the page's model passed as the rules were written: one took both tests, the other the second. The large model passed the first and not the second: its ranges were too wide for young adults. **The model on the page now was fitted again afterwards and has had no such test.** A reviewer tried to prove each result wrong, and the refit too; what they found is in the text below and in the log.

### The test on young adults in the US, 26 December 2026

The project's participants are young adults in the US, so this is the test that counts most (`PROTOCOL.md`, log items 54 to 77). The children of the NLSY79 women were interviewed as young adults up to 2020. One family in five was locked away, and for everyone else every interview after 2014. They were opened once, after the code was frozen: 6,369 people aged 16 to 35, 13,683 forecasts from 2010, 2012 and 2014, two in three of them six years ahead and the rest four. The new version had also learned from the open part of this generation; the page's earlier version had not.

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

### The model on the page now

It is the version for young adults, fitted once more after that test (log items 67 and 70 to 78). It has learned from 9,966 people of the NLSY79 (interviews to 2016), 6,996 of the NLSY97 (to 2017) and 6,522 children of the NLSY79 women (to 2020), 361,369 interviews in all. Four things changed. The children's interviews after 2014 are in. It takes the average of the last ten years as normal instead of three (two for a new child and for health). It is no longer told the year of birth. And one more year of school counts wherever it is certain. The surveys' own weights were tried and not taken. The rules for these choices were written before they were tried.

**It has not been tested on later years**, because this generation has not been interviewed since 2020. It took the page because it did better than the earlier version on young adults kept out of every fit, which was the condition set beforehand:

| 1,491 young adults kept out of every fit | Like the country (886) | The over-sampled rest (605) |
|---|---|---|
| Error against the earlier version | 1.5% less (1.0 to 2.0) | 1.2% less (0.8 to 1.8) |
| Chances off by, outcome by outcome (earlier version) | 2.9 points (3.3) | 2.5 points (3.2) |
| 80% ranges held | 79.7% | 80.6% |

That says less than a test would:

- It had learned from other people how these same years went, and the earlier version had not.
- Most of the gain is in household income and schooling. On being in school it is a little worse, on work, a partner, marriage, a child and a home there is no clear gain for people like the country.
- The choices had been made on interviews that include those of these 1,491 people. Made again without them, they come out the same (`results/choices_open.json`).
- For those like the country born in 1985 or later, the closest to today's young adults, its chances are off by 3.6 points.
- Work (76% given, 81% happened) and hourly pay (12% too low) came out higher than it said for people like the country, partly because it takes average years as normal and these were better ones. Partly it is the surveys' mix of people, which holds more poor families than the country does: for people like the country it leans low on household income (7%) and on owning a home (28 and 33%), for the rest high on both.
- Living with a parent, being happy and earning more than today were not part of either test. What was given and what happened is on the page (`results/look_more.json`).

Figures: `results/look.json`, `results/page_model.json`.

### The test on two older groups, 25 December 2026

Both models passed all four parts of the rule (log item 40). One family in five, 4,393 people, and every interview after 2016 (NLSY79) or 2017 (NLSY97) were set aside before any modelling. The people were opened once, after the code was frozen; the later interviews of everyone else are still locked, for the next test. The agent who kept the locked-away people has recomputed every main figure with their own code, and it agrees. A second reviewer tried to prove the result wrong and found no leak. But they found that XGBoost had not been given everything our models had, as the rules promise. That part was settled again on the same people, by a rule written down first and with our forecasts left as they were (items 49, 50, 53 and 58): both models still make less error, by about half a percent.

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
| `lives/levels.py`, `lives/nation.py`, `lives/look.py` | Building the page's model after that exam: which level to assume for the coming years, odds that fit the country's mix, and the look that decides whether it takes the page |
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

No person's record is in this repository or in the page. Source: Bureau of Labor Statistics, U.S. Department of Labor, National Longitudinal Survey of Youth 1979 cohort, 1979-2022, its Child and Young Adult survey, 1986-2020, and 1997 cohort, 1997-2023, produced and distributed by the Center for Human Resource Research (CHRR), The Ohio State University. The files come from the survey's own site. A first draft used the NLSY79 extract in the R package `yowie` (D. Amaliah, D. Cook, E. Tanaka, K. Hyde and N. Tierney); nothing on the page rests on it now.
