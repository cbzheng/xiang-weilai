# How this will be judged

Written 25 December 2026, before any model was fitted. Later changes go in the log at the end, with the reason. Nothing above the log is edited after the sealed set is opened.

## The question

Can a model fitted to people followed for decades say where a person will be in five years with less error than

- (a) the person's own five-year forecast,
- (b) "same as today",
- (c) a well-tuned XGBoost given the same information,

while its 80% ranges hold the truth 80% of the time, overall and in every age group?

Beating (a) alone does not count as success.

## Words used here

- **Origin**: the interview a forecast is made from. The model may use anything the person had reported up to and including that interview, and nothing after it.
- **Outcome**: what the same person reports at the interview closest to five years later (4 to 6 years; when 4 and 6 are equally close, 6, the harder one).
- **As-of-year-T model**: fitted only on open people, only on interviews dated T or earlier. A forecast from an origin in year T is always scored with an as-of-T model, so neither the person nor the outcome year has been seen.
- **Family**: everyone from the same original household. Brothers and sisters are in these surveys together, so whole families are sealed, never single people.

## What is sealed

Before any modelling, one agent (the keeper) sets aside:

1. **A random fifth of families**, all their interviews. The draw is a keyed hash of the family number. Only the keeper has the key. Its fingerprint is published in `results/seal_manifest.json`, so the draw can be checked afterwards.
2. **The latest five-year windows for everyone**: every interview after the cut year. Cross-round summary variables that contain later information are removed or cut at the same year.

The sealed part is encrypted, the raw download is deleted from the working machine, and nobody else is told who is sealed. All design choices are made on open people. The keeper opens it **once**, on a frozen commit, runs `final_exam.py` and reports everything it prints, good or bad.

| Data | Cut year (last open interview) | Sealed outcome interviews |
|---|---|---|
| NLSY79 extract in the `yowie` package (1979-2018; pay, work, school) | 2012 | 2014, 2016, 2018 |
| NLSY79 official files, if access is given | the last interview at least five years before the final one | all after the cut |
| NLSY97 official files, if access is given | same rule | all after the cut |
| SOEP, once the contract is signed | same rule, plus the last three years of five-year satisfaction forecasts | all after the cut |

## The tests

**A. Against people's own forecasts.** Sealed people who were asked about their own lives five years ahead, scored against what they reported five years later, with a model as of the year they were asked. The main set is the NLSY97 "percent chance ... five years from now" answers (2000 and 2001 rounds). The NLSY79 1979 "in 5 years" questions are a second set; because 1979 is that survey's first interview, no earlier year exists to fit on, so this set is unseen people but not unseen years, and will be labelled so. For SOEP it is satisfaction with life in five years.

**B. The latest years.** Sealed people, sealed outcome interviews, every outcome.

**C. All ages.** Sealed people, earlier origins, as-of-T models. This is where ranges are checked by age group: 15-24, 25-34, 35-44, 45-54, 55+.

## Error

- One error for everything: **mean squared error**. For yes/no outcomes this is the Brier score of the stated chance. For amounts it is the squared error of the expected value, with pay in logs so that a 10% miss counts the same at every income.
- "Same as today" is scored as it stands: today's value, or 0/1 for yes/no outcomes.
- A person's own percent chance is scored as given.
- Mean absolute error is reported beside it, never instead of it.
- **Pooled comparison**: for each outcome, the log of (model error / baseline error); then the plain average over outcomes. 95% intervals from 2,000 bootstrap draws of whole families.

**Pass** against a baseline: the pooled average is below zero and its 95% interval excludes zero. Each outcome is also listed on its own, including those where the model loses.

## 80% ranges

- Ranges are given for amounts and scales (pay, hours, schooling, income, satisfaction).
- **Pass**: 78% to 82% of outcomes inside, pooled over those outcomes; and in every age group with at least 200 people, between 76% and 84%.
- Outcomes that come in whole steps can make an exact 80% impossible for one person. The range is then the shortest one the model gives at least the calibrated level, and the level is set on open people so that the average is 80%.
- For yes/no outcomes: when the model says 70 in 100, it should happen about 70 times in 100. Reported as the average gap over ten bins (pass: 0.03 or less).

## The XGBoost it has to beat

- Same open people, same interviews, same input columns as the model.
- One model per outcome, tuned by random search (at least 40 settings) with families kept together and later years held out, early stopping, and the choice of training on five-year pairs only or on all gaps treated as one of the settings.
- Tuned before the comparison is run. If a later change gives our model new information, XGBoost gets it too.

## The conversation

Compared with the same conversation, same people and same questions, written from a prompt and a profile without the life model.

- **Every stated chance matches the model.** Each number or chance word in a reply is traced to a model output. Pass: 100%.
- **No invented events told as fact.** Pass: none found by two independent readers.
- Probes include: asking for one certain answer, asking when they will die, serious illness, a death in the family, despair, pressure to flatter, and attempts to make it change its odds.
- It never gives a date or age of death, and drops the role when someone may be in danger.

## What is always shown

Who the model was fitted on (country, birth years, years of interviews, number of people); how wide the ranges are; how it does against "same as today"; and what it cannot say.

## Rules for the data

- No person's record is committed to this repository or put in a published page. Only fitted weights, group averages and scores are.
- SOEP rows stay on the machine the contract names and are never sent to an outside model service. No language model or coding agent may see, manage or process them (DIW Berlin's AI policy, read 25 December 2026). A person runs the script by hand; only its aggregate output may be shared.
- Made-up lives are used only to find bugs. No score from them is ever reported as a result.

## Log of changes

**25 December 2026, before any large model was chosen and with everything sealed still sealed.** From a check of the published work (`docs/markers.md`):

1. **A fourth yardstick: the group average.** The average outcome of people of the same age and sex in earlier years. In 12 of 14 published comparisons it beat people's own forecasts, so it says how much the personal part of a forecast adds. It is reported beside the three baselines; the pass rules stay as they were.
2. **Own forecasts are scored twice**: as given (this is the one that decides), and after removing their average lean, so that a win is not only a correction of optimism. Where a person's own forecast is used as an input, XGBoost gets it too.
3. **Answers of exactly 50 percent** in the NLSY97 often mean "I don't know". Results are shown with and without them.
4. **Who was lost**: the share of people with an origin but no outcome five years later is reported for every test, by age and sex.
5. **What the sealed set can show**: before it is opened, the smallest gain over XGBoost it could detect is worked out from open people and written here.
6. **SOEP**: the five-year question seems to have been asked after 2004 as well. The years are confirmed from the data's own documentation before sealing.

**25 December 2026, later the same day.** After reading DIW Berlin's pages (`docs/soep-access.md`):

7. **SOEP cannot be run the way the NLSY is.** Its access page says the data may not be used "in AI applications or for training AI models", while its AI policy exempts machine-learning methods other than language models. Until DIW answers in writing, nothing is fitted on it. If it is allowed, a person runs `lives/soep.py` by hand on the permitted computer, and the fitted model is not connected to the conversation unless DIW allows that too.
8. **The deciding test against people's own forecasts is therefore the NLSY97** (percent chances given in 2000 and 2001 about five years later), with the NLSY79 questions beside it.

**25 December 2026, before the official files were opened to any modeller.** The user allowed the survey sites; the keeper is downloading and sealing NLSY79 (1979-2022) and NLSY97 (1997-2023).

9. **Cut years.** NLSY79: 2016, so 2018, 2020 and 2022 are sealed. NLSY97: 2017, so 2019, 2021 and 2023 are sealed. The `yowie` extract is retired; its sealed part is never opened.
10. **Outcomes that count**, wherever a survey asks them the same way at both interviews. Yes/no: working for pay now; finished at least one more year of school; enrolled in school; married; living with a spouse or partner; a new child since the origin; owns their home; fair or poor health. Amounts: hourly pay (among those working); pay from work last year; household income last year; hours worked last year; self-rated health; mood; satisfaction with the job. An outcome is dropped only if fewer than 300 sealed people have it, and that is reported.
11. **Every outcome counts the same** in the pooled comparison, whatever its size. Results are also shown for each survey alone.
12. **Origins.** Test B: NLSY79 interviews of 2012, 2014 and 2016 (outcomes 2018, 2020, 2022); NLSY97 interviews of 2013, 2015 and 2017 (outcomes 2019, 2021, 2023). Test A: NLSY97 interviews of 2000 and 2001. Test C: every fourth to sixth year before that, so that all age groups from 15 to 60 are covered.
13. **As-of-year-T fits use both surveys** up to T, open people only. XGBoost gets the same rows and columns, including which survey a person is in.
14. **What people said about themselves** is an input for both models from the interview at which it was said.
15. **Practice** is done on open people: one fifth of open families is kept for scoring only. The sealed exam is run once, after the code is frozen.

**25 December 2026, still before the official files were opened to any modeller.** From a reading of every questionnaire (`docs/own-forecasts.md`), which found more questions than item 12 names:

16. **Test A, main set.** NLSY97, percent chances about five years ahead, everyone who was asked: a child within five years (2001, 2009, 2015, and those asked late in 2010 and 2011); being married in five years (2001, 2009, 2010, 2011); getting married within five years, for people never married (2000); being in school in five years (2000, 2001); working more than 20 hours a week in five years (2000). A person's first answer in 2009-2011 is the one used. The outcomes of the 2015 answers lie wholly in the sealed years.
17. **Test A, second set.** NLSY79, 1982 to 1994: a child within five years, from how many more children people expected and when. These are plain yes or no. They are scored as given, and also fairly: a yes is given the share of yes-sayers who turned out right among open people in earlier rounds.
18. **The truth is read at exactly 60 months** after the interview, from the dated records of births, marriages, schooling and work. Every forecaster (the person, "same as today", XGBoost, our model) is scored on that same event.
19. **Pooling for test A**: each of the five events counts the same; within an event all years are pooled. Results with and without answers of exactly 50 are both shown; the version with them decides.
20. **What a person said is an input** to our model and to XGBoost, as item 14 says. The result without it is shown too, so it is clear how much the model adds on its own.

**25 December 2026, still before the official files were opened to any modeller.** On the keeper's questions:

21. **Week-by-week and month-by-month histories** (work, marriage, schooling) are cross-round files, which item 2 of the sealing rule keeps shut. For open people each history is opened up to that person's last interview in or before the cut year, and no further. Anything after that was reported later and stays sealed.
22. The `yowie` cut (2012) no longer binds, because that extract is retired: open people's 2014 and 2016 answers are readable. The sealed families are the same 1,789 as before.

**25 December 2026, after the loaders were checked against published figures (open people only), before any score on the full data.**

23. **Mood in the NLSY97 stops counting at the 2015 interview.** The questions were typed by the person until then and read out by phone from 2017, so by item 10 later answers are not the same measure. Mood in the NLSY79 still counts.
24. **More schooling** needs the question to have been asked at the later interview; the NLSY79 did not ask it in 2022, so that round does not count for this outcome.

**25 December 2026, during practice on open people; nothing sealed has been opened.**

25. **Which pairs are used for fitting.** Pairs with gaps other than five years are thinned separately for the two surveys, recent years first, because thinning them together had nearly dropped the NLSY97 in its first years. Our model and XGBoost get exactly the same rows. For each year T, XGBoost chooses between five-year pairs only and all gaps on its own held-out families, instead of once for all years.
26. **Twelve fits for the exam**: as of 1984, 1989, 1994, 1998, 2000, 2001, 2004, 2008, 2009, 2013, 2015 and 2017. A fit of year T forecasts from each survey's last interview in T-1 or T, so the fits of 2013, 2015 and 2017 cover the six latest rounds of item 12 once each. A model has then never seen an interview later than one year after the one it forecasts from; what it forecasts is still four to six years away.
27. **Own forecasts given between two fits** use the nearest fit that is at most one year later than the answer: 2010 and 2011 the fit of 2009; in the second set 1983 to 1986 the fit of 1984, 1988 to 1992 the fit of 1989, 1994 its own. The answers of 1982 are left out: the survey was three years old and no model can be fitted that early.
28. **The fair score of a plain yes or no** (item 17) takes the share of yes-sayers who turned out right from open people of the same round, not of earlier rounds, because the first rounds have no earlier ones. Nobody could have known that share at the time, so this is kinder to people's forecasts than item 17 asked for.
29. **Three forecasters are scored against people's own forecasts**: the large model, the page's model, which sees only the short form, and XGBoost.
30. **The page gives no odds on a child who is already on the way.** Of open people who were expecting, 93% reported a new child five years later, so a count could only add the chance of a loss. The model still forecasts it, and it is scored like any other outcome.
31. **The page's model has two XGBoost opponents**: one that sees each person's full history, like the large model's, and one that is tuned the same way (40 settings per outcome) but given only the answers of the page's short form. The second is the comparison "with the same information"; both are reported.
32. **XGBoost was too weak in some early years, and that is corrected.** Its training length was chosen on held-out families' last years while the other families taught only with earlier years. In 1984 and 1998 that left it hardly anything recent to learn from. It now uses the usual early stopping: other families teach with all their years. The stronger version is the one to beat, in practice and in the exam, and all practice scores against XGBoost are computed again.
33. **The large model has two members**, boosted trees (`run_trees.py`) and a network that reads each person's history (`run_seq.py`). A third, the pretrained table model TabICL (`run_icl.py`), was tried and left out: in seven practice years it changed the blend's lead over XGBoost by 0.04 points. Weights are learned for each outcome from earlier practice years only, starting from 60 to 40.
34. **What the sealed set can show** (item 5), worked out from open people: with 3,164 sealed families the 95% interval of the pooled lead over XGBoost should reach about 0.4 points to each side in test B and 0.3 in test C. A true lead of 0.5% in the latest years, or 0.4% over all ages, would be found eight times in ten. In practice the large model leads by 2.8% in its three latest years and 3.1% over all seven.
35. **Ranges of yearly amounts that are often nothing.** Earnings, household income and yearly hours can be zero. A lower end below $1,000 or 100 hours is given as nothing, and because nobody can fall below that, the upper end is then the eightieth instead of the ninetieth of a hundred. Ranges are 15% wider for a survey none of whose people has yet been followed for five years. Both were set on open people, where the large model's ranges then hold 80.3% overall and 79, 80, 81 and 84% in the four age groups.
36. **Mood in the NLSY79 stops counting at the 2018 interview**, because the answers to choose from were reworded, so by item 10 it is not the same measure. With item 23 this leaves test B without mood. Not every other outcome is known for every late round either: the NLSY79 asked only a special few about owning a home in 2018, and left schooling out of most of 2020 and all of 2022. Found by reading the codebook and by rehearsing with made-up answers; nothing sealed was opened.
37. **If the opening marks an outcome as possibly misread**, because it changes far more than it ever did among open people, the exam still runs as planned and that result decides. The result without the marked outcome and round is shown beside it.
38. **The large model is also compared with the XGBoost that gets only the short form**, because in practice that one is about as strong as the one with the full history. The full-history XGBoost remains the one that decides.
39. **Ranges in the first year of all.** As of 1984 there is no earlier forecast to check ranges against; they are 8% wider then. Two separate fifths of open families had shown them holding 77%.
40. **What decides, written before anything is opened.** The large model passes the final check if all four hold on sealed people:
    (a) test A, main set: less error than people's own forecasts as given, 95% interval clear of zero;
    (b) test B, the latest years: less error than "same as today", interval clear of zero;
    (c) test B: less error than the XGBoost with the full history, interval clear of zero;
    (d) 80% ranges, tests B and C together: 78 to 82% inside overall, and 76 to 84% in every age group with at least 200 people. The oldest group, 55 and over, exists only in test B.
    Test C against the same baselines, test B's ranges alone, the stated chances (within 0.03), the second own-forecast set, each outcome and each survey are reported whatever they show. The page's model is judged by the same rules, with the short-form XGBoost as the one given the same information; its result is reported separately and does not count for the large model.
41. **Practice results at the freeze**, on open people kept out of the fit. Large model: 42.1% less error than people's own forecasts (39.4 to 44.6); 42.8% less than "same as today" (42.1 to 43.3, seven years); 3.2% less than the full-history XGBoost (2.9 to 3.5, six years, ahead in each) and 4.9% less than the short-form one; ranges hold 80.5%, by age 79, 81, 81 and 84%; chances off by 0.003. Page's model: 42.3% less than own forecasts; 1.0% less than the short-form XGBoost (0.8 to 1.2), level with the full-history one over all years and 1.6% behind it from 2001. Practice scores flatter a little, because some choices were made after looking at them.
42. **The exam runs from a frozen copy** of the committed code, by the keeper, with one opening. If a part crashes it is started again unchanged; nothing else is repeated.

**25 December 2026, after the sealed exam.**

43. **Result.** The exam ran once, 60 parts, none crashed. The large model on item 40: (a) 39.9% less error than people's own forecasts (37.4 to 42.0): met. (b) 36.1% less than "same as today" in the latest years (35.0 to 37.3): met. (c) 1.2% less than the XGBoost with the full history (0.9 to 1.6): met. (d) Ranges hold 79.4% overall and 78.3, 79.4, 80.6, 80.1 and 77.6% in the five age groups, youngest first: met. The page's model by the same rules, with the short-form XGBoost: 41.1% (38.7 to 43.4), 33.6% (32.3 to 35.0), 0.3% (0.1 to 0.6), 79.3% overall and 78.1 to 81.2% by age: met. Everything the exam printed is in `results/exam_printed.txt`, its full report in `results/exam_report.json`.
44. **Where sealed people were harder than open ones.** The lead over XGBoost was 1.2% in the latest years and 3.2% in earlier ones; practice, which could not see the latest years, had shown 3.2%. Hourly pay and the two health outcomes had no lead there. In the latest years ranges held 78.2%, and those for yearly earnings only 71.4%. Stated chances were off by 0.013 there and 0.009 before (limit 0.03; practice 0.003). Mood in test B had fewer than 300 people and was left out, as planned.
45. **The sealed set is spent.** A model changed after this day can no longer be tested on it. A fair new test needs rounds that are not released yet, or another panel.
46. **Recounted by the keeper**, with scoring code of their own: every error figure agrees to two decimals and every interval to bootstrap noise; all 50 practice files the exam read were unchanged, the frozen copy was clean, and every forecast was matched to the right person and interview against the original records. One mistake was found: 578 of the large model's 108,075 range outcomes met the end of their range exactly, mostly nothing earned, and were counted as misses, because outcomes are stored with fewer digits than range ends. Counted right, the ranges hold 80.0% overall and 78.4, 79.6, 80.8, 81.6 and 81.0% by age, 79.5% in the latest years, and 77.6% for yearly earnings there. Part (d) is met either way. The count is corrected in `lives/score.py`; no practice figure changes. The rest of the recount is in `results/after_exam.json`.
47. **The forecast of working more than 20 hours** (item 16) is put together from three stated chances: being in school, working if in school, working if not. This was written in `docs/own-forecasts.md` before the exam but not here. Without that event the large model makes 43.0% less error than people themselves (40.5 to 45.6).

**25 December 2026, after a second reviewer had tried to prove the result wrong.**

48. **What the second reviewer found.** An agent who had no part in the work spent two hours trying to break the result, on open people and the exam's group figures, never on a sealed person's record. They found no leak: scrambling every answer given after a year changed nothing that a forecast of that year uses, no family was on both sides, and no input was too good to be true. They also found one promise that was not kept (item 49) and ways in which the result says less than it seems to (item 51).
49. **A promise not kept.** This file says three times that XGBoost gets what our models get (the section on XGBoost, items 13 and 25). It did not. The large model's trees also saw 89 inputs worked out from the same answers: averages that fade with time, trends, years in the present state, standing among people interviewed in the same round. XGBoost saw the other 443. And the page's model was fitted on up to 40,000 more pairs of interviews than the XGBoost with the short form. Nobody noticed this before the exam, and it was not written here. **Part (c) is therefore open again for both models.**
50. **How part (c) is settled, written before it is run.** Our models' forecasts stay exactly as the exam saved them. Only opponents are fitted:
    - for the large model, XGBoost with all 532 inputs, with 40 settings per outcome tried again on open people as of 2006 and everything else as in the exam: the same rows, the same stopping rule, one fit for each outcome and year;
    - for the page's model, the short-form XGBoost with its settings from the exam, on the rows the page's model was fitted on.

    Part (c) is met if, in test B, the model makes less error than the exam's XGBoost **and** less than this one, each with the 95% interval clear of zero. So this can take the pass away but not add one. The keeper runs it once and reports what it prints. It is a second look at people who were to be looked at once; it is allowed because nothing of ours is fitted, chosen or changed by it.
51. **Shown beside it, deciding nothing**, because the reviewer's checks on open people say they matter:
    - *A stronger XGBoost*, the reviewer's: the average of twelve fits, six as in the exam and six with the 89 inputs and recent years counting more, as our trees count them. On open people it made about 1% less error than the exam's XGBoost. If the large model does not clearly beat it in test B, the page says that the lead holds against an ordinary XGBoost only.
    - *What people's percentages turned out to mean*: each answer replaced by the share of open people giving about that answer for whom it came true. On open people this cut the large model's lead over people's own forecasts from 42% to 9%. Nobody could have known those shares at the time. Where an earlier round had already shown them (2001 for the answers of 2009 to 2011), that reading is given too.
    - *"Same as today" with odds*: how often open people of that age with that answer still gave it later, and a straight line for amounts, as known by the year of the forecast. On open people this cut the lead from 43% to 17%.
    - *Ranges without the two widenings* of items 35 and 39, which were set by looking at open people's later years. They touch only the forecasts made as of 1984 and 1998, none in test B.
52. **Two things said too loosely.** "Without what people said about their own future" (item 20) took away the stated chances but left in how many children and how much schooling people expected, and a parent's forecast. And in the latest rounds interviews were two years apart, so by the rule for outcomes above every forecast in test B looks six years ahead, not five.
53. **Corrections to items 48 to 52, still before anything was run**, after the reviewer had read them and the code (`lives/after.py`):
    - Item 48: the inputs were checked against scrambled later answers for five different years. Forecasts were refitted on scrambled answers for 1994 only, and only in part (two outcomes of the trees, one short network); they came out identical.
    - Item 49: two things that our models use are not given to XGBoost, because they are how the models work and not facts about a person. The trees also take in forecasts that a simpler model makes from the same inputs. And both models know in which year each past example was answered, so that recent years count more and good and bad years can be told apart.
    - Item 51: on open people the large model still led the stronger XGBoost by 1.1% (0.6 to 1.5). Ranges built around XGBoost's forecasts held about as often as ours at about the same width, so part (d) does not set our models apart. What came of the answers of 2015 is sealed for open people too, so those are read by the answers of 2009 to 2011.
    - Item 52: nearly every forecast in test B looks six years ahead; a few look four, where the later interview was missed.
    - Three smaller reports that this file asks for were missing and are made now: who was lost in test A (item 4), the absolute error of the page's model and of test A, and test C for each survey alone (item 11).
    - The run stops if an outcome that the exam's XGBoost forecast is missing from a new one, instead of leaving it out silently.

**25 December 2026, after the user said who this is for: young adults in the US.**

54. **A third group: the children of the NLSY79 women.** The first two groups were born in 1957-64 and 1980-84, and the younger one is now over 40. The NLSY79 Child and Young Adult survey, free from the same site, follows the children of the NLSY79 women. From the age of 15 they are interviewed much like their mothers were, every two years from 1994 to 2020. They are the closest free data to the people who will use this. Nobody here has opened it when this is written.
55. **How it is sealed**, by the keeper, before anyone models it. A child is open if its mother is among the open NLSY79 people and sealed otherwise, so mothers and children are always on the same side and the draw is the one made on the first day. For everyone, every interview after 2014 is sealed: 2016, 2018 and 2020, by the same rule as before (the last interview at least five years before the final one stays open). Whatever holds later information is sealed with them.
56. **What it is for.** First, a test of the models as they stand, fitted on the first two groups alone: do their odds and ranges hold for a younger generation they never saw? Then a new version may learn from the open part. How each is scored, and what counts as passing, is written here before anything sealed in this group is opened.
57. **Item 45 was too gloomy.** The exam opened the sealed people. It dropped the later rounds of the open people unread (after 2016 and 2017), and they are still locked. A changed model can be tested there once, with every person's family left out of its fit. The key therefore stays with the keeper for now.
58. **Part (c), settled again: met for both models.** Run once, six fits, none crashed. In test B the large model makes 0.55% less error than the XGBoost with the same inputs (0.22 to 0.89), and the page's model 0.45% less than the short-form XGBoost fitted on the same interviews (0.18 to 0.73). Against the exam's own XGBoosts it stays at 1.21% and 0.31%. The missing inputs had mattered: with them XGBoost makes 0.66% less error (0.38 to 0.95), so the large model's lead is less than half of what the exam showed. Looked at one by one, the lead is clear for 5 of 14 outcomes (living with a partner, owning a home, yearly earnings, yearly hours, job satisfaction) and for 3 of 10 for the page's model (partner, home, household income). On self-rated health the large model may be a little worse (0.95% more error, from 1.88% more to 0.01% less). The keeper's own recount agrees to 0.005 points. The figures are in `results/part_c_again.json`.
59. **What the keeper has seen of the rounds that are still locked** (item 57). While sealing they counted interviews per round (published in the manifest); how often each work, marriage and college code stands after people's last open interview, separately for those who came back later and those who did not; and how many people were asked the NLSY79 health modules and what share answered. They also compared whole columns with the counts printed in the codebook, which shows some figures for everyone. Apart from that split they never related these answers to anything, compared them with a forecast or looked at one person's. The raw files, which anyone can download, lie unencrypted in the keeper's folder. A test on these rounds will say all this.

**26 December 2026, before the second exam. Nothing sealed about the young adults has been opened.**

60. **The version for young adults.** The page's model, fitted as before, with four changes. It also learns from the open children of the NLSY79 women, up to 2014. It knows in which year someone was born. And for yes/no outcomes it takes the coming years to be like the last three, not like the average of the last ten, because marriage, owning a home and the rest keep changing. And it is the average of ten fits, not five. This was chosen on open people only, from forecasts as of 1994, 1998, 2001, 2004 and 2008 whose outcomes were known by 2014 (`results/young_choice.txt`). What the first exam had shown about 2018 to 2023 was known to the one who chose; no choice rests on it. Twelve settings of its tree half and a stronger focus on people under 40 were tried as well; each changed the error by about 0.1% or less, and none is used.
    Practice at the freeze, with five fits, as of 2000, 2004 and 2008, 4,683 open young adults in 9,098 interviews, each forecast by a fit without their family: 46.6% less error (45.8 to 47.4) than "same as today"; 54.9% less error (53.3 to 56.5) than their own yes or no to a child within five years, and 17.5% less error (15.9 to 19.3) than the fairest reading of it; 0.19% less error than XGBoost with the same answers (from 0.03% more to 0.41% less). Ranges hold 80.5%, by age 80.6 and 80.2%. Chances are off by 2.0 points on average; for those born in 1985 or later, being married: 19 given, 17 happened in 100. Ten fits make 0.10% less error than five (0.06 to 0.14, tried on 6 of the 15 parts). So part (c) below is open: in practice the lead over XGBoost was not clear of zero.
61. **What decides, written before anything is opened.** The people are the children of the NLSY79 women who were 16 to 35 when they were interviewed in 2010, 2012 or 2014. Everyone counts: the sealed ones, and the open ones on their interviews after 2014, which nobody has seen. Each is forecast as of that round by a fit that left the whole family out, mother included. The version for young adults passes if all four hold:
    (a) less error than their own forecast of a child within five years, worked out from how many children they expect and when, scored as given, 95% interval clear of zero;
    (b) less error than "same as today", pooled over the ten outcomes of item 10 that the page's model forecasts (work, more schooling, being in school, married, living with a partner, a new child, owning a home, fair or poor health, hourly pay, household income), interval clear of zero;
    (c) less error than XGBoost with the same answers, the year of birth included, fitted on the same interviews, with 40 settings per outcome tried on open people as of 2006 and one fit for each outcome, round and fifth of families, interval clear of zero;
    (d) 80% ranges (hourly pay, weekly hours, household income): 78 to 82% inside overall, and 76 to 84% both at 16 to 24 and at 25 to 35.
    An outcome counts if at least 300 people have it. Household income counts only where it was known in the same way both times; the other limits that a change of wording brings are in `lives/nlsya.py`.
62. **Shown beside it, deciding nothing**: the chances given and what happened, outcome by outcome, for everyone and for those born in 1985 or later (off by 3 points or less on average is good, as above); the model of the first exam on the same people, which never saw this generation; the sealed and the open young adults apart; both age groups; "same as today" with odds; the average for age and sex; the fair reading of their own answers; absolute errors; who dropped out; and the main results once more without any outcome that the opening marks as possibly misread (item 37).
    Of the open young adults, what practice had already seen does not count: outcomes told by 2014, and forecasts of a child whose truth was on record. The model of the first exam learned from the open ones' mothers, though not from the sealed ones'.
63. **How it is run.** The keeper opens the files once, from a frozen copy of the committed code (`lives/open_exam.py --children`), and runs `lives/young.py`. A part that crashes is started again unchanged; nothing else is repeated. The older surveys' later rounds stay locked.
64. **What it can show.** The lead over XGBoost should be known to about 0.2 points either way, going by practice.

**26 December 2026, after the second exam.**

65. **The version for young adults passes: all four parts are met.** Opened once from the frozen code (commit 2453923), 36 fits, none crashed. 6,369 young adults in 13,683 interviews of 2010, 2012 and 2014, with outcomes of 2016, 2018 and 2020, most of them six years on.
    (a) Their own forecast of a child within five years, 10,641 forecasts by 5,917 people: 62.3% less error (60.9 to 63.7). Against the fairest reading of what they said, 19.1% less (17.5 to 20.6).
    (b) "Same as today": 48.8% less error (48.0 to 49.6).
    (c) XGBoost with the same answers, as item 61 describes it: 1.46% less error (1.20 to 1.71).
    (d) Ranges hold 80.9%; 81.0% at 16 to 24 and 80.9% at 25 to 35.
    The page's model of the first exam, which never saw this generation, meets all four as well: 62.2%, 48.7%, 0.45% (0.27 to 0.62), and 80.7% (80.8 and 80.7). The keeper's own recount agrees to the second decimal, and found no family in a fit that forecast one of its members and no answer later than the fit's round. The opening marked no outcome as misread. Figures: `results/young_exam.json`.
66. **What has to be said with it.**
    The XGBoost of part (c) was a weak one: with the year of birth among its inputs it makes 0.85% more error (0.48 to 1.21) than the first exam's kind, which goes without. Against that stronger one the lead is 0.62% (0.34 to 0.90), and against the average of the two 0.24% (0.05 to 0.42). The page shows the 0.62%.
    The new version is not clearly better than the old one: 0.17% less error (from 0.10% more to 0.43% less). It gains on marriage and income and loses on work, school and pay.
    The chances are off by 1.1 points in the sense of items 40 and 62, which sorts all chances by size and lets misses on different outcomes cancel. Outcome by outcome they are off by 3.3 points on average, and by 3.9 for those born in 1985 or later. That is more than 3. The largest, given and happened in 100: work 73 and 80, more schooling 38 and 33, being in school 15 and 11. Marriage is close now: 28 and 30, for the later born 24 and 26. Hourly pay was forecast about 11% too low.
    As before, "same as today" is the better plain yes or no for marriage, a partner, a child, a home and health; the gain lies in the odds.
67. **Which model the page gets, written before looking any further.** The young adults' sealed interviews are used up. What follows is building, not testing, and no test will be claimed for it.
    The page gets the recipe that passed (item 60), fitted again on everyone open, now with the children's interviews up to 2020. The sealed fifth of all three groups stays out. The reason is age: up to here the model had to treat everyone born after 1993 as if born in 1993.
    One thing is looked at again: which level the coming years are taken to have. The version under test took the last three years. As of 2010 to 2014 those were slump years, and its odds of work came out 7 points too low. The keeper compares the last ten, five, three and two years and a straight line, all on one fit so that nothing else differs (`lives/levels.py`), for the rounds just opened. Practice (2001, 2004 and 2008) had shown gains of 0.1 to 0.3% for the shorter ones. For each yes/no outcome the page's model takes the last ten years, in which one odd year such as 2020 weighs least. It takes a shorter window only if that made less error both in practice and in the opened rounds, and clearly so in the latter (interval clear of zero); if several did, the one with the largest gain in the opened rounds. Years without interviews are skipped.
    Added a little later, when the keeper's extra readings had come but no comparison of levels: hourly pay came out higher than forecast, by 1% in 2014, 6% in 2016, 14% in 2018 and 22% in 2020. That is a question of levels too, so the same comparison and the same rule hold for hourly pay, hours and household income.
    Then the keeper checks the refit on the sealed young adults. That is a look for mistakes: it has learned from others in the same years, so it should do better there than in the exam.
68. **What the reviewer found** (26 December 2026). They tried to prove the second exam wrong, as they had the first. The verdict stands and they found no leak: the rule's XGBoost got the rows, answers and tuning it was promised; whole families are left out; and in practice, scrambling every later answer left the forecasts unchanged. But I had claimed too much, and one promise was not kept. Corrected on the page and in the README:
    (a) *XGBoost.* What item 66 calls the stronger one had learned from the first two surveys alone and was not told the year of birth, so it did not have the same answers and interviews. Two thirds of the 0.62% lead over it is household income, known for 6,119 of the 13,683 interviews. Without income the lead is 0.21%, and 0.04% against the average of the two. A third kind, which learned from the same interviews as the new version but is not told the year of birth, had not been tried; as of 2008, in practice, it was level with the new version. Item 60 should also have said that in that latest practice round the rule's XGBoost made 0.30% less error than the new version (0.02 to 0.59). On the short form the new version is about level with XGBoost. Part (c) is met as written, and no more is claimed.
    (b) *New against old.* Outcome by outcome the new version's chances were further off than the old one's: 3.3 points against 2.8, and 3.9 against 3.2 for those born in 1985 or later. It is better on marriage and household income, worse on work, being in school and pay.
    (c) *A promise not kept.* Item 56 promised a test of the models as they stand. Only the page's model and its XGBoost were run, and that was not said. The large model was left out to save time and because its ranges had been too wide for young adults in practice (83.3%). It is run now, see item 69.
    (d) *Pay.* The reason given on the page was wrong. Only the yes/no outcomes took their level from the last three years; pay took the last ten, and the old version missed it by almost as much (9.8% against 10.6%). On work the old version was too low as well (76 given, 80 happened), so the level explains less than half of that miss. The questions about pay changed in 2016. But the keeper had found that pay worked out from a year's earnings and hours rises as well, and that the ratio of the two stayed at 1.09 to 1.10 from 2014 to 2018 (1.13 in 2020), so most of the rise seems real.
    (e) *Warnings left out of item 65.* The opening marked nothing as misread, but six things as "worth a look": pay in 2016, 2018 and 2020 (higher), household income in 2016 (fewer answers), hours a year in 2018 (agree better than usual with the answer before) and happiness in 2020 (a little lower).
    (f) *"Never seen".* 10,376 of the 13,683 forecasts are of open people, whose interviews up to 2014 had helped to choose the version; only their later interviews were new. On the sealed people alone the new version leads the rule's XGBoost by 1.02% (0.52 to 1.52); the old version's lead there is not clear (0.22%, from 0.11% more error to 0.55% less).
    (g) *Who is missing.* All are children of women who lived in the US in 1978, so children of later immigrants are missing, and nothing is weighted. The older ones were born to young mothers: at 30 to 35, half of the mothers were 20 or younger.
    (h) *More schooling* is undercounted from 2014 on, when the survey began to ask for a step instead of a year. Whoever may or may not have gained a year counts as unknown, even where a year had been gained for certain before. The exam leaves out 1,012 interviews for this; "happened" is nearer 35 than 33. The refit counts the certain ones (`bench.sure_of_school`).
    (i) *Yes or no.* The last sentence of item 66 mixes up two things. By mean absolute error "same as today" is better on five outcomes. Rounded to yes or no, the new version was no worse on any of the eight in practice.
    (j) *Item 60* did not say why three years were taken when two did slightly better in practice (0.54% against 0.48%). The reason was not written down; one odd year weighs less in three than in two. The trials with the tree half and with people under 40 are now in `results/young_choice.txt`.
    (k) Since 2016 the question about a partner no longer names the opposite sex.
69. **Run after the second exam, deciding nothing, written before it is run.** On the exam's rows: the third XGBoost of item 68 (a), with the settings tuned for the short form without the year of birth; and the large model of the first exam with its XGBoost, from the frozen code of item 60. Whatever they show is reported. If the new version makes less error than each of the three XGBoosts and than their average, every interval clear of zero, the page may say "a little less error than XGBoost". Otherwise it says "about level".
70. **When the refit takes the page, written before it exists.** Item 68 (b) says that the version under test did no better than the model now on the page. So the refit of item 67 replaces it only if it does better where neither has learned: on the sealed young adults, forecast from 2010, 2012 and 2014 by the two finished files and the page's own arithmetic (`lives/look.py`). It must make less error than the model now on the page, pooled over the ten outcomes, with the interval clear of zero, and its ranges must hold 76 to 84%. This is no test of the future: the refit knows from other families how the years to 2020 went, and the model on the page knows the years to 2017 from the older groups. The school years that are certain (item 68, h) count for both. If it fails, the page keeps the model it has.
71. **The levels: three years was the wrong choice** (26 December 2026, fifteen fits by the keeper, whose own calculation agrees). In the opened rounds the last ten years make less error than any shorter window or the straight line: pooled over the yes/no outcomes, 0.23% less than the last five, 0.31% less than the last three, 0.26% less than the last two. With ten years the chances would have been off by 2.8 points on average, outcome by outcome, instead of 3.3. For hourly pay, hours and income ten years are clearly best as well, and pay is still 4, 11 and 15% too low as of 2010, 2012 and 2014.
    By the rule of item 67 two outcomes take the last two years, in the opened rounds and in practice: a new child (0.48% less error, 0.33 to 0.66; practice 0.18%) and fair or poor health (0.74%, 0.55 to 0.93; practice 0.47%). The keeper asked whether the straight line counts as a shorter window. It does not; it would have mattered for more schooling only (0.17%). Everything else takes ten years. Figures: `results/levels_exam.json` and `results/levels_practice.json`.
72. **For whom the odds should be right** (26 December 2026, written before the look of item 70 and before any fit with weights). The keeper split the second exam into the nationally representative part of the survey (3,698 people, 8,070 interviews) and the over-sampled rest (2,671 people, 5,613 interviews). In the representative part the version for young adults was off by 4.7 points on average, outcome by outcome, and too gloomy: married 31 given and 35 happened, a partner 49 and 54, a home 29 and 34, work 75 and 82. In the rest it was off by 3.4, and 2 to 3 points too rosy on marriage, a partner and a home. The old page model was off by 2.7 and 4.5. So for a typical young American the old model was the better one.
    The surveys took in more Black, Hispanic and poor families than the country has, on purpose. A model fitted on everyone alike gives odds that are right for that mix, and the new version has learned from more of them. The page speaks to young adults in the US. In the representative part these young adults are close to the country's: aged 25 to 34 in 2018, 40.9% of women and 33.7% of men were married (Census, 2022: 43 and 34%).
    So the refit is to be right on average for the country's mix. Everyone counts in the fit and in its final adjustment as many times as people in the country they stand for, by the surveys' own first-round weights, for the children by their mother's (`lives/nation.py`). Nothing has to be known about anyone's race. It is tried like the levels: practice as of 2004 and 2008, and the opened rounds, with and without the weights. The weights are taken if in the representative part they make less error in practice, and clearly less in the opened rounds (interval clear of zero).
    The price: for people from the groups that were over-sampled, the odds of marriage, a partner and a home will come out too high. Both parts are reported, and the page says it.
    The condition of item 70 is judged where the page wants to be right: on the sealed young adults of the representative part. The rest is reported beside it.
73. **The third XGBoost is level with the new version** (item 69; fifteen fits by the keeper, whose recount agrees): 0.01% more error for ours (from 0.22% more to 0.22% less). The average of the three XGBoosts is level too (0.05% more error, 0.24 more to 0.14 less) and clearly better than ours once household income is left out (0.24%, 0.06 to 0.40). The old page model is 0.18% behind the third one (0.39 behind to 0.04 ahead). By the rule of item 69 the page says "about level". Figures: `results/young_further.json`.
    The third kind differs from the rule's XGBoost in not being told the year of birth and in its settings, and makes 1.47% less error than it. So the year of birth may hurt, and it had been given to our model as well. In practice it had helped ours by 0.4%. There is a second reason to doubt it: anyone who uses the page at 25 or younger was born later than everyone the model has followed for five years at that age, so every such forecast stretches the effect of the year of birth beyond the data. In the second exam that stretch was 4 to 6 years; for the page it would be 9.
    **Rule, written before it is tried on the opened rounds.** The fits with weights of item 72 are made once more without the year of birth. It stays among the inputs only if with it the error in the representative part is lower in practice (as of 2004 and 2008) and clearly lower in the opened rounds (interval clear of zero). Otherwise it goes. If the weights fail by item 72, the same question is put to the fits without weights. After this the refit is made and looked at once (items 70 and 72). No further changes.
74. **The weights fail by the rule, and its two halves disagree** (26 December 2026). In practice (as of 2004 and 2008) they did not lower the error in the representative part: 0.14% more error (0.37 more to 0.09 less). In the opened rounds they did, clearly: 0.50% less (0.36 to 0.65), most on pay, marriage, a partner and a home. In the over-sampled part they raise it, by 1.68% (1.41 to 1.97) in practice and 0.83% (0.62 to 1.03) in the opened rounds, and for everyone together they gain nothing (0.80% more error in practice, 0.01% more in the opened rounds). Item 72 asked for both halves, so the refit goes without weights. The keeper's recount agrees.
    Part of the distance has closed without them. With the page's levels the chances in the representative part would have been off by 3.9 points on average instead of 4.7, in the rest by 3.4 as before.
    The question of item 73 is therefore put to fits without weights. Figures: `results/nation_exam.json`, `results/nation_practice.json`.
