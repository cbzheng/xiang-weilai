# Questions that ask people to forecast their own lives

Read on 25 December 2026 from the questionnaires, guides and open codebooks of two US surveys: NLSY97 (born 1980-84) and NLSY79 (born 1957-64). No person's answers were opened. The documentation gives no count of answers per question, so "people" below means everyone interviewed that year. The full list, with exact wording, is `own_items.csv` in the open data folder of the working machine: 287 rows, marked 1 for the main test, 2 for a second set, 3 for background and 4 for what cannot be used.

## In short

1. **There is more to test than the two rounds in the plan.** Besides 2000 and 2001, NLSY97 asked everyone for the percent chance of a child within five years in 2009, 2015 and 2019, of being married in five years in 2009, and of working more than 20 hours a week in five years in 2019.
2. **2009 and 2015 make the fairest test.** Everyone was asked, the answer is a percent chance, and by then the survey holds five-year stretches of its own people's lives to learn from. In 2000 and 2001 such stretches exist only in the older survey.
3. **The largest set is in NLSY79.** In nine rounds from 1982 to 1994, people said how many more children they expect and how soon the next one will come. That gives up to 97,000 forecasts, each a plain yes or no to "a child within five years".
4. **The truth is dated.** Births, marriages and college are recorded by month, work by week. So it can be read at exactly five years, even for someone who missed an interview and came back.
5. **After age 50, two questions are usable**: when people expect to start Social Security, and their chance of working full time after 62.
6. **Nobody was asked what they would earn, how many hours they would work or how healthy they would be in five years.**

One published result that is not in `markers.md`, found through PubMed. Of 4,556 people aged 16 to 18 without children in 2000, 35% gave a 0% chance of a pregnancy within five years, 37% said 1 to 49, 18% said exactly 50 and 10% said more. By 2005, 30.5% had a child. With background allowed for, those who said 1 to 49 were no more likely to have one than those who said 0. Those who said 50 or more were ([Smith 2018](https://doi.org/10.1177/0192513x16684894)).

## NLSY97

"Percent" means the stated chance is used as given.

| What they forecast | Question, year (ages) | People | Their answer as a forecast | "Same as today" | Where the truth is |
|---|---|---|---|---|---|
| **First choice** | | | | | |
| A child within five years | `YFER-4861` 2009 (24-30), 2015 (30-36) | 7,559; 7,103 | percent | no | birth dates, `CV_CHILD_BIRTH_MONTH.01` and up |
| Married in five years | `YMAR-620B` 2009 (24-30) | 7,559 | percent | married today | `MAR_STATUS` in that month |
| The same two, asked later of people missed in 2009 | `YFER-4861`, `YMAR-620B` 2010, 2011 | not given | percent | no; married today | the same records |
| Married in five years; a child within five years | `YEXP-4750A`, `YEXP-5400` 2001 (16-22) | about 3,940, two of four random groups | percent | married today; no | the same records |
| In school in five years | `YEXP-4500` 2000 (15-21), 2001 (16-22) | 8,080; about 1,970, one random group | percent | in school today | `CV_ENROLLSTAT` 2005, 2006 |
| Working more than 20 hours a week in five years | `YEXP-4500`, `-4600`, `-4700` 2000 | 8,080 | chance of school × chance of work if in school, plus chance of no school × chance of work if not | over 20 hours today | `EMP_HOURS` in that week |
| Getting married within five years | `YEXP-4750` 2000 | 8,080, less those already married | percent | no | `CVC_FIRST_MARRY_MONTH` |
| **Second set** | | | | | |
| Arrested within five years | `YEXP-5300` 2000 | 8,080 | percent | no | `ARREST_STATUS` by month |
| Pregnant, or getting someone pregnant, within five years | `YEXP-4900`, `YEXP-5000` 2000 | 8,080 | percent | no | births 9 to 69 months later |
| Working more than 20 hours; a child | `YEMP-EXP2`, `YFER-4861` 2019 (34-40) | 6,947 | percent | over 20 hours today; no | 2023 interview, only four years on |
| Married; working; next child, as yes or no | `YMAR-624C`; `YEMP-120010`; `YFER-5300B`, `-5300C`, `-5300C1` 2001 | about 1,970 each | yes = 1, no = 0; next child in 5 years or less = 1 | married today; working today; no | `MAR_STATUS`, `EMP_STATUS`, birth dates |
| By their 20th birthday: a diploma, jail, a baby | `YEXP-1500`, `-1600`, `-1800` 1997 (15-18) | 3,565 | percent | has a diploma today; no; no | dated, 2 to 5 years on |
| Background: back in jail within five years | `YSAQ-548` 2008-2015, `YSAQF-548` 2017 | few, all just released | percent | no | `INCARC_STATUS` by month |

Variable numbers: 2000, R5156200 to R5157100. 2001, R6884300, R6884500, R6884600, group in R7089200. 2009, T4278200 (married), T4356900 (child). 2010, T5915500, T5999600. 2011, T7340600, T7419900. 2015, U0863600. 2019, U4112200 (work), U4247900 (child).

## NLSY79

| What they forecast | Question, year (ages) | People | Their answer as a forecast | "Same as today" | Where the truth is |
|---|---|---|---|---|---|
| **First choice** | | | | | |
| A child within five years | how many (more) children, and months or years to the next: 1982, 83, 84, 85, 86, 88, 90, 92, 94 (17-25 rising to 29-37) | 12,123 in 1982, 8,891 in 1994 | none = 0; next in 5 years or less = 1; later = 0 | no | birth dates, `C1DOB`, `C2DOB` and so on |
| **Second set** | | | | | |
| The same | 1979 (14-22), 1996, 1998, 2000 (31-44) | 12,686; 8,636; 8,399; 8,033 | the same | no | the same |
| In school; working, in five years | `EXP-9`, `EXP-10` 1979 | 12,686 | yes = 1, no = 0 | in school today; working today | 1984 interview |
| Married in five years | `EXP-7` 1979 | never married only, roughly 11,000 | yes = 1, no = 0 | no | 1984 interview |
| Drawing Social Security by 2022 | `RETIRE_FIN_SS3`, `RETIRE_FIN_SS4` 2018 | aged 58 and over and not drawing it yet; not given | expected starting age reached by then = 1, else 0 | no | `RETINCR-SOCSEC-1` 2022, four years on |
| Working full time after 62 | `RETIRE_EXP_P2_E1` 2014, 2016 | those aged 56-58; perhaps 2,000 a round, my estimate | percent | full time today | weekly hours at the first interview after the 62nd birthday |
| Background: how much longer in this job | `CPS-51` 1980, 81, 82 | working 20 hours or more; not given | up to 2 years = gone after three; 6 years or more = still there after six | still there | dates with that employer |

Names of the child questions. 1979: `FER-3`, `FER-4_M`, `FER-4_Y`. 1982-88, women: `FFER-3`, `FFER-4_M`, `FFER-4_Y` (`FER-4_Y` in 1988). Men: `MFER-3`, `MFER-4_M`, `MFER-4_Y` in 1982, then `MFER-7`, `MFER-8_M`, `MFER-8_Y`. 1990: the same names, in months only. 1992: `FER-3`, `FFER-4_M`, in months only. From 1994: `Q9-61A`, `B`, `CA`, `CB` for people with children, `Q9-61D`, `E`, `FA`, `FB` for the others.

## Traps

1. **Exactly 50** often means "I don't know". In 1997, 2000 and 2001 people were told they could say 46 or 52. In 2009, 2015 and 2019 they were not. Show results with and without the 50s.
2. **A plain yes is easy to beat.** It becomes 1, so a wrong yes costs as much as an answer can. The fairer score gives a yes the share of yes-sayers who turned out right, learned from open people. Report the share right as well, and let the percent chances decide. In 2001 one group gave both kinds of answer about marriage and children, which shows how much this matters.
3. **"Getting married" is not "being married".** `YEXP-4750` (2000) asks about getting married and also went to married people: leave them out. `YEXP-4750A` (2001) and `YMAR-620B` (2009) ask about being married, so a divorce counts. The codebook title of the 2001 question says "get".
4. **"More" children** means births after the interview. A child already on the way counts in the answer, so the model must be told who is expecting.
5. **"In 5 years" sits on the line.** Count it as yes, and show the result without those answers.
6. **Skipped can be an answer.** Someone who expects no more children is not asked when: that is a 0. Someone who says 0 for work after 62 is not asked about 65: also a 0. Someone who expects a child but cannot say when has given no forecast.
7. **Who was asked.** In 2001 people were split at random into four groups (`SYMBOL!TXGROUP`) with different questions, and the fourth got none. In 2010 and 2011 only people missed earlier were asked. Keep each person's first answer.
8. **Printed but not asked.** `YFER-4861` also stands in the 2013, 2017 and 2021 questionnaires, where a check skips it.
9. **Questionnaire and codebook disagree** on who was asked, so count the answers first. `YEMP-EXP2` 2019: everyone, or only people who had talked with others about work issues. `FFER-3` 1988: all women, or only those pregnant since the last interview. `YFER-4861` 2011: people who missed 2009 or 2010, or who missed both. A likely slip: in 2008-2012 the printed form asks the expected retirement age (`RETIRE_EXP_P2_3A`) only of people who already call themselves retired.
10. **Wishes are not forecasts.** `EXP-8` asks at what age people would like to marry, `EXP-1` what they would like to be doing at 35, and `Q10-73` whether they would like to marry, although the codebook calls that one "likelihood".
11. **Reversed wording.** From 2006 to 2012 the retirement question is the chance of *not* working at 62, 65 and 67. From 2014 it is the chance of working full time.
12. **People who are gone.** NLSY79 dropped 1,079 soldiers after 1984 and 1,643 others after 1990, so roughly 7,600 of the 97,000 child forecasts have no outcome. Others missed interviews: NLSY97 had 8,080 people in 2000 and 7,338 in 2005.
13. **The pandemic.** The 2019 interviews ran from September 2019 to July 2020, so some answers came after it began.
14. **Things people leave out.** Pregnancies that did not end in a birth, and arrests, are under-reported, so the recorded truth is too low.
15. **Codes.** -1 refused, -2 don't know, -4 not asked, -5 not interviewed. In the monthly records -4 means no interview covers that month. 995 means never. `EMP_STATUS` 6 is military service and counts as working.

## What cannot be tested

- **Pay, hours, income and health in five years**: not asked. The chance that health will limit work (from 2014) looks ten years ahead, too far to check yet.
- **Satisfaction**: in 2009 people placed themselves on a ladder from 0 to 10, today and in five years (`YTEL-70`, `YTEL-72`). The ladder was never asked again.
- **Getting drunk, or being the victim of a violent crime** (2000): no later question covers the same years.
- **Living to 75, or dying within a year**: this project gives no forecast of death.
- **Five-year questions asked in 2021 and 2023**: too early.
- **Ages 45 to 52**: the child questions have almost no yes left, and retirement is still too far off.

## What this suggests for the plan

1. Make 2000, 2001, 2009 (with its late answers from 2010 and 2011) and 2015 the main set of test A, and NLSY79 1982-1994 the second set.
2. Decide before opening anything whether the truth is read at exactly 60 months or at the interview closest to five years. For 2009 and 2015 the interviews fall about four and six years on.
3. Birth dates are in each round's own file. The monthly and weekly records are not: they run to the latest year, so for open people the keeper has to cut them at the cut year.
4. The truth for the 2015 answers lies after the 2017 cut, so it is sealed for everyone. The 2019 answers and the 2018 Social Security ones are sealed themselves.
5. NLSY79 now has a 2024 round, but only in the NLS Investigator, not in the one-file download used here. It would add two years for the questions asked after 50.

Two leads. In 1997 a parent gave percent chances for the same teenagers (`PC11-005` to `PC11-015`), so a third person's forecast can be compared too. And the survey of NLSY79 women's own children asks every young adult, in each round since 1994, how many children they expect and when. I did not search that one.

Left out of the list: questions about a spouse, about imagined situations, and due dates of pregnancies under way.

Sources: NLS guides on [NLSY97 expectations](https://www.nlsinfo.org/content/cohorts/nlsy97/topical-guide/attitudes/expectations), [NLSY79 attitudes and expectations](https://www.nlsinfo.org/content/cohorts/nlsy79/topical-guide/attitudes/introduction), [fertility](https://www.nlsinfo.org/content/cohorts/nlsy79/topical-guide/marriage-and-children/fertility), [retirement](https://www.nlsinfo.org/content/cohorts/nlsy79/topical-guide/employment/retirement), [who was dropped and who was interviewed](https://www.nlsinfo.org/content/cohorts/nlsy79/intro-to-the-sample/retention-reasons-noninterview) and [young adults](https://www.nlsinfo.org/content/cohorts/nlsy79-children/topical-guide/attitudes/introduction); the questionnaires of every round of both surveys; and the public codebooks.
