"""The reading of the CPS's March files, on made-up households: one year as tables in a zip, one as rows of fixed width, and the monthly file with the pay."""
import gzip
import zipfile
import numpy as np
import pandas as pd
import pytest
from lives import cps
from lives.panel import to_2024

ID = "000110116792163{:05d}{:02d}"                                      # the household's number in two parts, and the line
ANN, BEN, CAL, DOT, EVE, FAY, GUS, HAL, IDA, JON, KIM, LEO, MOE = range(13)
NOBODY = dict(A_AGE=30, A_SEX=2, A_MARITL=7, A_SPOUSE=0, PECOHAB=-1, A_EXPRRP=14, P_STAT=1, A_HGA=39, A_ENRLW=2, PEMLR=1, A_USLHRS=40, HEA=2, PENATVTY=57, PEINUSYR=0,
              MARSUPWT=150_000, FL_665=1, PEPAR1=-1, PEPAR2=-1, PEPAR1TYP=-1, PEPAR2TYP=-1, WKSWORK=52, HRSWK=40)
PEOPLE = [  # house, family, line, and what is not as above. Amounts are of the year before
    (1, 1, 1, dict(A_AGE=41, A_EXPRRP=1, A_MARITL=1, A_SPOUSE=2, A_HGA=43, ERN_VAL=60_000, WSAL_VAL=60_000, PEARNVAL=60_000, PTOTVAL=60_500)),
    (1, 1, 2, dict(A_AGE=40, A_SEX=1, A_EXPRRP=3, A_MARITL=1, A_SPOUSE=1, ERN_VAL=20_000, WSAL_VAL=20_000, PEARNVAL=20_000, PTOTVAL=20_000, WKSWORK=50, HRSWK=20)),
    (1, 1, 3, dict(A_AGE=3, P_STAT=3, PEMLR=0, A_ENRLW=0, PEPAR1=1, PEPAR2=2, PEPAR1TYP=1, PEPAR2TYP=1)),
    (1, 1, 4, dict(A_AGE=7, P_STAT=3, PEMLR=0, A_ENRLW=0, PEPAR1=1, PEPAR2=2, PEPAR1TYP=1, PEPAR2TYP=2)),      # his stepchild
    (1, 1, 5, dict(A_AGE=19, A_HGA=40, A_ENRLW=1, PEMLR=7, A_USLHRS=-1, PEPAR1=1, PEPAR2=2, PEPAR1TYP=1, PEPAR2TYP=1, WKSWORK=0, HRSWK=0)),
    (2, 1, 1, dict(A_AGE=24, A_EXPRRP=2, PECOHAB=2, A_USLHRS=-4, ERN_VAL=9_000, I_ERNVAL=2, WSAL_VAL=9_000, PEARNVAL=9_000, PTOTVAL=9_000)),
    (2, 2, 2, dict(A_AGE=26, A_SEX=1, A_EXPRRP=13, PECOHAB=1, P_STAT=2, PEMLR=0, A_USLHRS=-1, A_ENRLW=0)),      # a soldier
    (3, 1, 1, dict(A_AGE=30, A_SEX=1, A_EXPRRP=2, FL_665=2, I_HEA=3, I_ERNVAL=9, I_WKSWK=9, I_HRSWK=9, ERN_VAL=70_000, WSAL_VAL=70_000, PEARNVAL=70_000, PTOTVAL=70_000)),
    (4, 1, 1, dict(A_AGE=50, A_EXPRRP=1, ERN_VAL=50_000, WSAL_VAL=50_000, PEARNVAL=50_000, PTOTVAL=50_000)),
    (4, 1, 2, dict(A_AGE=22, A_SEX=1, A_EXPRRP=5, PEPAR1=1, PEPAR1TYP=1, ERN_VAL=30_000, I_ERNVAL=5, WSAL_VAL=30_000, PEARNVAL=30_000, PTOTVAL=30_000)),      # a guess
    (4, 1, 3, dict(A_AGE=0, P_STAT=3, PEMLR=0, A_ENRLW=0, PEPAR2=2, PEPAR2TYP=1)),
    (5, 1, 1, dict(A_AGE=28, A_SEX=1, A_EXPRRP=2, PENATVTY=303, PEINUSYR=27, AXLFSR=4, PXMARITL=43, I_HEA=1)),
    (5, 2, 2, dict(A_AGE=29, A_EXPRRP=14, PENATVTY=303, PEINUSYR=28, AXAGE=4)),                      # the age is a guess: nobody we know
]
HOUSES = [(1, 1, 2, 5, 80_500, 2), (2, 2, 1, 2, 9_000, 1), (3, 1, 3, 1, 70_000, 1), (4, 1, 4, 3, 80_000, 1), (5, 2, 4, 2, 0, 0)]      # number, tenure, region, people, income, who answered
FAMILIES = [(1, 1, 80_500), (2, 1, 9_000), (2, 2, 0), (3, 1, 70_000), (4, 1, 80_000), (5, 1, 0), (5, 2, 0)]
PAY = {ANN: (100_000, 40, 0), BEN: (50_000, 20, 1), FAY: (0, -4, 0)}      # week in cents, usual hours, filled in; Fay's hours vary, she gets 15 an hour


def persons():
    rows = [{**{c: 0 for c in cps.PERSON}, **NOBODY, **d, "PH_SEQ": h, "PF_SEQ": f, "A_LINENO": n, "PERIDNUM": ID.format(h, n)} for h, f, n, d in PEOPLE]
    return pd.DataFrame(rows)[cps.PERSON]


def monthly(path):
    with gzip.open(path, "wb") as f:
        for who, (h, _, n, d) in enumerate(PEOPLE):
            week, usual, filled = PAY.get(who, (-1, -1, 0))
            cell = {"id": ID[:15], "id2": f"{h:05d}", "line": n, "asked": int(who in PAY), "weekly": week, "hourly": 1500 if who == FAY else -1, "usual": usual, "weight": 60_000_000, "filled": filled}
            row = bytearray(b" " * 950)
            for k, (a, b) in cps.MONTHLY.items():
                row[a - 1:b] = f"{cell[k]:>{b - a + 1}}".encode()
            f.write(bytes(row) + b"\r\n")


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    to = tmp_path_factory.mktemp("cps")
    houses, families = pd.DataFrame(HOUSES, columns=cps.HOUSE), pd.DataFrame(FAMILIES, columns=cps.FAMILY)
    (to / "2023").mkdir(), (to / "2018").mkdir()
    with zipfile.ZipFile(to / "2023" / "asecpub23csv.zip", "w") as z:
        for name, t in (("pppub23.csv", persons()), ("ffpub23.csv", families), ("hhpub23.csv", houses)):
            z.writestr(f"some/folder/{name}", t.assign(MORE=1).to_csv(index=False))
    # the same people as rows of fixed width, with the names and the flags of those years
    text, lines = "", []
    for kind, t in ((1, houses), (2, families), (3, persons().assign(PXMARITL=lambda d: (d.PXMARITL > 0) * 4))):
        at, places = 2, {}
        for c in t:
            n = 22 if c == "PERIDNUM" else 8
            places[c], at = at, at + n
            text += f"D {cps.OLD.get(c, c).replace('_', '-')}   {n}   {places[c]}  (0:9)\n     what it is\nV 0 .none\n"
        for _, r in t.iterrows():
            lines.append(str(kind) + "".join(f"{str(r[c]):>{22 if c == 'PERIDNUM' else 8}}" for c in t))
    (to / "2018" / cps.FIXED[2018][0]).write_text(text)
    with gzip.open(to / "2018" / cps.FIXED[2018][1], "wb") as f:
        f.write("\n".join(lines).encode())
    monthly(to / "2023" / "mar23pub.dat.gz"), monthly(to / "2018" / "mar18pub.dat.gz")
    return str(to)


def one(t, who):
    h, _, n, _ = PEOPLE[who]
    return t[t.pid % 10_000_000 == h * 100 + n].iloc[0]


@pytest.fixture(scope="module", params=[2023, 2018])
def march(folder, request):
    return request.param, cps.march(request.param, folder), cps.march(request.param, folder, told=False)


def test_who_is_in(march):
    year, told, all_ = march
    assert len(told) == 8 and len(all_) == 9                             # nobody under 15 or over 45; one age is a guess
    assert told.pid.is_unique and told.fam.nunique() == 5 and set(told.year) == {year} and set(told.weight) == {1500.}
    ann = one(told, ANN)
    assert (ann.event_proxy, one(told, BEN).event_proxy, one(told, FAY).event_proxy) == (1, 0, 0) and np.isnan(one(told, LEO).event_proxy)
    assert ann.woman == 1 and ann.age == 41.5 and ann.age == pytest.approx(ann.when - ann.born) and ann.region == 2 and ann.household == 5


def test_family(march):
    _, t, _ = march
    ann, ben, eve, fay, gus, jon = (one(t, k) for k in (ANN, BEN, EVE, FAY, GUS, JON))
    assert (ann.married, ann.partner, ann.kids, ann.youngest) == (1, 1, 3, 3.5) and (ben.kids, ben.youngest) == (2, 3.5)      # not the stepchild
    assert (fay.married, fay.partner, gus.partner) == (0, 1, 1) and fay.kids == 0 and np.isnan(fay.youngest)
    assert (eve.athome, ann.athome, jon.athome) == (1, 0, 1) and (jon.kids, jon.youngest) == (1, .5)
    assert (ann.owner, ben.owner, eve.owner, fay.owner, jon.owner) == (1, 1, 0, 0, 0)
    assert cps.newchild(t, 5).sum() == 3 and cps.newchild(t, 3).sum() == 1


def test_school_and_work(march):
    year, t, all_ = march
    ann, ben, eve, fay, gus = (one(t, k) for k in (ANN, BEN, EVE, FAY, GUS))
    assert (ann.school, ann.degree, ann.student) == (16, 4, 0) and (eve.school, eve.degree, eve.student) == (12, 2, 1) and np.isnan(gus.student)
    assert (ann.work, ann.hours, eve.work, eve.hours, gus.work) == (1, 40, 0, 0, 1) and np.isnan(gus.hours) and np.isnan(fay.hours)
    assert ann.pay == pytest.approx(to_2024([25], [year])[0]) and fay.pay == pytest.approx(to_2024([15], [year])[0]) and ann.weight_pay == 6000
    assert np.isnan(ben.pay) and one(all_, BEN).pay == ann.pay and np.isnan(one(all_, EVE).pay)      # his was filled in
    assert ben.pay_year == pytest.approx(to_2024([20], [year - 1])[0]) and ben.hoursyear == 1000 and ben.earnings == pytest.approx(to_2024([20_000], [year - 1])[0])


def test_answers_that_were_filled_in(march):
    year, t, all_ = march
    hal, leo, jon = (one(t, k) for k in (HAL, LEO, JON))
    assert hal.made_up == 1 and hal.work == 1 and np.isnan([hal.health, hal.income, hal.pay_year, hal.weeks]).all()
    assert one(all_, HAL).income == pytest.approx(to_2024([70_000], [year - 1])[0]) and one(all_, HAL).health == 4
    assert np.isnan([leo.work, leo.hours, leo.married, leo.partner, leo.health]).all() and one(all_, LEO).work == 1 and one(all_, LEO).married == 0
    assert np.isnan([jon.income, jon.earnings]).all() and one(all_, JON).income == pytest.approx(to_2024([80_000], [year - 1])[0])      # five eighths of it were told
    assert one(t, ANN).income == pytest.approx(to_2024([80_500], [year - 1])[0]) and one(t, ANN).income_household == one(t, ANN).income
    assert np.isnan(one(t, FAY).income) == (year == 2018)                # from a range she gave: up to 2018 that cannot be told from a guess


def test_arrival(march):
    year, t, _ = march
    assert one(t, LEO).abroad == 1 and one(t, LEO).arrived == min(2021, year) and one(t, ANN).abroad == 0 and np.isnan(one(t, ANN).arrived)


def test_sealed_years(folder):
    for y in (2025, 2026):
        with pytest.raises(PermissionError):
            cps.march(y, folder)
        with pytest.raises(PermissionError):
            cps.fetch(y, folder)
    with pytest.raises(FileNotFoundError):                               # the keeper may, once the file is there
        cps.march(2025, folder, opening=True)
