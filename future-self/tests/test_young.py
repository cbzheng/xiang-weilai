"""The verdict of the second exam (lives/young.py), on made-up results."""
import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lives.young import verdict


def result(own=True, today=True, xgb=True, inside=80., young=79., older=81.):
    ok = lambda v: {"pooled": {"passes": v}}
    return dict(against_themselves={"said": ok(own)}, against_today=ok(today), against_xgboost=ok(xgb),
                ranges=dict(all={"inside_pct": inside}, by_age={"16-24": {"inside_pct": young}, "25-35": {"inside_pct": older}}))


def test_all_four_parts_are_needed():
    assert verdict(result()) == dict(a=True, b=True, c=True, d=True, all=True)
    for part, r in (("a", result(own=False)), ("b", result(today=False)), ("c", result(xgb=False)), ("d", result(inside=82.1)), ("d", result(inside=77.9)),
                    ("d", result(young=75.9)), ("d", result(older=84.1))):
        v = verdict(r)
        assert not v[part] and not v["all"] and sum(v[k] for k in "abcd") == 3


def test_the_ends_count_as_inside():
    assert verdict(result(inside=78., young=76., older=84.))["d"] and verdict(result(inside=82.))["d"]


def test_nothing_known_is_no_pass():
    r = result()
    r["against_xgboost"], r["ranges"], r["against_themselves"] = None, None, None
    assert verdict(r) == dict(a=False, b=True, c=False, d=False, all=False)
    r = result()
    del r["ranges"]["by_age"]["16-24"]                             # too few people in an age group
    assert not verdict(r)["d"]


def test_levels_skip_years_without_interviews():
    from lives import levels, small
    shift, have = np.array([0., 1., 9., 2., 9., 3.]), np.array([1, 1, 0, 1, 0, 1], bool)
    assert small.ahead(shift[have], levels.rule("last2")) == 2.5 and small.ahead(shift[have], levels.rule("last3")) == 2.
    assert abs(small.ahead(np.arange(12.), levels.rule("trend0")) - 11.) < 1e-9
