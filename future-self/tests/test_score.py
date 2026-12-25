"""How a range is counted: an end that is met exactly is inside, whatever number of digits it was stored with."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from lives.score import coverage, held

NOTHING = np.log(2000.)                                      # how no earnings are stored


def test_nothing_earned_is_inside_a_range_that_ends_at_nothing():
    y = np.array([0., 0.], np.float32) + np.float32(NOTHING)  # seven digits, as outcomes are kept
    assert held(y, np.full(2, NOTHING), np.full(2, NOTHING)).all()
    assert coverage(y, np.full(2, NOTHING), np.full(2, NOTHING), np.array([30., 50.]))["all"]["inside_pct"] == 100


def test_a_real_miss_is_still_a_miss():
    one_dollar = np.float32(np.log(2001.))
    assert not held(one_dollar, NOTHING, NOTHING)
    assert not held(np.float32(2081.), 0., 2080.)
    assert not held(np.float32(np.log(5000.)), np.log(5100.), np.log(9000.))
