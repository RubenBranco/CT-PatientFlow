"""Tests for ct_patientflow/disclosure.py."""

from ct_patientflow.disclosure import WITHHELD, Mean, Rate, shown, small_count


def test_shown_bounds_a_rate_at_4_and_shows_it_at_5():
    assert shown(Rate(4, 150)) == "< 0.0333"
    assert shown(Rate(146, 150)) == "> 0.967"
    assert shown(Rate(5, 150)) == 0.033 and shown(Rate(145, 150)) == 0.967
    assert shown(Rate(0, 150)) == 0.0 and shown(Rate(150, 150)) == 1.0
    assert all(isinstance(shown(Rate(c, 150)), str) for c in (1, 4, 146, 149))
    assert shown(Rate(4.5, 150)) == "< 0.0333"  # a mean over datasets
    assert shown(Rate(4, 100000)) == "< 5e-05"
    assert shown(Rate(4, 150), real=False) == 0.027
    assert shown(Rate(2, 3), real=False) == 0.667


def test_shown_withholds_a_rate_on_a_small_total_or_linked_count():
    assert shown(Rate(0, 3)) == shown(Rate(2, 4)) == WITHHELD
    assert shown(Rate(50, 150, linked=(4,))) == WITHHELD
    assert shown(Rate(50, 150, linked=(0, 5))) == 0.333
    # a total 1-4 short of the population would give that count away
    assert shown(Rate(30, 148), population=150) == WITHHELD
    assert shown(Rate(30, 140), population=150) == 0.214
    assert shown(Rate(30, 148), real=False, population=150) == 0.203


def test_shown_withholds_a_mean_over_few_patients_and_rounds_numbers():
    assert shown(Mean(5.5, 4)) == WITHHELD
    assert shown(Mean(5.5, 4), real=False) == shown(Mean(5.5, 5)) == 5.5
    assert shown(Mean(1 / 3, 5)) == 0.333
    assert shown(0.123456) == 0.1235 and shown(12345.6) == 12350.0


def test_small_count():
    assert small_count(4) == "<5" and small_count(0.05) == "<5"
    assert small_count(5) == 5 and small_count(0) == 0


def test_without_withholding_every_value_is_published():
    assert shown(Rate(4, 150), withhold=False) == 0.027
    assert shown(Rate(146, 150), withhold=False) == 0.973
    assert shown(Rate(2, 4), withhold=False) == 0.5
    assert shown(Rate(50, 150, linked=(4,)), withhold=False) == 0.333
    assert shown(Rate(30, 148), population=150, withhold=False) == 0.203
    assert shown(Mean(5.5, 4), withhold=False) == 5.5
    assert small_count(4, withhold=False) == 4
    assert small_count(0.05, withhold=False) == 0.05
