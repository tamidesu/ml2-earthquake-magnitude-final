from itertools import product

import numpy as np
import pandas as pd
import pytest

from alert_timing import (RULES, SCENARIOS, THRESHOLDS, Scenario, alert_seconds, cheapest_thresholds, comparison,
                          costs, fit_calibration, outcomes, probabilities, saved_rules)
from cnn_experiments import SEEDS

STRONG = np.array([True, True, False, False])


def test_costs_of_every_outcome():
    # alert at 1 s, alert at 3 s, false alarm, correct silence, miss
    seconds, strong = np.array([1, 3, 2, 0, 0]), np.array([True, True, False, False, True])
    assert np.allclose(costs(seconds, strong, Scenario(false_alarm=0.2, delay=0.05)), [0, 0.1, 0.2, 0, 1])


def test_alert_comes_at_the_first_second_that_reaches_its_threshold():
    probability = np.array([[0.6, 0.1, 0.1], [0.4, 0.5, 0.9], [0.1, 0.2, 0.3], [0.1, 0.2, 0.2]])
    assert alert_seconds(probability, [0.5, 0.4, 0.3]).tolist() == [1, 2, 3, 0]
    assert alert_seconds(probability, [np.inf] * 3).tolist() == [0, 0, 0, 0]


@pytest.mark.parametrize('seconds', [1, 2])
def test_a_decision_does_not_depend_on_later_estimates(seconds):
    rng = np.random.default_rng(0)
    probability, thresholds = rng.random((500, 3)), [0.7, 0.6, 0.5]
    changed = probability.copy()
    changed[:, seconds:] = rng.random((500, 3 - seconds))
    before, after = alert_seconds(probability, thresholds), alert_seconds(changed, thresholds)
    decided = (before > 0) & (before <= seconds)
    assert decided.any() and np.array_equal(before[decided], after[decided])
    assert not ((after[~decided] > 0) & (after[~decided] <= seconds)).any()


def test_rule_waits_only_when_waiting_is_cheap():
    # The first second cannot tell the records apart, the second one can.
    probability = np.array([[0.5, 0.9, 0.9], [0.5, 0.9, 0.9], [0.5, 0.01, 0.01], [0.5, 0.01, 0.01]])
    table = outcomes(probability, STRONG)
    for delay, expected in [(0.05, [2, 2, 0, 0]), (0.5, [1, 1, 1, 1])]:
        thresholds = cheapest_thresholds(table, Scenario(false_alarm=0.2, delay=delay), RULES['adaptive'])
        assert alert_seconds(probability, thresholds).tolist() == expected


def test_outcomes_match_a_direct_count():
    rng = np.random.default_rng(0)
    probability, strong = rng.random((200, 3)), rng.random(200) < 0.3
    table, scenario = outcomes(probability, strong), Scenario()
    combinations = list(product(THRESHOLDS, repeat=3))
    for index in rng.integers(len(combinations), size=50):
        direct = costs(alert_seconds(probability, combinations[index]), strong, scenario).sum()
        assert table[index] @ [1, scenario.false_alarm, scenario.delay] == pytest.approx(direct)


def test_fixed_rules_use_only_their_own_second():
    table = outcomes(np.random.default_rng(0).random((4, 3)), STRONG)
    assert np.isinf(cheapest_thresholds(table, Scenario(), RULES['only at 2 s'])[[0, 2]]).all()
    assert np.isinf(cheapest_thresholds(table, Scenario(), RULES['never'])).all()


def test_calibration_recovers_the_true_probabilities():
    rng = np.random.default_rng(0)
    magnitude = rng.normal(4, 0.5, (40_000, 3))
    truth = 1 / (1 + np.exp(-3 * (magnitude[:, 0] - 4.5)))
    calibration = fit_calibration(magnitude, rng.random(len(magnitude)) < truth)
    assert np.abs(probabilities(calibration, magnitude)[:, 0] - truth).max() < 0.03


def test_comparison_counts_found_earthquakes_and_false_alarms():
    records = pd.DataFrame({'magnitude': [5.0, 4.5, 4.4, 3.0], 'earthquake': range(4)})
    seconds = {'adaptive': np.array([[1], [2], [1], [0]]), 'never': np.zeros((4, 1), dtype=int)}
    adaptive, never = comparison('made up', records, Scenario(), seconds)
    assert (adaptive['found'], adaptive['false_alarms'], adaptive['mean_second']) == (1, 1, 1.5)
    assert adaptive['cost'] == pytest.approx((0.05 + 0.2) / 4) and never['cost'] == 0.5
    assert never['adaptive_minus_rule'] == pytest.approx(adaptive['cost'] - 0.5)


def test_saved_rules_cover_every_scenario():
    assert set(saved_rules()) == {(scenario, rule, seed) for scenario in SCENARIOS for rule in RULES for seed in SEEDS}
