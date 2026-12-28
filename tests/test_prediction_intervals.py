import numpy as np
import pandas as pd

from prediction_intervals import intervals, margins_by_scale, one_width, upper_limit


def records_with_errors(errors, scale='ml'):
    records = pd.DataFrame({'magnitude': 3 + np.asarray(errors), 'magnitude_type': scale})
    return records, pd.DataFrame({'seed0': np.full(len(records), 3.0)})


def test_limit_counts_the_new_record():
    assert upper_limit(np.arange(1, 10), 0.9) == 9
    assert upper_limit(np.arange(1, 20), 0.9) == 18
    assert upper_limit(np.arange(1, 9), 0.9) == np.inf


def test_coverage_is_90_percent_when_new_records_resemble_the_known_ones():
    rng = np.random.default_rng(0)
    for method in (one_width, margins_by_scale):
        known, new = [records_with_errors(rng.normal(0.3, 0.4, 20_000)) for _ in range(2)]
        covered, width = intervals(method, *known, *new)
        assert abs(covered.mean().mean() - 0.9) < 0.01


def test_margins_follow_the_side_and_the_scale_of_the_errors():
    errors = np.arange(1, 40) / 100
    parts = [records_with_errors(errors, 'ml'), records_with_errors(-2 * errors, 'mb')]
    known, predictions = [pd.concat(tables, ignore_index=True) for tables in zip(*parts)]
    low, high = margins_by_scale(predictions['seed0'], known, pd.Series([4.0, 4.0]),
                                 pd.DataFrame({'magnitude_type': ['ml', 'mb']}))
    assert np.allclose(high - 4, [0.38, -0.04]) and np.allclose(4 - low, [-0.02, 0.76])
