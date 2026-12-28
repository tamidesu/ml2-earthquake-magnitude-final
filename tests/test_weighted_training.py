import numpy as np
import pandas as pd

from cnn import magnitude_weights
from weighted_training import comparison_table, stretch, stretch_factor_at_equal_cost, strong_calls

MAGNITUDE = np.array([2.6] * 16 + [3.2] * 4 + [5.5])


def test_weights_follow_the_rarity_of_the_bin():
    assert np.array_equal(magnitude_weights(MAGNITUDE, 0), np.ones(21))
    root, full = magnitude_weights(MAGNITUDE, 0.5), magnitude_weights(MAGNITUDE, 1)
    assert np.isclose(root.mean(), 1) and np.isclose(full.mean(), 1)
    assert np.isclose(root[-1] / root[0], 4) and np.isclose(full[-1] / full[0], 16)
    assert np.isclose(full[:16].sum(), full[-1])


def test_stretch_moves_only_high_predictions_and_respects_the_cost():
    center = pd.Series([3.0, 3.0, 4.0])
    predictions = pd.DataFrame({'seed0': [2.5, 4.0, 4.5]})
    assert np.allclose(stretch(predictions, center, 1.5)['seed0'], [2.5, 4.5, 4.75])
    magnitude = pd.Series([2.5, 4.5, 4.75])
    assert stretch_factor_at_equal_cost(predictions, center, magnitude, allowed_mae=1e-9) == 1.5
    assert stretch_factor_at_equal_cost(predictions, center, magnitude, allowed_mae=-1) == 1


def test_table_and_strong_calls():
    records = pd.DataFrame({'earthquake': range(4), 'station': 'A.B', 'magnitude': [3.0, 4.6, 5.2, 5.4]})
    plain = pd.DataFrame({'seed0': [3.0, 4.6, 4.8, 5.0], 'seed1': [3.0, 4.6, 4.8, 4.8]})
    models = {'CNN': plain, 'CNN root': plain + 0.4, 'CNN stretched like root': plain + 0.4}
    table = comparison_table(records, models).set_index(['records', 'model'])
    assert np.isclose(table.loc[('M5+', 'CNN root'), 'against_plain'], 0.05 - 0.45)
    assert np.isclose(table.loc[('all', 'CNN root'), 'against_stretched'], 0)
    calls = strong_calls(records, models)
    assert calls.loc['CNN'].tolist() == [0.5, 0]
    assert calls.loc['CNN root'].tolist() == [2, 1]
