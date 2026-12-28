import numpy as np
import pandas as pd
import pytest
import torch

from cnn import make_inputs
from fine_tune_qz import SEEDS, VERSIONS, fine_tune, results_table, starting_model, time_blocks
from test_cnn import random_velocity


def small_set():
    magnitude = np.linspace(3.5, 5, 40)
    return make_inputs(random_velocity(40), np.ones(40), 3), magnitude


def test_time_blocks_keep_earthquakes_together_and_follow_time():
    records = pd.DataFrame({'earthquake': list('ccaabbddee'),
                            'trace_name': [f'2023010{day}_x' for day in (3, 3, 1, 1, 2, 2, 4, 4, 5, 5)]})
    assert time_blocks(records).tolist() == [2, 2, 0, 0, 1, 1, 3, 3, 4, 4]


@pytest.mark.parametrize('version, parameters', zip(VERSIONS, [33, 2_177, 49_233, 49_233]))
def test_only_the_named_layers_are_trained(version, parameters):
    inputs, magnitude = small_set()
    _, trained = starting_model(version, 0, inputs, torch.tensor(magnitude, dtype=torch.float32))
    assert sum(parameter.numel() for parameter in trained) == parameters


def test_fine_tuning_starts_from_the_offset_and_changes_the_predictions():
    inputs, magnitude = small_set()
    predictions = fine_tune('whole network', 1e-3, 2, 0, inputs, magnitude, inputs)
    assert len(predictions) == 3
    assert abs(np.median(magnitude - predictions[0])) < 1e-5
    assert not np.allclose(predictions[0], predictions[-1])


def test_a_version_equal_to_the_offset_has_no_difference():
    predictions = pd.DataFrame({'earthquake': range(6), 'magnitude': np.linspace(3, 5, 6)})
    for name in ['offset', *VERSIONS]:
        for seed in SEEDS:
            predictions[f'{name}_seed{seed}'] = predictions['magnitude'] + 0.2
    table = results_table(predictions)
    np.testing.assert_allclose(table['mae'], 0.2)
    np.testing.assert_allclose(table[['against_offset', 'low', 'high']], 0, atol=1e-12)
