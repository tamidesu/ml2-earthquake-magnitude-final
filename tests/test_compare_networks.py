import numpy as np
import pandas as pd
import pytest
import torch

from cnn import make_inputs
from compare_networks import comparison_table
from sequence_networks import MagnitudeAttention, MagnitudeGRU


@pytest.mark.parametrize('network', [MagnitudeGRU, MagnitudeAttention])
def test_order_of_the_signal_matters_and_every_part_is_trained(network):
    torch.manual_seed(0)
    velocity = np.random.default_rng(0).normal(size=(8, 700)) * 1e-6
    inputs = make_inputs(velocity, np.zeros(8), 3)
    model = network(0)
    prediction = model(inputs)
    assert prediction.shape == (8,)
    prediction.sum().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())
    model.eval()
    before = model(inputs)
    inputs.shape = inputs.shape.flip(-1)
    assert not torch.allclose(before, model(inputs))


def test_table_uses_paired_differences_between_seed_averaged_errors():
    magnitude = np.random.default_rng(0).uniform(2.5, 5.5, 300)
    predictions = pd.DataFrame({'earthquake': np.arange(300) // 2, 'station': 'A.B', 'magnitude': magnitude,
                                'B2_3s': magnitude + 0.4})
    for model, error in [('CNN_3s', 0.3), ('GRU', 0.2), ('attention', 0.3)]:
        predictions[f'{model}_seed0'], predictions[f'{model}_seed1'] = magnitude + error, magnitude - error
    table = comparison_table(predictions).query('records == "all"').set_index('model')
    assert np.allclose(table['mae'], [0.4, 0.3, 0.2, 0.3])
    assert np.allclose(table.loc['GRU', ['difference_to_CNN', 'low_to_CNN', 'high_to_CNN']].astype(float), -0.1)
    assert np.isclose(table.loc['attention', 'difference_to_CNN'], 0)
    assert np.isclose(table.loc['GRU', 'difference_to_B2'], -0.2)
