import numpy as np
import pandas as pd

import few_earthquakes_qz as few
from cnn import make_inputs
from test_cnn import random_velocity


def test_simple_models_learn_only_from_the_sample():
    sample = pd.DataFrame({'magnitude': [3.0, 4.0, 5.0], 'CNN_3s_seed0': [2.7, 3.7, 4.7]})
    later = pd.DataFrame({'magnitude': [3.5, 4.5], 'CNN_3s_seed0': [3.2, 4.2]})
    errors = few.simple_errors(sample, np.array([-6.0, -5.0, -4.0]), later, np.array([-5.5, -4.5]))
    np.testing.assert_allclose(errors[[few.OURS, few.LINE]], 0, atol=1e-9)
    np.testing.assert_allclose(errors[few.CONSTANT], 0.5)


def test_number_of_steps_is_chosen_without_the_later_records():
    table = pd.DataFrame({'trace_name': ['a', 'b']})
    outside_mae = np.array([0.5, 0.2, 0.4])
    later_errors = np.array([[0.0, 0.0], [0.7, 0.9], [0.1, 0.1]])
    chosen, steps = few.with_best_steps([(table, outside_mae, later_errors)])
    assert steps == few.STEPS_BETWEEN_CHECKS
    assert chosen[few.NETWORK].tolist() == [0.7, 0.9]


def test_training_repeats_with_the_same_seed(monkeypatch):
    monkeypatch.setattr(few, 'MAX_STEPS', 100)
    inputs = make_inputs(random_velocity(20), np.ones(20), 3)
    runs = [few.train_in_steps(3e-3, 1, inputs[:12], np.linspace(3, 5, 12), inputs[12:]) for _ in range(2)]
    assert runs[0].shape == (3, 8)
    assert np.array_equal(*runs)
