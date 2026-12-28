import numpy as np
import torch

from cnn import MagnitudeCNN, Settings, make_inputs, predict, train_cnn


def random_velocity(records, seed=0):
    return np.random.default_rng(seed).normal(size=(records, 700)) * 1e-6


def test_inputs_use_only_the_window_after_p():
    velocity = random_velocity(4)
    changed = velocity.copy()
    changed[:, :400] = 99
    changed[:, 500:] = 99
    original, other = make_inputs(velocity, np.zeros(4), 1), make_inputs(changed, np.zeros(4), 1)
    assert torch.equal(original.shape, other.shape) and torch.equal(original.scalars, other.scalars)


def test_amplitude_enters_only_through_the_peak():
    velocity = random_velocity(4)
    quiet, loud = make_inputs(velocity, np.zeros(4), 3), make_inputs(velocity * 10, np.zeros(4), 3)
    torch.testing.assert_close(quiet.shape, loud.shape)
    torch.testing.assert_close(quiet.scalars[:, 0] + 1, loud.scalars[:, 0])


def test_model_is_small():
    assert 40_000 < sum(p.numel() for p in MagnitudeCNN(0.2).parameters()) < 60_000


def test_training_learns_from_amplitude_and_repeats_with_the_same_seed():
    rng = np.random.default_rng(0)
    magnitude = rng.uniform(2.5, 5, size=600)
    velocity = random_velocity(600) * 10 ** magnitude[:, None]
    inputs = make_inputs(velocity, np.zeros(600), 1)
    # A constant flag has no spread, so one record gets the other value.
    inputs.scalars[0, 1] = 1
    runs = [train_cnn(Settings(batch_size=32), 1, inputs[:500], magnitude[:500], inputs[500:], magnitude[500:])
            for _ in range(2)]
    predictions = [predict(model, inputs[500:]) for model, _ in runs]
    assert np.array_equal(*predictions)
    assert np.abs(predictions[0] - magnitude[500:]).mean() < 0.25
