import numpy as np
import pandas as pd
import torch

from ablation import remove
from adapt_qz import offset, straight_line
from cnn import make_inputs
from pick_shift import move_pick


def test_moved_pick_reads_the_right_samples():
    velocity = np.tile(np.arange(750.0), (2, 1))
    assert move_pick(velocity, 0)[0, 400] == 400 and move_pick(velocity, 0)[0, -1] == 699
    assert move_pick(velocity, 0.5)[0, 400] == 450 and move_pick(velocity, 0.5)[0, -1] == 749
    assert move_pick(velocity, -0.2)[0, 400] == 380


def test_corrections_recover_a_known_shift_and_slope():
    magnitude = pd.Series(np.linspace(3, 5, 20))
    np.testing.assert_allclose(offset(magnitude - 0.3, magnitude)(magnitude - 0.3), magnitude)
    np.testing.assert_allclose(straight_line(magnitude * 0.5 + 1, magnitude)(magnitude * 0.5 + 1), magnitude)


def test_ablation_removes_only_the_named_input():
    velocity = np.random.default_rng(0).normal(size=(3, 700)) * 1e-6
    inputs = make_inputs(velocity, np.ones(3), 3)
    no_peak = remove('no_peak', inputs)
    assert torch.equal(no_peak.shape, inputs.shape) and torch.equal(no_peak.scalars[:, 1], inputs.scalars[:, 1])
    assert not no_peak.scalars[:, 0].any() and inputs.scalars[:, 0].any()
    assert not remove('no_shape', inputs).shape.any()
    assert not remove('no_scale_flag', inputs).scalars[:, 1].any()
