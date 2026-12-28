import numpy as np

from picking import pick_p
from processing import ground_velocity


def test_samples_after_the_window_cannot_change_the_result():
    rng = np.random.default_rng(0)
    counts = rng.normal(size=(3, 800))
    changed = counts.copy()
    changed[:, 500:] = 1e6
    sensitivity = np.full(3, 2.0)
    np.testing.assert_array_equal(ground_velocity(counts, sensitivity, 1), ground_velocity(changed, sensitivity, 1))


def test_shorter_window_is_the_start_of_the_longer_one():
    counts = np.random.default_rng(0).normal(size=(3, 800))
    sensitivity = np.full(3, 2.0)
    np.testing.assert_allclose(ground_velocity(counts, sensitivity, 1),
                               ground_velocity(counts, sensitivity, 3)[:, :500])


def test_counts_are_converted_to_metres_per_second():
    time = np.arange(800) / 100
    velocity = 1e-6 * np.sin(2 * np.pi * 5 * time)
    recovered = ground_velocity((velocity * 4e8)[None], np.array([4e8]), 3)[0]
    assert np.isclose(np.abs(recovered[300:]).max(), 1e-6, rtol=0.05)


def test_picker_finds_a_known_onset():
    rng = np.random.default_rng(0)
    signal = rng.normal(size=3000)
    signal[2000:] += 20 * rng.normal(size=1000)
    assert abs(pick_p(signal, slice(0, 1500), slice(1500, 2800)) - 2000) <= 3


def test_picker_returns_nothing_for_pure_noise():
    signal = np.random.default_rng(0).normal(size=3000)
    assert pick_p(signal, slice(0, 1500), slice(1500, 2800)) is None
