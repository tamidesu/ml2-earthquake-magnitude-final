import numpy as np
import pandas as pd

from evaluation import bootstrap_mean, summarize
from features import waveform_features


def sine(frequency, amplitude=1e-6):
    time = np.arange(700) / 100
    return amplitude * np.cos(2 * np.pi * frequency * (time - 4))[None]


def test_features_use_only_the_window_after_p():
    velocity = np.random.default_rng(0).normal(size=(4, 700))
    changed = velocity.copy()
    changed[:, :400] = 99
    changed[:, 600:] = 99
    pd.testing.assert_frame_equal(waveform_features(velocity, 2), waveform_features(changed, 2))


def test_period_and_peaks_of_a_sine():
    features = waveform_features(sine(4), 3).iloc[0]
    assert np.isclose(10 ** features['log_period'], 1 / 4, rtol=0.02)
    assert np.isclose(10 ** features['log_peak_velocity'], 1e-6, rtol=0.01)
    assert np.isclose(10 ** features['log_peak_displacement'], 1e-6 / (2 * np.pi * 4), rtol=0.02)


def test_mean_bin_mae_gives_rare_strong_events_equal_weight():
    magnitude = pd.Series([2.7] * 9 + [5.5])
    prediction = pd.Series([2.7] * 9 + [3.5])
    result = summarize(magnitude, prediction)
    assert np.isclose(result['mae'], 0.2)
    assert np.isclose(result['mean_bin_mae'], 1.0)


def test_interval_is_wider_when_records_repeat_the_same_earthquake():
    values = np.repeat(np.random.default_rng(0).normal(size=100), 10)
    together = bootstrap_mean(values, np.repeat(np.arange(100), 10))
    separate = bootstrap_mean(values, np.arange(1000))
    assert np.ptp(together) > 2 * np.ptp(separate)
