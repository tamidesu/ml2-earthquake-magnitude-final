import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid

from processing import SAMPLE_RATE
from select_stead import SAMPLES_BEFORE_P

CLASSICAL = ['log_peak_velocity', 'log_peak_displacement', 'log_period']


def waveform_features(velocity, seconds):
    """Features of the first seconds after P. Nothing before P or after the window is used."""
    velocity = velocity[:, SAMPLES_BEFORE_P:SAMPLES_BEFORE_P + seconds * SAMPLE_RATE]
    displacement = cumulative_trapezoid(velocity, dx=1 / SAMPLE_RATE, axis=1, initial=0)
    energy = velocity ** 2
    spectrum = np.abs(np.fft.rfft(velocity, axis=1)) ** 2
    frequency = np.fft.rfftfreq(velocity.shape[1], 1 / SAMPLE_RATE)
    half = velocity.shape[1] // 2

    def log_ratio(first, second):
        return np.log10(first.sum(axis=1) / second.sum(axis=1))

    return pd.DataFrame({
        'log_peak_velocity': np.log10(np.abs(velocity).max(axis=1)),
        'log_peak_displacement': np.log10(np.abs(displacement).max(axis=1)),
        'log_period': np.log10(2 * np.pi * np.sqrt((displacement ** 2).sum(axis=1) / energy.sum(axis=1))),
        'log_rms_velocity': np.log10(energy.mean(axis=1)) / 2,
        'log_first_half_second_rms': np.log10(energy[:, :SAMPLE_RATE // 2].mean(axis=1)) / 2,
        'log_energy_growth': log_ratio(energy[:, half:], energy[:, :half]),
        'log_low_to_high_frequency': log_ratio(spectrum[:, (frequency >= 1) & (frequency < 4)],
                                               spectrum[:, (frequency >= 4) & (frequency < 15)]),
        'time_of_peak': np.abs(velocity).argmax(axis=1) / SAMPLE_RATE,
    })
