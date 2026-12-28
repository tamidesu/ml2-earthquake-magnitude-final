import numpy as np
from scipy.signal import butter, sosfilt

from select_stead import SAMPLES_BEFORE_P

SAMPLE_RATE = 100
BAND_HZ = (1, 15)
NOISE_SAMPLES = SAMPLES_BEFORE_P - 50
MIN_SNR_DB = 10


def causal_bandpass(signal):
    return sosfilt(butter(4, BAND_HZ, 'bandpass', fs=SAMPLE_RATE, output='sos'), signal)


def snr_db(velocity, onset):
    noise = velocity[onset - SAMPLES_BEFORE_P:onset - 50]
    signal = velocity[onset:onset + SAMPLE_RATE]
    return 20 * np.log10(signal.std() / noise.std())


def ground_velocity(counts, sensitivity, seconds_after_p):
    """Counts start 4 s before P, one record per row. Returns band-limited velocity in m/s."""
    counts = counts[:, :SAMPLES_BEFORE_P + round(seconds_after_p * SAMPLE_RATE)].astype(float)
    noise_mean = counts[:, :NOISE_SAMPLES].mean(axis=1, keepdims=True)
    return causal_bandpass((counts - noise_mean) / sensitivity[:, None])
