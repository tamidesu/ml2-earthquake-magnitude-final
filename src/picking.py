import numpy as np

from processing import SAMPLE_RATE

TRIGGER_RATIO = 3.5
AVERAGING_SAMPLES = 50
AIC_BEFORE = 3 * SAMPLE_RATE
AIC_AFTER = SAMPLE_RATE


def aic_onset(signal):
    """Akaike criterion onset: the split that best separates noise from signal by variance."""
    n = len(signal)
    split = np.arange(10, n - 10)
    cumulative = np.cumsum(signal)
    cumulative_square = np.cumsum(signal ** 2)
    variance_before = cumulative_square[split - 1] / split - (cumulative[split - 1] / split) ** 2
    after = n - split
    variance_after = ((cumulative_square[-1] - cumulative_square[split - 1]) / after
                      - ((cumulative[-1] - cumulative[split - 1]) / after) ** 2)
    aic = split * np.log(variance_before) + after * np.log(variance_after)
    return split[np.argmin(aic)]


def pick_p(velocity, noise, search):
    """First arrival in the search slice as a sample index, or None if nothing rises above the noise slice."""
    energy = np.convolve(velocity ** 2, np.ones(AVERAGING_SAMPLES) / AVERAGING_SAMPLES)[:len(velocity)]
    level = np.sqrt(energy / np.mean(velocity[noise] ** 2))
    above = np.flatnonzero(level[search] > TRIGGER_RATIO)
    if not len(above):
        return None
    trigger = search.start + above[0]
    first = max(trigger - AIC_BEFORE, 0)
    return first + aic_onset(velocity[first:trigger + AIC_AFTER])
