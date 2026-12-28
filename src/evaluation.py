import numpy as np
import pandas as pd

MAGNITUDE_BINS = [2.5, 3, 3.5, 4, 4.5, 5, 10]
BIN_LABELS = ['2.5-3', '3-3.5', '3.5-4', '4-4.5', '4.5-5', '5+']
BOOTSTRAP_ROUNDS = 2000
SEED = 42


def magnitude_bin(magnitude):
    return pd.cut(magnitude, MAGNITUDE_BINS, right=False, labels=BIN_LABELS)


def summarize(magnitude, prediction):
    error = prediction - magnitude
    return {
        'mae': error.abs().mean(),
        'rmse': np.sqrt((error ** 2).mean()),
        'bias': error.mean(),
        'within_05': (error.abs() <= 0.5).mean(),
        'mean_bin_mae': error.abs().groupby(magnitude_bin(magnitude), observed=True).mean().mean(),
    }


def bootstrap_mean(values, earthquake):
    """95% interval of a mean over records when whole earthquakes are resampled."""
    by_earthquake = pd.DataFrame({'value': values, 'earthquake': earthquake}).groupby('earthquake')['value']
    totals, counts = by_earthquake.sum().to_numpy(), by_earthquake.size().to_numpy()
    rng = np.random.default_rng(SEED)
    drawn = rng.integers(len(totals), size=(BOOTSTRAP_ROUNDS, len(totals)))
    means = totals[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    return np.percentile(means, [2.5, 97.5])
