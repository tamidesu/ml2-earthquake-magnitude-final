import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from evaluation import bootstrap_mean, magnitude_bin, summarize
from features import CLASSICAL, waveform_features
from select_stead import RAW
from split import load_part

RESULTS = RAW.parents[1] / 'results'
WINDOWS_S = [1, 2, 3]
TUNING_WINDOW_S = 3
MAX_TREES = 800
SEED = 42
BOOSTING_GRID = {
    'loss': ['squared_error', 'absolute_error'],
    'learning_rate': [0.03, 0.1],
    'max_leaf_nodes': [7, 15, 31],
}


def scale_flag(records):
    return (records['magnitude_type'] == 'mb').astype(int)


class ScaleMedian:
    """B0: the training median of each magnitude scale."""

    def fit(self, features, is_mb, magnitude):
        self.medians = magnitude.groupby(is_mb).median()
        return self

    def predict(self, features, is_mb):
        return is_mb.map(self.medians).to_numpy()


class ClassicalRegression:
    """B1: a linear regression on classical early-warning measures, one per magnitude scale."""

    def fit(self, features, is_mb, magnitude):
        self.models = {scale: LinearRegression().fit(features.loc[is_mb == scale, CLASSICAL], magnitude[is_mb == scale])
                       for scale in (0, 1)}
        return self

    def predict(self, features, is_mb):
        prediction = np.empty(len(features))
        for scale, model in self.models.items():
            chosen = (is_mb == scale).to_numpy()
            prediction[chosen] = model.predict(features.loc[chosen, CLASSICAL])
        return prediction


class Boosting:
    """B2: gradient boosting on all features and the magnitude scale."""

    def __init__(self, trees, **settings):
        self.model = HistGradientBoostingRegressor(max_iter=trees, early_stopping=False, random_state=SEED, **settings)

    def fit(self, features, is_mb, magnitude):
        self.model.fit(features.assign(is_mb=is_mb), magnitude)
        return self

    def predict(self, features, is_mb):
        return self.model.predict(features.assign(is_mb=is_mb))

    def error_after_each_tree(self, features, is_mb, magnitude):
        stages = self.model.staged_predict(features.assign(is_mb=is_mb))
        return np.array([np.abs(prediction - magnitude).mean() for prediction in stages])


def best_number_of_trees(settings, train, validation):
    errors = Boosting(MAX_TREES, **settings).fit(*train).error_after_each_tree(*validation)
    return errors.argmin() + 1, errors.min()


def tune_boosting(train, validation):
    trials = []
    for values in itertools.product(*BOOSTING_GRID.values()):
        settings = dict(zip(BOOSTING_GRID, values))
        trees, mae = best_number_of_trees(settings, train, validation)
        trials.append(settings | {'trees': trees, 'validation_mae': mae})
    return pd.DataFrame(trials).sort_values('validation_mae', ignore_index=True)


def model_inputs(records, velocity, seconds):
    return waveform_features(velocity, seconds), scale_flag(records), records['magnitude']


def main():
    train_records, train_velocity = load_part('train')
    records, velocity = load_part('validation')

    trials = tune_boosting(model_inputs(train_records, train_velocity, TUNING_WINDOW_S),
                           model_inputs(records, velocity, TUNING_WINDOW_S))
    trials.round(4).to_csv(RESULTS / 'boosting_tuning.csv', index=False)
    print(trials.round(4).to_string(index=False))
    settings = trials.loc[0, list(BOOSTING_GRID)].to_dict()

    predictions = records[['trace_name', 'earthquake', 'site', 'magnitude_type', 'magnitude', 'distance_km']].copy()
    summary, by_bin = [], []
    for seconds in WINDOWS_S:
        train = model_inputs(train_records, train_velocity, seconds)
        validation = model_inputs(records, velocity, seconds)
        trees, _ = best_number_of_trees(settings, train, validation)
        models = {'B0': ScaleMedian(), 'B1': ClassicalRegression(), 'B2': Boosting(trees, **settings)}
        for name, model in models.items():
            prediction = model.fit(*train).predict(*validation[:2])
            predictions[f'{name}_{seconds}s'] = prediction
            error = np.abs(prediction - records['magnitude'])
            low, high = bootstrap_mean(error, records['earthquake'])
            train_mae = np.abs(model.predict(*train[:2]) - train_records['magnitude']).mean()
            row = {'model': name, 'seconds': seconds}
            summary.append(row | {'train_mae': train_mae} | summarize(records['magnitude'], pd.Series(prediction))
                           | {'mae_low': low, 'mae_high': high, 'trees': trees if name == 'B2' else None})
            by_bin.append(row | error.groupby(magnitude_bin(records['magnitude']), observed=True).mean().to_dict())

    predictions.round(4).to_csv(RESULTS / 'validation_predictions_baselines.csv', index=False)
    for table, name in [(summary, 'validation_baselines.csv'), (by_bin, 'validation_baselines_by_magnitude.csv')]:
        table = pd.DataFrame(table).round(6)
        table.to_csv(RESULTS / name, index=False)
        print(table.to_string(index=False))


if __name__ == '__main__':
    main()
