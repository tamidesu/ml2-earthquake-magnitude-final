import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from baselines import BOOSTING_GRID, RESULTS, TUNING_WINDOW_S, Boosting, model_inputs
from cnn import magnitude_weights
from cnn_experiments import PREPARED, SEEDS, TUNING, best_settings, run
from compare_cnn import UNUSUAL_STATION
from evaluation import bootstrap_mean, magnitude_bin, summarize
from split import load_part

POWERS = {'root': 0.5, 'full': 1}
PARALLEL_RUNS = 2
STRONG_MAGNITUDE = 5
STRETCH_FACTORS = np.arange(100, 201) / 100
PREDICTIONS = RESULTS / 'weighted_predictions.csv'
HISTORIES = RESULTS / 'weighted_histories.csv'
COMPARISON = RESULTS / 'weighted_comparison.csv'


def train_networks():
    settings = best_settings(pd.read_csv(TUNING).to_dict('records'))
    predictions, histories = {}, []
    with ProcessPoolExecutor(PARALLEL_RUNS) as pool:
        futures = {(name, seed): pool.submit(run, settings, TUNING_WINDOW_S, seed, weight_power=power)
                   for name, power in POWERS.items() for seed in SEEDS}
        for (name, seed), future in futures.items():
            _, predictions[f'CNN_{name}_seed{seed}'], history = future.result()
            histories.append(history.assign(weights=name, seed=seed))
            print(f'{name}, seed {seed}: MAE {history["validation_mae"].min():.4f}, {len(history)} epochs', flush=True)
    pd.concat(histories).round(5).to_csv(HISTORIES, index=False)
    return predictions


def train_boosting():
    settings = pd.read_csv(RESULTS / 'boosting_tuning.csv').loc[0, list(BOOSTING_GRID)].to_dict()
    trees = pd.read_csv(RESULTS / 'validation_baselines.csv').query('model == "B2"').set_index('seconds')['trees']
    features, is_mb, magnitude = model_inputs(*load_part('train'), TUNING_WINDOW_S)
    validation = model_inputs(*load_part('validation'), TUNING_WINDOW_S)
    predictions = {}
    for name, power in POWERS.items():
        boosting = Boosting(int(trees[TUNING_WINDOW_S]), **settings)
        boosting.model.fit(features.assign(is_mb=is_mb), magnitude, sample_weight=magnitude_weights(magnitude, power))
        predictions[f'B2_{name}'] = boosting.predict(*validation[:2])
    return predictions


def train():
    trace_names = pd.read_csv(PREPARED / 'validation_records.csv', usecols=['trace_name'])
    trace_names.assign(**train_boosting(), **train_networks()).round(4).to_csv(PREDICTIONS, index=False)


def stretch(predictions, center, factor):
    """Moves predictions above the center away from it. The others stay."""
    above = predictions.sub(center, axis=0).clip(lower=0)
    return predictions + (factor - 1) * above


def absolute_error(predictions, magnitude):
    return predictions.sub(magnitude, axis=0).abs().mean(axis=1)


def stretch_factor_at_equal_cost(predictions, center, magnitude, allowed_mae):
    errors = [absolute_error(stretch(predictions, center, factor), magnitude).mean() for factor in STRETCH_FACTORS]
    allowed = STRETCH_FACTORS[np.array(errors) <= allowed_mae]
    return allowed.max() if len(allowed) else 1.0


def load_models():
    """Validation records and one table of predictions per model, with a column for each seed."""
    records = pd.read_csv(PREPARED / 'validation_records.csv',
                          usecols=['trace_name', 'earthquake', 'station', 'magnitude', 'magnitude_type'])
    tables = [pd.read_csv(RESULTS / f'{name}.csv') for name in
              ['validation_predictions_baselines', 'validation_predictions_cnn', 'weighted_predictions']]
    assert all(table['trace_name'].equals(records['trace_name']) for table in tables)
    boosting, cnn, weighted = tables
    models = {'B2': boosting[['B2_3s']], 'CNN': cnn.filter(regex='^CNN_3s_seed')}
    for name in POWERS:
        models[f'B2 {name}'] = weighted[[f'B2_{name}']]
        models[f'CNN {name}'] = weighted.filter(regex=f'^CNN_{name}_seed')

    center = boosting['B0_3s']
    factors = {}
    for name in POWERS:
        allowed_mae = absolute_error(models[f'CNN {name}'], records['magnitude']).mean()
        factors[name] = stretch_factor_at_equal_cost(models['CNN'], center, records['magnitude'], allowed_mae)
        models[f'CNN stretched like {name}'] = stretch(models['CNN'], center, factors[name])
    return records, models, factors


def subsets(records):
    return {'all': records['station'].notna(), '4.5-5': magnitude_bin(records['magnitude']) == '4.5-5',
            'M5+': records['magnitude'] >= STRONG_MAGNITUDE,
            f'all without {UNUSUAL_STATION}': records['station'] != UNUSUAL_STATION,
            f'M5+ without {UNUSUAL_STATION}': (records['magnitude'] >= STRONG_MAGNITUDE)
            & (records['station'] != UNUSUAL_STATION)}


def comparison_table(records, models):
    rows = []
    for subset, chosen in subsets(records).items():
        magnitude = records.loc[chosen, 'magnitude']
        for model, predictions in models.items():
            predictions = predictions[chosen]
            by_seed = pd.DataFrame([summarize(magnitude, column) for _, column in predictions.items()])
            row = {'records': subset, 'n': len(magnitude), 'model': model, 'mae': by_seed['mae'].mean(),
                   'sd_over_seeds': by_seed['mae'].std(), 'rmse': by_seed['rmse'].mean(), 'bias': by_seed['bias'].mean()}
            references = {'plain': model.split()[0]}
            if model in [f'CNN {name}' for name in POWERS]:
                references['stretched'] = model.replace('CNN', 'CNN stretched like')
            for label, reference in references.items():
                if reference != model:
                    difference = (absolute_error(predictions, magnitude)
                                  - absolute_error(models[reference][chosen], magnitude))
                    low, high = bootstrap_mean(difference, records.loc[chosen, 'earthquake'])
                    row |= {f'against_{label}': difference.mean(), f'{label}_low': low, f'{label}_high': high}
            rows.append(row)
    return pd.DataFrame(rows)


def strong_calls(records, models):
    """Records called strong at a threshold of 5.0, mean over seeds."""
    strong = records['magnitude'] >= STRONG_MAGNITUDE
    return pd.DataFrame({model: {'strong found': (predictions[strong] >= STRONG_MAGNITUDE).sum().mean(),
                                 'weaker called strong': (predictions[~strong] >= STRONG_MAGNITUDE).sum().mean()}
                         for model, predictions in models.items()}).T


def compare():
    records, models, factors = load_models()
    table = comparison_table(records, models)
    table.round(6).to_csv(COMPARISON, index=False)
    print(table.round(4).to_string(index=False))
    print('stretch factors:', factors)
    print(strong_calls(records, models))


if __name__ == '__main__':
    {'train': train, 'compare': compare}[sys.argv[1]]()
