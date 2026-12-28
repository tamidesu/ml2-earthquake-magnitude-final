import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from baselines import RESULTS
from cnn import MagnitudeCNN
from cnn_experiments import PREPARED, SEEDS, TUNING_WINDOW_S, best_settings, run, search
from compare_cnn import UNUSUAL_STATION
from evaluation import bootstrap_mean, summarize
from sequence_networks import MagnitudeAttention, MagnitudeGRU

NETWORKS = {'GRU': MagnitudeGRU, 'attention': MagnitudeAttention}
PARALLEL_RUNS = 2
STRONG_MAGNITUDE = 5
COMPARISON = RESULTS / 'network_comparison.csv'


def tuning_path(name):
    return RESULTS / f'network_tuning_{name}.csv'


def predictions_path(name):
    return RESULTS / f'network_predictions_{name}.csv'


def tune(name):
    with ProcessPoolExecutor(PARALLEL_RUNS) as pool:
        trials = search(pool, NETWORKS[name])
    pd.DataFrame(trials).round(5).to_csv(tuning_path(name), index=False)
    print(name, 'chosen:', best_settings(trials))


def train(name):
    settings = best_settings(pd.read_csv(tuning_path(name)).to_dict('records'))
    predictions = pd.read_csv(PREPARED / 'validation_records.csv', usecols=['trace_name'])
    with ProcessPoolExecutor(PARALLEL_RUNS) as pool:
        futures = [pool.submit(run, settings, TUNING_WINDOW_S, seed, NETWORKS[name]) for seed in SEEDS]
        for seed, future in zip(SEEDS, futures):
            _, prediction, history = future.result()
            predictions[f'{name}_seed{seed}'] = prediction
            print(f'{name}, seed {seed}: MAE {history["validation_mae"].min():.4f}, {len(history)} epochs', flush=True)
    predictions.round(4).to_csv(predictions_path(name), index=False)


def load_predictions():
    records = pd.read_csv(PREPARED / 'validation_records.csv',
                          usecols=['trace_name', 'earthquake', 'station', 'magnitude'])
    boosting = pd.read_csv(RESULTS / 'validation_predictions_baselines.csv', usecols=['trace_name', 'B2_3s'])
    cnn = pd.read_csv(RESULTS / 'validation_predictions_cnn.csv').filter(regex='trace_name|CNN_3s')
    predictions = records
    for other in [boosting, cnn] + [pd.read_csv(predictions_path(name)) for name in NETWORKS]:
        predictions = predictions.merge(other, on='trace_name', validate='one_to_one')
    assert len(predictions) == len(records)
    return predictions


def errors(predictions, model):
    """One column per seed. Boosting has a single column."""
    prefix = {'CNN': 'CNN_3s_seed', 'B2': 'B2_3s'}.get(model, f'{model}_seed')
    return predictions.filter(regex=f'^{prefix}').sub(predictions['magnitude'], axis=0)


def difference(predictions, model, reference):
    absolute = [errors(predictions, name).abs().mean(axis=1) for name in (model, reference)]
    change = absolute[0] - absolute[1]
    low, high = bootstrap_mean(change, predictions['earthquake'])
    return {'difference': change.mean(), 'low': low, 'high': high}


def comparison_table(predictions):
    rows = []
    for subset, chosen in [('all', predictions['station'].notna()),
                           (f'without {UNUSUAL_STATION}', predictions['station'] != UNUSUAL_STATION),
                           ('M5+', predictions['magnitude'] >= STRONG_MAGNITUDE)]:
        part = predictions[chosen].reset_index(drop=True)
        for model in ['B2', 'CNN', *NETWORKS]:
            by_seed = pd.DataFrame([summarize(part['magnitude'], part['magnitude'] + error)
                                    for _, error in errors(part, model).items()])
            row = {'records': subset, 'n': len(part), 'model': model, 'mae': by_seed['mae'].mean(),
                   'sd_over_seeds': by_seed['mae'].std(), 'rmse': by_seed['rmse'].mean(), 'bias': by_seed['bias'].mean()}
            for reference in ['CNN', 'B2']:
                if model != reference:
                    row |= {f'{key}_to_{reference}': value for key, value in difference(part, model, reference).items()}
            rows.append(row)
    return pd.DataFrame(rows)


def parameter_count(network):
    return sum(parameter.numel() for parameter in network(0).parameters())


def compare():
    predictions = load_predictions()
    table = comparison_table(predictions)
    table.round(6).to_csv(COMPARISON, index=False)
    print(table.round(4).T.to_string())
    print('parameters:', {name: parameter_count(network) for name, network in ({'CNN': MagnitudeCNN} | NETWORKS).items()})
    mean_errors = pd.DataFrame({name: errors(predictions, name).mean(axis=1) for name in ['B2', 'CNN', *NETWORKS]})
    print(mean_errors.corr().round(3).to_string())


if __name__ == '__main__':
    {'tune': tune, 'train': train, 'compare': compare}[sys.argv[1]](*sys.argv[2:])
