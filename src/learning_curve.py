import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from baselines import (BOOSTING_GRID, RESULTS, TUNING_WINDOW_S, Boosting, ClassicalRegression, best_number_of_trees,
                       model_inputs)
from cnn import MAX_EPOCHS, PATIENCE, MagnitudeCNN, predict, train_cnn
from cnn_experiments import MODELS, PREPARED, SEEDS, THREADS_PER_RUN, TUNING, best_settings, load_inputs
from compare_cnn import UNUSUAL_STATION
from evaluation import bootstrap_mean, summarize
from split import load_part

PASSES_PER_EPOCH = {10: 10, 25: 4, 50: 2}
PERCENTS = [*PASSES_PER_EPOCH, 100]
MODEL_NAMES = ['B1', 'B2', 'CNN']
PARALLEL_RUNS = 2
STRONG_MAGNITUDE = 5
PREDICTIONS = RESULTS / 'learning_curve_predictions.csv'
TRAINING = RESULTS / 'learning_curve_training.csv'
FINER_CHECKS = RESULTS / 'learning_curve_finer_checks.csv'
COMPARISON = RESULTS / 'learning_curve.csv'


def drawn_records(earthquake, percent, seed):
    """Positions of all records of randomly drawn earthquakes. Smaller draws of a seed lie inside its larger ones."""
    shuffled = np.random.default_rng(seed).permutation(earthquake.unique())
    chosen = shuffled[:round(len(shuffled) * percent / 100)]
    return np.flatnonzero(earthquake.isin(chosen))


def train_network(settings, percent, seed, finer_checks=False):
    """With finer checks the validation error is measured after every pass, for the same number of training steps."""
    torch.set_num_threads(THREADS_PER_RUN)
    train_inputs, train_magnitude, validation_inputs, validation_magnitude = load_inputs(TUNING_WINDOW_S)
    drawn = drawn_records(pd.read_csv(PREPARED / 'train_records.csv', usecols=['earthquake'])['earthquake'], percent, seed)
    passes = PASSES_PER_EPOCH[percent]
    epoch = drawn if finer_checks else np.tile(drawn, passes)
    checks = passes if finer_checks else 1
    model, history = train_cnn(settings, seed, train_inputs[epoch], train_magnitude.to_numpy()[epoch],
                               validation_inputs, validation_magnitude, patience=PATIENCE * checks,
                               max_epochs=MAX_EPOCHS * checks)
    train_mae = np.abs(predict(model, train_inputs[drawn]) - train_magnitude.to_numpy()[drawn]).mean()
    return predict(model, validation_inputs), train_mae, len(history)


def train_networks():
    settings = best_settings(pd.read_csv(TUNING).to_dict('records'))
    predictions, training = {}, []
    with ProcessPoolExecutor(PARALLEL_RUNS) as pool:
        futures = {(percent, seed): pool.submit(train_network, settings, percent, seed)
                   for percent in PASSES_PER_EPOCH for seed in SEEDS}
        for (percent, seed), future in futures.items():
            predictions[f'CNN_{percent}_seed{seed}'], train_mae, epochs = future.result()
            training.append({'model': 'CNN', 'percent': percent, 'seed': seed, 'train_mae': train_mae, 'epochs': epochs})
            print(training[-1], flush=True)
    return predictions, training


def check_smallest_size():
    """Added after the first results: at 10% every run was best at its first check, so it may have peaked earlier."""
    settings = best_settings(pd.read_csv(TUNING).to_dict('records'))
    percent = min(PASSES_PER_EPOCH)
    predictions = pd.read_csv(PREPARED / 'validation_records.csv', usecols=['trace_name'])
    with ProcessPoolExecutor(PARALLEL_RUNS) as pool:
        futures = [pool.submit(train_network, settings, percent, seed, finer_checks=True) for seed in SEEDS]
        for seed, future in zip(SEEDS, futures):
            predictions[f'CNN_{percent}_seed{seed}'], train_mae, passes = future.result()
            print(f'seed {seed}: training MAE {train_mae:.4f}, best after {passes - PATIENCE * PASSES_PER_EPOCH[percent]} passes',
                  flush=True)
    predictions.round(4).to_csv(FINER_CHECKS, index=False)
    records, all_predictions = load_predictions()
    finer = predictions.filter(regex='^CNN')
    print('MAE by seed:', finer.sub(records['magnitude'], axis=0).abs().mean().round(4).tolist())
    print('minus B2 at the same size:', np.round(paired_difference(records, finer, all_predictions['B2', percent]), 4))


def final_network_training_error():
    train_inputs, train_magnitude = load_inputs(TUNING_WINDOW_S)[:2]
    rows = []
    for seed in SEEDS:
        model = MagnitudeCNN(dropout=0)
        model.load_state_dict(torch.load(MODELS / f'cnn_{TUNING_WINDOW_S}s_seed{seed}.pt'))
        train_mae = np.abs(predict(model, train_inputs) - train_magnitude.to_numpy()).mean()
        rows.append({'model': 'CNN', 'percent': 100, 'seed': seed, 'train_mae': train_mae})
    return rows


def train_baselines():
    settings = pd.read_csv(RESULTS / 'boosting_tuning.csv').loc[0, list(BOOSTING_GRID)].to_dict()
    records, velocity = load_part('train')
    train, validation = model_inputs(records, velocity, TUNING_WINDOW_S), model_inputs(*load_part('validation'), TUNING_WINDOW_S)
    predictions, training = {}, []
    for percent in PASSES_PER_EPOCH:
        for seed in SEEDS:
            drawn = drawn_records(records['earthquake'], percent, seed)
            part = [values.iloc[drawn] for values in train]
            trees, _ = best_number_of_trees(settings, part, validation)
            for name, model in {'B1': ClassicalRegression(), 'B2': Boosting(trees, **settings)}.items():
                model.fit(*part)
                predictions[f'{name}_{percent}_seed{seed}'] = model.predict(*validation[:2])
                training.append({'model': name, 'percent': percent, 'seed': seed, 'records': len(drawn),
                                 'earthquakes': part_count(records, drawn, 'earthquake'),
                                 'sites': part_count(records, drawn, 'site'),
                                 'strong': (part[2] >= STRONG_MAGNITUDE).sum(),
                                 'train_mae': np.abs(model.predict(*part[:2]) - part[2]).mean()})
    return predictions, training


def part_count(records, drawn, column):
    return records[column].iloc[drawn].nunique()


def train():
    trace_names = pd.read_csv(PREPARED / 'validation_records.csv', usecols=['trace_name'])
    baseline_predictions, baseline_training = train_baselines()
    network_predictions, network_training = train_networks()
    trace_names.assign(**baseline_predictions, **network_predictions).round(4).to_csv(PREDICTIONS, index=False)
    pd.DataFrame(baseline_training + network_training + final_network_training_error()).round(5).to_csv(TRAINING, index=False)


def load_predictions():
    """Validation records and the predictions for each model and size, one column per seed."""
    records = pd.read_csv(PREPARED / 'validation_records.csv', usecols=['trace_name', 'earthquake', 'station', 'magnitude'])
    tables = [pd.read_csv(RESULTS / f'{name}.csv') for name in
              ['learning_curve_predictions', 'validation_predictions_baselines', 'validation_predictions_cnn']]
    assert all(table['trace_name'].equals(records['trace_name']) for table in tables)
    drawn, baselines, cnn = tables
    predictions = {(model, percent): drawn.filter(regex=f'^{model}_{percent}_') for model in MODEL_NAMES
                   for percent in PASSES_PER_EPOCH}
    predictions |= {('B1', 100): baselines[['B1_3s']], ('B2', 100): baselines[['B2_3s']],
                    ('CNN', 100): cnn.filter(regex='^CNN_3s_')}
    return records, predictions


def paired_difference(records, first, second):
    first, second = [predictions.sub(records['magnitude'], axis=0).abs().mean(axis=1) for predictions in (first, second)]
    low, high = bootstrap_mean(first - second, records['earthquake'])
    return (first - second).mean(), low, high


def comparison_table(records, predictions):
    """Each size against the next smaller one, and the CNN against B2 at the same size."""
    rows = []
    for subset, chosen in [('all', records['station'].notna()),
                           (f'without {UNUSUAL_STATION}', records['station'] != UNUSUAL_STATION),
                           ('M5+', records['magnitude'] >= STRONG_MAGNITUDE)]:
        part = records[chosen]
        for (model, percent), prediction in predictions.items():
            by_seed = pd.DataFrame([summarize(part['magnitude'], column) for _, column in prediction[chosen].items()])
            row = {'records': subset, 'n': len(part), 'model': model, 'percent': percent, 'mae': by_seed['mae'].mean(),
                   'sd_over_seeds': by_seed['mae'].std(), 'bias': by_seed['bias'].mean()}
            smaller = [size for size in PERCENTS if size < percent]
            if smaller:
                row |= zip(['against_smaller', 'smaller_low', 'smaller_high'],
                           paired_difference(part, prediction[chosen], predictions[model, smaller[-1]][chosen]))
            if model == 'CNN':
                row |= zip(['against_B2', 'B2_low', 'B2_high'],
                           paired_difference(part, prediction[chosen], predictions['B2', percent][chosen]))
            rows.append(row)
    return pd.DataFrame(rows).sort_values(['records', 'model', 'percent'], ignore_index=True)


def compare():
    table = comparison_table(*load_predictions())
    table.round(6).to_csv(COMPARISON, index=False)
    print(table.round(4).to_string(index=False))
    training = pd.read_csv(TRAINING)
    print(training.groupby(['model', 'percent']).mean().drop(columns='seed').round(3).to_string())


if __name__ == '__main__':
    {'train': train, 'compare': compare, 'finer': check_smallest_size}[sys.argv[1]]()
