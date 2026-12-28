import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from baselines import RESULTS, TUNING_WINDOW_S, WINDOWS_S, scale_flag
from cnn import MagnitudeCNN, Settings, make_inputs, predict, train_cnn
from select_stead import RAW
from split import load_part

PREPARED = RAW.parent / 'processed'
MODELS = RESULTS / 'models'
TUNING = RESULTS / 'cnn_tuning.csv'
TUNING_SEED = 42
SEEDS = range(5)
LEARNING_RATES = (3e-4, 1e-3, 3e-3, 1e-2)
RATES_BEYOND_THE_GRID = {3e-4: 1e-4, 1e-2: 3e-2}
PARALLEL_RUNS = 3
THREADS_PER_RUN = 3


def prepare_parts():
    """Saves train and validation once, so that parallel runs do not repeat the filtering."""
    PREPARED.mkdir(exist_ok=True)
    for part in ['train', 'validation']:
        records, velocity = load_part(part)
        np.save(PREPARED / f'{part}_velocity.npy', velocity.astype('float32'))
        records.to_csv(PREPARED / f'{part}_records.csv', index=False)


@lru_cache(maxsize=1)
def load_inputs(seconds):
    data = []
    for part in ['train', 'validation']:
        records = pd.read_csv(PREPARED / f'{part}_records.csv', usecols=['magnitude', 'magnitude_type'])
        velocity = np.load(PREPARED / f'{part}_velocity.npy', mmap_mode='r')
        data += [make_inputs(velocity, scale_flag(records), seconds), records['magnitude']]
    return data


def run(settings, seconds, seed, network=MagnitudeCNN, weight_power=0):
    torch.set_num_threads(THREADS_PER_RUN)
    model, history = train_cnn(settings, seed, *load_inputs(seconds), network, weight_power)
    return model.state_dict(), predict(model, load_inputs(seconds)[2]), pd.DataFrame(history)


def run_trials(pool, stage, candidates, network):
    futures = [pool.submit(run, settings, TUNING_WINDOW_S, TUNING_SEED, network) for settings in candidates]
    trials = []
    for settings, future in zip(candidates, futures):
        history = future.result()[2]
        best = history.loc[history['validation_mae'].idxmin()]
        trials.append({'stage': stage} | asdict(settings) | {'best_epoch': int(best['epoch']), 'epochs': len(history),
                                                             'validation_mae': best['validation_mae']})
        print(trials[-1], flush=True)
    return trials


def best_settings(trials):
    best = min(trials, key=lambda trial: trial['validation_mae'])
    return Settings(**{name: best[name] for name in asdict(Settings())})


def search(pool, network):
    """12 trials: first the learning rate, then dropout and weight decay, then the batch size."""
    trials = run_trials(pool, 'learning rate', [Settings(learning_rate=rate) for rate in LEARNING_RATES], network)
    outer_rate = RATES_BEYOND_THE_GRID.get(best_settings(trials).learning_rate)
    if outer_rate and network is not MagnitudeCNN:
        trials += run_trials(pool, 'learning rate', [Settings(learning_rate=outer_rate)], network)
    best = best_settings(trials)
    trials += run_trials(pool, 'regularisation', [
        replace(best, dropout=dropout, weight_decay=decay)
        for dropout in (0.0, 0.2, 0.4) for decay in (1e-4, 1e-2)
        if (dropout, decay) != (best.dropout, best.weight_decay)], network)
    best = best_settings(trials)
    return trials + run_trials(pool, 'batch size', [replace(best, batch_size=size) for size in (64, 256, 512)], network)


def tune():
    with ProcessPoolExecutor(PARALLEL_RUNS) as pool:
        trials = search(pool, MagnitudeCNN)
    pd.DataFrame(trials).round(5).to_csv(TUNING, index=False)
    print('chosen:', best_settings(trials))


def train_seeds():
    settings = best_settings(pd.read_csv(TUNING).to_dict('records'))
    MODELS.mkdir(exist_ok=True)
    validation = pd.read_csv(PREPARED / 'validation_records.csv', usecols=['trace_name'])
    histories = []
    with ProcessPoolExecutor(PARALLEL_RUNS) as pool:
        futures = {(seconds, seed): pool.submit(run, settings, seconds, seed) for seconds in WINDOWS_S for seed in SEEDS}
        for (seconds, seed), future in futures.items():
            state, prediction, history = future.result()
            torch.save(state, MODELS / f'cnn_{seconds}s_seed{seed}.pt')
            validation[f'CNN_{seconds}s_seed{seed}'] = prediction
            histories.append(history.assign(seconds=seconds, seed=seed))
            print(f'{seconds} s, seed {seed}: MAE {history["validation_mae"].min():.4f}, {len(history)} epochs', flush=True)
    validation.round(4).to_csv(RESULTS / 'validation_predictions_cnn.csv', index=False)
    pd.concat(histories).round(5).to_csv(RESULTS / 'cnn_histories.csv', index=False)


if __name__ == '__main__':
    {'prepare': prepare_parts, 'tune': tune, 'train': train_seeds}[sys.argv[1]]()
