import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from torch import nn

from adapt_qz import SPLIT_DATE
from baselines import RESULTS
from cnn import HUBER_DELTA, MagnitudeCNN, make_inputs, predict
from cnn_experiments import MODELS, SEEDS
from evaluation import bootstrap_mean, summarize
from final_test import load_qz_like_stead

SECONDS = 3
VERSIONS = ['last layer', 'dense layers', 'whole network', 'from scratch']
LEARNING_RATES = {'from scratch': [1e-3, 3e-3, 1e-2]}
MAX_EPOCHS = {'from scratch': 200}
FINE_TUNING_RATES = [1e-4, 3e-4, 1e-3, 3e-3]
FINE_TUNING_EPOCHS = 60
BATCH_SIZE = 16
WEIGHT_DECAY = 1e-4
TIME_BLOCKS = 5
PARALLEL_RUNS = 3
THREADS_PER_RUN = 2
TUNING = RESULTS / 'qz_fine_tuning_cv.csv'
PREDICTIONS = RESULTS / 'qz_fine_tuning_predictions.csv'


def load_periods():
    """QZ mb records before 2025 and from 2025 on, each with its CNN inputs."""
    records, velocity = load_qz_like_stead()
    records['date'] = pd.to_datetime(records['trace_name'].str[:8])
    is_mb = records['magnitude_type'] == 'mb'
    periods = []
    for chosen in [is_mb & (records['date'] < SPLIT_DATE), is_mb & (records['date'] >= SPLIT_DATE)]:
        period = records[chosen].reset_index(drop=True)
        periods.append((period, make_inputs(velocity[chosen], np.ones(len(period)), SECONDS)))
    return periods


def time_blocks(records):
    """Consecutive blocks with about the same number of earthquakes. Records of one earthquake stay together."""
    order = records.groupby('earthquake')['trace_name'].min().sort_values().index
    block = pd.Series(np.arange(len(order)) * TIME_BLOCKS // len(order), order)
    return records['earthquake'].map(block).to_numpy()


def starting_model(version, seed, inputs, magnitude):
    if version == 'from scratch':
        torch.manual_seed(seed)
        model = MagnitudeCNN(dropout=0)
        model.use_training_statistics(inputs, magnitude)
        return model, list(model.parameters())

    model = MagnitudeCNN(dropout=0)
    model.load_state_dict(torch.load(MODELS / f'cnn_{SECONDS}s_seed{seed}.pt'))
    model.magnitude_mean += float(np.median(magnitude.numpy() - predict(model, inputs)))
    trained = {'last layer': model.head[-1], 'dense layers': model.head, 'whole network': model}[version]
    model.requires_grad_(False)
    trained.requires_grad_(True)
    return model, list(trained.parameters())


def fine_tune(version, learning_rate, epochs, seed, inputs, magnitude, new_inputs):
    """Predictions for the new records before training and after every epoch."""
    magnitude = torch.tensor(np.asarray(magnitude), dtype=torch.float32)
    model, trained = starting_model(version, seed, inputs, magnitude)
    optimizer = torch.optim.AdamW(trained, lr=learning_rate, weight_decay=WEIGHT_DECAY)
    loss_function = nn.HuberLoss(delta=HUBER_DELTA)
    torch.manual_seed(seed)
    predictions = [predict(model, new_inputs)]
    for _ in range(epochs):
        model.train(version == 'from scratch')
        for batch in torch.randperm(len(magnitude)).split(BATCH_SIZE):
            optimizer.zero_grad()
            loss_function(model(inputs[batch]), magnitude[batch]).backward()
            optimizer.step()
        predictions.append(predict(model, new_inputs))
    return np.stack(predictions)


def cross_validate(version, learning_rate):
    """Mean error after every epoch, over the held-out records and the seeds."""
    torch.set_num_threads(THREADS_PER_RUN)
    (records, inputs), _ = load_periods()
    magnitude, block = records['magnitude'].to_numpy(), time_blocks(records)
    epochs = MAX_EPOCHS.get(version, FINE_TUNING_EPOCHS)
    errors = np.empty((len(SEEDS), epochs + 1, len(records)))
    for seed in SEEDS:
        for held_out in range(TIME_BLOCKS):
            fit, new = np.flatnonzero(block != held_out), np.flatnonzero(block == held_out)
            predictions = fine_tune(version, learning_rate, epochs, seed, inputs[fit], magnitude[fit], inputs[new])
            errors[seed][:, new] = predictions - magnitude[new]
    return pd.DataFrame({'version': version, 'learning_rate': learning_rate, 'epochs': range(epochs + 1),
                         'cv_mae': np.abs(errors).mean(axis=(0, 2))})


def tune():
    trials = [(version, rate) for version in VERSIONS for rate in LEARNING_RATES.get(version, FINE_TUNING_RATES)]
    with ProcessPoolExecutor(PARALLEL_RUNS) as pool:
        table = pd.concat(pool.map(cross_validate, *zip(*trials)), ignore_index=True)
    table.round(6).to_csv(TUNING, index=False)
    print(chosen_settings().round(4).to_string())


def chosen_settings():
    table = pd.read_csv(TUNING)
    return table.loc[table.groupby('version')['cv_mae'].idxmin()].set_index('version').loc[VERSIONS]


def score():
    if PREDICTIONS.exists():
        raise SystemExit(f'already scored, not repeated: {PREDICTIONS}')
    (earlier, earlier_inputs), (later, later_inputs) = load_periods()
    predictions = later[['trace_name', 'earthquake', 'station', 'magnitude']].copy()
    for version, chosen in chosen_settings().iterrows():
        for seed in SEEDS:
            by_epoch = fine_tune(version, chosen['learning_rate'], int(chosen['epochs']), seed, earlier_inputs,
                                 earlier['magnitude'], later_inputs)
            predictions[f'{version}_seed{seed}'] = by_epoch[-1]
            if version == VERSIONS[0]:
                predictions[f'offset_seed{seed}'] = by_epoch[0]
    predictions.round(5).to_csv(PREDICTIONS, index=False)
    print(results_table(predictions).round(3).to_string(index=False))


def results_table(predictions):
    magnitude = predictions['magnitude']

    def error(version):
        return predictions.filter(regex=f'^{version}_seed').sub(magnitude, axis=0)

    rows = []
    for version in ['offset', *VERSIONS]:
        errors = error(version)
        difference = errors.abs().mean(axis=1) - error('offset').abs().mean(axis=1)
        low, high = bootstrap_mean(difference, predictions['earthquake'])
        runs = pd.DataFrame([summarize(magnitude, magnitude + errors[column]) for column in errors])
        rows.append({'version': version} | runs.mean().to_dict()
                    | {'mae_sd_over_seeds': runs['mae'].std(), 'against_offset': difference.mean(), 'low': low,
                       'high': high})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    {'tune': tune, 'score': score}[sys.argv[1]]()
