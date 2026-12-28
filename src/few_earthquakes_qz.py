from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from torch import nn

from adapt_qz import FEW_EARTHQUAKES, corrected, offset, straight_line
from baselines import RESULTS
from cnn import HUBER_DELTA, predict
from cnn_experiments import SEEDS
from evaluation import bootstrap_mean
from fine_tune_qz import BATCH_SIZE, WEIGHT_DECAY, chosen_settings, load_periods, starting_model

DRAWS = 30
MAX_STEPS = 1000
STEPS_BETWEEN_CHECKS = 50
PARALLEL_RUNS = 3
THREADS_PER_RUN = 2
OURS = 'CNN from STEAD with offset'
NETWORK = 'network, QZ only'
LINE = 'line from peak velocity, QZ only'
CONSTANT = 'median magnitude'
MODELS = [OURS, NETWORK, LINE, CONSTANT]
ERRORS = RESULTS / 'qz_few_earthquakes_errors.csv'


@lru_cache(maxsize=1)
def periods_with_predictions():
    saved = pd.read_csv(RESULTS / 'final_predictions_qz.csv').filter(regex='trace_name|CNN_3s')
    return [(records[['trace_name', 'earthquake', 'magnitude']].merge(saved, on='trace_name', validate='one_to_one'), inputs)
            for records, inputs in load_periods()]


def train_in_steps(learning_rate, seed, inputs, magnitude, new_inputs):
    """Trains from random weights and predicts the new records after every 50 steps."""
    magnitude = torch.tensor(np.asarray(magnitude), dtype=torch.float32)
    model, weights = starting_model('from scratch', seed, inputs, magnitude)
    optimizer = torch.optim.AdamW(weights, lr=learning_rate, weight_decay=WEIGHT_DECAY)
    loss_function = nn.HuberLoss(delta=HUBER_DELTA)
    predictions = [predict(model, new_inputs)]
    model.train()
    batches = []
    for step in range(1, MAX_STEPS + 1):
        batches = batches or list(torch.randperm(len(magnitude)).split(BATCH_SIZE))
        batch = batches.pop()
        optimizer.zero_grad()
        loss_function(model(inputs[batch]), magnitude[batch]).backward()
        optimizer.step()
        if step % STEPS_BETWEEN_CHECKS == 0:
            predictions.append(predict(model, new_inputs))
            model.train()
    return np.stack(predictions)


def simple_errors(sample, sample_peak, later, later_peak):
    """Absolute error of every later record for the models that need no training steps."""
    magnitude = later['magnitude']
    line = straight_line(sample_peak, sample['magnitude'])(later_peak)
    return pd.DataFrame({
        OURS: corrected('CNN', offset, sample, later).sub(magnitude, axis=0).abs().mean(axis=1),
        LINE: (line - magnitude).abs(),
        CONSTANT: (sample['magnitude'].median() - magnitude).abs(),
    })


def run_draw(count, draw, learning_rate):
    torch.set_num_threads(THREADS_PER_RUN)
    (earlier, earlier_inputs), (later, later_inputs) = periods_with_predictions()
    rng = np.random.default_rng([count, draw])
    chosen = earlier['earthquake'].isin(rng.choice(earlier['earthquake'].unique(), count, replace=False)).to_numpy()
    inside, outside = np.flatnonzero(chosen), np.flatnonzero(~chosen)

    errors = simple_errors(earlier.iloc[inside], earlier_inputs.scalars[inside, 0].numpy(), later,
                           later_inputs.scalars[:, 0].numpy())
    errors = errors.assign(earthquakes=count, draw=draw, trace_name=later['trace_name'], earthquake=later['earthquake'])
    new_inputs = type(later_inputs)(torch.cat([earlier_inputs.shape[outside], later_inputs.shape]),
                                    torch.cat([earlier_inputs.scalars[outside], later_inputs.scalars]))
    predictions = train_in_steps(learning_rate, draw % len(SEEDS), earlier_inputs[inside],
                                 earlier['magnitude'].iloc[inside], new_inputs)
    outside_mae = np.abs(predictions[:, :len(outside)] - earlier['magnitude'].to_numpy()[outside]).mean(axis=1)
    later_errors = np.abs(predictions[:, len(outside):] - later['magnitude'].to_numpy())
    return errors, outside_mae, later_errors


def with_best_steps(draws):
    """Adds the network at the number of steps that is best on earlier records outside the draws."""
    best = int(np.mean([outside_mae for _, outside_mae, _ in draws], axis=0).argmin())
    tables = [errors.assign(**{NETWORK: later_errors[best]}) for errors, _, later_errors in draws]
    return pd.concat(tables, ignore_index=True), best * STEPS_BETWEEN_CHECKS


def results_table(errors):
    rows = []
    for count, group in errors.groupby('earthquakes'):
        first_and_means = {'earthquake': 'first'} | dict.fromkeys(MODELS, 'mean')
        by_record = group.groupby('trace_name').agg(first_and_means)
        for model in MODELS:
            by_draw = group.groupby('draw')[model].mean()
            row = {'earthquakes': count, 'model': model, 'mae': by_draw.mean(), 'mae_5': by_draw.quantile(0.05),
                   'mae_95': by_draw.quantile(0.95)}
            if model != OURS:
                difference = by_record[OURS] - by_record[model]
                low, high = bootstrap_mean(difference, by_record['earthquake'])
                row |= {'ours_minus_model': difference.mean(), 'low': low, 'high': high}
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    if ERRORS.exists():
        raise SystemExit(f'already scored, not repeated: {ERRORS}')
    learning_rate = chosen_settings().loc['from scratch', 'learning_rate']
    tables = []
    with ProcessPoolExecutor(PARALLEL_RUNS) as pool:
        futures = {count: [pool.submit(run_draw, count, draw, learning_rate) for draw in range(DRAWS)]
                   for count in FEW_EARTHQUAKES}
        for count, runs in futures.items():
            table, steps = with_best_steps([run.result() for run in runs])
            tables.append(table)
            print(f'{count} earthquakes: network trained for {steps} of {MAX_STEPS} steps', flush=True)
    errors = pd.concat(tables, ignore_index=True)
    errors.round(5).to_csv(ERRORS, index=False)
    print(results_table(errors).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
