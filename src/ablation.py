from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from baselines import RESULTS
from cnn import Inputs, predict, train_cnn
from cnn_experiments import PREPARED, SEEDS, TUNING, best_settings, load_inputs

SECONDS = 3
PARALLEL_RUNS = 2
THREADS_PER_RUN = 4
SHORTEST_INPUT = 16
VARIANTS = ['no_shape', 'no_peak', 'no_scale_flag']


def remove(variant, inputs):
    """Replaces one part of the input by zeros. An empty waveform is also shortened, which only saves time."""
    shape, scalars = inputs.shape, inputs.scalars.clone()
    if variant == 'no_shape':
        shape = torch.zeros_like(shape[..., :SHORTEST_INPUT])
    elif variant == 'no_peak':
        scalars[:, 0] = 0
    elif variant == 'no_scale_flag':
        scalars[:, 1] = 0
    return Inputs(shape, scalars)


def run(variant, seed):
    torch.set_num_threads(THREADS_PER_RUN)
    train_inputs, train_magnitude, validation_inputs, validation_magnitude = load_inputs(SECONDS)
    train_inputs, validation_inputs = remove(variant, train_inputs), remove(variant, validation_inputs)
    settings = best_settings(pd.read_csv(TUNING).to_dict('records'))
    model, history = train_cnn(settings, seed, train_inputs, train_magnitude, validation_inputs, validation_magnitude)
    return predict(model, validation_inputs), len(history)


def main():
    predictions = pd.read_csv(PREPARED / 'validation_records.csv', usecols=['trace_name', 'earthquake', 'magnitude'])
    with ProcessPoolExecutor(PARALLEL_RUNS) as pool:
        futures = {(variant, seed): pool.submit(run, variant, seed) for variant in VARIANTS for seed in SEEDS}
        for (variant, seed), future in futures.items():
            prediction, epochs = future.result()
            predictions[f'{variant}_seed{seed}'] = prediction
            mae = (predictions[f'{variant}_seed{seed}'] - predictions['magnitude']).abs().mean()
            print(f'{variant}, seed {seed}: MAE {mae:.4f}, {epochs} epochs', flush=True)
    predictions.round(4).to_csv(RESULTS / 'ablation_predictions.csv', index=False)


if __name__ == '__main__':
    main()
