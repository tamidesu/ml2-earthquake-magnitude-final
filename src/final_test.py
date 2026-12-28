import sys

import numpy as np
import pandas as pd
import torch

from baselines import (BOOSTING_GRID, RESULTS, WINDOWS_S, Boosting, ClassicalRegression, ScaleMedian, model_inputs,
                       scale_flag)
from cnn import MagnitudeCNN, make_inputs, predict
from cnn_experiments import MODELS, SEEDS
from datasets import load_qz
from split import load_part

ABOUT_RECORD = ['earthquake', 'site', 'station', 'magnitude', 'magnitude_type', 'distance_km', 'depth_km', 'snr_db']


def load_qz_like_stead(**options):
    records, velocity = load_qz(**options)
    return records.assign(trace_name=records['record'], earthquake=records['event_id'], site=records['station'],
                          central_asia=True), velocity


def fit_baselines(train_records, train_velocity):
    settings = pd.read_csv(RESULTS / 'boosting_tuning.csv').loc[0, list(BOOSTING_GRID)].to_dict()
    trees = pd.read_csv(RESULTS / 'validation_baselines.csv').query('model == "B2"').set_index('seconds')['trees']
    fitted = {}
    for seconds in WINDOWS_S:
        train = model_inputs(train_records, train_velocity, seconds)
        models = {'B0': ScaleMedian(), 'B1': ClassicalRegression(), 'B2': Boosting(int(trees[seconds]), **settings)}
        fitted |= {(name, seconds): model.fit(*train) for name, model in models.items()}
    return fitted


def predict_all(records, velocity, baselines):
    predictions = records[['trace_name', *ABOUT_RECORD, 'central_asia']].copy()
    for (name, seconds), model in baselines.items():
        predictions[f'{name}_{seconds}s'] = model.predict(*model_inputs(records, velocity, seconds)[:2])
    for seconds in WINDOWS_S:
        inputs = make_inputs(velocity, scale_flag(records), seconds)
        for seed in SEEDS:
            model = MagnitudeCNN(dropout=0)
            model.load_state_dict(torch.load(MODELS / f'cnn_{seconds}s_seed{seed}.pt'))
            predictions[f'CNN_{seconds}s_seed{seed}'] = predict(model, inputs)
    assert np.isfinite(predictions.filter(regex='^(B|CNN)').to_numpy()).all()
    return predictions


def main(names):
    """`rehearsal` scores validation, which is already known. `final` scores the test part and QZ, once."""
    loaders = {'validation': lambda: load_part('validation'), 'test': lambda: load_part('test'), 'qz': load_qz_like_stead}
    files = {name: RESULTS / f'final_predictions_{name}.csv' for name in names}
    already_scored = [str(file) for file in files.values() if file.exists()]
    if already_scored:
        raise SystemExit(f'already scored, not repeated: {already_scored}')
    baselines = fit_baselines(*load_part('train'))
    for name, file in files.items():
        predictions = predict_all(*loaders[name](), baselines)
        predictions.round(5).to_csv(file, index=False)
        print(name, len(predictions), 'records saved')


if __name__ == '__main__':
    main({'rehearsal': ['validation'], 'final': ['test', 'qz']}[sys.argv[1]])
