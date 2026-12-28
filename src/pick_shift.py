import numpy as np
import pandas as pd

from baselines import RESULTS
from final_tables import MODELS, model_errors
from final_test import fit_baselines, load_qz_like_stead, predict_all
from processing import SAMPLE_RATE
from select_stead import SAMPLES_BEFORE_P
from split import load_part

SHIFTS_S = [-0.5, -0.2, -0.1, 0, 0.1, 0.2, 0.5]
WINDOWS_S = [1, 3]
LONGEST_SHIFT_S = max(SHIFTS_S)


def move_pick(velocity, shift_s, seconds_after_p=3):
    """The record as the models would see it with P picked `shift_s` later. Models read nothing before the pick."""
    first = SAMPLES_BEFORE_P + round(shift_s * SAMPLE_RATE)
    moved = np.zeros((len(velocity), SAMPLES_BEFORE_P + seconds_after_p * SAMPLE_RATE))
    moved[:, SAMPLES_BEFORE_P:] = velocity[:, first:first + seconds_after_p * SAMPLE_RATE]
    return moved


def main():
    baselines = fit_baselines(*load_part('train'))
    datasets = {'STEAD test': load_part('test', seconds_after_p=3 + LONGEST_SHIFT_S),
                'QZ mb': load_qz_like_stead(seconds_after_p=3 + LONGEST_SHIFT_S)}
    rows = []
    for name, (records, velocity) in datasets.items():
        for shift in SHIFTS_S:
            predictions = predict_all(records, move_pick(velocity, shift), baselines)
            if name == 'QZ mb':
                predictions = predictions[predictions['magnitude_type'] == 'mb']
            for model in MODELS:
                for seconds in WINDOWS_S:
                    errors = model_errors(predictions, model, seconds)
                    rows.append({'data': name, 'shift_s': shift, 'model': model, 'seconds': seconds,
                                 'mae': errors.abs().mean().mean(), 'bias': errors.mean().mean()})
        print(name, 'done', flush=True)
    results = pd.DataFrame(rows)
    results.round(6).to_csv(RESULTS / 'pick_shift.csv', index=False)
    for value in ['mae', 'bias']:
        print(value, results.pivot(index=['data', 'seconds', 'model'], columns='shift_s', values=value).round(3), sep='\n')


if __name__ == '__main__':
    main()
