import numpy as np
import pandas as pd

from baselines import RESULTS
from evaluation import bootstrap_mean, summarize
from final_tables import model_errors

SPLIT_DATE = '2025-01-01'
SECONDS = 3
CORRECTED_MODELS = ['B1', 'B2', 'CNN']
FEW_EARTHQUAKES = [5, 10, 20, 40, 80]
DRAWS = 200
SEED = 42


def offset(prediction, magnitude):
    shift = (magnitude - prediction).median()
    return lambda new_prediction: new_prediction + shift


def straight_line(prediction, magnitude):
    slope, intercept = np.polyfit(prediction, magnitude, 1)
    return lambda new_prediction: intercept + slope * new_prediction


def seed_predictions(records, model):
    return records.filter(regex=f'^{model}_{SECONDS}s')


def corrected(model, fit, earlier, later):
    """Each CNN seed gets its own correction."""
    return pd.DataFrame({column: fit(earlier[column], earlier['magnitude'])(later[column])
                         for column in seed_predictions(earlier, model)})


def few_labels(earlier, later):
    """Error on the later records when the CNN offset comes from only a few earlier earthquakes."""
    rng = np.random.default_rng(SEED)
    earthquakes = earlier['earthquake'].unique()
    rows = []
    for count in FEW_EARTHQUAKES:
        maes = []
        for _ in range(DRAWS):
            sample = earlier[earlier['earthquake'].isin(rng.choice(earthquakes, count, replace=False))]
            errors = corrected('CNN', offset, sample, later).sub(later['magnitude'], axis=0)
            maes.append(errors.abs().mean().mean())
        rows.append({'earthquakes': count, 'mae': np.mean(maes), 'mae_5': np.percentile(maes, 5),
                     'mae_95': np.percentile(maes, 95)})
    return pd.DataFrame(rows)


def main():
    qz = pd.read_csv(RESULTS / 'final_predictions_qz.csv').query('magnitude_type == "mb"')
    qz = qz.assign(date=qz['trace_name'].str[:8].pipe(pd.to_datetime))
    earlier = qz[qz['date'] < SPLIT_DATE].reset_index(drop=True)
    later = qz[qz['date'] >= SPLIT_DATE].reset_index(drop=True)
    assert not set(earlier['earthquake']) & set(later['earthquake'])
    central_asia = pd.concat([pd.read_csv(RESULTS / f'final_predictions_{part}.csv') for part in ['validation', 'test']])
    central_asia = central_asia[central_asia['central_asia'] & (central_asia['magnitude_type'] == 'mb')]
    print(f'{len(earlier)} earlier and {len(later)} later QZ records, {len(central_asia)} from Central Asian STEAD')

    constant = earlier['magnitude'].median()
    constant_error = (later['magnitude'] - constant).abs()
    rows = [{'model': 'constant from earlier QZ', 'correction': 'none'}
            | summarize(later['magnitude'], pd.Series(constant, later.index))]
    predictions = {}
    for model in CORRECTED_MODELS:
        predictions[model, 'none'] = seed_predictions(later, model)
        predictions[model, 'offset'] = corrected(model, offset, earlier, later)
        predictions[model, 'line'] = corrected(model, straight_line, earlier, later)
        predictions[model, 'offset from Central Asian STEAD'] = corrected(model, offset, central_asia, later)
    for (model, correction), prediction in predictions.items():
        difference = prediction.sub(later['magnitude'], axis=0).abs().mean(axis=1) - constant_error
        low, high = bootstrap_mean(difference, later['earthquake'])
        runs = pd.DataFrame([summarize(later['magnitude'], prediction[column]) for column in prediction])
        rows.append({'model': model, 'correction': correction} | runs.mean().to_dict()
                    | {'against_constant': difference.mean(), 'low': low, 'high': high})
    results = pd.DataFrame(rows)
    results.round(6).to_csv(RESULTS / 'qz_adaptation.csv', index=False)
    print(results.round(3).to_string(index=False))

    shifts = model_errors(earlier, 'CNN', SECONDS).median().mean(), model_errors(later, 'CNN', SECONDS).median().mean()
    print('median CNN error before and from 2025: %.3f and %.3f' % shifts)
    few = few_labels(earlier, later)
    few.round(6).to_csv(RESULTS / 'qz_adaptation_few_labels.csv', index=False)
    print(few.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
