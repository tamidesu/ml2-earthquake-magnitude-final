import pandas as pd

from baselines import BOOSTING_GRID, RESULTS, WINDOWS_S, Boosting, ClassicalRegression, ScaleMedian, model_inputs
from evaluation import summarize
from split import load_part, split_by_site_and_earthquake

REPEATS = 10


def main():
    """How much the baseline results depend on which stations are held out. Uses the training part only."""
    records, velocity = load_part('train')
    settings = pd.read_csv(RESULTS / 'boosting_tuning.csv').loc[0, list(BOOSTING_GRID)].to_dict()
    chosen = pd.read_csv(RESULTS / 'validation_baselines.csv').query('model == "B2"').set_index('seconds')['trees']

    rows = []
    for seconds in WINDOWS_S:
        features, is_mb, magnitude = model_inputs(records, velocity, seconds)
        for seed in range(REPEATS):
            part = split_by_site_and_earthquake(records, seed)
            fitted, held_out = part == 'train', part == 'test'
            models = {'B0': ScaleMedian(), 'B1': ClassicalRegression(),
                      'B2': Boosting(int(chosen[seconds]), **settings)}
            for name, model in models.items():
                model.fit(features[fitted], is_mb[fitted], magnitude[fitted])
                prediction = pd.Series(model.predict(features[held_out], is_mb[held_out]), magnitude[held_out].index)
                rows.append({'seconds': seconds, 'split': seed, 'model': name, 'records': held_out.sum()}
                            | summarize(magnitude[held_out], prediction))
    results = pd.DataFrame(rows)
    results.round(6).to_csv(RESULTS / 'repeated_splits_baselines.csv', index=False)

    print(results.groupby(['seconds', 'model'])[['mae', 'mean_bin_mae', 'bias']].agg(['mean', 'std']).round(3).to_string())
    mae = results.pivot(index=['seconds', 'split'], columns='model', values='mae')
    print('B2 better than B1 in', (mae['B2'] < mae['B1']).groupby('seconds').sum().to_dict(), f'of {REPEATS} splits')


if __name__ == '__main__':
    main()
