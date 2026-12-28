import pandas as pd

from baselines import BOOSTING_GRID, RESULTS, Boosting, model_inputs
from evaluation import summarize
from split import load_part

SECONDS = 3


def main():
    """How much of the B2 error on validation disappears when the true distance and depth are given."""
    train_records, train_velocity = load_part('train')
    records, velocity = load_part('validation')
    train_features, train_is_mb, train_magnitude = model_inputs(train_records, train_velocity, SECONDS)
    features, is_mb, magnitude = model_inputs(records, velocity, SECONDS)
    tuning = pd.read_csv(RESULTS / 'boosting_tuning.csv').loc[0]
    settings = tuning[list(BOOSTING_GRID)].to_dict()

    rows = []
    for extra in [[], ['distance_km'], ['distance_km', 'depth_km']]:
        model = Boosting(int(tuning['trees']), **settings).fit(train_features.join(train_records[extra]), train_is_mb,
                                                               train_magnitude)
        prediction = pd.Series(model.predict(features.join(records[extra]), is_mb))
        rows.append({'extra_inputs': ' and '.join(extra) or 'none'} | summarize(magnitude, prediction))
    results = pd.DataFrame(rows).round(6)
    results.to_csv(RESULTS / 'distance_reference.csv', index=False)
    print(results.to_string(index=False))


if __name__ == '__main__':
    main()
