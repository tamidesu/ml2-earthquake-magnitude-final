import numpy as np
import pandas as pd

from datasets import load_stead
from evaluation import MAGNITUDE_BINS
from select_stead import RAW

SPLIT = RAW.parents[1] / 'splits' / 'stead_split.csv'
HELD_OUT_SHARE = 0.1
CANDIDATE_SEEDS = range(200)


def split_by_site_and_earthquake(records, seed):
    """Sites go to one part each. Earthquakes seen in test leave validation and train, those in validation leave train."""
    rng = np.random.default_rng(seed)
    test_sites, validation_sites = set(), set()
    for _, region in records.groupby('central_asia'):
        sites = rng.permutation(np.sort(region['site'].unique()))
        held_out = max(1, round(HELD_OUT_SHARE * len(sites)))
        test_sites.update(sites[:held_out])
        validation_sites.update(sites[held_out:2 * held_out])

    in_test = records['site'].isin(test_sites)
    in_validation = records['site'].isin(validation_sites)
    test_earthquakes = records.loc[in_test, 'earthquake']
    in_validation_only = in_validation & ~records['earthquake'].isin(test_earthquakes)
    held_out_earthquakes = pd.concat([test_earthquakes, records.loc[in_validation_only, 'earthquake']])
    in_train = ~in_test & ~in_validation & ~records['earthquake'].isin(held_out_earthquakes)

    part = pd.Series('dropped', index=records.index)
    part[in_train], part[in_validation_only], part[in_test] = 'train', 'validation', 'test'
    return part


def magnitude_imbalance(records, part):
    """Largest difference between a part and the whole set in the share of any scale and magnitude bin."""
    cells = records['magnitude_type'] + pd.cut(records['magnitude'], MAGNITUDE_BINS, right=False).astype(str)
    shares = pd.crosstab(cells, part, normalize='columns')
    overall = cells.value_counts(normalize=True)
    return shares[['train', 'validation', 'test']].sub(overall, axis=0).abs().max().max()


def load_part(part, **options):
    records, velocity = load_stead(**options)
    saved = pd.read_csv(SPLIT)
    if not saved['trace_name'].equals(records['trace_name']):
        raise ValueError('the saved split belongs to a different set of records')
    chosen = (saved['part'] == part).to_numpy()
    return records[chosen].reset_index(drop=True), velocity[chosen]


def main():
    records, _ = load_stead()
    imbalance = {seed: magnitude_imbalance(records, split_by_site_and_earthquake(records, seed))
                 for seed in CANDIDATE_SEEDS}
    seed = min(imbalance, key=imbalance.get)
    print(f'seed {seed}: imbalance {imbalance[seed]:.3f}, median over seeds {np.median(list(imbalance.values())):.3f}')

    records['part'] = split_by_site_and_earthquake(records, seed)
    SPLIT.parent.mkdir(exist_ok=True)
    records[['trace_name', 'earthquake', 'site', 'part']].to_csv(SPLIT, index=False)
    print(records.groupby('part').agg(records=('site', 'size'), earthquakes=('earthquake', 'nunique'),
                                      sites=('site', 'nunique'), central_asia=('central_asia', 'sum'),
                                      strong=('magnitude', lambda m: (m >= 5).sum())).to_string())


if __name__ == '__main__':
    main()
