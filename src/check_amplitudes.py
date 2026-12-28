import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from datasets import load_qz, load_stead
from select_stead import RAW, SAMPLES_BEFORE_P

RESULTS = RAW.parents[1] / 'results'
MAGNITUDE_BINS = [2.5, 3, 3.5, 4, 4.5, 5, 6]
BOOTSTRAP_ROUNDS = 1000
SEED = 42


def describe(records, velocity, dataset):
    peak = np.abs(velocity[:, SAMPLES_BEFORE_P:]).max(axis=1)
    return records.assign(dataset=dataset, log_peak=np.log10(peak))


def design(records):
    distance = np.hypot(records['distance_km'], records['depth_km'].fillna(10))
    return np.column_stack([np.ones(len(records)), records['magnitude'], np.log10(distance)])


def median_with_interval(records, rng):
    by_event = [group.to_numpy() for _, group in records.groupby('event_id')['offset']]
    medians = [np.median(np.concatenate([by_event[i] for i in rng.integers(len(by_event), size=len(by_event))]))
               for _ in range(BOOTSTRAP_ROUNDS)]
    low, high = np.percentile(medians, [2.5, 97.5])
    return pd.Series({'records': len(records), 'events': len(by_event), 'median_offset': records['offset'].median(),
                      'low': low, 'high': high, 'spread': records['offset'].std()})


def main():
    stead = describe(*load_stead(), 'STEAD, other regions')
    stead.loc[stead['central_asia'], 'dataset'] = 'STEAD, Central Asia'
    qz = describe(*load_qz(), 'QZ')
    columns = ['dataset', 'event_id', 'station', 'magnitude', 'magnitude_type', 'distance_km', 'depth_km', 'log_peak']
    records = pd.concat([stead[columns], qz[columns]], ignore_index=True)
    records = records[records['magnitude_type'] == 'mb'].copy()

    reference = records[records['dataset'] == 'STEAD, other regions']
    coefficients = np.linalg.lstsq(design(reference), reference['log_peak'], rcond=None)[0]
    records['offset'] = records['log_peak'] - design(records) @ coefficients
    print('reference fit: log10 peak = {:.2f} {:+.2f} M {:+.2f} log10 R'.format(*coefficients))

    rng = np.random.default_rng(SEED)
    offsets = pd.DataFrame({name: median_with_interval(group, rng) for name, group in records.groupby('dataset')}).T
    print(offsets.round(2).to_string())
    offsets.round(3).to_csv(RESULTS / 'gate1_offsets.csv', index_label='dataset')
    print(records[records['dataset'] == 'QZ'].groupby('station')['offset'].agg(['size', 'median']).round(2).to_string())

    records['bin'] = pd.cut(records['magnitude'], MAGNITUDE_BINS, right=False)
    at_100_km = records['log_peak'] - coefficients[2] * (np.log10(np.hypot(records['distance_km'],
                                                                           records['depth_km'].fillna(10))) - 2)
    records['log_peak_at_100_km'] = at_100_km
    table = records.pivot_table(index='bin', columns='dataset', values='log_peak_at_100_km',
                                aggfunc=['median', 'size'], observed=True)
    print(table.round(2).to_string())

    figure, axes = plt.subplots(figsize=(8, 5))
    styles = {'STEAD, other regions': ('#b8b8b8', 3), 'STEAD, Central Asia': ('#2a78d6', 8), 'QZ': ('#eb6834', 14)}
    for name, (color, size) in styles.items():
        group = records[records['dataset'] == name]
        axes.scatter(group['magnitude'], group['log_peak_at_100_km'], s=size, color=color, alpha=0.5, linewidths=0)
        medians = group.groupby('bin', observed=True).agg(magnitude=('magnitude', 'median'),
                                                          peak=('log_peak_at_100_km', 'median'),
                                                          records=('magnitude', 'size'))
        medians = medians[medians['records'] >= 8]
        axes.plot(medians['magnitude'], medians['peak'], 'o-', color=color, markeredgecolor='black', label=name)
    axes.set(xlabel='Catalogue magnitude (mb)', ylabel='log10 peak velocity in first 3 s, m/s, scaled to 100 km',
             title='P-wave amplitude at equal magnitude: QZ and STEAD')
    axes.legend()
    figure.tight_layout()
    figure.savefig(RESULTS / 'figures' / 'gate1_amplitudes.png', dpi=130)


if __name__ == '__main__':
    main()
