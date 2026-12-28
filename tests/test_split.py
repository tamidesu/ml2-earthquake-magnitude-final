import numpy as np
import pandas as pd

from grouping import number_earthquakes, number_sites
from split import SPLIT, split_by_site_and_earthquake


def random_records():
    rng = np.random.default_rng(0)
    return pd.DataFrame({'site': rng.integers(100, size=5000), 'earthquake': rng.integers(1500, size=5000),
                         'central_asia': False})


def shared_values(records, column):
    parts = [set(records.loc[records['part'] == name, column]) for name in ['train', 'validation', 'test']]
    return len(parts[0] & parts[1]) + len(parts[0] & parts[2]) + len(parts[1] & parts[2])


def test_parts_share_no_site_and_no_earthquake():
    records = random_records()
    records['part'] = split_by_site_and_earthquake(records, seed=1)
    assert set(records['part']) == {'train', 'validation', 'test', 'dropped'}
    assert shared_values(records, 'site') == 0
    assert shared_values(records, 'earthquake') == 0


def test_saved_split_shares_no_site_and_no_earthquake():
    records = pd.read_csv(SPLIT)
    assert shared_values(records, 'site') == 0
    assert shared_values(records, 'earthquake') == 0


def test_same_seed_gives_the_same_split():
    records = random_records()
    assert split_by_site_and_earthquake(records, 3).equals(split_by_site_and_earthquake(records, 3))


def test_one_earthquake_under_two_catalogue_ids_gets_one_number():
    times = pd.to_datetime(pd.Series(['2010-01-01 00:00:05', '2010-01-02 00:00:00', '2010-01-01 00:00:04']))
    numbers = number_earthquakes(times, pd.Series([35.0, 35.0, 35.05]), pd.Series([-117.0, -117.0, -117.0]))
    assert numbers[0] == numbers[2] != numbers[1]


def test_two_instruments_at_one_place_share_a_site():
    sites = number_sites(np.array([35.0, 35.001, 36.0]), np.array([-117.0, -117.0, -117.0]))
    assert sites[0] == sites[1] != sites[2]
