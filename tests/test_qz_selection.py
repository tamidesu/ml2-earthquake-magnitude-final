import pandas as pd

from select_qz import drop_quarry_blasts, drop_repeated_events


def event(event_id, time, latitude, author):
    return {'EventID': event_id, 'Time': time, 'Latitude': latitude, 'Longitude': 79.6, 'MagAuthor': author}


def test_one_earthquake_listed_by_two_agencies_is_kept_once():
    events = pd.DataFrame([
        event('other', '2022-12-28T17:16:36.5Z', 41.83, 'AUST'),
        event('emsc', '2022-12-28T17:16:37.2Z', 41.79, 'EMSC'),
    ])
    assert drop_repeated_events(events)['EventID'].tolist() == ['emsc']


def test_aftershock_and_distant_event_are_both_kept():
    events = pd.DataFrame([
        event('main', '2022-12-28T17:16:36Z', 41.8, 'EMSC'),
        event('aftershock', '2022-12-28T17:17:36Z', 41.8, 'EMSC'),
        event('distant', '2022-12-28T17:16:38Z', 48.0, 'EMSC'),
    ])
    assert len(drop_repeated_events(events)) == 3


def test_events_at_the_quarry_are_dropped():
    events = pd.DataFrame({'EventID': ['blast', 'earthquake'], 'Latitude': [41.1, 42.5], 'Longitude': [70.1, 80.5]})
    assert drop_quarry_blasts(events)['EventID'].tolist() == ['earthquake']
