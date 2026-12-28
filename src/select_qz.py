from io import StringIO

import pandas as pd
import requests
from obspy.geodetics import kilometers2degrees, locations2degrees, degrees2kilometers
from obspy.taup import TauPyModel

from grouping import number_earthquakes
from select_stead import DEFAULT_SERVICE, DISTANCE_KM, MIN_S_MINUS_P, RAW, fetch_channel_table, read_table

EVENTS = RAW / 'qz_events.csv'
STATIONS = RAW / 'qz_stations.csv'
SELECTION = RAW / 'qz_selection.csv'
EVENTS_URL = 'https://www.seismicportal.eu/fdsnws/event/1/query'

PERIOD = ('2022-08-07', '2026-12-25')
MIN_MAGNITUDE = 3
SEARCH_MARGIN_DEG = 3
SAMPLE_RATE = 100
QUARRY = {'latitude': 41.08, 'longitude': 70.11, 'radius_km': 30}


def fetch_events(stations):
    params = {
        'start': PERIOD[0], 'end': PERIOD[1], 'minmag': MIN_MAGNITUDE, 'format': 'text', 'limit': 20000,
        'minlat': stations['Latitude'].min() - SEARCH_MARGIN_DEG,
        'maxlat': stations['Latitude'].max() + SEARCH_MARGIN_DEG,
        'minlon': stations['Longitude'].min() - SEARCH_MARGIN_DEG,
        'maxlon': stations['Longitude'].max() + SEARCH_MARGIN_DEG,
    }
    response = requests.get(EVENTS_URL, params=params, timeout=120)
    response.raise_for_status()
    events = pd.read_csv(StringIO(response.text), sep='|')
    events.columns = events.columns.str.strip('# ')
    return events


def drop_repeated_events(events):
    # EMSC sometimes lists one earthquake twice, once from another agency. Its own solution is preferred.
    events = events.assign(origin_time=pd.to_datetime(events['Time'], format='ISO8601').dt.tz_localize(None))
    events['earthquake'] = number_earthquakes(events['origin_time'], events['Latitude'], events['Longitude'])
    events['from_other_agency'] = events['MagAuthor'] != 'EMSC'
    unique = events.sort_values(['from_other_agency', 'origin_time']).drop_duplicates('earthquake')
    return unique.drop(columns=['earthquake', 'from_other_agency']).sort_values('origin_time')


def drop_quarry_blasts(events):
    # All 36 selected events in this circle happened between 06 and 14 UTC, daytime there, unlike earthquakes.
    degrees = locations2degrees(events['Latitude'], events['Longitude'], QUARRY['latitude'], QUARRY['longitude'])
    return events[degrees2kilometers(degrees) > QUARRY['radius_km']]


def pair_events_with_stations(events, stations):
    pairs = events.merge(stations, how='cross', suffixes=('', '_station'))
    recording = pairs['origin_time'] >= pd.to_datetime(pairs['StartTime'], format='ISO8601')
    degrees = locations2degrees(pairs['Latitude'], pairs['Longitude'],
                                pairs['Latitude_station'], pairs['Longitude_station'])
    pairs['distance_km'] = degrees2kilometers(degrees)
    return pairs[recording & pairs['distance_km'].between(*DISTANCE_KM)].copy()


def add_predicted_arrivals(pairs):
    model = TauPyModel('iasp91')

    def first_arrival(phases, depth_km, distance_km):
        return model.get_travel_times(depth_km, kilometers2degrees(distance_km), phases)[0].time

    places = list(zip(pairs['Depth/km'].clip(lower=0), pairs['distance_km']))
    pairs['p_travel_s'] = [first_arrival(['p', 'P'], *place) for place in places]
    pairs['s_travel_s'] = [first_arrival(['s', 'S'], *place) for place in places]
    return pairs


def main():
    if not STATIONS.exists():
        fetch_channel_table(DEFAULT_SERVICE, ['QZ'], 'HHZ').to_csv(STATIONS, index=False)
    stations = read_table(STATIONS)
    if not EVENTS.exists():
        fetch_events(stations).to_csv(EVENTS, index=False)
    listed = read_table(EVENTS)
    unique = drop_repeated_events(listed)
    events = drop_quarry_blasts(unique)

    pairs = pair_events_with_stations(events, stations)
    print(f'{len(listed)} listed events M{MIN_MAGNITUDE}+, {len(unique)} after removing repeats, '
          f'{len(events)} after removing quarry blasts')
    print(f'{len(pairs)} recordings at 10-200 km')
    pairs = add_predicted_arrivals(pairs)
    pairs = pairs[(pairs['s_travel_s'] - pairs['p_travel_s']) * SAMPLE_RATE >= MIN_S_MINUS_P]
    print(f'{len(pairs)} with S at least 3.5 s after P')

    selection = pd.DataFrame({
        'record': pairs['EventID'] + '_' + pairs['Station'],
        'event_id': pairs['EventID'],
        'origin_time': pairs['origin_time'],
        'latitude': pairs['Latitude'],
        'longitude': pairs['Longitude'],
        'depth_km': pairs['Depth/km'],
        'magnitude': pairs['Magnitude'],
        'magnitude_type': pairs['MagType'].str.lower(),
        'magnitude_author': pairs['MagAuthor'],
        'station': pairs['Station'],
        'distance_km': pairs['distance_km'].round(2),
        'predicted_p_time': pairs['origin_time'] + pd.to_timedelta(pairs['p_travel_s'], unit='s'),
        'predicted_s_minus_p_s': (pairs['s_travel_s'] - pairs['p_travel_s']).round(2),
        'sensitivity': pairs['Scale'],
    }).sort_values(['origin_time', 'station'])
    selection.to_csv(SELECTION, index=False)
    print(f'selected {len(selection)} records, {selection["event_id"].nunique()} events')
    print(selection['magnitude_type'].value_counts().to_string())
    print(selection['station'].value_counts().to_string())


if __name__ == '__main__':
    main()
