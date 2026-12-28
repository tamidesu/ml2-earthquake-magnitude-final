import numpy as np
import pandas as pd
from obspy.geodetics import degrees2kilometers, locations2degrees
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

SAME_EVENT_SECONDS = 10
SAME_EVENT_KM = 100
SAME_SITE_KM = 1
EARTH_RADIUS_KM = 6371


def number_earthquakes(times, latitudes, longitudes):
    """One number per physical earthquake, even if catalogues list it under different ids."""
    origins = pd.DataFrame({'time': times, 'latitude': latitudes, 'longitude': longitudes}).sort_values('time')
    previous = origins.shift()
    gap_s = (origins['time'] - previous['time']).dt.total_seconds()
    gap_km = degrees2kilometers(locations2degrees(origins['latitude'], origins['longitude'],
                                                  previous['latitude'], previous['longitude']))
    repeats_previous = (gap_s < SAME_EVENT_SECONDS) & (gap_km < SAME_EVENT_KM)
    return (~repeats_previous).cumsum().reindex(times.index)


def number_sites(latitudes, longitudes):
    """One number per location: stations closer than 1 km share it."""
    latitude, longitude = np.radians(latitudes), np.radians(longitudes)
    points = EARTH_RADIUS_KM * np.column_stack([np.cos(latitude) * np.cos(longitude),
                                                np.cos(latitude) * np.sin(longitude), np.sin(latitude)])
    pairs = cKDTree(points).query_pairs(SAME_SITE_KM, output_type='ndarray')
    links = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(points), len(points)))
    return connected_components(links, directed=False)[1]
