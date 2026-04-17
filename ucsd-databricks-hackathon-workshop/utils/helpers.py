# Shared utility functions for the hackathon workshop

import requests
from pyspark.sql.functions import lit, radians, sin, cos, asin, sqrt


def fetch_usgs_earthquakes(min_magnitude=4.5, period="month"):
    """
    Fetch earthquake data from USGS API.

    Args:
        min_magnitude: Minimum magnitude (1.0, 2.5, 4.5, significant)
        period: Time period (hour, day, week, month)

    Returns:
        dict: GeoJSON response
    """
    mag_map = {1.0: "1.0", 2.5: "2.5", 4.5: "4.5"}
    mag_str = mag_map.get(min_magnitude, "significant")
    url = f"https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/{mag_str}_{period}.geojson"
    response = requests.get(url)
    response.raise_for_status()
    return response.json()


def geojson_to_records(geojson_data):
    """Convert USGS GeoJSON response to flat list of dicts."""
    records = []
    for feature in geojson_data["features"]:
        props = feature["properties"]
        coords = feature["geometry"]["coordinates"]
        records.append({
            "id": feature["id"],
            "magnitude": props["mag"],
            "place": props["place"],
            "time_ms": props["time"],
            "tsunami": props["tsunami"],
            "longitude": coords[0],
            "latitude": coords[1],
            "depth_km": coords[2],
            "felt": props.get("felt"),
            "significance": props.get("sig"),
        })
    return records


def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate distance between two points on Earth in km using Haversine formula.
    Works with PySpark column expressions.
    """
    R = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    c = 2 * asin(sqrt(a))
    return R * c
