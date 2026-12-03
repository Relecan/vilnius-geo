"""
Vilnius GeoGuessr - data check.
Counts Mapillary images per Vilnius eldership (seniunija) so we know
which districts have enough photos to train on.

Setup (once):
    pip install osmnx geopandas mercantile mapbox-vector-tile requests
    Get a free token: https://www.mapillary.com/dashboard/developers
Run:
    MLY_TOKEN="MLY|..." python check_coverage.py
Output: a table in the terminal + coverage_by_district.csv
"""
import os
import time
import requests
import mercantile
import mapbox_vector_tile
import osmnx as ox
import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

TOKEN = os.environ["MLY_TOKEN"]
ZOOM = 14  # Mapillary's "image" layer lives at z14

# 1. District polygons from OpenStreetMap (21 elderships, admin_level=10)
d = ox.features_from_place(
    "Vilniaus miesto savivaldybė, Lithuania",
    {"boundary": "administrative", "admin_level": "10"},
)
d = d[d.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].reset_index()
type_col = "element" if "element" in d.columns else "element_type"
d = d[d[type_col] == "relation"][["name", "geometry"]].to_crs(4326)
print(f"Found {len(d)} districts: {', '.join(sorted(d['name']))}\n")

# 2. Pull Mapillary image points tile by tile
w, s, e, n = d.total_bounds
tiles = list(mercantile.tiles(w, s, e, n, ZOOM))
rows = []
for i, t in enumerate(tiles, 1):
    url = f"https://tiles.mapillary.com/maps/vtp/mly1_public/2/{t.z}/{t.x}/{t.y}"
    r = requests.get(url, params={"access_token": TOKEN}, timeout=30)
    if r.status_code != 200 or not r.content:
        continue
    layer = mapbox_vector_tile.decode(r.content).get("image")
    if not layer:
        continue
    ext = layer.get("extent", 4096)
    b = mercantile.xy_bounds(t)
    for f in layer["features"]:
        px, py = f["geometry"]["coordinates"]
        X = b.left + px / ext * (b.right - b.left)
        Y = b.bottom + py / ext * (b.top - b.bottom)  # decoder default: y-up
        lon, lat = mercantile.lnglat(X, Y)
        p = f["properties"]
        rows.append({
            "id": p.get("id"),
            "seq": p.get("sequence_id"),
            "pano": bool(p.get("is_pano")),
            "year": pd.to_datetime(p.get("captured_at"), unit="ms").year if p.get("captured_at") else None,
            "geometry": Point(lon, lat),
        })
    if i % 25 == 0:
        print(f"  tiles {i}/{len(tiles)}  images so far: {len(rows)}")
    time.sleep(0.05)

pts = gpd.GeoDataFrame(rows, crs=4326)
j = gpd.sjoin(pts, d, predicate="within")

# 3. Summary per district
summary = (
    j.groupby("name")
    .agg(
        images=("id", "count"),
        non_pano=("pano", lambda x: int((~x).sum())),
        sequences=("seq", "nunique"),
        newest_year=("year", "max"),
        median_year=("year", "median"),
    )
    .sort_values("images", ascending=False)
)
pd.set_option("display.width", 140)
print("\n", summary.to_string())
summary.to_csv("coverage_by_district.csv")
print("\nRule of thumb: a district is usable with >=500 non-pano images from >=30 sequences.")
