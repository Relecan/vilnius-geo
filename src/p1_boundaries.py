"""Phase 1 — Vilnius eldership (seniūnija) boundaries from OpenStreetMap.

Idempotent: if data/districts.geojson exists, reuse it. Otherwise fetch from OSM
(with an Overpass fallback) and save. Also writes results/districts_map.png.
"""
from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import geopandas as gpd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DISTRICTS_PATH = C.DATA / "districts.geojson"
APP_DISTRICTS_PATH = C.DATA / "districts_app.geojson"


def _short_name(osm_name: str) -> str:
    """'Senamiesčio seniūnija' -> 'Senamiestis'. Handle genitive -> nominative heuristically."""
    n = (osm_name or "").replace("seniūnija", "").strip()
    # common Lithuanian genitive endings on the eldership stem
    repl = [
        ("Senamiesčio", "Senamiestis"), ("Naujamiesčio", "Naujamiestis"),
        ("Žvėryno", "Žvėrynas"), ("Šnipiškių", "Šnipiškės"),
        ("Antakalnio", "Antakalnis"), ("Žirmūnų", "Žirmūnai"),
        ("Fabijoniškių", "Fabijoniškės"), ("Pašilaičių", "Pašilaičiai"),
        ("Justiniškių", "Justiniškės"), ("Karoliniškių", "Karoliniškės"),
        ("Lazdynų", "Lazdynai"), ("Šeškinės", "Šeškinė"),
        ("Verkių", "Verkiai"), ("Naujininkų", "Naujininkai"),
        ("Viršuliškių", "Viršuliškės"), ("Pilaitės", "Pilaitė"),
        ("Naujosios Vilnios", "Naujoji Vilnia"), ("Rasų", "Rasos"),
        ("Panerių", "Paneriai"), ("Grigiškių", "Grigiškės"),
        ("Vilkpėdės", "Vilkpėdė"), ("Naujosios", "Naujoji Vilnia"),
    ]
    for a, b in repl:
        if n.startswith(a):
            return b
    return n


def fetch_from_osm() -> gpd.GeoDataFrame:
    import osmnx as ox

    # City municipality boundary, used to drop neighbouring-municipality elderships.
    city = ox.geocode_to_gdf("Vilniaus miesto savivaldybė, Lithuania").to_crs(C.CRS_WGS84)
    city_poly = city.geometry.iloc[0]

    gdf = ox.features_from_place(
        "Vilniaus miesto savivaldybė, Lithuania",
        {"boundary": "administrative", "admin_level": "10"},
    )
    gdf = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].reset_index()
    type_col = "element" if "element" in gdf.columns else (
        "element_type" if "element_type" in gdf.columns else None
    )
    if type_col:
        gdf = gdf[gdf[type_col] == "relation"]
    gdf = gdf[["name", "geometry"]].dropna(subset=["name"]).to_crs(C.CRS_WGS84)
    # Only true elderships, and only those lying mostly inside the city municipality.
    gdf = gdf[gdf["name"].str.contains("seniūnija", na=False)]
    frac = gdf.geometry.apply(
        lambda g: g.intersection(city_poly).area / g.area if g.area else 0.0
    )
    gdf = gdf[frac > 0.5]
    gdf = gdf.drop_duplicates(subset=["name"]).reset_index(drop=True)
    return gdf


def fetch_from_overpass() -> gpd.GeoDataFrame:
    import requests
    from shapely.geometry import shape
    from shapely.ops import polygonize, unary_union

    q = (
        '[out:json][timeout:120];'
        'area["name"="Vilniaus m. savivaldybė"]["admin_level"="5"]->.a;'
        'rel(area.a)["boundary"="administrative"]["admin_level"="10"];'
        'out geom;'
    )
    r = requests.post("https://overpass-api.de/api/interpreter", data={"data": q}, timeout=180)
    r.raise_for_status()
    data = r.json()
    rows = []
    for el in data.get("elements", []):
        if el.get("type") != "relation":
            continue
        name = el.get("tags", {}).get("name")
        lines = []
        for m in el.get("members", []):
            if m.get("type") == "way" and "geometry" in m:
                coords = [(p["lon"], p["lat"]) for p in m["geometry"]]
                if len(coords) >= 2:
                    lines.append({"type": "LineString", "coordinates": coords})
        if not lines:
            continue
        geoms = [shape(g) for g in lines]
        polys = list(polygonize(unary_union(geoms)))
        if polys:
            rows.append({"name": name, "geometry": unary_union(polys)})
    return gpd.GeoDataFrame(rows, crs=C.CRS_WGS84)


def build() -> gpd.GeoDataFrame:
    if DISTRICTS_PATH.exists():
        print(f"[p1] reuse {DISTRICTS_PATH}")
        return gpd.read_file(DISTRICTS_PATH)

    try:
        gdf = fetch_from_osm()
        print(f"[p1] OSM returned {len(gdf)} polygons")
        if len(gdf) < 15:
            raise RuntimeError("too few polygons from OSM")
    except Exception as e:  # noqa: BLE001
        print(f"[p1] OSM path failed ({e}); trying Overpass")
        gdf = fetch_from_overpass()
        print(f"[p1] Overpass returned {len(gdf)} polygons")

    gdf["short"] = gdf["name"].map(_short_name)
    gdf = gdf.sort_values("short").reset_index(drop=True)
    gdf = gdf[["name", "short", "geometry"]]
    gdf.to_file(DISTRICTS_PATH, driver="GeoJSON")
    print(f"[p1] wrote {DISTRICTS_PATH} ({len(gdf)} districts)")
    return gdf


def make_app_geojson(gdf: gpd.GeoDataFrame) -> None:
    if APP_DISTRICTS_PATH.exists():
        print(f"[p1] reuse {APP_DISTRICTS_PATH}")
        return
    simp = gdf.copy()
    simp["geometry"] = simp.geometry.simplify(0.0003, preserve_topology=True)
    simp.to_file(APP_DISTRICTS_PATH, driver="GeoJSON")
    kb = APP_DISTRICTS_PATH.stat().st_size / 1024
    print(f"[p1] wrote {APP_DISTRICTS_PATH} ({kb:.0f} KB)")


def plot(gdf: gpd.GeoDataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 11))
    gdf.boundary.plot(ax=ax, color="black", linewidth=0.6)
    gdf.plot(ax=ax, column="short", cmap="tab20", alpha=0.5, legend=False)
    for _, row in gdf.iterrows():
        c = row.geometry.representative_point()
        ax.annotate(row["short"], (c.x, c.y), ha="center", fontsize=7)
    ax.set_title(f"Vilnius elderships (n={len(gdf)})")
    ax.set_axis_off()
    fig.tight_layout()
    out = C.RESULTS / "districts_map.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"[p1] wrote {out}")


if __name__ == "__main__":
    C.set_seed()
    gdf = build()
    print("[p1] districts:", ", ".join(sorted(gdf["short"].tolist())))
    make_app_geojson(gdf)
    plot(gdf)
