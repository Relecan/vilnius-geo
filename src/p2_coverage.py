"""Phase 2 — Mapillary coverage check (go/no-go gate).

Downloads z14 coverage vector tiles over the Vilnius municipality bbox (cached),
decodes image points, spatial-joins to districts, flags usable photos, writes
coverage_by_district.csv + coverage_map.png, and selects the classes.

Idempotent: cached tiles under data/raw/tiles/, points cached to data/raw/points.parquet.
"""
from __future__ import annotations

import concurrent.futures as cf
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import geopandas as gpd  # noqa: E402
import mapbox_vector_tile as mvt  # noqa: E402
import mercantile  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
from shapely.geometry import Point, box  # noqa: E402

ZOOM = 14
TILE_DIR = C.RAW / "tiles"
POINTS_PATH = C.RAW / "points.parquet"
COVERAGE_CSV = C.DATA / "coverage_by_district.csv"

TARGET = list(C.TARGET_CLASSES)
REPLACEMENTS = ["Justiniškės", "Karoliniškės", "Lazdynai", "Šeškinė",
                "Viršuliškės", "Naujininkai", "Verkiai", "Pilaitė"]
SOVIET = {"Žirmūnai", "Fabijoniškės", "Pašilaičiai", "Justiniškės",
          "Karoliniškės", "Lazdynai", "Šeškinė", "Viršuliškės"}


def tile_url(t) -> str:
    return f"https://tiles.mapillary.com/maps/vtp/mly1_public/2/{t.z}/{t.x}/{t.y}"


def fetch_tile(t, token: str) -> bytes | None:
    cache = TILE_DIR / f"{t.z}_{t.x}_{t.y}.mvt"
    if cache.exists():
        return cache.read_bytes() or None
    for attempt in range(5):
        try:
            r = requests.get(tile_url(t), params={"access_token": token}, timeout=30)
            if r.status_code == 200:
                cache.write_bytes(r.content)
                return r.content or None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            # 4xx other: cache empty to avoid refetch
            cache.write_bytes(b"")
            return None
        except requests.RequestException:
            time.sleep(2 ** attempt)
    return None


def decode_tile(content: bytes, t, flip_y: bool) -> list[dict]:
    try:
        decoded = mvt.decode(content)
    except Exception:  # noqa: BLE001
        return []
    layer = decoded.get("image")
    if not layer:
        return []
    ext = layer.get("extent", 4096)
    b = mercantile.xy_bounds(t)
    out = []
    for f in layer["features"]:
        geom = f["geometry"]
        if geom["type"] != "Point":
            continue
        px, py = geom["coordinates"]
        X = b.left + px / ext * (b.right - b.left)
        yy = (ext - py) if flip_y else py
        Y = b.bottom + yy / ext * (b.top - b.bottom)
        lon, lat = mercantile.lnglat(X, Y)
        p = f["properties"]
        ca = p.get("captured_at")
        out.append({
            "id": str(p.get("id")),
            "seq": p.get("sequence_id"),
            "pano": bool(p.get("is_pano")),
            "captured_at": ca,
            "lon": lon, "lat": lat,
        })
    return out


def determine_flip(sample_tile, token: str) -> bool:
    """Return True if y must be flipped: pick the orientation putting more points in-bounds."""
    content = fetch_tile(sample_tile, token)
    if not content:
        return False
    b = mercantile.xy_bounds(sample_tile)
    west, south = mercantile.lnglat(b.left, b.bottom)
    east, north = mercantile.lnglat(b.right, b.top)
    bb = box(min(west, east), min(south, north), max(west, east), max(south, north))
    frac = {}
    for flip in (False, True):
        pts = decode_tile(content, sample_tile, flip)
        if not pts:
            frac[flip] = 0.0
            continue
        inside = sum(bb.contains(Point(p["lon"], p["lat"])) for p in pts)
        frac[flip] = inside / len(pts)
    flip = frac.get(True, 0) > frac.get(False, 0)
    print(f"[p2] y-orientation in-bounds frac: no-flip={frac.get(False,0):.2f} "
          f"flip={frac.get(True,0):.2f} -> flip_y={flip}")
    return flip


def collect_points(districts: gpd.GeoDataFrame, token: str) -> gpd.GeoDataFrame:
    if POINTS_PATH.exists():
        print(f"[p2] reuse {POINTS_PATH}")
        df = pd.read_parquet(POINTS_PATH)
        return gpd.GeoDataFrame(
            df, geometry=gpd.points_from_xy(df.lon, df.lat), crs=C.CRS_WGS84)

    w, s, e, n = districts.total_bounds
    tiles = list(mercantile.tiles(w, s, e, n, ZOOM))
    print(f"[p2] {len(tiles)} z{ZOOM} tiles over bbox")

    # verify y orientation on a central (Old Town) tile
    ot = districts[districts["short"] == "Senamiestis"].geometry.iloc[0].representative_point()
    center_tile = mercantile.tile(ot.x, ot.y, ZOOM)
    flip_y = determine_flip(center_tile, token)

    # download all tiles (cached) with a thread pool, concurrency 8
    def _dl(t):
        return t, fetch_tile(t, token)

    contents = {}
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for i, (t, content) in enumerate(ex.map(_dl, tiles), 1):
            if content:
                contents[(t.x, t.y)] = content
            if i % 50 == 0:
                print(f"[p2] fetched {i}/{len(tiles)} tiles")

    rows = []
    for t in tiles:
        content = contents.get((t.x, t.y))
        if content:
            rows.extend(decode_tile(content, t, flip_y))
    print(f"[p2] decoded {len(rows)} raw image points")

    df = pd.DataFrame(rows).drop_duplicates(subset=["id"])
    pts = gpd.GeoDataFrame(
        df, geometry=gpd.points_from_xy(df.lon, df.lat), crs=C.CRS_WGS84)
    # spatial join to districts
    pts = gpd.sjoin(pts, districts[["short", "geometry"]], predicate="within", how="inner")
    pts = pts.rename(columns={"short": "district"}).drop(columns=["index_right"])
    # year
    pts["year"] = pd.to_datetime(pts["captured_at"], unit="ms", errors="coerce").dt.year
    pts.drop(columns="geometry").to_parquet(POINTS_PATH, index=False)
    print(f"[p2] {len(pts)} points inside districts -> {POINTS_PATH}")
    return pts


def mark_usable(pts: gpd.GeoDataFrame, districts: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """usable = not pano, year>=2015, >100 m inside its district border (EPSG:3346)."""
    pts_m = pts.to_crs(C.CRS_LKS94).copy()
    dist_m = districts.to_crs(C.CRS_LKS94)[["short", "geometry"]]
    bmap = dict(zip(dist_m["short"], dist_m.geometry.boundary))
    # vectorized distance-to-boundary, per district (fast C path)
    pts_m["dist_to_border_m"] = 0.0
    for name, bgeom in bmap.items():
        mask = pts_m["district"] == name
        if mask.any():
            pts_m.loc[mask, "dist_to_border_m"] = pts_m.loc[mask].geometry.distance(bgeom).values
    pts = pts.copy()
    pts["dist_to_border_m"] = pts_m["dist_to_border_m"].values
    pts["usable"] = (
        (~pts["pano"].astype(bool))
        & (pts["year"].fillna(0) >= 2015)
        & (pts["dist_to_border_m"] > 100)
    )
    return pts


def summarise(pts: gpd.GeoDataFrame) -> pd.DataFrame:
    g = pts.groupby("district")
    summary = pd.DataFrame({
        "total": g.size(),
        "usable": g["usable"].sum().astype(int),
        "sequences_usable": pts[pts.usable].groupby("district")["seq"].nunique(),
        "median_year": g["year"].median(),
    }).fillna(0)
    summary["sequences_usable"] = summary["sequences_usable"].astype(int)
    summary = summary.sort_values("usable", ascending=False)
    summary.to_csv(COVERAGE_CSV)
    print(f"[p2] wrote {COVERAGE_CSV}")
    print(summary.to_string())
    return summary


def select_classes(summary: pd.DataFrame) -> list[str]:
    MIN_PHOTOS, MIN_SEQ = 400, 25

    def qualifies(d, thr=MIN_PHOTOS):
        if d not in summary.index:
            return False
        return summary.loc[d, "usable"] >= thr and summary.loc[d, "sequences_usable"] >= MIN_SEQ

    chosen, log = [], []
    for d in TARGET:
        thr = 250 if d == "Naujamiestis" else MIN_PHOTOS
        if qualifies(d, thr):
            chosen.append(d)
            log.append(f"{d}: OK ({int(summary.loc[d,'usable'])} usable, thr {thr})")
        elif d == "Naujamiestis":
            chosen.append(d)  # must stay
            log.append(f"{d}: KEPT despite shortfall ({int(summary.loc[d,'usable']) if d in summary.index else 0} usable) — demo venue")
        else:
            prefer_soviet = d in SOVIET
            pool = ([r for r in REPLACEMENTS if r in SOVIET]
                    + [r for r in REPLACEMENTS if r not in SOVIET]) if prefer_soviet else REPLACEMENTS
            repl = next((r for r in pool if r not in chosen and qualifies(r)), None)
            if repl:
                chosen.append(repl)
                log.append(f"{d}: SHORT -> replaced with {repl}")
            else:
                log.append(f"{d}: SHORT, no replacement available")
    print("[p2] class selection:")
    for line in log:
        print("   ", line)
    return chosen


def plot_coverage(pts: gpd.GeoDataFrame, districts: gpd.GeoDataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 11))
    districts.boundary.plot(ax=ax, color="black", linewidth=0.5)
    use = pts[pts.usable]
    ax.scatter(use.lon, use.lat, s=0.4, c="tab:blue", alpha=0.3, label="usable")
    for _, row in districts.iterrows():
        c = row.geometry.representative_point()
        ax.annotate(row["short"], (c.x, c.y), ha="center", fontsize=6)
    ax.set_title(f"Mapillary usable coverage (n={len(use)})")
    ax.set_axis_off()
    fig.tight_layout()
    out = C.RESULTS / "coverage_map.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"[p2] wrote {out}")


if __name__ == "__main__":
    C.set_seed()
    token = C.load_env_token()
    districts = gpd.read_file(C.DATA / "districts.geojson")
    pts = collect_points(districts, token)
    pts = mark_usable(pts, districts)
    summary = summarise(pts)
    classes = select_classes(summary)
    print(f"[p2] CHOSEN CLASSES ({len(classes)}): {classes}")
    if len(classes) < 5:
        print("[p2] WARNING: fewer than 5 classes qualify — fallback task may be needed.")
    C.set_classes(classes)
    # persist usable flag for Phase 3
    pts.drop(columns="geometry").to_parquet(C.RAW / "points_usable.parquet", index=False)
    plot_coverage(pts, districts)
    print("[p2] done.")
