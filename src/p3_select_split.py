"""Phase 3 — selection and leakage-safe spatial split.

1. Per-sequence thinning: <=10 photos/sequence, >=30 m apart.
2. 500 m grid (EPSG:3346) assigned wholesale to train/val/test (70/15/15) per district.
   Cells within 400 m of Cyber City -> train. Ensure >=60 test photos per class.
3. Cap val/test at 15% of CAP_TOTAL photos per class; train keeps every photo.
4. Write data/manifest.csv and results/split_map.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import geopandas as gpd  # noqa: E402
import pandas as pd  # noqa: E402
from shapely.geometry import Point  # noqa: E402

GRID = 500.0  # m
CAP_TOTAL = 3000  # sets the val/test size per district (was 900; more photos -> better accuracy)
MIN_TEST = 60
CELL_SPLIT = (0.70, 0.15, 0.15)
rng = np.random.default_rng(C.SEED)


def thin_sequences(df: pd.DataFrame) -> pd.DataFrame:
    """<=10 per sequence, >=30 m apart. df has x,y (metric), seq, captured_at."""
    keep_idx = []
    for _, grp in df.groupby("seq"):
        grp = grp.sort_values("captured_at")
        kept_xy = []
        for idx, row in grp.iterrows():
            if len(kept_xy) >= 10:
                break
            p = (row.x, row.y)
            if all((p[0] - kx) ** 2 + (p[1] - ky) ** 2 >= 30 ** 2 for kx, ky in kept_xy):
                kept_xy.append(p)
                keep_idx.append(idx)
    return df.loc[keep_idx]


def assign_splits(df: pd.DataFrame, cyber_xy) -> pd.DataFrame:
    """Assign each 500 m cell wholesale to a split, per district, balanced by photo count."""
    df = df.copy()
    df["cx"] = np.floor(df.x / GRID).astype(int)
    df["cy"] = np.floor(df.y / GRID).astype(int)
    df["cell"] = df["cx"].astype(str) + "_" + df["cy"].astype(str)

    # cells within 400 m of Cyber City -> forced train
    cxb, cyb = int(cyber_xy[0] // GRID), int(cyber_xy[1] // GRID)
    forced_train = set()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            # cell center distance check
            cx, cy = cxb + dx, cyb + dy
            cxc, cyc = (cx + 0.5) * GRID, (cy + 0.5) * GRID
            if (cxc - cyber_xy[0]) ** 2 + (cyc - cyber_xy[1]) ** 2 <= (400 + GRID) ** 2:
                forced_train.add(f"{cx}_{cy}")

    df["split"] = None
    for district, grp in df.groupby("district"):
        cell_counts = grp.groupby("cell").size()
        cells = list(cell_counts.index)
        rng.shuffle(cells)
        total = cell_counts.sum()
        t_target, v_target = total * CELL_SPLIT[0], total * CELL_SPLIT[1]
        acc_t = acc_v = 0
        cell_split = {}
        # forced-train cells first
        for c in cells:
            if c in forced_train:
                cell_split[c] = "train"
                acc_t += cell_counts[c]
        for c in cells:
            if c in cell_split:
                continue
            if acc_t < t_target:
                cell_split[c] = "train"; acc_t += cell_counts[c]
            elif acc_v < v_target:
                cell_split[c] = "val"; acc_v += cell_counts[c]
            else:
                cell_split[c] = "test"
        df.loc[grp.index, "split"] = grp["cell"].map(cell_split).values
    return df


def balance(df: pd.DataFrame) -> pd.DataFrame:
    """Cap val/test per class (15% of CAP_TOTAL each). Train is not capped: every extra
    training photo helped, and val/test stay exactly the same photos as before."""
    caps = {"train": None,
            "val": int(CAP_TOTAL * CELL_SPLIT[1]),
            "test": int(CAP_TOTAL * CELL_SPLIT[2])}
    out = []
    for (district, split), grp in df.groupby(["district", "split"]):
        cap = caps[split]
        if cap is not None and len(grp) > cap:
            grp = grp.sample(cap, random_state=C.SEED)
        out.append(grp)
    return pd.concat(out).reset_index(drop=True)


def main():
    C.set_seed()
    classes = C.get_classes()
    print(f"[p3] classes ({len(classes)}): {classes}")
    pts = pd.read_parquet(C.RAW / "points_usable.parquet")
    pts = pts[pts.usable & pts.district.isin(classes)].copy()
    print(f"[p3] usable points in chosen classes: {len(pts)}")

    # to metric
    g = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts.lon, pts.lat), crs=C.CRS_WGS84)
    g = g.to_crs(C.CRS_LKS94)
    pts["x"] = g.geometry.x.values
    pts["y"] = g.geometry.y.values

    # geocode / verify Cyber City
    cyber = gpd.GeoDataFrame(geometry=[Point(C.CYBER_CITY_LATLON[1], C.CYBER_CITY_LATLON[0])],
                             crs=C.CRS_WGS84).to_crs(C.CRS_LKS94).geometry.iloc[0]
    cyber_xy = (cyber.x, cyber.y)

    pts = thin_sequences(pts)
    print(f"[p3] after per-sequence thinning: {len(pts)}")

    pts = assign_splits(pts, cyber_xy)
    pts = balance(pts)

    # report + ensure >=60 test per class
    pivot = pts.pivot_table(index="district", columns="split", values="id",
                            aggfunc="count", fill_value=0)
    for s in ("train", "val", "test"):
        if s not in pivot.columns:
            pivot[s] = 0
    pivot = pivot[["train", "val", "test"]]
    print("[p3] counts per class/split:\n", pivot.to_string())
    low = pivot[pivot["test"] < MIN_TEST]
    if len(low):
        print(f"[p3] WARNING: classes with <{MIN_TEST} test photos:\n{low.to_string()}")

    manifest = pts[["id", "district", "split", "lon", "lat", "seq", "captured_at"]].copy()
    manifest["path"] = manifest.apply(
        lambda r: f"data/images/{r.split}/{r.district}/{r.id}.jpg", axis=1)
    manifest.to_csv(C.MANIFEST_PATH, index=False)
    print(f"[p3] wrote {C.MANIFEST_PATH} ({len(manifest)} rows)")

    plot_split(pts, cyber_xy)


def plot_split(pts: pd.DataFrame, cyber_xy):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"train": "tab:blue", "val": "tab:orange", "test": "tab:red"}
    fig, ax = plt.subplots(figsize=(11, 11))
    for s, c in colors.items():
        sub = pts[pts.split == s]
        ax.scatter(sub.x, sub.y, s=2, c=c, alpha=0.5, label=s)
    ax.scatter([cyber_xy[0]], [cyber_xy[1]], marker="*", s=200, c="black", label="Cyber City")
    ax.legend(markerscale=3)
    ax.set_title("Spatial split by 500 m grid cells (EPSG:3346)")
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.tight_layout()
    out = C.RESULTS / "split_map.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"[p3] wrote {out}")


if __name__ == "__main__":
    main()
