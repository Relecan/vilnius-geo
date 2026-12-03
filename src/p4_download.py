"""Phase 4 — download selected images from the Mapillary Graph API.

Resume-safe: skips files already present. Fetches thumb_1024_url, applies EXIF
transpose, resizes short side to 320 px, saves JPEG q90. Drops corrupt/tiny/dark
frames and logs counts.
"""
from __future__ import annotations

import concurrent.futures as cf
import io
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

GRAPH = "https://graph.mapillary.com/{id}?fields=thumb_1024_url"
SHORT_SIDE = 320
DARK_THRESH = 15


def _session(token: str) -> requests.Session:
    s = requests.Session()
    s.headers.update({"Authorization": f"OAuth {token}"})
    return s


def fetch_one(row, token: str) -> tuple[str, str]:
    out = C.ROOT / row["path"]
    if out.exists() and out.stat().st_size > 1024:
        return "exists", row["id"]
    out.parent.mkdir(parents=True, exist_ok=True)
    s = _session(token)
    for attempt in range(5):
        try:
            r = s.get(GRAPH.format(id=row["id"]), timeout=30)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt); continue
            r.raise_for_status()
            url = r.json().get("thumb_1024_url")
            if not url:
                return "no_url", row["id"]
            ir = s.get(url, timeout=60)
            ir.raise_for_status()
            img = Image.open(io.BytesIO(ir.content))
            img = ImageOps.exif_transpose(img).convert("RGB")
            w, h = img.size
            if min(w, h) < 64:
                return "tiny", row["id"]
            if np.asarray(img).mean() < DARK_THRESH:
                return "dark", row["id"]
            scale = SHORT_SIDE / min(w, h)
            img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
            img.save(out, "JPEG", quality=90)
            return "ok", row["id"]
        except Exception:  # noqa: BLE001
            time.sleep(2 ** attempt)
    return "fail", row["id"]


def main():
    token = C.load_env_token()
    man = pd.read_csv(C.MANIFEST_PATH, dtype={"id": str})
    print(f"[p4] {len(man)} images to ensure")
    rows = man.to_dict("records")
    counts: dict[str, int] = {}
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch_one, r, token) for r in rows]
        for i, f in enumerate(cf.as_completed(futs), 1):
            status, _ = f.result()
            counts[status] = counts.get(status, 0) + 1
            if i % 200 == 0:
                print(f"[p4] {i}/{len(rows)}  {counts}")
    print(f"[p4] done: {counts}")

    # prune manifest to rows that actually have a file
    exists_mask = man["path"].apply(lambda p: (C.ROOT / p).exists())
    dropped = int((~exists_mask).sum())
    if dropped:
        man = man[exists_mask].reset_index(drop=True)
        man.to_csv(C.MANIFEST_PATH, index=False)
        print(f"[p4] pruned {dropped} missing rows; manifest now {len(man)}")
    # per-class/split counts
    print(man.pivot_table(index="district", columns="split", values="id",
                          aggfunc="count", fill_value=0).to_string())


if __name__ == "__main__":
    main()
