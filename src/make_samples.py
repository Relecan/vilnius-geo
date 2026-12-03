"""Copy ~24 test images (3 per class, mix of right/wrong) into samples/ for the app."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import pandas as pd  # noqa: E402


def main():
    classes = C.get_classes()
    man = pd.read_csv(C.MANIFEST_PATH, dtype={"id": str})
    path_of = dict(zip(man.id, man.path))
    preds = pd.read_csv(C.RESULTS / "test_predictions.csv", dtype={"id": str})

    rows = []
    for c in classes:
        sub = preds[preds.true == c]
        correct = sub[sub.true == sub.pred].sort_values("conf", ascending=False)
        wrong = sub[sub.true != sub.pred].sort_values("conf", ascending=False)
        picks = list(correct.head(2).id) + list(wrong.head(1).id)
        if len(picks) < 3:
            picks += list(correct.id[2:2 + (3 - len(picks))])
        for pid in picks[:3]:
            src = C.ROOT / path_of[pid]
            if not src.exists():
                continue
            fname = f"{c}_{pid}.jpg"
            shutil.copy(src, C.SAMPLES / fname)
            rows.append({"file": fname, "district": c, "id": pid})
    pd.DataFrame(rows).to_csv(C.SAMPLES / "labels.csv", index=False)
    print(f"[samples] wrote {len(rows)} sample images + labels.csv")


if __name__ == "__main__":
    main()
