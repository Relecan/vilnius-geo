"""Phase 5 — linear baseline: logistic regression on 32x32 RGB pixels."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

SIZE = 32


def load_split(man: pd.DataFrame, split: str, classes: list[str]):
    sub = man[man.split == split]
    X, y = [], []
    for _, r in sub.iterrows():
        p = C.ROOT / r["path"]
        if not p.exists():
            continue
        try:
            img = Image.open(p).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        except Exception:  # noqa: BLE001
            continue
        X.append(np.asarray(img, dtype=np.float32).ravel())
        y.append(classes.index(r["district"]))
    return np.array(X), np.array(y)


def topk_acc(proba, y, k):
    topk = np.argsort(-proba, axis=1)[:, :k]
    return float(np.mean([yi in row for yi, row in zip(y, topk)]))


def update_metrics(key: str, value: dict):
    m = {}
    if C.METRICS_PATH.exists():
        m = json.loads(C.METRICS_PATH.read_text(encoding="utf-8"))
    m[key] = value
    C.METRICS_PATH.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    C.set_seed()
    classes = C.get_classes()
    K = len(classes)
    man = pd.read_csv(C.MANIFEST_PATH, dtype={"id": str})
    Xtr, ytr = load_split(man, "train", classes)
    Xva, yva = load_split(man, "val", classes)
    Xte, yte = load_split(man, "test", classes)
    print(f"[p5] train {len(ytr)} val {len(yva)} test {len(yte)}  K={K}")

    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xva_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xte)

    best, best_C, best_acc = None, None, -1
    for Cval in (0.001, 0.01, 0.1, 1):
        clf = LogisticRegression(C=Cval, max_iter=2000)
        clf.fit(Xtr_s, ytr)
        acc = clf.score(Xva_s, yva)
        print(f"[p5] C={Cval}: val acc={acc:.3f}")
        if acc > best_acc:
            best, best_C, best_acc = clf, Cval, acc
    print(f"[p5] best C={best_C} (val acc {best_acc:.3f})")

    proba = best.predict_proba(Xte_s)
    pred = proba.argmax(1)
    top1 = float((pred == yte).mean())
    top3 = topk_acc(proba, yte, min(3, K))
    macro_f1 = float(f1_score(yte, pred, average="macro"))
    # per-class acc
    per_class = {}
    for i, c in enumerate(classes):
        m = yte == i
        per_class[c] = float((pred[m] == yte[m]).mean()) if m.any() else 0.0
    # context
    vals, cnts = np.unique(ytr, return_counts=True)
    majority = classes[int(vals[cnts.argmax()])]
    majority_acc = float((yte == classes.index(majority)).mean())
    n_params = 3072 * K + K

    update_metrics("baseline", {
        "model": "LogisticRegression(32x32 RGB pixels)",
        "C": best_C, "test_top1": top1, "test_top3": top3, "macro_f1": macro_f1,
        "per_class_acc": per_class, "n_params": n_params,
        "majority_class": majority, "majority_acc": majority_acc,
        "random_chance": 1.0 / K, "n_test": int(len(yte)),
    })
    print(f"[p5] baseline test top1={top1:.3f} top3={top3:.3f} macroF1={macro_f1:.3f} "
          f"(majority {majority_acc:.3f}, chance {1/K:.3f})")

    plot_confusion(yte, pred, classes, "Baseline (logistic regression)",
                   C.RESULTS / "confusion_baseline.png")


def plot_confusion(y, pred, classes, title, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y, pred, labels=range(len(classes)))
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=8)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center",
                    fontsize=6, color="black" if cmn[i, j] < 0.5 else "white")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"[p5] wrote {out}")


if __name__ == "__main__":
    main()
