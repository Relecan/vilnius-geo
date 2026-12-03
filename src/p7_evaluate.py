"""Phase 7 — evaluate the CNN on the test set; look-alike analysis."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402


@torch.no_grad()
def predict_test(model, man, classes, device, img_size):
    tf = C.eval_transforms(img_size)
    sub = man[man.split == "test"].reset_index(drop=True)
    probs, ys, ids = [], [], []
    for _, r in sub.iterrows():
        p = C.ROOT / r["path"]
        if not p.exists():
            continue
        x = tf(Image.open(p).convert("RGB")).unsqueeze(0).to(device)
        pr = torch.softmax(model(x), 1).cpu().numpy()[0]
        probs.append(pr); ys.append(classes.index(r["district"])); ids.append(r["id"])
    return np.array(probs), np.array(ys), ids


def topk_acc(proba, y, k):
    topk = np.argsort(-proba, axis=1)[:, :k]
    return float(np.mean([yi in row for yi, row in zip(y, topk)]))


def main():
    C.set_seed()
    device = C.get_device()
    model, ckpt = C.load_trained_model(device=device)
    classes = ckpt["classes"]
    K = len(classes)
    img_size = ckpt.get("img_size", C.IMG_SIZE)
    man = pd.read_csv(C.MANIFEST_PATH, dtype={"id": str})

    probs, y, ids = predict_test(model, man, classes, device, img_size)
    pred = probs.argmax(1)
    top1 = float((pred == y).mean())
    top3 = topk_acc(probs, y, min(3, K))
    macro_f1 = float(f1_score(y, pred, average="macro"))
    per_class = {c: (float((pred[y == i] == i).mean()) if (y == i).any() else 0.0)
                 for i, c in enumerate(classes)}
    print(f"[p7] CNN test top1={top1:.3f} top3={top3:.3f} macroF1={macro_f1:.3f}")

    m = json.loads(C.METRICS_PATH.read_text())
    m.setdefault("cnn", {})["test"] = {
        "test_top1": top1, "test_top3": top3, "macro_f1": macro_f1,
        "per_class_acc": per_class, "n_test": int(len(y)),
    }
    base = m.get("baseline", {})
    worth = (f"Yes: {top1*100:.0f}% vs {base.get('test_top1',0)*100:.0f}% top-1, "
             f"and {top3*100:.0f}% of photos have the right district in the top 3."
             if top1 > base.get("test_top1", 0) else
             f"No: CNN {top1*100:.0f}% vs baseline {base.get('test_top1',0)*100:.0f}% top-1.")
    m["cnn"]["worth_it"] = worth
    C.METRICS_PATH.write_text(json.dumps(m, ensure_ascii=False, indent=2))
    print(f"[p7] worth it? {worth}")

    # save test predictions for Phase 8
    pd.DataFrame({
        "id": ids, "true": [classes[i] for i in y],
        "pred": [classes[i] for i in pred],
        "conf": probs.max(1),
        **{f"p_{c}": probs[:, i] for i, c in enumerate(classes)},
    }).to_csv(C.RESULTS / "test_predictions.csv", index=False)

    cm = confusion_matrix(y, pred, labels=range(K))
    plot_confusion(cm, classes)
    lookalikes(cm, classes)


def plot_confusion(cm, classes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=8)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center",
                    fontsize=6, color="black" if cmn[i, j] < 0.5 else "white")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("CNN confusion (row-normalised)")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(C.RESULTS / "confusion_cnn.png", dpi=120)
    plt.close(fig)
    print(f"[p7] wrote {C.RESULTS/'confusion_cnn.png'}")


def lookalikes(cm, classes):
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    K = len(classes)
    pairs = []
    for i in range(K):
        for j in range(i + 1, K):
            pairs.append((classes[i], classes[j], int(cm[i, j] + cm[j, i])))
    pairs.sort(key=lambda t: -t[2])
    top5 = pairs[:5]
    pd.DataFrame(pairs, columns=["district_a", "district_b", "confused_count"]).to_csv(
        C.RESULTS / "lookalikes.csv", index=False)
    print("[p7] top look-alike pairs:")
    for a, b, c in top5:
        print(f"    {a} <-> {b}: {c}")

    districts = gpd.read_file(C.DATA / "districts.geojson")
    cent = {r["short"]: r.geometry.representative_point() for _, r in districts.iterrows()}
    fig, ax = plt.subplots(figsize=(10, 10))
    districts.boundary.plot(ax=ax, color="lightgray", linewidth=0.6)
    maxc = max(c for *_, c in pairs) or 1
    for a, b, c in pairs:
        if c == 0 or a not in cent or b not in cent:
            continue
        pa, pb = cent[a], cent[b]
        ax.plot([pa.x, pb.x], [pa.y, pb.y], color="crimson",
                linewidth=0.3 + 5 * c / maxc, alpha=0.6)
    for c, p in cent.items():
        if c in classes:
            ax.plot(p.x, p.y, "o", color="navy", ms=4)
            ax.annotate(c, (p.x, p.y), fontsize=7, ha="center")
    ax.set_title("Look-alike map (thicker = more confused)")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(C.RESULTS / "lookalike_map.png", dpi=120)
    plt.close(fig)
    print(f"[p7] wrote {C.RESULTS/'lookalike_map.png'}")

    # honest soviet check
    soviet = {"Žirmūnai", "Fabijoniškės", "Pašilaičiai"}
    top_soviet = [p for p in top5 if p[0] in soviet and p[1] in soviet]
    print(f"[p7] Soviet-block pairs in top 5: {len(top_soviet)}")


if __name__ == "__main__":
    main()
