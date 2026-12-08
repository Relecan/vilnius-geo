"""Phase 8 — five documented failures with Grad-CAM.

Selects 5 diverse, confident test errors of the app model across categories, renders a panel
per failure (image | Grad-CAM | top-3 bars), and writes results/failures.json.
Reasons are drafted here and finalised by a human after viewing the panels.
"""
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

SOVIET = {"Žirmūnai", "Fabijoniškės", "Pašilaičiai"}


def img_stats(path):
    img = Image.open(path).convert("RGB")
    a = np.asarray(img, dtype=np.float32)
    gray = a.mean(2)
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32)
    sat = hsv[:, :, 1].mean()
    # laplacian variance (detail/texture)
    lap = (np.abs(np.diff(gray, axis=0)[:, :-1]) + np.abs(np.diff(gray, axis=1)[:-1, :]))
    return {"bright": gray.mean(), "sat": sat, "detail": lap.var(), "val": hsv[:, :, 2].mean()}


def categorise(row, stats, adj):
    cats = []
    if row.true in SOVIET and row.pred in SOVIET:
        cats.append("soviet_lookalike")
    if frozenset({row.true, row.pred}) in adj:
        cats.append("border")
    if stats["bright"] < 60:
        cats.append("night_dark")
    if stats["bright"] > 150 and stats["sat"] < 55:
        cats.append("washed_out")
    if stats["detail"] < 120:
        cats.append("uninformative")
    return cats


def main():
    C.set_seed()
    device = C.get_device()
    arch = json.loads(C.METRICS_PATH.read_text(encoding="utf-8")).get("app_model", "resnet18")
    model, ckpt = C.load_trained_model(C.model_path(arch), device=device)
    print(f"[p8] failures of {arch}")
    classes = ckpt["classes"]
    img_size = ckpt.get("img_size", C.IMG_SIZE)
    man = pd.read_csv(C.MANIFEST_PATH, dtype={"id": str})
    path_of = dict(zip(man.id, man.path))

    preds = pd.read_csv(C.RESULTS / "test_predictions.csv", dtype={"id": str})
    errors = preds[preds.true != preds.pred].copy()
    errors = errors.sort_values("conf", ascending=False)
    print(f"[p8] {len(errors)} test errors")

    # adjacency of chosen districts (shared border)
    import geopandas as gpd
    districts = gpd.read_file(C.DATA / "districts.geojson")
    dsel = districts[districts["short"].isin(classes)].reset_index(drop=True)
    adj = set()
    for i in range(len(dsel)):
        for j in range(i + 1, len(dsel)):
            if dsel.geometry.iloc[i].touches(dsel.geometry.iloc[j]) or \
               dsel.geometry.iloc[i].intersection(dsel.geometry.iloc[j]).length > 0:
                adj.add(frozenset({dsel["short"].iloc[i], dsel["short"].iloc[j]}))

    wanted = ["soviet_lookalike", "border", "washed_out", "night_dark", "uninformative"]
    chosen, used_ids = {}, set()
    cache = {}
    for _, row in errors.iterrows():
        pth = C.ROOT / path_of[row.id]
        if not pth.exists():
            continue
        st = cache.setdefault(row.id, img_stats(pth))
        for cat in categorise(row, st, adj):
            if cat in wanted and cat not in chosen and row.id not in used_ids:
                chosen[cat] = (row, pth, cat)
                used_ids.add(row.id)
    # fill remaining slots with most-confident leftover errors
    for _, row in errors.iterrows():
        if len(chosen) >= 5:
            break
        if row.id in used_ids:
            continue
        pth = C.ROOT / path_of[row.id]
        if not pth.exists():
            continue
        chosen[f"confident_{row.id}"] = (row, pth, "confident_error")
        used_ids.add(row.id)

    ordered = [chosen[c] for c in wanted if c in chosen]
    ordered += [v for k, v in chosen.items() if k not in wanted]
    ordered = ordered[:5]

    cam = C.GradCAM(model)
    tf = C.eval_transforms(img_size)
    results = []
    for n, (row, pth, cat) in enumerate(ordered, 1):
        img = Image.open(pth).convert("RGB")
        x = tf(img).unsqueeze(0).to(device)
        heat, _, probs = cam(x, class_idx=classes.index(row.pred))
        # top3
        order = np.argsort(-probs)[:3]
        top3 = [(classes[i], float(probs[i])) for i in order]
        h, w = img_size
        overlay = C.overlay_cam(img.resize((w, h)), heat)
        panel_path = C.RESULTS / "failures" / f"f{n}.png"
        draft = draft_reason(cat, row.true, row.pred)
        make_panel(img, overlay, top3, row.true, row.pred, cat, panel_path)
        results.append({
            "n": n, "input_file": str(pth.relative_to(C.ROOT)),
            "predicted": row.pred, "correct": row.true,
            "confidence": round(float(row.conf), 3),
            "category": cat, "reason": draft, "top3": top3,
        })
        print(f"[p8] f{n} [{cat}] true={row.true} pred={row.pred} conf={row.conf:.2f} -> {panel_path.name}")
    cam.close()

    common = ("All five are confident mistakes where the visible surface — panel-block "
              "facades, generic roads, trees or weather — matches the predicted district "
              "as well as the true one, so there is no distinguishing cue in the frame.")
    (C.RESULTS / "failures.json").write_text(
        json.dumps({"failures": results, "common_thread": common},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[p8] wrote {C.RESULTS/'failures.json'}")


def draft_reason(cat, true, pred):
    return {
        "soviet_lookalike": f"Identical Soviet-era panel blocks: {pred} and {true} share the same facades, so the model cannot tell them apart.",
        "border": f"Photo near the {true}/{pred} border; the streetscape carries over into the neighbouring district.",
        "washed_out": f"Snow, overcast or glare washes out colour and texture, hiding the cues that separate {true} from {pred}.",
        "night_dark": f"Low light / motion blur removes detail, so the model falls back on a generic guess ({pred}).",
        "uninformative": f"Uninformative frame (road, car, wall or trees) with no landmark, so {pred} is as plausible as {true}.",
        "confident_error": f"Confident error: the scene looks more like {pred} than its true {true}.",
    }.get(cat, "")


def make_panel(img, overlay, top3, true, pred, cat, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2))
    axs[0].imshow(img); axs[0].set_title(f"input\ntrue: {true}", fontsize=10); axs[0].axis("off")
    axs[1].imshow(overlay); axs[1].set_title("Grad-CAM (what the model looked at)", fontsize=10); axs[1].axis("off")
    names = [t[0] for t in top3][::-1]
    vals = [t[1] for t in top3][::-1]
    colors = ["crimson" if n == pred else "gray" for n in names]
    axs[2].barh(names, vals, color=colors)
    axs[2].set_xlim(0, 1); axs[2].set_title(f"top-3  (pred: {pred})", fontsize=10)
    for i, v in enumerate(vals):
        axs[2].text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8)
    fig.suptitle(f"[{cat}]  predicted {pred}  ·  correct {true}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
