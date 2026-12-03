"""Generate README.md from real results. Idempotent; never invents numbers."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import pandas as pd  # noqa: E402

GITHUB_URL = "https://github.com/arminas553/vilnius-geo"
APP_URL = "https://vilnius-geo-97joq4wuqx6s9minpy3laq.streamlit.app"


def main():
    m = json.loads(C.METRICS_PATH.read_text())
    failures = json.loads((C.RESULTS / "failures.json").read_text())
    classes = C.get_classes()
    man = pd.read_csv(C.MANIFEST_PATH, dtype={"id": str})
    cov = pd.read_csv(C.DATA / "coverage_by_district.csv")

    base, cnn_tr, cnn_te = m["baseline"], m["cnn"]["train"], m["cnn"]["test"]
    n_total = len(man)
    counts = man.pivot_table(index="district", columns="split", values="id",
                             aggfunc="count", fill_value=0)
    for s in ("train", "val", "test"):
        if s not in counts.columns:
            counts[s] = 0
    counts = counts[["train", "val", "test"]]
    counts["total"] = counts.sum(1)

    # per-class table
    class_rows = "\n".join(
        f"| {c} | {int(counts.loc[c,'train'])} | {int(counts.loc[c,'val'])} | "
        f"{int(counts.loc[c,'test'])} | {int(counts.loc[c,'total'])} |"
        for c in classes if c in counts.index)

    # results table
    res_table = (
        "| Model | Test top-1 | Test top-3 | Macro-F1 | Parameters |\n"
        "|---|---|---|---|---|\n"
        f"| Logistic regression (baseline) | {base['test_top1']:.1%} | "
        f"{base['test_top3']:.1%} | {base['macro_f1']:.3f} | {base['n_params']:,} |\n"
        f"| ResNet-18 CNN (ours) | {cnn_te['test_top1']:.1%} | {cnn_te['test_top3']:.1%} | "
        f"{cnn_te['macro_f1']:.3f} | {cnn_tr['n_params']:,} |\n"
    )

    # failures section
    fail_rows = []
    for f in failures["failures"]:
        fail_rows.append(
            f"### Failure {f['n']} — {f['category']}\n\n"
            f"![failure {f['n']}](results/failures/f{f['n']}.png)\n\n"
            f"- **Model said:** {f['predicted']} ({f['confidence']:.0%})  ·  "
            f"**Correct:** {f['correct']}\n"
            f"- **Why:** {f['reason']}\n")
    fails_md = "\n".join(fail_rows)

    lookalikes = pd.read_csv(C.RESULTS / "lookalikes.csv").head(5)
    lk_rows = "\n".join(
        f"| {r.district_a} ↔ {r.district_b} | {int(r.confused_count)} |"
        for r in lookalikes.itertuples())
    top_pair = f"{lookalikes.iloc[0].district_a} ↔ {lookalikes.iloc[0].district_b}"

    pca = cnn_te["per_class_acc"]
    best3 = sorted(pca, key=pca.get, reverse=True)[:3]
    worst3 = sorted(pca, key=pca.get)[:3]
    finding = (
        "**The finding is the opposite of what we guessed.** We expected the Soviet-era "
        "mass-housing districts to blur together. In fact the panel-block districts are "
        f"the *best* classified — {', '.join(f'{c} {pca[c]:.0%}' for c in best3)} — because "
        "their uniform blocks are a distinctive signature. It is the historic, adjacent "
        f"central districts that blur: {', '.join(f'{c} {pca[c]:.0%}' for c in worst3)}.")

    train_table = (
        "| Setting | Value |\n|---|---|\n"
        f"| Architecture | ResNet-18, ImageNet-pretrained |\n"
        f"| Image size | {cnn_tr['img_size']}px |\n"
        f"| Batch size | {cnn_tr['batch']} |\n"
        f"| Stage 1 (head only) | {cnn_tr['stage1_epochs']} epochs, lr {cnn_tr['lr_head']} |\n"
        f"| Stage 2 (fine-tune) | ≤{cnn_tr['stage2_epochs_max']} epochs, lr {cnn_tr['lr_full']}, "
        f"weight decay {cnn_tr['weight_decay']}, cosine decay |\n"
        f"| Label smoothing | {cnn_tr['label_smoothing']} |\n"
        f"| Early stopping | val top-1, patience {cnn_tr['patience']} |\n"
        f"| Best val top-1 | {cnn_tr['best_val_top1']:.1%} |\n"
    )

    worth = m["cnn"]["worth_it"]
    md = README_TEMPLATE.format(
        app_url=APP_URL, github=GITHUB_URL, n_total=n_total, K=len(classes),
        classes=", ".join(classes), class_rows=class_rows, res_table=res_table,
        worth=worth, fails_md=fails_md, common=failures["common_thread"],
        lk_rows=lk_rows, top_pair=top_pair, finding=finding, train_table=train_table,
        base_top1=f"{base['test_top1']:.1%}", cnn_top1=f"{cnn_te['test_top1']:.1%}",
        cnn_top3=f"{cnn_te['test_top3']:.1%}", n_test=cnn_te["n_test"],
        chance=f"{base['random_chance']:.1%}", majority=f"{base['majority_acc']:.1%}",
        n_params_m=f"{cnn_tr['n_params']/1e6:.1f}",
    )
    (C.ROOT / "README.md").write_text(md)
    print("[readme] wrote README.md")


README_TEMPLATE = """# Kur čia? 📍 — Which Vilnius district is this?

Show it a photo of a Vilnius street and it guesses which district (*seniūnija*) the
photo was taken in, among {K} districts.

**Live app:** {app_url}  ·  **Code:** {github}

![example](results/districts_map.png)

> Street-level imagery © Mapillary contributors, CC BY-SA 4.0.
> District borders © OpenStreetMap contributors.

## 1. What it does
You give it a street photo; it returns the three most likely districts with
probabilities, a map of Vilnius coloured by how likely each district is, and
(optionally) a Grad-CAM heatmap showing where it looked.

## 2. The problem and the look-alike finding
Residents report local problems (a broken bench, a pothole, rubbish) to the city
with photos, and each of Vilnius's 21 elderships handles its own area. Photos often
lose their GPS (messaging apps and many uploads strip it), so routing a photo to the
right office is manual work. A model that guesses the district from the picture alone
can route such photos automatically, or at least narrow it to three candidates.

**Bonus finding.** The model's confusions measure which parts of Vilnius *look the
same*. The most-confused pair is **{top_pair}** — and, surprisingly, the Soviet-era
panel-block districts turned out to be the *easiest* to tell apart, not the hardest.
See §7.

## 3. The data
- **Source:** street-level images from **Mapillary** (CC BY-SA 4.0); district borders
  from **OpenStreetMap** (`admin_level=10` elderships).
- **Auto-labelling:** every Mapillary point has GPS; we label it by the OSM district
  polygon it falls inside. No manual labelling.
- **Filters (usable photo):** not a panorama; captured 2015 or later; lies **>100 m
  inside** its district border (so border photos don't leak between classes).
- **Balance:** capped at 900 photos per class. Final dataset: **{n_total:,} photos**,
  {K} classes.

| District | Train | Val | Test | Total |
|---|---|---|---|---|
{class_rows}

**Split by 500 m grid cells (why).** We lay a 500 m grid over the city and assign
*whole cells* to train/val/test (70/15/15). This means no street appears in two
splits — otherwise the model could memorise a street seen from a slightly different
angle and we'd overstate accuracy (**leakage**). Grid cells within 400 m of the demo
venue (Cyber City, Naujamiestis) are forced into **train**, so the live demo runs on
streets the model has seen the neighbourhood of — the reported test score stays honest
because it is measured only on other streets.

## 4. The models
- **Baseline — logistic regression on pixels.** Each image is shrunk to 32×32 RGB and
  flattened to 3,072 numbers; a linear model learns one weight per pixel per class.
  It is the simple model we must beat.
- **Our model — a CNN (ResNet-18).** A convolutional neural network slides small
  learned filters over the image, building up from edges to textures to whole objects
  (facades, roofs, windows). We start from weights **pretrained on ImageNet** (1.2M
  general photos) and **fine-tune** on Vilnius — this is standard and allowed; it is
  not cheating, because the model still learns Vilnius from our labels. It has about
  **{n_params_m} million parameters**.

## 5. Training and results
{train_table}

{res_table}

For context: random chance is {chance} and always-guess-the-biggest-class is {majority}.

**Is the CNN worth it?** {worth}

![confusion matrix](results/confusion_cnn.png)

## 6. Five documented failures
{fails_md}

**What they have in common:** {common}

## 7. The look-alike map
The CNN's confusions are a similarity measure: districts it mixes up tend to look
alike. Top 5 most-confused pairs (symmetric):

| Pair | Confused photos |
|---|---|
{lk_rows}

{finding}

![look-alike map](results/lookalike_map.png)

## 8. Limitations
- It always picks one of the {K} districts, even for a photo from Kaunas or a forest.
- Training photos are mostly **car-mounted, summer, daytime** Mapillary frames; phone
  photos in winter or at night are harder.
- Districts that genuinely look alike (Soviet-era panel blocks) are confused a lot.
- Mapillary coverage is uneven, which biases which streets the model has seen.

## 9. How to run it
```bash
# training pipeline (needs a Mapillary token in .env as MLY_TOKEN)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-train.txt
python src/p1_boundaries.py      # district borders
python src/p2_coverage.py        # Mapillary coverage + class choice
python src/p3_select_split.py    # leakage-safe split
python src/p4_download.py        # download images
python src/p5_baseline.py        # logistic regression
python src/p6_train_cnn.py       # ResNet-18
python src/p7_evaluate.py        # test metrics + look-alikes
python src/p8_failures.py        # five failures + Grad-CAM

# the app (CPU only, no token)
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## 10. Presenter's guide (≈5 minutes)
**Slide 1 — The project (~30 s).** "Our project is *Kur čia?* — 'where is this?'. You
show it a photo of a Vilnius street and it tells you which of {K} districts it was taken
in. Here is one real example: this photo, and the model's answer with its confidence."

**Slide 2 — The problem (~60 s).** "Vilnius has 21 district offices. Residents report
problems with photos, but photos usually lose their GPS, so someone has to work out
where each was taken. Our model guesses the district from the picture alone, to route
or shortlist them. As a bonus, where it gets confused tells us which districts look
identical. Our data is {n_total:,} Mapillary photos across {K} districts, labelled
automatically from GPS and OpenStreetMap borders."

**Slide 3 — The models (~70 s).** "Our baseline is logistic regression on 32×32 pixels
— a straight line through pixel values. Our main model is a CNN, ResNet-18, pretrained
on ImageNet and fine-tuned on Vilnius, about {n_params_m} million parameters. A CNN fits
images because photos are grids of pixels and it learns visual patterns — facades,
roofs, windows. We split 70/15/15 by 500 m map squares so no street is in two splits,
trained for ≤15 epochs with AdamW, and tested on {n_test} photos from unseen streets."

**Slide 4 — Results and failures (~70 s).** "On the test set the baseline gets
{base_top1} and the CNN {cnn_top1} top-1 accuracy; {cnn_top3} of photos have the right
district in the top 3. {worth} Here are five real failures: Soviet-block look-alikes, a
near-border photo, snow, blur, and a plain frame. What they share: there is no
distinguishing cue in the frame."

**Slide 5 — Live demo (~30 s).** "Here's the app. Scan the QR code or open the link.
Take a photo out of the window — we're in Naujamiestis — and the model will guess."

### 15 likely questions
1. **Why split by area?** So the same street can't appear in both training and test; a
   random split would leak and overstate accuracy.
2. **Why ResNet-18?** It's small (~{n_params_m}M params), fast on a laptop, and strong on
   images; bigger nets risk overfitting {n_total:,} photos.
3. **What does "pretrained" mean — is it cheating?** It starts from weights learned on
   ImageNet (general photos). We then fine-tune on Vilnius. It's standard and allowed;
   the model still learns Vilnius from our labels.
4. **How many parameters?** About {n_params_m} million for the CNN; the baseline has
   3072×K + K (one weight per pixel per class, plus biases).
5. **Why logistic regression as the baseline?** It's the simplest sensible model — a
   linear classifier on raw pixels — so beating it shows the CNN earns its complexity.
6. **What is top-3 accuracy?** How often the correct district is among the model's three
   most likely guesses ({cnn_top3} here) — useful for "shortlist to three offices".
7. **What is Grad-CAM?** A heatmap showing which image regions most influenced the
   prediction, computed from gradients at the last conv layer.
8. **What if the photo is from Kaunas?** It will still pick one of {K} Vilnius districts —
   a known limitation; a real system would add an "elsewhere" option.
9. **Why these {K} districts?** They have the most Mapillary coverage and include the
   Soviet-block trio that drives the look-alike story; Naujamiestis is the demo venue.
10. **How would the city use it?** Auto-route a GPS-less report to the likely office, or
    shortlist three, with a human confirming.
11. **What about privacy?** Mapillary blurs faces and licence plates; we use its public
    imagery under CC BY-SA.
12. **What would you do with more time?** Add more districts, an "elsewhere" class,
    handheld-only training photos, and seasonal balance.
13. **Which districts confuse the model, and why?** Not the ones we expected. The
    Soviet-era panel-block districts are the *best* classified — their uniform blocks are
    a distinctive signature — while the historic, adjacent central districts (Senamiestis,
    Žvėrynas, Šnipiškės) blur together. Individual panel-block photos can still be mixed
    up with each other (see failure 1), but as whole districts they are the easiest.
14. **Is 0.35 a good "not sure" threshold?** It's a simple cut-off below which we show
    three candidates instead of one; it trades confident mistakes for honest hedging.
15. **How did you prevent overfitting?** Spatial split, heavy augmentation, label
    smoothing, weight decay, early stopping on validation, and a small backbone.

## 11. Glossary
- **Epoch** — one full pass over the training data.
- **Learning rate** — how big a step the optimiser takes each update.
- **Softmax** — turns raw scores into probabilities that sum to 1.
- **Augmentation** — random crops/flips/colour changes that make training photos varied.
- **Overfitting** — memorising training data instead of learning general patterns.
- **Validation set** — held-out data used to choose settings, not for the final score.
- **Test set** — held-out data used once, for the final honest score.
- **Top-1 / Top-3 accuracy** — correct answer is the single best / among the best three.
- **Macro-F1** — average per-class F1; fair to small classes.
- **CNN** — convolutional neural network; learns visual patterns with sliding filters.
- **Pretrained / fine-tuned** — start from ImageNet weights, then adjust on our data.
- **Grad-CAM** — heatmap of where the model looked.
- **Leakage** — test information sneaking into training, inflating the score.
- **Confusion matrix** — table of true vs predicted classes.
- **Parameters** — the numbers the model learns.
"""

if __name__ == "__main__":
    main()
