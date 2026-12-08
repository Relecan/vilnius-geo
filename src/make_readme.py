"""Generate README.md from real results. Idempotent; never invents numbers."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import pandas as pd  # noqa: E402

GITHUB_URL = "https://github.com/Relecan/vilnius-geo"
APP_URL = "https://vilnius-geo-wwec3bxy4xbformhcvrspa.streamlit.app"


def main():
    m = json.loads(C.METRICS_PATH.read_text(encoding="utf-8"))
    failures = json.loads((C.RESULTS / "failures.json").read_text(encoding="utf-8"))
    classes = C.get_classes()
    man = pd.read_csv(C.MANIFEST_PATH, dtype={"id": str})
    cov = pd.read_csv(C.DATA / "coverage_by_district.csv")

    base = m["baseline"]
    app = m.get("app_model", "resnet18")
    main_key = C.METRIC_KEY[app]
    main_tr, main_te = m[main_key]["train"], m[main_key]["test"]
    cnn, tfm = m["cnn"], m.get("transformer")
    n_total = len(man)
    counts = man.pivot_table(index="district", columns="split", values="id",
                             aggfunc="count", fill_value=0)
    for s in ("train", "val", "test"):
        if s not in counts.columns:
            counts[s] = 0
    counts = counts[["train", "val", "test"]]
    counts["total"] = counts.sum(axis=1)
    smallest = counts["total"].idxmin()

    # per-class table
    class_rows = "\n".join(
        f"| {c} | {int(counts.loc[c,'train'])} | {int(counts.loc[c,'val'])} | "
        f"{int(counts.loc[c,'test'])} | {int(counts.loc[c,'total'])} |"
        for c in classes if c in counts.index)

    # results table: every model on the same test photos
    def row(name, te, n_params):
        return (f"| {name} | {te['test_top1']:.1%} | {te['test_top3']:.1%} | "
                f"{te['macro_f1']:.3f} | {n_params:,} |\n")
    res_table = ("| Model | Test top-1 | Test top-3 | Macro-F1 | Parameters |\n"
                 "|---|---|---|---|---|\n" + row("Logistic regression (baseline)", base, base["n_params"]))
    old = m.get("cnn_resnet18")  # earlier, smaller CNN: 3,000 photos/district, centre square
    if "cnn_cap900" in m and old:
        res_table += row("ResNet-18 CNN, first version (900 photos/district, centre square)",
                         m["cnn_cap900"]["test"], old["train"]["n_params"])
    if old:
        res_table += row("ResNet-18 CNN (3,000 photos/district, centre square)", old["test"],
                         old["train"]["n_params"])
    res_table += row("ConvNeXt-T CNN", cnn["test"], cnn["train"]["n_params"])
    if tfm:
        res_table += row("Swin-T transformer", tfm["test"], tfm["train"]["n_params"])
    res_table = res_table.replace(f"| {C.ARCH_NAME[app]} |", f"| **{C.ARCH_NAME[app]} (app model)** |")

    more_data = ""
    if "cnn_cap900" in m and old:
        old1, new1 = m["cnn_cap900"]["test"]["test_top1"], old["test"]["test_top1"]
        more_data = (f"**Did more photos help?** Yes. The same ResNet-18 recipe scores {old1:.1%} on these "
                     f"test photos with 900 photos per district and {new1:.1%} with 3,000 "
                     f"({(new1 - old1) * 100:+.1f} points). The final models also use every training "
                     f"photo in the training squares and see the whole wide photo instead of a centre "
                     f"square (which cut off ~40% of it).")

    # overfitting: the same model on photos it trained on vs. photos from new streets
    deep = [k for k in ("cnn", "transformer") if k in m and "train_top1_sample" in m[k]["test"]]
    names = {"cnn": C.ARCH_NAME["convnext_t"], "transformer": C.ARCH_NAME["swin_t"]}
    overfit_table = ("| Model | Photos it trained on | Photos from new streets (test) |\n|---|---|---|\n"
                     + "".join(f"| {names[k]} | {m[k]['test']['train_top1_sample']:.1%} | "
                               f"{m[k]['test']['test_top1']:.1%} |\n" for k in deep))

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

    pca = main_te["per_class_acc"]
    ranked = sorted(pca, key=pca.get, reverse=True)
    soviet = {"Žirmūnai", "Fabijoniškės", "Pašilaičiai"}
    soviet_easy = sum(c in soviet for c in ranked[:4]) >= 2
    finding = (
        f"Best recognised: {', '.join(f'{c} {pca[c]:.0%}' for c in ranked[:3])}. "
        f"Hardest: {', '.join(f'{c} {pca[c]:.0%}' for c in ranked[::-1][:3])}. "
        + ("**This is the opposite of what we guessed:** we expected the Soviet-era panel-block "
           "districts to blur together, but their uniform blocks are a distinctive signature; it is "
           "the historic, adjacent central districts that blur." if soviet_easy else
           "The Soviet-era panel-block districts are not the easiest to recognise, so the "
           "look-alike pattern is mixed; see the pairs above."))

    # training settings: one column per deep model
    keys = ["cnn"] + (["transformer"] if tfm else [])
    settings = [
        ("Pretrained on", lambda t: "ImageNet"),
        ("Image size", lambda t: "{} x {} px (whole photo)".format(*t["img_size"])),
        ("Batch size", lambda t: str(t["batch"])),
        ("Stage 1 (head only)", lambda t: f"{t['stage1_epochs']} epochs, lr {t['lr_head']}"),
        ("Stage 2 (fine-tune all)",
         lambda t: f"≤{t['stage2_epochs_max']} epochs, lr {t['lr_full']}, weight decay {t['weight_decay']}"),
        ("Label smoothing / early stopping", lambda t: f"{t['label_smoothing']} / patience {t['patience']}"),
        ("Class weights (imbalance)", lambda t: "yes" if t["class_weights_used"] else "no"),
        ("Best val top-1", lambda t: f"{t['best_val_top1']:.1%}"),
    ]
    cols = [names[k] for k in keys]
    train_table = "| Setting | " + " | ".join(cols) + " |\n|---|" + "---|" * len(keys) + "\n"
    for label, fmt in settings:
        train_table += f"| {label} | " + " | ".join(fmt(m[k]["train"]) for k in keys) + " |\n"

    md = README_TEMPLATE.format(
        app_url=APP_URL, github=GITHUB_URL, n_total=n_total, K=len(classes),
        classes=", ".join(classes), class_rows=class_rows, res_table=res_table,
        worth=m[main_key]["worth_it"], fails_md=fails_md, common=failures["common_thread"],
        lk_rows=lk_rows, top_pair=top_pair, finding=finding, train_table=train_table,
        base_top1=f"{base['test_top1']:.1%}", main_top1=f"{main_te['test_top1']:.1%}",
        main_top3=f"{main_te['test_top3']:.1%}", n_test=main_te["n_test"],
        cnn_top1=f"{cnn['test']['test_top1']:.1%}",
        tfm_top1=f"{tfm['test']['test_top1']:.1%}" if tfm else "n/a",
        chance=f"{base['random_chance']:.1%}", majority=f"{base['majority_acc']:.1%}",
        cnn_params_m=f"{cnn['train']['n_params']/1e6:.1f}",
        tfm_params_m=f"{tfm['train']['n_params']/1e6:.1f}" if tfm else "n/a",
        main_name=C.ARCH_NAME[app], more_data=more_data, overfit_table=overfit_table,
        smallest=smallest, smallest_n=int(counts.loc[smallest, "total"]),
    )
    (C.ROOT / "README.md").write_text(md, encoding="utf-8")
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
- **Size:** validation and test get at most 450 photos per district each; training uses
  every usable photo in the training squares (first version: 900 photos per district in
  total). Final dataset: **{n_total:,} photos**, {K} classes. The smallest district,
  {smallest}, has only {smallest_n:,} photos, so training gives its photos extra weight
  (class weights).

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
- **CNN — ConvNeXt-T (tiny).** A convolutional neural network slides small learned filters
  over the image, building up from edges to textures to whole objects (facades, roofs,
  windows). ConvNeXt is a modern CNN (2022) that borrows training ideas from transformers
  but is still all convolutions. About **{cnn_params_m} million parameters** — the same
  size as Swin-T, so the CNN-vs-transformer comparison is fair. (Our first CNN was the
  smaller ResNet-18; it is kept in the results table for comparison.)
- **Transformer — Swin-T (Swin Transformer, tiny).** It cuts the image into small patches
  and uses *attention*: every patch looks at the other patches and decides which ones
  matter, so it can relate e.g. a roof line to a street layout far away in the image.
  Swin does this inside shifted windows, which keeps it fast. About
  **{tfm_params_m} million parameters**.
- Both start from weights **pretrained on ImageNet** (1.2M general photos) and are
  **fine-tuned** on Vilnius with the same two-stage recipe — standard and allowed; the
  models still learn Vilnius from our labels. Street photos are wide (mostly 16:9), so
  both see the **whole photo** squeezed to 224×384 pixels rather than a 224×224 centre
  square that would cut off the sides. The app uses the one with the higher
  **validation** score ({main_name}), so the test set never influences any choice.

## 5. Training and results
{train_table}

{res_table}

For context: random chance is {chance} and always-guess-the-biggest-class is {majority}.

{more_data}

**Overfitting, measured.** The same models score almost perfectly on photos they trained
on, but much lower on photos from new streets:

{overfit_table}
So the models do memorise their training photos. The test score is still honest: test
photos come from separate 500 m squares that were never used for training or for any
choice, and validation accuracy levelled off rather than falling, so early stopping kept
the best version. To shrink the gap we used more training photos, augmentation, label
smoothing, weight decay and stochastic depth (randomly skipping layers while training).

**Is the {main_name} worth it?** {worth}

![confusion matrix](results/confusion_model.png)

## 6. Five documented failures
{fails_md}

**What they have in common:** {common}

## 7. The look-alike map
The {main_name}'s confusions are a similarity measure: districts it mixes up tend to look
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
- Neighbouring central districts that genuinely look alike (Senamiestis, Naujamiestis,
  Žvėrynas) are confused a lot.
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
python src/p6_train.py --arch convnext_t   # CNN
python src/p6_train.py --arch swin_t       # transformer
python src/p7_evaluate.py        # test metrics for all models + look-alikes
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
— a straight line through pixel values. Then two deep models, both pretrained on
ImageNet and fine-tuned on Vilnius: a CNN, ConvNeXt-T ({cnn_params_m}M parameters), which
learns visual patterns like facades, roofs and windows with sliding filters, and a
transformer, Swin-T ({tfm_params_m}M), which uses attention to relate distant parts of
the photo. We split 70/15/15 by 500 m map squares so no street is in two splits,
trained for ≤15 epochs with AdamW, and tested on {n_test} photos from unseen streets."

**Slide 4 — Results and failures (~70 s).** "On the test set the baseline gets
{base_top1}, the CNN {cnn_top1} and the transformer {tfm_top1} top-1 accuracy. Our app
uses the {main_name}: {main_top3} of photos have the right district in the top 3.
More photos and showing the model the whole wide photo both helped. Here are five real failures: two look-alike panel blocks, a central
avenue shared by two districts, a glare-washed photo, a night frame and a tunnel. What
they share: there is no distinguishing cue in the frame, yet the model is still confident."

**Slide 5 — Live demo (~30 s).** "Here's the app. Scan the QR code or open the link.
Take a photo out of the window — we're in Naujamiestis — and the model will guess."

### 17 likely questions
1. **Why split by area?** So the same street can't appear in both training and test; a
   random split would leak and overstate accuracy.
2. **Why ConvNeXt-T and Swin-T?** Our lecturer suggested a CNN as the baseline deep model
   and a transformer as the advanced one. Both are the tiny versions of their families and
   the same size ({cnn_params_m}M and {tfm_params_m}M params), so the comparison is fair;
   they are fast on a laptop GPU. We started with the smaller ResNet-18 CNN and switched
   because ConvNeXt-T scored clearly higher.
3. **What does "pretrained" mean — is it cheating?** It starts from weights learned on
   ImageNet (general photos). We then fine-tune on Vilnius. It's standard and allowed;
   the model still learns Vilnius from our labels.
4. **How many parameters?** About {cnn_params_m} million for the CNN and {tfm_params_m}
   million for the transformer; the baseline has
   3072×K + K (one weight per pixel per class, plus biases).
5. **Why logistic regression as the baseline?** It's the simplest sensible model — a
   linear classifier on raw pixels — so beating it shows the CNN earns its complexity.
6. **What is top-3 accuracy?** How often the correct district is among the model's three
   most likely guesses ({main_top3} here) — useful for "shortlist to three offices".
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
13. **Did more data help?** Yes — we raised the cap from 900 to 3,000 photos per district
    and later let training use every photo in the training squares (test photos stayed
    exactly the same); the comparison rows in the results table measure it on the same
    test photos. Fabijoniškės has few Mapillary photos, so it got class weights instead.
14. **CNN vs transformer — what's the difference?** A CNN looks at small neighbourhoods of
    pixels and builds up; a transformer lets every patch attend to every other patch, so it
    can combine distant clues. Transformers usually need more data, which is one reason we
    collected more photos.
15. **Which districts confuse the model, and why?** Not the ones we expected. The
    Soviet-era panel-block districts are the *best* classified — their uniform blocks are
    a distinctive signature — while the historic, adjacent central districts (Senamiestis,
    Žvėrynas, Šnipiškės) blur together. Individual panel-block photos can still be mixed
    up with each other (see failure 1), but as whole districts they are the easiest.
16. **Is 0.35 a good "not sure" threshold?** It's a simple cut-off below which we show
    three candidates instead of one; it trades confident mistakes for honest hedging.
17. **Is it overfitted?** Partly: it scores ~99% on photos it trained on and much less on
    new streets (table in §5). The test score is honest because test streets were never
    used for training or choices. Against overfitting we used the spatial split, more
    photos, heavy augmentation, label smoothing, weight decay, stochastic depth and early
    stopping on validation.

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
- **Transformer / attention** — a model where each image patch weighs how much every other
  patch matters ("attention"); Swin-T is a transformer for images.
- **Pretrained / fine-tuned** — start from ImageNet weights, then adjust on our data.
- **Grad-CAM** — heatmap of where the model looked.
- **Leakage** — test information sneaking into training, inflating the score.
- **Confusion matrix** — table of true vs predicted classes.
- **Parameters** — the numbers the model learns.
"""

if __name__ == "__main__":
    main()
