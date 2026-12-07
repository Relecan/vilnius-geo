# Kur čia? 📍 — Which Vilnius district is this?

Show it a photo of a Vilnius street and it guesses which district (*seniūnija*) the
photo was taken in, among 8 districts.

**Live app:** https://vilnius-geo-wwec3bxy4xbformhcvrspa.streamlit.app  ·  **Code:** https://github.com/Relecan/vilnius-geo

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
same*. The most-confused pair is **Senamiestis ↔ Naujamiestis** — and, surprisingly, the Soviet-era
panel-block districts turned out to be the *easiest* to tell apart, not the hardest.
See §7.

## 3. The data
- **Source:** street-level images from **Mapillary** (CC BY-SA 4.0); district borders
  from **OpenStreetMap** (`admin_level=10` elderships).
- **Auto-labelling:** every Mapillary point has GPS; we label it by the OSM district
  polygon it falls inside. No manual labelling.
- **Filters (usable photo):** not a panorama; captured 2015 or later; lies **>100 m
  inside** its district border (so border photos don't leak between classes).
- **Balance:** at most 3,000 photos per district (first version: 900). Final dataset:
  **21,534 photos**, 8 classes. The smallest district, Fabijoniškės, has only
  1,473 photos, so training gives its photos extra weight (class weights).

| District | Train | Val | Test | Total |
|---|---|---|---|---|
| Senamiestis | 2100 | 445 | 350 | 2895 |
| Naujamiestis | 2098 | 450 | 450 | 2998 |
| Žvėrynas | 2094 | 450 | 339 | 2883 |
| Šnipiškės | 2100 | 450 | 154 | 2704 |
| Antakalnis | 2100 | 450 | 391 | 2941 |
| Žirmūnai | 2100 | 449 | 197 | 2746 |
| Fabijoniškės | 1057 | 278 | 138 | 1473 |
| Pašilaičiai | 2096 | 450 | 348 | 2894 |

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
- **CNN — ResNet-18.** A convolutional neural network slides small learned filters
  over the image, building up from edges to textures to whole objects (facades, roofs,
  windows). About **11.2 million parameters**.
- **Transformer — Swin-T (Swin Transformer, tiny).** It cuts the image into small patches
  and uses *attention*: every patch looks at the other patches and decides which ones
  matter, so it can relate e.g. a roof line to a street layout far away in the image.
  Swin does this inside shifted windows, which keeps it fast. About
  **27.5 million parameters**.
- Both start from weights **pretrained on ImageNet** (1.2M general photos) and are
  **fine-tuned** on Vilnius with the same two-stage recipe — standard and allowed; the
  models still learn Vilnius from our labels. The app uses the one with the higher
  **validation** score (Swin-T transformer), so the test set never influences any choice.

## 5. Training and results
| Setting | ResNet-18 CNN | Swin-T transformer |
|---|---|---|
| Pretrained on | ImageNet | ImageNet |
| Image size | 224px | 224px |
| Batch size | 32 | 32 |
| Stage 1 (head only) | 2 epochs, lr 0.001 | 2 epochs, lr 0.001 |
| Stage 2 (fine-tune all) | ≤13 epochs, lr 0.0001, weight decay 0.0001 | ≤13 epochs, lr 5e-05, weight decay 0.05 |
| Label smoothing / early stopping | 0.1 / patience 4 | 0.1 / patience 4 |
| Class weights (imbalance) | yes | yes |
| Best val top-1 | 62.9% | 66.9% |


| Model | Test top-1 | Test top-3 | Macro-F1 | Parameters |
|---|---|---|---|---|
| Logistic regression (baseline) | 34.3% | 67.0% | 0.325 | 24,584 |
| ResNet-18 CNN, old data (900 photos/district) | 45.3% | 75.2% | 0.438 | 11,180,616 |
| ResNet-18 CNN | 56.5% | 81.5% | 0.559 | 11,180,616 |
| **Swin-T transformer (app model)** | 59.8% | 86.1% | 0.594 | 27,525,506 |


For context: random chance is 12.5% and always-guess-the-biggest-class is 14.8%.

**Did more photos help?** The same ResNet-18 recipe trained on the old 900-photo dataset scores 45.3% on these test photos; trained on the new 21,534-photo dataset it scores 56.5% (+11.2 percentage points).

**Is the Swin-T transformer worth it?** Yes: 60% vs 34% top-1, and 86% of photos have the right district in the top 3.

![confusion matrix](results/confusion_model.png)

## 6. Five documented failures
### Failure 1 — soviet_lookalike

![failure 1](results/failures/f1.png)

- **Model said:** Fabijoniškės (98%)  ·  **Correct:** Žirmūnai
- **Why:** A plain five-storey Soviet panel block with a tower behind and cars on an inner road — the same courtyard look exists all over Fabijoniškės; the heatmap sits on the tower and block, which are identical in both districts.

### Failure 2 — border

![failure 2](results/failures/f2.png)

- **Model said:** Senamiestis (98%)  ·  **Correct:** Naujamiestis
- **Why:** A central avenue with bare trees, old lamp posts and pre-war facades: the part of Naujamiestis next to the Old Town looks just like Senamiestis, and the heatmap sits on the street and parked cars, not on any landmark.

### Failure 3 — washed_out

![failure 3](results/failures/f3.png)

- **Model said:** Naujamiestis (95%)  ·  **Correct:** Žvėrynas
- **Why:** An over-exposed sunny frame with a scaffolding-covered building; the heatmap sits on the dense pre-war facade, which looks like central Naujamiestis rather than Žvėrynas's villas and trees.

### Failure 4 — night_dark

![failure 4](results/failures/f4.png)

- **Model said:** Žvėrynas (95%)  ·  **Correct:** Naujamiestis
- **Why:** A night dashcam frame showing only one street lamp, a few lit windows and the car's own dashboard; the heatmap sits on the dashboard, so the confident Žvėrynas guess is essentially blind.

### Failure 5 — uninformative

![failure 5](results/failures/f5.png)

- **Model said:** Šnipiškės (94%)  ·  **Correct:** Pašilaičiai
- **Why:** Inside a concrete tunnel: walls, a ceiling and a van at the exit, with no street, facade or skyline; the heatmap sits on the exit, so there is nothing that could identify Pašilaičiai.


**What they have in common:** All five are confident (94–98%) mistakes where the frame has no cue unique to the true district — a generic panel block, an avenue shared by neighbouring districts, a washed-out facade, a dark dashboard, a tunnel — yet the model commits instead of saying "not sure".

## 7. The look-alike map
The Swin-T transformer's confusions are a similarity measure: districts it mixes up tend to look
alike. Top 5 most-confused pairs (symmetric):

| Pair | Confused photos |
|---|---|
| Senamiestis ↔ Naujamiestis | 165 |
| Naujamiestis ↔ Žvėrynas | 128 |
| Senamiestis ↔ Antakalnis | 72 |
| Senamiestis ↔ Žvėrynas | 60 |
| Naujamiestis ↔ Šnipiškės | 45 |

Best recognised: Fabijoniškės 85%, Pašilaičiai 76%, Antakalnis 66%. Hardest: Senamiestis 41%, Šnipiškės 44%, Žvėrynas 50%. **This is the opposite of what we guessed:** we expected the Soviet-era panel-block districts to blur together, but their uniform blocks are a distinctive signature; it is the historic, adjacent central districts that blur.

![look-alike map](results/lookalike_map.png)

## 8. Limitations
- It always picks one of the 8 districts, even for a photo from Kaunas or a forest.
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
python src/p6_train.py --arch resnet18   # CNN
python src/p6_train.py --arch swin_t     # transformer
python src/p7_evaluate.py        # test metrics for all models + look-alikes
python src/p8_failures.py        # five failures + Grad-CAM

# the app (CPU only, no token)
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## 10. Presenter's guide (≈5 minutes)
**Slide 1 — The project (~30 s).** "Our project is *Kur čia?* — 'where is this?'. You
show it a photo of a Vilnius street and it tells you which of 8 districts it was taken
in. Here is one real example: this photo, and the model's answer with its confidence."

**Slide 2 — The problem (~60 s).** "Vilnius has 21 district offices. Residents report
problems with photos, but photos usually lose their GPS, so someone has to work out
where each was taken. Our model guesses the district from the picture alone, to route
or shortlist them. As a bonus, where it gets confused tells us which districts look
identical. Our data is 21,534 Mapillary photos across 8 districts, labelled
automatically from GPS and OpenStreetMap borders."

**Slide 3 — The models (~70 s).** "Our baseline is logistic regression on 32×32 pixels
— a straight line through pixel values. Then two deep models, both pretrained on
ImageNet and fine-tuned on Vilnius: a CNN, ResNet-18 (11.2M parameters), which
learns visual patterns like facades, roofs and windows with sliding filters, and a
transformer, Swin-T (27.5M), which uses attention to relate distant parts of
the photo. We split 70/15/15 by 500 m map squares so no street is in two splits,
trained for ≤15 epochs with AdamW, and tested on 2367 photos from unseen streets."

**Slide 4 — Results and failures (~70 s).** "On the test set the baseline gets
34.3%, the CNN 56.5% and the transformer 59.8% top-1 accuracy. Our app
uses the Swin-T transformer: 86.1% of photos have the right district in the top 3.
Tripling the photos per district also helped. Here are five real failures: two look-alike panel blocks, a central
avenue shared by two districts, a glare-washed photo, a night frame and a tunnel. What
they share: there is no distinguishing cue in the frame, yet the model is still confident."

**Slide 5 — Live demo (~30 s).** "Here's the app. Scan the QR code or open the link.
Take a photo out of the window — we're in Naujamiestis — and the model will guess."

### 17 likely questions
1. **Why split by area?** So the same street can't appear in both training and test; a
   random split would leak and overstate accuracy.
2. **Why ResNet-18 and Swin-T?** Our lecturer suggested a CNN as the baseline deep model
   and a transformer as the advanced one. Both are the small versions of their families
   (11.2M and 27.5M params), fast on a laptop GPU and less likely to
   overfit 21,534 photos than big models.
3. **What does "pretrained" mean — is it cheating?** It starts from weights learned on
   ImageNet (general photos). We then fine-tune on Vilnius. It's standard and allowed;
   the model still learns Vilnius from our labels.
4. **How many parameters?** About 11.2 million for the CNN and 27.5
   million for the transformer; the baseline has
   3072×K + K (one weight per pixel per class, plus biases).
5. **Why logistic regression as the baseline?** It's the simplest sensible model — a
   linear classifier on raw pixels — so beating it shows the CNN earns its complexity.
6. **What is top-3 accuracy?** How often the correct district is among the model's three
   most likely guesses (86.1% here) — useful for "shortlist to three offices".
7. **What is Grad-CAM?** A heatmap showing which image regions most influenced the
   prediction, computed from gradients at the last conv layer.
8. **What if the photo is from Kaunas?** It will still pick one of 8 Vilnius districts —
   a known limitation; a real system would add an "elsewhere" option.
9. **Why these 8 districts?** They have the most Mapillary coverage and include the
   Soviet-block trio that drives the look-alike story; Naujamiestis is the demo venue.
10. **How would the city use it?** Auto-route a GPS-less report to the likely office, or
    shortlist three, with a human confirming.
11. **What about privacy?** Mapillary blurs faces and licence plates; we use its public
    imagery under CC BY-SA.
12. **What would you do with more time?** Add more districts, an "elsewhere" class,
    handheld-only training photos, and seasonal balance.
13. **Did more data help?** Yes — we raised the cap from 900 to 3,000 photos per district
    and retrained; the comparison row in the results table measures it on the same test
    photos. Fabijoniškės has few Mapillary photos, so it got class weights instead.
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
17. **How did you prevent overfitting?** Spatial split, heavy augmentation, label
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
- **Transformer / attention** — a model where each image patch weighs how much every other
  patch matters ("attention"); Swin-T is a transformer for images.
- **Pretrained / fine-tuned** — start from ImageNet weights, then adjust on our data.
- **Grad-CAM** — heatmap of where the model looked.
- **Leakage** — test information sneaking into training, inflating the score.
- **Confusion matrix** — table of true vs predicted classes.
- **Parameters** — the numbers the model learns.
