# CLAUDE.md — "Kur čia?" Master Plan (A → Z)

You are building a complete university AI/ML course project **end to end, autonomously**.
Read this whole file before doing anything. Then work through the phases in order, without
stopping to ask questions, until the Definition of Done (section 15) is met.

The owner is **Arminas** (solo group, ISM University, Vilnius). He does not want to do
technical work. He only does the steps listed in section 16 ("Human-only steps"). Everything
else is yours.

---

## 0. Operating rules (read first, follow always)

1. **Work nonstop.** Do not pause for confirmation between phases. Do not ask questions that this
   file already answers. When a choice is not covered, make the most reasonable decision,
   write it into `PROGRESS.md` under "Decisions", and move on.
2. **Keep `PROGRESS.md` updated.** After every phase, append: phase name, status, key numbers,
   decisions, problems. If your context is reset or the session restarts, **read `PROGRESS.md`
   first** and continue from the first unfinished phase. Make every script idempotent:
   re-running skips work already done (cached files, already-downloaded images).
3. **Never invent numbers.** Every number on the slides or in the README comes from files in
   `results/` that your code produced. If a number is missing, produce it. Never write a fact about
   Vilnius or the municipality that you cannot support. Keep claims modest and general.
4. **Secrets.** The Mapillary token is in `.env` as `MLY_TOKEN`. Load it with `python-dotenv`.
   Never print it in full, never hard-code it, never commit `.env`. The deployed app must
   **not** need the token.
5. **Time-box.** If any step is stuck for more than ~30 minutes, take the documented fallback
   and log it. The deadline is fixed: **submission 7 December 2026, 23:00 (Vilnius time)**.
6. **Look at the data yourself.** You can view images with your file-reading tool. Use it to
   sanity-check downloaded photos (spot-check about 10 per class), to write the failure
   explanations and to check the rendered slides.
7. **Human-only steps** (section 16): collect them and ask **once**, clearly, at the moment
   you reach them. Keep working on everything that does not depend on them while you wait.
8. Use `uv` (or `python3 -m venv`) with **Python 3.11**. Pin versions in the requirements files.

---

## 1. The project in one paragraph

**"Kur čia?" ("Where is this?")** — show it a photo of a Vilnius street and it tells you which
district (*seniūnija*) the photo was taken in.

**The problem:** residents send photos of local problems (a broken bench, a pothole, rubbish) to
the city, and each of Vilnius's 21 elderships handles its own area. Photos often lose their
location: messaging apps and many uploads strip the GPS data. Then someone has to work out where
the photo was taken. A model that guesses the district from the picture alone can route such
photos to the right office automatically, or at least narrow it down to three candidates.

**The bonus finding:** the model's confusions measure which parts of Vilnius *look the same*.
We expect Soviet-era mass-housing districts (Fabijoniškės, Pašilaičiai, Žirmūnai) to be confused
with each other much more than historic or distinctive districts. Report what the data actually shows.

**Course requirements this must satisfy:**
- Build and train one model from the course (we use a **CNN**). Pretrained weights are
  **allowed** (confirmed with the owner).
- Compare with a **simple baseline** (we use a **linear model**: logistic regression).
- Document **five examples the model gets wrong**, with a reason for each.
- Deploy as a **working app (Streamlit) from a GitHub repository**.
- A **five-slide presentation** following the template in `docs/slide_template.pptx`, exported as PDF.
- Live demo on **10 December 2026 at Cyber City (Švitrigailos g. 34, Vilnius, in the
  Naujamiestis eldership)**, on an input from the audience. 5 min talk + 5–10 min questions.
- Grading: idea, execution (40 points: models + results), live demo (10 points: runs from
  GitHub and works on an audience input), presentation and answers. The owner must be able
  to explain every slide, so the README doubles as his study guide.

---

## 2. Final repository layout

```
vilnius-geo/
├── CLAUDE.md                  # this file
├── PROGRESS.md                # your running log (create it)
├── README.md                  # project write-up + study guide (Phase 10)
├── streamlit_app.py           # the app (entry point for Streamlit Cloud)
├── requirements.txt           # APP ONLY, minimal, CPU torch (see Phase 8)
├── requirements-train.txt     # everything for data + training + slides
├── .env / .env.example / .gitignore
├── src/
│   ├── common.py              # paths, CLASSES, device, transforms, model builder, Grad-CAM
│   ├── p1_boundaries.py
│   ├── p2_coverage.py
│   ├── p3_select_split.py
│   ├── p4_download.py
│   ├── p5_baseline.py
│   ├── p6_train_cnn.py
│   ├── p7_evaluate.py
│   ├── p8_failures.py
│   └── p11_make_slides.py
├── data/
│   ├── districts.geojson          # all 21 elderships (committed)
│   ├── districts_app.geojson      # simplified polygons for the app map (committed)
│   ├── coverage_by_district.csv   # committed
│   ├── manifest.csv               # selected images: id, district, split, lon, lat, seq, captured_at, path
│   └── images/                    # gitignored
├── models/
│   └── resnet18_vilnius.pt        # committed if < 95 MB (it will be ~45 MB)
├── samples/                       # ~24 bundled test photos for the app's "random photo" button
├── results/                       # metrics.json, confusion matrices, failures/, figures
└── docs/
    ├── slide_template.pptx        # given template — do not modify, copy it
    ├── Kur_cia_slides.pptx
    ├── Kur_cia_slides.pdf
    └── qr.png
```

A reference script, `scripts/reference_check_coverage.py`, already exists. It was written
without network access and has never been run. Treat it as a sketch for Phase 2, not as
verified code.

---

## 3. Phase 0 — Environment

1. Check the tools: `python3 --version`, `uv --version`, `git --version`, `gh --version`, `brew --version`.
   Install what is missing (`brew install uv gh` on macOS; otherwise `curl -LsSf https://astral.sh/uv/install.sh | sh`).
2. `uv venv --python 3.11 .venv && source .venv/bin/activate`.
3. `requirements-train.txt` (pin the versions you actually install):
   `torch torchvision numpy pandas geopandas shapely pyproj osmnx mercantile mapbox-vector-tile
   requests python-dotenv pillow pillow-heif scikit-learn matplotlib tqdm python-pptx qrcode streamlit pyarrow`
4. In `src/common.py`, pick the device: `cuda` → `mps` (Apple Silicon) → `cpu`. Log which one is used.
5. Set the global seed to 42 (python, numpy, torch).
6. `git init`, first commit (without `.env`). Create `PROGRESS.md`.

---

## 4. Phase 1 — District boundaries

- Get all elderships of Vilnius city municipality from OpenStreetMap:
  `osmnx.features_from_place("Vilniaus miesto savivaldybė, Lithuania", {"boundary": "administrative", "admin_level": "10"})`.
- Keep only **relations** with Polygon/MultiPolygon geometry. Note: some *streets* in Vilnius carry
  `admin_level=10` tags too, so filtering to relations and polygons matters. Expect **21** names
  like "Senamiesčio seniūnija", "Naujamiesčio seniūnija", …
- **Fallback:** query Overpass directly
  (`area["name"="Vilniaus m. savivaldybė"]["admin_level"="5"]->.a; rel(area.a)["boundary"="administrative"]["admin_level"="10"]; out geom;`)
  and assemble the polygons with shapely `polygonize`/`unary_union`.
- Add a short display name (e.g. "Senamiestis", "Naujamiestis", "Žvėrynas", "Šnipiškės",
  "Antakalnis", "Žirmūnai", "Fabijoniškės", "Pašilaičiai", "Justiniškės", "Karoliniškės",
  "Lazdynai", "Šeškinė", "Verkiai", "Naujininkai", "Viršuliškės", "Pilaitė", "Naujoji Vilnia",
  "Rasos", "Paneriai", "Grigiškės" (if present), "Vilkpėdė" …). Build it from the OSM name;
  verify the list by eye.
- Save `data/districts.geojson` (EPSG:4326). For metric work use **EPSG:3346 (LKS-94)**.
- Plot all districts with labels to `results/districts_map.png` and look at it.

## 5. Phase 2 — Mapillary coverage check (go/no-go gate)

**Mapillary API facts:**
- Coverage vector tiles: `https://tiles.mapillary.com/maps/vtp/mly1_public/2/14/{x}/{y}?access_token=TOKEN`.
  The `image` layer exists at **zoom 14**. Each point has properties such as `id`, `sequence_id`,
  `captured_at` (ms epoch), `is_pano`, `compass_angle`. Print one feature first to confirm the
  property names.
- Decode with `mapbox_vector_tile.decode`. Convert tile-pixel coordinates to lon/lat using
  `mercantile.xy_bounds(tile)` and the layer `extent` (usually 4096). **Check the y-axis direction**:
  for one tile, at least 95% of decoded points must fall inside that tile's lon/lat bounds, and Old
  Town points must land on Old Town streets when plotted. If not, flip y.
- Graph API (Phase 4): `https://graph.mapillary.com/{image_id}?fields=thumb_1024_url,captured_at,camera_type,computed_geometry`,
  with the header `Authorization: OAuth <TOKEN>`. Thumbnail URLs are signed and short-lived, so download right away.
- Since late 2025, big bounding-box queries to `/images` can return HTTP 500. Use tiles for discovery;
  if you ever use `/images?bbox=`, keep boxes ≤ 0.01° per side. Be polite: ≤ 8 concurrent requests,
  retry with exponential backoff on 429/5xx.
- Images are licensed **CC BY-SA 4.0** — attribute "Street-level imagery © Mapillary contributors,
  CC BY-SA 4.0" in the README, the app and the slide footer (small).

**Steps:**
1. Get all z14 tiles covering the municipality's bounding box. Download them with caching
   (`data/raw/tiles/`), decode, spatial-join to districts, save `data/raw/points.parquet`.
2. Mark a photo **usable** if it: is not a panorama; was captured in 2015 or later; lies **more than
   100 m inside** its district border (distance to the boundary in EPSG:3346).
3. Print and save `data/coverage_by_district.csv`: total, usable, distinct sequences, median year, per district.
4. Make a coverage map (`results/coverage_map.png`).

**Class selection rule (decide automatically, log it):**
- Target classes (8): **Senamiestis, Naujamiestis, Žvėrynas, Šnipiškės, Antakalnis, Žirmūnai,
  Fabijoniškės, Pašilaičiai**.
- A class needs **≥ 400 usable photos from ≥ 25 sequences** (after the per-sequence cap from Phase 3).
- If a target class falls short, replace it with the first qualifying district from:
  Justiniškės, Karoliniškės, Lazdynai, Šeškinė, Viršuliškės, Naujininkai, Verkiai, Pilaitė.
  Prefer a Soviet-block replacement for a Soviet-block class, so the look-alike story survives.
- **Naujamiestis must stay** (the demo venue is in Naujamiestis). If it is short, lower its threshold
  to 250 and log it.
- If fewer than 5 classes qualify in total, stop and switch to the fallback task: 4 classes by
  building era/type, labelled by district groups (Old Town = Senamiestis; Soviet blocks =
  Fabijoniškės+Pašilaičiai+Žirmūnai+Justiniškės; modern centre = Šnipiškės+Naujamiestis;
  private houses/greenery = Žvėrynas+Verkiai+Antakalnis). Log it and adapt every later phase.
  (Unlikely: Lithuania has good Mapillary coverage.)

## 6. Phase 3 — Selection and split

1. **Per-sequence thinning:** within each sequence, keep at most **10** photos, at least **30 m** apart.
   This reduces near-duplicate frames.
2. **Spatial split (critical — protects against leakage):** lay a **500 m × 500 m grid** (EPSG:3346)
   over the city. Assign whole cells to splits, per district, **70% train / 15% val / 15% test**
   (shuffle the cells with seed 42; balance by photo count, not cell count). No street appears in two splits.
   - Exception (demo venue): grid cells within **400 m of Cyber City** (geocode "Švitrigailos g. 34,
     Vilnius"; it is roughly lat 54.674, lon 25.264, but verify) go to **train**, never test. Log it and
     mention it in the README. The test metric stays honest because it is measured on other streets.
   - Make sure every class has **≥ 60 test photos**. If not, re-draw the cells.
3. **Balance:** cap each class at **900 photos in total** (about 630/135/135), sampling at random
   within each split. Fewer is fine when coverage is limited; use class weights in training if the
   imbalance exceeds 1.5×.
4. Save `data/manifest.csv` and a split map (`results/split_map.png`, cells coloured by split).

## 7. Phase 4 — Download

- For each manifest row, fetch `thumb_1024_url` from the Graph API, download it, apply
  `ImageOps.exif_transpose`, resize so the short side is **320 px**, save as JPEG (quality 90) to
  `data/images/{split}/{class}/{id}.jpg`.
- Concurrency 8, retries, resume-safe (skip existing files). Drop corrupt or tiny files and log the counts.
- Spot-check about 10 images per class by viewing them. If a class is dominated by junk (e.g. motorway
  only, black frames), log it and filter (e.g. drop very dark images, mean brightness < 15).
- Copy **24 test images** (3 per class, a mix of right and wrong predictions; chosen after Phase 7)
  into `samples/` with a `samples/labels.csv`.

## 8. Phase 5 — Baseline (linear model)

- Features: each image resized to **32×32 RGB**, flattened (3,072 numbers), standardised (fit on train).
- Model: `sklearn.linear_model.LogisticRegression` (multinomial, `max_iter=2000`); pick `C` from
  {0.001, 0.01, 0.1, 1} on validation.
- Also report the **majority-class** accuracy and **random chance** (1/K) for context.
- Save to `results/metrics.json → baseline`: test top-1, top-3, macro-F1, number of parameters
  (3072×K + K), confusion matrix (`results/confusion_baseline.png`).

## 9. Phase 6 — Main model (CNN)

- `torchvision.models.resnet18(weights=IMAGENET1K_V1)`, with the final layer replaced by `Linear(512, K)`.
  Count the parameters exactly and save the number (≈ 11.2 M).
- Training transforms: `RandomResizedCrop(224, scale=(0.5, 1.0))`, `RandomHorizontalFlip`,
  `ColorJitter(0.3, 0.3, 0.3, 0.05)`, `RandomGrayscale(p=0.05)`,
  `RandomApply([GaussianBlur(5)], p=0.2)`, ImageNet normalisation.
  The augmentation helps phone photos look less foreign next to car-mounted Mapillary photos.
- Eval transforms: `Resize(256)`, `CenterCrop(224)`, normalise.
- Schedule: **stage 1:** 2 epochs, backbone frozen, AdamW lr 1e-3. **Stage 2:** unfreeze all,
  AdamW lr 1e-4, weight decay 1e-4, cosine decay, up to **13 more epochs**, batch size 32,
  label smoothing 0.1, early stopping on val top-1 (patience 4). Keep the best checkpoint by val top-1.
- If an epoch takes > 8 min on this machine: use 192 px crops and/or freeze `layer1`–`layer2`. Log it.
- Save `models/resnet18_vilnius.pt` (state_dict + class list + normalisation + image size), the
  training curves (`results/training_curves.png`) and the settings in `results/metrics.json → cnn.train`.

## 10. Phase 7 — Evaluation

On the **test set only** (never used for any choice):
- Top-1, top-3, macro-F1, per-class accuracy for both models → `results/metrics.json`.
- Confusion matrix for the CNN, row-normalised, with readable district names → `results/confusion_cnn.png`.
- **Look-alike finding:** compute the symmetric confusion between each pair of districts, list the top 5
  most-confused pairs (`results/lookalikes.csv`), and draw a map figure
  (`results/lookalike_map.png`, lines between district centroids, thicker = more confused).
  Check whether the Soviet-block districts dominate, and report the result honestly either way.
- One-line answer to "Is the CNN worth it?" (e.g. "Yes: X% vs Y% top-1, and Z% of photos have the
  right district in the top 3"). Generate it from the numbers.

## 11. Phase 8 — Five documented failures

1. From the CNN's **test** errors, pick **5 diverse** failures, ideally one of each:
   (a) Soviet look-alike confusion; (b) photo near a district border (still > 100 m, but the
   neighbourhood carries over); (c) snow, winter or bad weather; (d) night, blur or motion;
   (e) an uninformative frame (just road, a car, a tree, a wall). Prefer confident mistakes.
2. For each: save the image, the model's top-3 with probabilities, the correct district, and a
   **Grad-CAM** overlay on the last conv block (implement Grad-CAM yourself in `common.py`, about
   30 lines with hooks; no extra dependency) → `results/failures/f1..f5.png`.
3. **Look at each image** and write a one-sentence reason grounded in what is visible and in the
   heatmap (e.g. "identical 9-storey panel blocks; heatmap sits on the facade, which is the same in both districts").
4. Save `results/failures.json` with: input file, predicted, correct, confidence, reason, category.
   Also one sentence on what the five have in common.

## 12. Phase 9 — The app (`streamlit_app.py`)

**Functionality:**
- Title "Kur čia? 📍 Which Vilnius district is this?" plus a one-line explanation.
- Input: `st.camera_input` (works on phones) **and** `st.file_uploader` (jpg, jpeg, png, heic via
  `pillow-heif`), plus a **"🎲 Random test photo"** button using `samples/` (shows the true answer after the guess).
- Always apply `ImageOps.exif_transpose` (phone photos are often rotated) and convert to RGB.
- Output:
  1. The top-3 districts with probability bars.
  2. If top-1 < 0.35, show "Not sure — could be any of these three."
  3. A **map of Vilnius** (`st.pydeck_chart`, a GeoJsonLayer from `data/districts_app.geojson`), with
     the 8 classes coloured by probability and other districts grey.
  4. A **Grad-CAM** overlay ("what the model looked at"), behind a toggle.
- Footer: model info (ResNet-18, test top-1 from `results/metrics.json`), Mapillary CC BY-SA
  attribution, GitHub link.
- Load the model with `@st.cache_resource`, CPU inference, no token, no network calls.
- Make `data/districts_app.geojson` by simplifying the polygons (tolerance about 0.0003°) so it stays small.

**`requirements.txt` (app only — keep it small for Streamlit Community Cloud's memory limit):**
```
--extra-index-url https://download.pytorch.org/whl/cpu
torch==<pinned cpu version>
torchvision==<matching>
streamlit
pillow
pillow-heif
numpy
pandas
```
(If pydeck is not bundled with the Streamlit version you pin, add `pydeck`.) Use only stdlib `json`
for the geojson in the app; no geopandas in the app. Test it locally with
`streamlit run streamlit_app.py` in a **fresh venv built from requirements.txt only**. Load each input
type once (camera can't be tested headless; the file upload of a phone-style rotated JPEG and the random button can).

## 13. Phase 10 — GitHub, deploy, README

**GitHub:**
- Check `gh auth status`. If not logged in → **human-only step A**.
- Create the **public** repo `vilnius-geo` (or `kur-cia`) with `gh repo create --public --source . --push`.
- Before every push, verify that `.env` and `data/images/` are not tracked (`git ls-files | grep -E "\.env$|data/images"` must be empty).

**Deploy (human-only step B):** print these instructions for Arminas, then continue with Phase 11 while waiting:
1. Go to https://share.streamlit.io and sign in with GitHub.
2. "Create app" → "Deploy a public app from GitHub" → repo `<user>/vilnius-geo`, branch `main`,
   file `streamlit_app.py`. Under "Advanced settings" choose Python 3.11. Click Deploy.
3. Paste the resulting `https://….streamlit.app` URL back into the chat.
When you get the URL: `curl` it to confirm it responds, put it in the README, the app footer
(if useful) and the slides, then generate the QR code (`docs/qr.png`).

**README.md = write-up + study guide**, in plain English for a non-specialist. Sections:
1. What it does (1 sentence + example image + app link + QR).
2. The problem and the look-alike finding.
3. The data: Mapillary + OpenStreetMap, auto-labelling, filters, counts per class (table), the split
   by 500 m grid cells and **why** (leakage), the Cyber City cells note, CC BY-SA attribution.
4. The models: baseline and CNN, explained simply (what logistic regression on pixels does; what a CNN
   is and why it fits images; what "pretrained + fine-tuned" means; parameter counts).
5. Training settings (table) and results (table: baseline vs CNN, top-1, top-3, macro-F1; the confusion matrix image).
6. The five failures (long version, with images and heatmaps) + what they have in common.
7. The look-alike map and what it says about Vilnius.
8. Limitations: the model always picks one of 8 districts, even for photos from elsewhere; mostly
   car-mounted summer photos; borders; Mapillary coverage bias.
9. How to run it (train and app).
10. **Presenter's guide:** a 5-minute script, slide by slide (~30 s for slide 1, ~60–70 s for the
    others), plus **15 likely questions with short answers** (e.g. Why split by area? Why ResNet-18?
    What does pretrained mean, is that cheating? How many parameters? Why logistic regression as the
    baseline? What is top-3 accuracy? What is Grad-CAM? What if the photo is from Kaunas? Why these 8
    districts? How would the city actually use it? What about privacy (Mapillary blurs faces and
    plates)? What would you do with more time? Why are Soviet districts confused? Is 0.35 a good
    "not sure" threshold? How did you prevent overfitting?)
11. Glossary (10–15 terms: epoch, learning rate, softmax, augmentation, overfitting, validation set, …).

## 14. Phase 11 — Slides (5 slides, the template, PDF)

**About the template:** `docs/slide_template.pptx` has 5 slides: slide 1 = instructions (**delete**),
then "The project", "The models", "Results and five failures", "Live demonstration".
**The "The problem" slide is missing from the file**, but the instructions require it as slide 2.
Create it by duplicating "The project" slide's design (same background, title style, page number
style "2") and laying it out cleanly. Final order: 1 Project, 2 Problem, 3 Models, 4 Results,
5 Demo. Read each slide's **speaker notes**: they contain the grader's expectations. Keep (and
improve) the speaker notes as Arminas's talking points.

**Rules:** replace **every** `[bracketed]` text; delete every red "Tip (delete this line)" text box;
on "The models" **delete the third card ("Alternative specification")** because we did not use a
Transformer. Keep the template's fonts, colours and positions. Text must not overflow its box
(shorten rather than shrink below the template's sizes). Build with `python-pptx` in `src/p11_make_slides.py`.

**Content:**
1. **The project** — Title: "Kur čia? Guessing the Vilnius district from a street photo".
   Sentence: "Show it a photo of a Vilnius street and it tells you which district it was taken in."
   One example: *What goes in* = a real **correctly classified** test photo (insert the image, e.g. a
   distinctive Žvėrynas or Senamiestis street); *What comes out* = "Žvėrynas — 84%" (real numbers).
   Group name: **Kur čia**. Members: **Arminas [SURNAME]** (human-only step C; leave the placeholder until answered).
2. **The problem** — Who has it: Vilnius's 21 district offices (*seniūnijos*) and residents who report
   problems by photo. Why it matters: photos often lose their location, so routing them takes manual
   work; bonus: it reveals which districts look identical. Our data: N street photos from Mapillary
   (CC BY-SA), K districts, labels created automatically from GPS + OpenStreetMap district borders.
   Optionally a small coverage or district map image.
3. **The models** — Baseline: "Logistic regression on 32×32 pixels" / Why: "the simple linear model we
   must beat". Our model: "CNN: ResNet-18, pretrained, fine-tuned on Vilnius" / Why it fits: "photos are
   grids of pixels; a CNN learns visual patterns like facades, roofs, windows" / Size: exact parameter count.
   How we trained: Split "70% train / 15% val / 15% test — split by 500 m map squares"; Settings "≤15 epochs,
   AdamW, lr 1e-4 (1e-3 head)" (real values); Test "N photos from streets never seen in training".
4. **Results and five failures** — "Measured as: top-1 accuracy on N test photos"; two big numbers
   (baseline vs CNN); "Worth it?" sentence; a 5-row table from `results/failures.json` (short cells);
   final line: what the failures have in common. Optionally a tiny top-3 accuracy note.
5. **Live demonstration** — the app URL in large text; the QR code image (`docs/qr.png`, made with
   the `qrcode` library) replacing the grey QR box; the GitHub URL; "Try it: take a photo out of the
   window — we're in Naujamiestis."

**Export to PDF:** `soffice --headless --convert-to pdf --outdir docs docs/Kur_cia_slides.pptx`.
If LibreOffice is missing: `brew install --cask libreoffice`. If that is impossible → human-only step D
(export from PowerPoint or Keynote). Then render each PDF page to PNG (`pdftoppm -png -r 80`, or
`pymupdf`), **view every page**, and fix overflow, leftover brackets, leftover tip lines or overlaps.
Repeat until clean.

If the app URL is not available yet when you reach this phase, build everything else, keep a clear
`[APP URL]` placeholder, and finish slide 5 + the PDF once you have it.

## 15. Phase 12 — Final checks (Definition of Done)

- [ ] `PROGRESS.md` complete; all phases marked done.
- [ ] `results/metrics.json` has baseline + CNN test top-1/top-3/macro-F1, parameter counts, train settings, N test.
- [ ] CNN beats the baseline on test top-1 (if not: log it, try one documented improvement, then report honestly).
- [ ] 5 failures with images, Grad-CAM, reasons, common thread.
- [ ] Public GitHub repo, no secrets (`git log -p | grep -c "MLY|"` must be 0), model weights committed.
- [ ] App deployed, loads in < 60 s cold, works with the random button and an uploaded phone photo (test a rotated JPEG).
- [ ] `docs/Kur_cia_slides.pdf`: exactly 5 slides, template order, no brackets, no tip lines, no
      overflow, QR scans to the app (decode it with `cv2` or `pyzbar` if available, or verify the encoded string).
- [ ] README with study guide + 15 Q&A.
- [ ] Final message to Arminas (see section 16).

## 16. Human-only steps (ask clearly, once each, when reached)

- **A. GitHub login** (only if `gh auth status` fails): run `gh auth login` in the terminal and follow the browser prompt.
- **B. Streamlit deploy:** the click-through in Phase 10. Send back the URL.
- **C. Surname** for slide 1 (and confirm the group name "Kur čia").
- **D. PDF export** (only if LibreOffice can't be installed).
- **E. Submission (Arminas does this):** upload `docs/Kur_cia_slides.pdf` + the app link + the GitHub
  link to the course portal **by 7 December, 23:00**.
- **F. Demo day, 10 December (Cyber City, meet 9:30):** open the app 10 minutes before (free Streamlit
  apps go to sleep after a period without visitors, and waking takes ~30 s); have a screenshot of a
  working run ready in case the network fails; take one backup street photo outside Cyber City on arrival.

**Final message to Arminas** (when done): app URL, GitHub URL, path to the PDF, the two headline
numbers, the top look-alike pair, the remaining human steps (E, F), and a reminder to read the
Presenter's guide in the README.

---

## 17. Timeline (target)

| When | What |
|---|---|
| Thu 3 Dec | Phases 0–4 (environment, boundaries, coverage, split, download) |
| Fri 4 Dec | Phases 5–8 (baseline, CNN, evaluation, failures) |
| Sat 5 Dec | Phases 9–10 (app, GitHub, deploy, README) |
| Sun 6 Dec | Phase 11–12 (slides, PDF, final checks) |
| Mon 7 Dec | Buffer. Submit by 23:00. |

If you finish early, finish early. Don't add scope. Optional polish only after the Definition of
Done is met: (1) a second "from-scratch small CNN" row in the results for comparison; (2) restricting
training to Mapillary photos from handheld cameras, if the `camera_type`/`make` fields make that possible.
