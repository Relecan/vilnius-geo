# PROGRESS — "Kur čia?" build log

Read this first on any restart. Continue from the first unfinished phase.

## Status overview
- [x] Phase 0 — Environment
- [x] Phase 1 — District boundaries
- [x] Phase 2 — Mapillary coverage (go/no-go) — GO
- [x] Phase 3 — Selection & split
- [x] Phase 4 — Download
- [x] Phase 5 — Baseline (logistic regression)
- [x] Phase 6 — CNN (ResNet-18)
- [x] Phase 7 — Evaluation
- [x] Phase 8 — Five failures
- [x] Phase 9 — Streamlit app (boots headless, inference verified)
- [x] Phase 10 — GitHub pushed, deployed, README done
- [x] Phase 11 — Slides + PDF (surname Žvinys, app URL, QR filled; verified clean)
- [x] Phase 12 — Final checks: ALL PASS. App live (HTTP 303), QR byte-verified.

## Decisions
- Python 3.11.15 via uv venv. Device chosen at runtime (cuda→mps→cpu).
- Seed 42 everywhere.
- Autonomy: `.claude/settings.local.json` has `defaultMode: bypassPermissions` (gitignored).
- GitHub already authenticated (account arminas553). LibreOffice present → no human step A/D.
- requirements-train.txt and requirements.txt pinned to installed versions (torch 2.15.0 / tv 0.29.2).

## Human-only steps outstanding (ASKED user now)
- C. Surname for slide 1 (+ confirm group name "Kur čia"). ASKED.
- B. Streamlit deploy click → paste app URL back. ASKED. GitHub repo live:
    https://github.com/arminas553/vilnius-geo
- E. Submission by 7 Dec 23:00 (Arminas).
- F. Demo day 10 Dec.

## When user replies (to finish autonomously)
1. Put surname in src/p11_make_slides.py SURNAME; put URL in APP_URL (p11) + README
   (make_readme.py APP_URL) + streamlit_app GITHUB_URL already set.
2. Generate QR: qrcode -> docs/qr.png from the app URL.
3. Re-run src/make_readme.py and src/p11_make_slides.py; re-verify PDF pages; decode QR.
4. Commit + push. Final message to Arminas.

## Phase 0 — Environment — DONE
- Tools present: uv 0.9.29, git, gh 2.96.0 (logged in), brew 7.0.10, LibreOffice 26.2.
- Venv .venv (CPython 3.11.15). All training deps import OK.
- Token in .env validated (len 54, prefix "MLY|"), gitignored.

## Phase 1 — District boundaries — DONE
- osmnx features_from_place admin_level=10 returned 759 rows; filtered to 21 city
  elderships via name contains "seniūnija" + >50% area inside city municipality polygon.
- data/districts.geojson (21), data/districts_app.geojson (42 KB simplified),
  results/districts_map.png — verified by eye, geography correct.
- Overpass fallback exists but public endpoint was overloaded (406/capacity); OSM path worked.

## Phase 2 — Coverage — DONE (GO)
- 484 z14 tiles, 5.03M raw points, 4.07M inside districts, 1.48M usable.
- y_flip=False (verified: points trace streets on coverage_map.png).
- All 8 target classes qualify (usable range 13,205 Fabijoniškės → 70,955 Šnipiškės).
- CHOSEN CLASSES (8): Senamiestis, Naujamiestis, Žvėrynas, Šnipiškės, Antakalnis,
  Žirmūnai, Fabijoniškės, Pašilaičiai. Soviet-block trio retained.

## Phase 3 — Selection & split — DONE
- 421,022 usable in chosen classes → 31,965 after per-sequence thinning (≤10/seq, ≥30 m).
- 500 m grid spatial split, Cyber City cells forced to train. Balanced cap 900/class.
- Final: 630 train / 135 val / 135 test per class = 7,200 rows. All classes ≥60 test.
- data/manifest.csv, results/split_map.png (contiguous blocks, verified).

## Phases 4–9 — DONE
- Phase 4: 7,192 images downloaded (7 dark + 1 fail dropped). Spot-checked: valid street photos.
- Phase 5 baseline (logreg 32x32): test top1=0.324, top3=0.600, macroF1=0.321 (chance/majority 0.125).
- Phase 6 CNN (ResNet-18, 11,180,616 params, 224px, MPS): early-stopped ep8, best val top1=0.568.
  ~80s (frozen) / ~120s (full) per epoch. Model 43MB.
- Phase 7 CNN test: top1=0.475, top3=0.755, macroF1=0.459. CNN beats baseline (48% vs 32%).
- HONEST LOOK-ALIKE FINDING (opposite of hypothesis): Soviet panel-block districts are the
  BEST classified (Pašilaičiai 0.74, Fabijoniškės 0.71, Žirmūnai 0.61); historic central
  districts blur (Senamiestis 0.13, Šnipiškės 0.23, Žvėrynas 0.33). Top confused pair:
  Naujamiestis↔Žvėrynas (49). Reported honestly in README/slides.
- Phase 8: 5 diverse confident failures (soviet daytime look-alike, border, overcast, night,
  tunnel) with Grad-CAM; reasons written from viewing each image.
- Phase 9: streamlit_app.py boots headless (HTTP 200), inference + rotated-JPEG + geojson OK.
- Samples: 24 (3/class) + labels.csv. README.md generated with real numbers.

## Headline numbers (for final message)
- Baseline 32% vs CNN 48% top-1; CNN 76% top-3.
- Top look-alike pair: Naujamiestis ↔ Žvėrynas.

## Problems / notes
- sklearn 1.9 removed LogisticRegression(multi_class=) — removed arg.
- Look-alike result contradicts the Soviet-blur hypothesis; reporting the real result.
- Public Overpass endpoint intermittently 406/at-capacity. OSM (osmnx) path is primary and works.
- Autonomy: install has bypassPermissions DISABLED; switched defaultMode to "auto" and advised
  user to Shift+Tab to "auto mode on".

## v2 — more photos + transformer (7 Dec 2026, Einaras' laptop, RTX 4060)
- Repo moved to https://github.com/Relecan/vilnius-geo (Arminas unreachable); upstream kept as remote.
- Cap raised 900 -> 3000 photos/district: 21,534 photos (Fabijoniškės only 1,473 -> class weights).
  Split check: all 1,080 old test photos stay in test; no old train/val photo is in the new test.
- Added Swin-T transformer (torchvision) next to ResNet-18; one script p6_train.py --arch.
  Checkpoints saved fp16 (Swin-T 55 MB, under GitHub's 100 MB limit).
- Test top-1 on the same 2,367 photos: baseline 34.3%, old 900-cap CNN 45.3%, CNN 56.5%,
  Swin-T 59.8% (top-3 86.1%). App uses Swin-T (best val 66.9% vs 62.9%).
- Look-alike finding unchanged: Soviet-block districts easiest (Fabijoniškės 85%), centre hardest.
- Problems: first Swin run killed by low RAM (8+8 persistent loader workers) -> 4+2 workers and
  save-on-improvement. Windows needed UTF-8 file reads. PDF export via PowerPoint (no LibreOffice).
- App deployed: https://vilnius-geo-wwec3bxy4xbformhcvrspa.streamlit.app (QR, README, slides updated).
- Next (before 10 Dec demo): try full-width 224x384 training; val check showed CNN+Swin ensemble + flip only +1.7 pts, so not adopted.

## v3 — whole photo, ConvNeXt CNN, all training photos (8 Dec 2026)
- Models now see the whole wide photo (224x384) instead of a 224x224 centre square that cut
  ~40% of each 16:9 photo. Fixed an app bug: the app squashed photos to a square, unlike
  training; app and training now resize the same way (24/24 identical answers on samples).
- CNN switched from ResNet-18 (11M) to ConvNeXt-T (28M, same size as Swin-T: fair match).
- Training now uses every photo in the training squares: 15,745 -> 23,610 training photos.
  Val (3,422) and test (2,367) are exactly the same photos as before (checked by id).
- Stochastic depth raised (Swin 0.2->0.3, ConvNeXt 0.1->0.2) against overfitting.
- Test top-1 / top-3: Swin-T 63.6% / 88.5% (app model, best val 70.4%), ConvNeXt-T 64.6% /
  84.1% (val 69.2%). Was 59.8% / 86.1%. Intermediate (whole photo, old data): Swin-T 62.0%,
  ConvNeXt-T 60.1%.
- Overfitting measured: ~98-100% on training photos vs ~64% on new streets; reported in README.
- Problems: two training runs were stopped by Claude Code because the laptop ran low on RAM
  (League of Legends, browser etc. open) -> loader workers cut to 3+1, apps closed.
- Five failures re-picked by p8 for the new model; reasons rewritten after viewing each image.
