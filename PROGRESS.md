# PROGRESS — "Kur čia?" build log

Read this first on any restart. Continue from the first unfinished phase.

## Status overview
- [x] Phase 0 — Environment
- [x] Phase 1 — District boundaries
- [x] Phase 2 — Mapillary coverage (go/no-go) — GO
- [x] Phase 3 — Selection & split
- [ ] Phase 4 — Download
- [ ] Phase 5 — Baseline (logistic regression)
- [ ] Phase 6 — CNN (ResNet-18)
- [ ] Phase 7 — Evaluation
- [ ] Phase 8 — Five failures
- [ ] Phase 9 — Streamlit app
- [ ] Phase 10 — GitHub, deploy, README
- [ ] Phase 11 — Slides + PDF
- [ ] Phase 12 — Final checks (Definition of Done)

## Decisions
- Python 3.11.15 via uv venv. Device chosen at runtime (cuda→mps→cpu).
- Seed 42 everywhere.
- Autonomy: `.claude/settings.local.json` has `defaultMode: bypassPermissions` (gitignored).
- GitHub already authenticated (account arminas553). LibreOffice present → no human step A/D.
- requirements-train.txt and requirements.txt pinned to installed versions (torch 2.15.0 / tv 0.29.2).

## Human-only steps outstanding
- C. Surname for slide 1 (+ confirm group name "Kur čia") — needed at Phase 11.
- B. Streamlit deploy click — needed at Phase 10.
- E. Submission by 7 Dec 23:00 (Arminas).
- F. Demo day 10 Dec.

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

## Problems / notes
- Public Overpass endpoint intermittently 406/at-capacity. OSM (osmnx) path is primary and works.
- Autonomy: install has bypassPermissions DISABLED; switched defaultMode to "auto" and advised
  user to Shift+Tab to "auto mode on".
