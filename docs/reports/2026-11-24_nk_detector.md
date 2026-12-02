# NeuroKit R-peaks at both stages (sensitivity analysis), 2026-11-24

Task (user, 2026-11-24): recompute the results with NeuroKit2's default R-peak detector in place of rodrigues2021 for the Fiducial delineation and for the SQI gate; the detector is the only change. Driver `src/scripts/final/fin_nk_detector.py`; seed-44 NeuroKit delineation `src/scripts/final/fin_nk_seed44.py`. Outputs: `Tasks/final/runs/nk_detector/` (VM), `docs/RESULTS_NK.md`, `docs/thesis_tables_nk/`. `RESULTS_FINAL.md`, `docs/thesis_tables/` and every existing run folder are untouched (guard: `nk_detector/GUARD.txt`).

## Step 0: inventory

Re-detection and re-delineation on one record-lead per condition (not used by earlier controls), compared with the stored files: baseline s20141 V2, seed 42 s20221 II, seed 43 s20101 V2: R-peaks and all 18 delineation columns identical (`DATASET NK/final/nk_seed44/control/inventory_checks.txt`). NeuroKit call: `nk.ecg_peaks(x, 250, method="neurokit")` on the whole unfiltered lead; delineation `delineate_long_ecg_chunked`, dwt, 20/20/3 s, no filter; NeuroKit2 0.2.12. The published CMBEC delineation is this same call (reproduced bit-exactly 2026-11-02), so it is reused.

| condition | NK R-peaks | NK delineation | NK-peak SQI | Fiducial values on NK peaks | used |
|---|---|---|---|---|---|
| baseline | delineation `r_peak` (16/16) | `delin_raw_nofilter_neurokit` (16/16, 2026-03-23) | n/a | c5 `st5med_prmed` (5 samples), published 3-sample set | delineation reused; values recomputed, stored sets as cross-checks |
| seed 42 | delineation `r_peak` (16/16) | `delin_noise_nofilter_neurokit` (16/16, 2026-03-24) | phase 1 `main_noisy/per_record` (15/15) | c6 `noisy_st5med_prmed` | delineation reused; SQI and values recomputed, stored as cross-checks |
| seed 43 | `c21_step4/peaks` (32) | `delin_noise43_nofilter_neurokit` (16/16, 2026-11-08/09) | none | none | delineation reused |
| seed 44 | none | none | none | none | computed (`fin_nk_seed44.py`) |

<!-- phaseA -->
## Phase A (seed 42; early report)

Generated 2026-11-24 21:17:48 by `fin_nk_detector.py phaseA` (VM). Conditions: baseline, artifact (NSTDB `em`, seed 42), gated (seed 42, 6 dB). NK rows: NeuroKit R-peaks for the Fiducial delineation and for the gate. Reference rows ("rodrigues2021"): the current `RESULTS_FINAL.md` T5 (5-sample Fiducial in every condition). Learned predictions are identical under both detectors, so their baseline and artifact rows cannot change; only the gated row moves. Union of II and V2, FULL scope, 101 episodes (Monitor: 99, copied from the paper). Learned-1L (pretrained): mean ± SD over S1–S3.

Controls: all passed. C1 Fiducial on NeuroKit peaks, published sample counts (3 baseline / 5 artifact), .atr gate, baseline: TP/FP/FN/redundant (67, 32, 34, 13) vs published (67, 32, 34, 13); C1 Fiducial on NeuroKit peaks, published sample counts (3 baseline / 5 artifact), .atr gate, artifact: TP/FP/FN/redundant (67, 43, 34, 15) vs published (67, 43, 34, 15); C1 Fiducial on NeuroKit peaks, published sample counts (3 baseline / 5 artifact), .atr gate, gated: TP/FP/FN/redundant (64, 27, 37, 7) vs published (64, 27, 37, 7). C2: the rodrigues2021 path through this driver reproduces the current T5 Fiducial and Learned-1L (pretrained) rows exactly (every metric, every seed, all three conditions).

### (a) Alarms

Precision (P) = TP/(TP+FP); recall (R) = TP/(TP+FN). Redundant = extra alarms inside an already-detected episode.

| condition | system | R-peaks | TP | FP | FN | redundant | P | R | F1 |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|
| baseline | Monitor | – | 78 | 66 | 21 | n/a | 0.542 | 0.788 | 0.642 |
| baseline | Fiducial (NeuroKit peaks) | NeuroKit | 67.0 | 34.0 | 34.0 | 13.0 | 0.663 | 0.663 | 0.663 |
| baseline | Fiducial | rodrigues2021 | 72.0 | 26.0 | 29.0 | 12.0 | 0.735 | 0.713 | 0.724 |
| baseline | Learned-1L (pretrained) | NeuroKit | 74.7 ± 0.6 | 37.7 ± 3.2 | 26.3 ± 0.6 | 18.0 ± 2.6 | 0.665 ± 0.018 | 0.739 ± 0.006 | 0.700 ± 0.007 |
| baseline | Learned-1L (pretrained) | rodrigues2021 | 74.7 ± 0.6 | 37.7 ± 3.2 | 26.3 ± 0.6 | 18.0 ± 2.6 | 0.665 ± 0.018 | 0.739 ± 0.006 | 0.700 ± 0.007 |
| artifact | Monitor | – | 77 | 171 | 22 | n/a | 0.310 | 0.778 | 0.444 |
| artifact | Fiducial (NeuroKit peaks) | NeuroKit | 67.0 | 43.0 | 34.0 | 15.0 | 0.609 | 0.663 | 0.635 |
| artifact | Fiducial | rodrigues2021 | 67.0 | 51.0 | 34.0 | 13.0 | 0.568 | 0.663 | 0.612 |
| artifact | Learned-1L (pretrained) | NeuroKit | 73.0 ± 1.0 | 46.3 ± 2.5 | 28.0 ± 1.0 | 72.7 ± 13.8 | 0.612 ± 0.010 | 0.723 ± 0.010 | 0.663 ± 0.002 |
| artifact | Learned-1L (pretrained) | rodrigues2021 | 73.0 ± 1.0 | 46.3 ± 2.5 | 28.0 ± 1.0 | 72.7 ± 13.8 | 0.612 ± 0.010 | 0.723 ± 0.010 | 0.663 ± 0.002 |
| gated | Monitor | – | 76 | 54 | 23 | n/a | 0.585 | 0.768 | 0.664 |
| gated | Fiducial (NeuroKit peaks) | NeuroKit | 65.0 | 30.0 | 36.0 | 6.0 | 0.684 | 0.644 | 0.663 |
| gated | Fiducial | rodrigues2021 | 66.0 | 21.0 | 35.0 | 7.0 | 0.759 | 0.653 | 0.702 |
| gated | Learned-1L (pretrained) | NeuroKit | 74.0 ± 2.6 | 27.3 ± 3.5 | 27.0 ± 2.6 | 13.7 ± 1.5 | 0.731 ± 0.020 | 0.733 ± 0.026 | 0.731 ± 0.010 |
| gated | Learned-1L (pretrained) | rodrigues2021 | 75.3 ± 2.3 | 24.0 ± 4.6 | 25.7 ± 2.3 | 11.7 ± 2.5 | 0.760 ± 0.029 | 0.746 ± 0.023 | 0.752 ± 0.006 |

### (b) Temporal agreement

IoU, duration Se (time sensitivity), duration +P (time positive predictivity).

| condition | system | R-peaks | IoU | duration Se | duration +P |
|---|---|---|--:|--:|--:|
| baseline | Fiducial (NeuroKit peaks) | NeuroKit | 0.416 | 0.492 | 0.731 |
| baseline | Fiducial | rodrigues2021 | 0.445 | 0.523 | 0.749 |
| baseline | Learned-1L (pretrained) | NeuroKit | 0.552 ± 0.030 | 0.738 ± 0.022 | 0.687 ± 0.028 |
| baseline | Learned-1L (pretrained) | rodrigues2021 | 0.552 ± 0.030 | 0.738 ± 0.022 | 0.687 ± 0.028 |
| artifact | Fiducial (NeuroKit peaks) | NeuroKit | 0.389 | 0.456 | 0.725 |
| artifact | Fiducial | rodrigues2021 | 0.392 | 0.462 | 0.719 |
| artifact | Learned-1L (pretrained) | NeuroKit | 0.491 ± 0.021 | 0.614 ± 0.021 | 0.709 ± 0.019 |
| artifact | Learned-1L (pretrained) | rodrigues2021 | 0.491 ± 0.021 | 0.614 ± 0.021 | 0.709 ± 0.019 |
| gated | Fiducial (NeuroKit peaks) | NeuroKit | 0.432 | 0.510 | 0.739 |
| gated | Fiducial | rodrigues2021 | 0.452 | 0.526 | 0.763 |
| gated | Learned-1L (pretrained) | NeuroKit | 0.527 ± 0.028 | 0.697 ± 0.018 | 0.682 ± 0.031 |
| gated | Learned-1L (pretrained) | rodrigues2021 | 0.528 ± 0.025 | 0.724 ± 0.020 | 0.660 ± 0.023 |

### Learned-1L (pretrained), per training seed (NeuroKit gate)

| condition | seed | TP | FP | FN | redundant | P | R | F1 | IoU | duration Se | duration +P |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| baseline | S1 | 75 | 40 | 26 | 19 | 0.652 | 0.743 | 0.694 | 0.527 | 0.716 | 0.667 |
| baseline | S2 | 75 | 39 | 26 | 15 | 0.658 | 0.743 | 0.698 | 0.544 | 0.737 | 0.675 |
| baseline | S3 | 74 | 34 | 27 | 20 | 0.685 | 0.733 | 0.708 | 0.586 | 0.760 | 0.719 |
| artifact | S1 | 74 | 49 | 27 | 57 | 0.602 | 0.733 | 0.661 | 0.482 | 0.613 | 0.693 |
| artifact | S2 | 73 | 46 | 28 | 78 | 0.613 | 0.723 | 0.664 | 0.475 | 0.594 | 0.704 |
| artifact | S3 | 72 | 44 | 29 | 83 | 0.621 | 0.713 | 0.664 | 0.515 | 0.636 | 0.730 |
| gated | S1 | 77 | 31 | 24 | 15 | 0.713 | 0.762 | 0.737 | 0.496 | 0.679 | 0.648 |
| gated | S2 | 72 | 27 | 29 | 12 | 0.727 | 0.713 | 0.720 | 0.533 | 0.699 | 0.691 |
| gated | S3 | 73 | 24 | 28 | 14 | 0.753 | 0.723 | 0.737 | 0.551 | 0.714 | 0.707 |

### Fiducial windows with a value

10 s windows of the NeuroKit grid, 15 records, excluded pairs left out.

| condition | lead | windows | NeuroKit peaks: with value (%) | rodrigues2021: with value (%) |
|---|---|--:|--:|--:|
| baseline | II | 111,142 | 88,837 (79.9) | 89,708 (80.7) |
| baseline | V2 | 94,816 | 83,845 (88.4) | 71,169 (75.1) |
| artifact | II | 111,142 | 91,468 (82.3) | 92,218 (83.0) |
| artifact | V2 | 94,816 | 85,249 (89.9) | 74,116 (78.2) |

### Share of windows the gate keeps (seed 42)

Learned grid windows (anchor 2500k + 2499), 15 records, excluded pairs left out; SQI ≥ 6 dB (a window with no SQI is not kept).

| lead | windows | NeuroKit gate: kept (%) | rodrigues2021 gate: kept (%) |
|---|--:|--:|--:|
| II | 111,142 | 91,821 (82.6) | 86,796 (78.1) |
| V2 | 94,816 | 72,677 (76.7) | 72,754 (76.7) |
<!-- /phaseA -->

<!-- phaseB -->
## Phase B (noise seeds 42–44, all systems; 2026-11-24)

**Runs.** Seed-44 NeuroKit peaks and delineation: `fin_nk_seed44.py` (control: seed 43, s20101 V2, R-peaks re-detected and delineation identical to the stored files; 32 files, finished 23:09). Values for seeds 43 and 44 and Phase B through `run_nk_phaseB.sh`. Phase B first stopped at its last line (a numpy bool in the summary JSON); every step had passed and no protected file had changed (git: no diff in `RESULTS_FINAL.md`, `docs/thesis_tables/`, `docs/thesis_figures/`; no new file in an existing run folder). Fixed (`bool()` cast) and Phase B re-run in full under the guard; this section is the re-run.

**Code paths.** The post-cleanup step-7 scripts, imported unchanged in behaviour, with their input and output folders redirected to `Tasks/final/runs/nk_detector/` (tier 1: T1, T5, T7; rest: T2, T3, T4, T6; t10: A1 and A4b; appendix: per-record and Fiducial loss; data_reference: relabel). Three small edits to those scripts, each with a default that reproduces the thesis behaviour exactly: `fin_step7_tier1.t7(..., pairs=None)` (adds Learned-1L − Fiducial here); `fin_step7_rest.t2` reads only the scored NeuroKit columns; `fin_step7_appendix.PR_DET` (the delineation's detector, default rodrigues2021). No Fiducial-FP, Fiducial-FP (NeuroKit peaks) or A3 anywhere; no false-alarm hours or alarm-time coverage.

**Controls and checks (all PASS).**
- Guard: 1,648 protected files unchanged after every stage (`nk_detector/GUARD.txt`).
- Values: seeds 43 and 44 have the same windows, anchors and NeuroKit-grid flags as step 5, and the same burst fractions.
- Tier 1: the published R1 predictions with the `.atr` gate reproduce the paper (6/6).
- T6: seed 42 equals the tier-1 gated rows (3/3). A4b: the 6 dB point equals tier 1 (2/2).
- Appendix: per-record FULL-scope components equal tier 1; TP + FN = episodes; per-lead totals equal the gated union totals; pooled gated MAE equals T7 / A4a. Fiducial loss: windows with a value equal the step-5 coverage; beat categories add up.
- Comparison: the rodrigues2021 gated MAE values equal the current T7 A / B values.
- Independent check (`check_nk_detector_independent.py`, separate code): **39 / 39** — SQI recomputed from its definition at 60 random anchors on 3 record-leads × seeds 42 and 44; Fiducial windows from plain numpy slices (4 record-leads, baseline and seeds 42, 44); every T5 per-seed row and every T5 row string in `RESULTS_NK.md`; 5 T1 rows; T7: own bootstrap (other RNG) for all 10 alarm rows (same verdicts) and all 10 gated MAE values; T6 rows.
- Relabel (as §20) on `docs/thesis_tables_nk/` and `RESULTS_NK.md`: no old system names, no "clean"/"noisy", every listed replacement applied; banned-term check: 0 lines. Gate wording changed to "NeuroKit R-peaks" in the NK outputs; LaTeX labels are `tab:nk_*` and captions start "NeuroKit R-peaks." so both table sets can sit in one document. The remaining "rodrigues2021" mentions are the reference rows and the comparison block only.

**Results (gated, seed 42; mean ± SD over S1–S3).**

| system | F1 rod. → NK | FP rod. → NK | IoU rod. → NK | MAE II / V2 (NK) |
|---|---|---|---|---|
| Fiducial → Fiducial (NeuroKit peaks) | 0.702 → 0.663 | 21.0 → 30.0 | 0.452 → 0.432 | 0.0358 / 0.0441 |
| Learned-1L (pretrained) | 0.752 → 0.731 | 24.0 → 27.3 | 0.528 → 0.527 | 0.0287 / 0.0359 |
| Learned-2L (pretrained) | 0.770 → 0.740 | 20.0 → 25.7 | 0.503 → 0.498 | 0.0291 / 0.0293 |
| Learned-1L (supervised-only) | 0.685 → 0.653 | 21.7 → 26.7 | 0.439 → 0.421 | 0.0365 / 0.0340 |
| Learned-2L (supervised-only) | 0.698 → 0.676 | 17.0 → 22.3 | 0.346 → 0.349 | 0.0363 / 0.0356 |

- Every system loses 0.02–0.04 gated F1 and gains 3–9 FP with the NeuroKit gate; Fiducial loses most (it also loses its delineation).
- Ranking: the pretrained learned systems stay first and second on F1, IoU and duration Se under both detectors; Fiducial drops from third to fourth on F1 (below Learned-2L (supervised-only)) and from third to last on FP.
- T7 (NeuroKit): Learned-2L − Fiducial (NeuroKit peaks) ΔF1 +0.076 [−0.094, +0.222], ΔMAE V2 −0.0148* ; Learned-1L − Fiducial (NeuroKit peaks) ΔF1 +0.068 [−0.074, +0.213]. Pretraining: Learned-1L +0.078* [+0.024, +0.140]; **Learned-2L +0.064 [−0.011, +0.140], CI now includes 0** (rodrigues2021: +0.072*).
- T6 (seeds 42–44, S1): Learned-2L 0.761 ± 0.015, Learned-1L 0.723 ± 0.018, Fiducial (NeuroKit peaks) 0.678 ± 0.013.

**Outputs.** `docs/RESULTS_NK.md` (Phase A, tier 1, T2–T4, T6, T10, comparison), `docs/thesis_tables_nk/` (11 tables), run files in `Tasks/final/runs/nk_detector/`.
<!-- /phaseB -->
