# NeuroKit R-peaks at both stages: sensitivity analysis

Sensitivity analysis to `RESULTS_FINAL.md` (user, 2026-11-24). NeuroKit2's default R-peak detector (`neurokit`, NeuroKit2 0.2.12) replaces rodrigues2021 at both stages: the Fiducial delineation and the SQI gate (every gated system, learned systems included). Everything else is the final pipeline. Run log: `docs/reports/2026-11-24_nk_detector.md`. Driver: `src/scripts/final/fin_nk_detector.py`.

<!-- phaseA -->
## Phase A: seed 42, Fiducial (NeuroKit peaks) and Learned-1L (pretrained)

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

| lead | windows | NeuroKit gate: kept (%) | NeuroKit gate: kept (%) |
|---|--:|--:|--:|
| II | 111,142 | 91,821 (82.6) | 86,796 (78.1) |
| V2 | 94,816 | 72,677 (76.7) | 72,754 (76.7) |
<!-- /phaseA -->

<!-- tier1 -->
## Tier 1 (T1, T5, T7)

Generated 2026-11-24 23:36:49 by `src/scripts/final/fin_step7_tier1.py` (VM). 15 records, 101 ischemic episodes (Monitor: 99, as published). Learned rows: mean ± SD (ddof 1) over training seeds S1–S3; per-seed values in `Tasks/final/runs/step7/`. Noise: NSTDB `em`, seed 42. Gate: the paper's SQI from NeuroKit R-peaks on the artifact signal, 6 dB.

Control (published R1 predictions through this alarm path, `.atr` gate): all 6 conditions reproduce the paper.

### T1. Regression, all windows (baseline)

Set A: the 10 s grid windows, label = median `.16a` `ee` of the window's beats; excluded pairs not scored; each pipeline on its own windows with a value (coverage = share of labelled windows with a value). Slope = OLS of prediction on label.

| lead | pipeline | coverage % | n | MAE (mV) | bias (mV) | RMSE (mV) | slope | r | p100 % | R² |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| II | Learned-1L (pretrained) | 100.0 ± 0.0 | 110783 ± 0 | 0.0288 ± 0.0003 | 0.0033 ± 0.0010 | 0.0429 ± 0.0005 | 0.702 ± 0.016 | 0.928 ± 0.002 | 4.7 ± 0.8 | 0.830 ± 0.004 |
| II | Learned-2L (pretrained) | 100.0 ± 0.0 | 110783 ± 0 | 0.0290 ± 0.0018 | 0.0020 ± 0.0023 | 0.0444 ± 0.0016 | 0.661 ± 0.011 | 0.931 ± 0.008 | 5.1 ± 0.3 | 0.817 ± 0.013 |
| II | Fiducial (NeuroKit peaks) | 79.9 | 88509 | 0.0354 | -0.0317 | 0.0644 | 0.936 | 0.845 | 7.5 | 0.532 |
| V2 | Learned-1L (pretrained) | 100.0 ± 0.0 | 94475 ± 0 | 0.0355 ± 0.0003 | 0.0077 ± 0.0006 | 0.0444 ± 0.0002 | 0.374 ± 0.012 | 0.502 ± 0.006 | 2.6 ± 0.4 | 0.168 ± 0.006 |
| V2 | Learned-2L (pretrained) | 100.0 ± 0.0 | 94475 ± 0 | 0.0290 ± 0.0011 | 0.0020 ± 0.0007 | 0.0368 ± 0.0011 | 0.389 ± 0.037 | 0.659 ± 0.027 | 0.7 ± 0.3 | 0.427 ± 0.036 |
| V2 | Fiducial (NeuroKit peaks) | 88.4 | 83549 | 0.0432 | -0.0404 | 0.0581 | 0.625 | 0.637 | 8.8 | -0.384 |

### T5. Alarms, main table

Alarms of both leads, each scored against the gold-standard episodes of its own lead; counts pooled over the 26 evaluated record–lead pairs. Precision (P) = TP/(TP+FP); recall (R) = TP/(TP+FN). Duration Se / +P = time sensitivity / time PPV; redundant = Ignored (extra alarms inside an already-detected episode). Monitor copied from the paper (episode counts only).

| condition | pipeline | TP | FP | FN | precision | recall | F1 | IoU | duration Se | duration +P | redundant |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| baseline | Monitor | 78 | 66 | 21 | 0.542 | 0.788 | 0.642 | – | – | – | n/a |
| baseline | Fiducial (NeuroKit peaks) | 67.0 | 34.0 | 34.0 | 0.663 | 0.663 | 0.663 | 0.416 | 0.492 | 0.731 | 13.0 |
| baseline | Learned-1L (pretrained) | 74.7 ± 0.6 | 37.7 ± 3.2 | 26.3 ± 0.6 | 0.665 ± 0.018 | 0.739 ± 0.006 | 0.700 ± 0.007 | 0.552 ± 0.030 | 0.738 ± 0.022 | 0.687 ± 0.028 | 18.0 ± 2.6 |
| baseline | Learned-2L (pretrained) | 77.3 ± 1.5 | 29.7 ± 2.3 | 23.7 ± 1.5 | 0.723 ± 0.016 | 0.766 ± 0.015 | 0.744 ± 0.011 | 0.546 ± 0.033 | 0.694 ± 0.034 | 0.720 ± 0.051 | 20.3 ± 0.6 |
| artifact | Monitor | 77 | 171 | 22 | 0.310 | 0.778 | 0.444 | – | – | – | n/a |
| artifact | Fiducial (NeuroKit peaks) | 67.0 | 43.0 | 34.0 | 0.609 | 0.663 | 0.635 | 0.389 | 0.456 | 0.725 | 15.0 |
| artifact | Learned-1L (pretrained) | 73.0 ± 1.0 | 46.3 ± 2.5 | 28.0 ± 1.0 | 0.612 ± 0.010 | 0.723 ± 0.010 | 0.663 ± 0.002 | 0.491 ± 0.021 | 0.614 ± 0.021 | 0.709 ± 0.019 | 72.7 ± 13.8 |
| artifact | Learned-2L (pretrained) | 73.3 ± 2.1 | 66.7 ± 18.1 | 27.7 ± 2.1 | 0.530 ± 0.061 | 0.726 ± 0.021 | 0.610 ± 0.034 | 0.402 ± 0.027 | 0.454 ± 0.022 | 0.780 ± 0.074 | 109.7 ± 1.5 |
| gated | Monitor | 76 | 54 | 23 | 0.585 | 0.768 | 0.664 | – | – | – | n/a |
| gated | Fiducial (NeuroKit peaks) | 65.0 | 30.0 | 36.0 | 0.684 | 0.644 | 0.663 | 0.432 | 0.510 | 0.739 | 6.0 |
| gated | Learned-1L (pretrained) | 74.0 ± 2.6 | 27.3 ± 3.5 | 27.0 ± 2.6 | 0.731 ± 0.020 | 0.733 ± 0.026 | 0.731 ± 0.010 | 0.527 ± 0.028 | 0.697 ± 0.018 | 0.682 ± 0.031 | 13.7 ± 1.5 |
| gated | Learned-2L (pretrained) | 74.3 ± 1.5 | 25.7 ± 1.5 | 26.7 ± 1.5 | 0.743 ± 0.008 | 0.736 ± 0.015 | 0.740 ± 0.005 | 0.498 ± 0.022 | 0.641 ± 0.007 | 0.692 ± 0.041 | 18.0 ± 1.7 |

### T7. Paired differences (gated, seed 42)

Record-clustered paired bootstrap, 5,000 resamples (seed 20260805); training seeds averaged inside each resample. dMAE: set A windows the gate keeps (gate at the learned anchor, same for both), artifact predictions against the baseline labels, excluded pairs left out, each pipeline on its own windows. * = 95 % CI excludes 0.

| comparison | metric | A | B | A − B | 95 % CI |
|---|---|--:|--:|--:|---|
| Learned-2L (pretrained) - Fiducial (NeuroKit peaks) | dF1 (union) | 0.740 | 0.663 | +0.076 | [-0.094, +0.222] |
| Learned-2L (pretrained) - Fiducial (NeuroKit peaks) | dFP (union) | 25.7 | 30.0 | -4.3 | [-32.7, +31.3] |
| Learned-2L (pretrained) - Fiducial (NeuroKit peaks) | dMAE II (mV) | 0.0291 | 0.0358 | -0.0068 | [-0.0348, +0.0168] |
| Learned-2L (pretrained) - Fiducial (NeuroKit peaks) | dMAE V2 (mV) | 0.0293 | 0.0441 | -0.0148 * | [-0.0285, -0.0012] |
| Learned-1L (pretrained) - Fiducial (NeuroKit peaks) | dF1 (union) | 0.731 | 0.663 | +0.068 | [-0.074, +0.213] |
| Learned-1L (pretrained) - Fiducial (NeuroKit peaks) | dFP (union) | 27.3 | 30.0 | -2.7 | [-27.0, +25.0] |
| Learned-1L (pretrained) - Fiducial (NeuroKit peaks) | dMAE II (mV) | 0.0287 | 0.0358 | -0.0071 | [-0.0336, +0.0144] |
| Learned-1L (pretrained) - Fiducial (NeuroKit peaks) | dMAE V2 (mV) | 0.0359 | 0.0441 | -0.0082 | [-0.0228, +0.0063] |
| Learned-2L (pretrained) - Learned-1L (pretrained) | dF1 (union) | 0.740 | 0.731 | +0.008 | [-0.065, +0.087] |
| Learned-2L (pretrained) - Learned-1L (pretrained) | dFP (union) | 25.7 | 27.3 | -1.7 | [-16.0, +13.0] |
| Learned-2L (pretrained) - Learned-1L (pretrained) | dMAE II (mV) | 0.0291 | 0.0287 | +0.0003 | [-0.0027, +0.0036] |
| Learned-2L (pretrained) - Learned-1L (pretrained) | dMAE V2 (mV) | 0.0293 | 0.0359 | -0.0066 * | [-0.0120, -0.0018] |
| Learned-1L (pretrained) - Learned-1L (supervised-only) | dF1 (union) | 0.731 | 0.653 | +0.078 * | [+0.024, +0.140] |
| Learned-1L (pretrained) - Learned-1L (supervised-only) | dFP (union) | 27.3 | 26.7 | +0.7 | [-5.7, +5.7] |
| Learned-1L (pretrained) - Learned-1L (supervised-only) | dMAE II (mV) | 0.0287 | 0.0365 | -0.0078 * | [-0.0123, -0.0040] |
| Learned-1L (pretrained) - Learned-1L (supervised-only) | dMAE V2 (mV) | 0.0359 | 0.0340 | +0.0019 | [-0.0024, +0.0080] |
| Learned-2L (pretrained) - Learned-2L (supervised-only) | dF1 (union) | 0.740 | 0.676 | +0.064 | [-0.011, +0.140] |
| Learned-2L (pretrained) - Learned-2L (supervised-only) | dFP (union) | 25.7 | 22.3 | +3.3 | [-7.0, +14.3] |
| Learned-2L (pretrained) - Learned-2L (supervised-only) | dMAE II (mV) | 0.0291 | 0.0363 | -0.0072 * | [-0.0140, -0.0024] |
| Learned-2L (pretrained) - Learned-2L (supervised-only) | dMAE V2 (mV) | 0.0293 | 0.0356 | -0.0063 * | [-0.0108, -0.0013] |
<!-- /tier1 -->

<!-- t2 -->
## T2. Regression, DMY beats (baseline)

Generated 2026-11-24 23:36:50 by `src/scripts/final/fin_step7_data_reference.py` (VM). DMY beats (label = the beat's expert ST deviation); estimate = the 10 s window containing the beat (C §9, phase 1's set B); excluded pairs not scored; T1's metrics; coverage = share of DMY beats with a value. Learned-1L (pretrained), Learned-2L (pretrained): mean ± SD over S1–S3.

| lead | pipeline | coverage % | n | MAE (mV) | bias (mV) | RMSE (mV) | slope | r | p100 % | R² |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| II | Learned-1L (pretrained) | 100.0 ± 0.0 | 1702 ± 0 | 0.0303 ± 0.0008 | 0.0030 ± 0.0017 | 0.0464 ± 0.0014 | 0.704 ± 0.016 | 0.915 ± 0.006 | 4.4 ± 0.4 | 0.814 ± 0.011 |
| II | Learned-2L (pretrained) | 100.0 ± 0.0 | 1702 ± 0 | 0.0311 ± 0.0020 | 0.0020 ± 0.0019 | 0.0483 ± 0.0015 | 0.664 ± 0.009 | 0.914 ± 0.008 | 4.5 ± 0.3 | 0.799 ± 0.012 |
| II | Fiducial (NeuroKit peaks) | 82.5 | 1405 | 0.0386 | -0.0350 | 0.0702 | 0.934 | 0.848 | 8.6 | 0.541 |
| V2 | Learned-1L (pretrained) | 100.0 ± 0.0 | 1425 ± 0 | 0.0322 ± 0.0003 | 0.0101 ± 0.0005 | 0.0410 ± 0.0002 | 0.445 ± 0.008 | 0.578 ± 0.005 | 1.8 ± 0.3 | 0.252 ± 0.009 |
| V2 | Learned-2L (pretrained) | 100.0 ± 0.0 | 1425 ± 0 | 0.0283 ± 0.0010 | 0.0037 ± 0.0004 | 0.0360 ± 0.0011 | 0.430 ± 0.030 | 0.656 ± 0.028 | 1.0 ± 0.5 | 0.424 ± 0.036 |
| V2 | Fiducial (NeuroKit peaks) | 89.1 | 1269 | 0.0447 | -0.0416 | 0.0586 | 0.687 | 0.647 | 9.5 | -0.520 |

DMY beats per lead (excluded pairs left out): II 1,702, V2 1,425.
<!-- /t2 -->

<!-- t3 -->
## T3. Error by true ST band (baseline)

Generated 2026-11-24 23:36:55 by `src/scripts/final/fin_step7_data_reference.py` (VM). Set A windows (as T1), excluded pairs not scored, banded by |label| (lower bound inclusive). Bias = estimate − label; shrinkage = mean of −sign(label) × (estimate − label), positive when the estimate is closer to 0 than the label. Bands partition the labelled windows: yes. Learned-1L (pretrained), Learned-2L (pretrained): mean ± SD over S1–S3.

| lead | \|ST\| band (mV) | windows (% of lead) | pipeline | n with value | MAE (mV) | bias (mV) | shrinkage (mV) |
|---|---|--:|---|--:|--:|--:|--:|
| II | < 0.05 | 46,966 (42.4 %) | Learned-1L (pretrained) | 46966 ± 0 | 0.0147 ± 0.0004 | -0.0019 ± 0.0006 | -0.0009 ± 0.0006 |
|  |  |  | Learned-2L (pretrained) | 46966 ± 0 | 0.0137 ± 0.0020 | -0.0068 ± 0.0036 | 0.0013 ± 0.0003 |
|  |  |  | Fiducial (NeuroKit peaks) | 37574 | 0.0244 | -0.0214 | -0.0053 |
| II | 0.05–0.10 | 35,237 (31.8 %) | Learned-1L (pretrained) | 35237 ± 0 | 0.0259 ± 0.0009 | -0.0131 ± 0.0010 | 0.0069 ± 0.0010 |
|  |  |  | Learned-2L (pretrained) | 35237 ± 0 | 0.0259 ± 0.0023 | -0.0160 ± 0.0032 | 0.0086 ± 0.0020 |
|  |  |  | Fiducial (NeuroKit peaks) | 28171 | 0.0358 | -0.0315 | -0.0130 |
| II | 0.10–0.20 | 19,252 (17.4 %) | Learned-1L (pretrained) | 19252 ± 0 | 0.0323 ± 0.0042 | 0.0086 ± 0.0020 | 0.0193 ± 0.0024 |
|  |  |  | Learned-2L (pretrained) | 19252 ± 0 | 0.0312 ± 0.0005 | 0.0112 ± 0.0021 | 0.0207 ± 0.0014 |
|  |  |  | Fiducial (NeuroKit peaks) | 17028 | 0.0498 | -0.0462 | -0.0294 |
| II | ≥ 0.20 | 9,328 (8.4 %) | Learned-1L (pretrained) | 9328 ± 0 | 0.1033 ± 0.0075 | 0.0807 ± 0.0093 | 0.1026 ± 0.0076 |
|  |  |  | Learned-2L (pretrained) | 9328 ± 0 | 0.1128 ± 0.0032 | 0.0953 ± 0.0029 | 0.1115 ± 0.0030 |
|  |  |  | Fiducial (NeuroKit peaks) | 5736 | 0.0622 | -0.0567 | 0.0228 |
| V2 | < 0.05 | 17,948 (19.0 %) | Learned-1L (pretrained) | 17948 ± 0 | 0.0416 ± 0.0012 | 0.0406 ± 0.0013 | -0.0148 ± 0.0008 |
|  |  |  | Learned-2L (pretrained) | 17948 ± 0 | 0.0396 ± 0.0019 | 0.0379 ± 0.0034 | -0.0155 ± 0.0021 |
|  |  |  | Fiducial (NeuroKit peaks) | 15535 | 0.0266 | -0.0229 | 0.0124 |
| V2 | 0.05–0.10 | 38,283 (40.5 %) | Learned-1L (pretrained) | 38283 ± 0 | 0.0275 ± 0.0005 | 0.0196 ± 0.0008 | -0.0194 ± 0.0008 |
|  |  |  | Learned-2L (pretrained) | 38283 ± 0 | 0.0202 ± 0.0013 | 0.0132 ± 0.0012 | -0.0130 ± 0.0011 |
|  |  |  | Fiducial (NeuroKit peaks) | 34487 | 0.0340 | -0.0297 | 0.0294 |
| V2 | 0.10–0.20 | 35,661 (37.7 %) | Learned-1L (pretrained) | 35661 ± 0 | 0.0359 ± 0.0014 | -0.0134 ± 0.0014 | 0.0135 ± 0.0014 |
|  |  |  | Learned-2L (pretrained) | 35661 ± 0 | 0.0293 ± 0.0015 | -0.0220 ± 0.0016 | 0.0220 ± 0.0016 |
|  |  |  | Fiducial (NeuroKit peaks) | 31118 | 0.0569 | -0.0560 | 0.0560 |
| V2 | ≥ 0.20 | 2,583 (2.7 %) | Learned-1L (pretrained) | 2583 ± 0 | 0.1049 ± 0.0040 | -0.1045 ± 0.0040 | 0.1049 ± 0.0040 |
|  |  |  | Learned-2L (pretrained) | 2583 ± 0 | 0.0834 ± 0.0030 | -0.0831 ± 0.0030 | 0.0834 ± 0.0030 |
|  |  |  | Fiducial (NeuroKit peaks) | 2409 | 0.1061 | -0.1060 | 0.1061 |
<!-- /t3 -->

<!-- t4 -->
## T4. Noise robustness (NSTDB `em`, seed 42)

Generated 2026-11-24 23:37:01 by `src/scripts/final/fin_step7_data_reference.py` (VM). Artifact estimates against the baseline labels, set A windows, excluded pairs not scored. Gated = windows the 6 dB SQI gate (NeuroKit R-peaks, at the learned grid anchor) keeps, the same windows for every pipeline (as T7). Bursts = windows entirely inside a burst of the seed-42 contamination log. n = windows with a value. Learned-1L (pretrained), Learned-2L (pretrained): mean ± SD over S1–S3.

| lead | pipeline | ungated MAE (mV) | n | ungated burst MAE (mV) | n | gated MAE (mV) | n | gated burst MAE (mV) | n |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| II | Learned-1L (pretrained) | 0.0349 ± 0.0003 | 110,783 | 0.0729 ± 0.0012 | 14,754 | 0.0287 ± 0.0003 | 91,721 | 0.1047 ± 0.0135 | 33 |
| II | Learned-2L (pretrained) | 0.0352 ± 0.0015 | 110,783 | 0.0742 ± 0.0006 | 14,754 | 0.0291 ± 0.0017 | 91,721 | 0.1296 ± 0.0042 | 33 |
| II | Fiducial (NeuroKit peaks) | 0.0638 | 91,131 | 0.2108 | 14,227 | 0.0358 | 73,041 | 0.1270 | 33 |
| V2 | Learned-1L (pretrained) | 0.0354 ± 0.0002 | 94,475 | 0.0349 ± 0.0007 | 12,586 | 0.0359 ± 0.0004 | 72,593 | 0.0432 ± 0.0007 | 2,077 |
| V2 | Learned-2L (pretrained) | 0.0304 ± 0.0009 | 94,475 | 0.0391 ± 0.0012 | 12,586 | 0.0293 ± 0.0013 | 72,593 | 0.0459 ± 0.0041 | 2,077 |
| V2 | Fiducial (NeuroKit peaks) | 0.0456 | 84,950 | 0.0586 | 12,355 | 0.0441 | 64,215 | 0.0636 | 2,026 |

Labelled windows: II 110,783 (bursts 14,754), gate keeps 91,721 (bursts 33); V2 94,475 (bursts 12,586), gate keeps 72,593 (bursts 2,077).
<!-- /t4 -->

<!-- t6 -->
## T6. Alarm robustness across noise seeds (gated)

Generated 2026-11-24 23:37:14 by `src/scripts/final/fin_step7_data_reference.py` (VM). NSTDB `em` seeds 42, 43, 44, each with its own artifact signal, predictions, NeuroKit values and SQI gate (NeuroKit R-peaks, 6 dB). Alarms of both leads, each scored against the gold-standard episodes of its own lead; counts pooled over the 26 evaluated record–lead pairs. Precision (P) = TP/(TP+FP); recall (R) = TP/(TP+FN). Mean ± SD (ddof 1) over the three noise seeds; Learned-1L (pretrained), Learned-2L (pretrained): training seed S1. Check: seed 42 equals the tier-1 gated rows (3 / 3).

| pipeline | TP | FP | FN | F1 | per seed 42 / 43 / 44: TP / FP / FN |
|---|--:|--:|--:|--:|---|
| Learned-1L (pretrained, S1) | 74.7 ± 2.1 | 31.0 ± 3.0 | 26.3 ± 2.1 | 0.723 ± 0.018 | 77/31/24; 73/34/28; 74/28/27 |
| Learned-2L (pretrained, S1) | 77.3 ± 1.5 | 25.0 ± 1.7 | 23.7 ± 1.5 | 0.761 ± 0.015 | 76/27/25; 79/24/22; 77/24/24 |
| Fiducial (NeuroKit peaks) | 66.3 ± 1.2 | 28.3 ± 1.5 | 34.7 ± 1.2 | 0.678 ± 0.013 | 65/30/36; 67/28/34; 67/27/34 |
<!-- /t6 -->

<!-- t10 -->
## T10. Ablations A1 and A4b under the NeuroKit gate

Generated 2026-11-24 23:39:39 by `fin_nk_detector.py phaseB` through `fin_step7_t10_fig1.t10` (VM). Noise seed 42. Gate: NeuroKit R-peaks, 6 dB. A1: pretrained vs supervised-only (end-to-end runs), S1–S3 mean ± SD (tier-1 rows). A4b: SQI threshold sweep, S1. Alarms of both leads, each scored against the gold-standard episodes of its own lead; counts pooled over the 26 evaluated record–lead pairs. Precision (P) = TP/(TP+FP); recall (R) = TP/(TP+FN).

Check: the 6 dB point of the sweep equals the tier-1 gated rows (2 / 2).

### T10b. A1 alarms (T5 metrics, union, FULL)

| ablation | condition | pipeline | seeds | gate | TP | FP | FN | precision | recall | F1 | IoU | redundant |
|---|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| A1 | baseline | Learned-1L (pretrained) | S1–S3 | – | 74.7 ± 0.6 | 37.7 ± 3.2 | 26.3 ± 0.6 | 0.665 ± 0.018 | 0.739 ± 0.006 | 0.700 ± 0.007 | 0.552 ± 0.030 | 18.0 ± 2.6 |
| A1 | artifact | Learned-1L (pretrained) | S1–S3 | – | 73.0 ± 1.0 | 46.3 ± 2.5 | 28.0 ± 1.0 | 0.612 ± 0.010 | 0.723 ± 0.010 | 0.663 ± 0.002 | 0.491 ± 0.021 | 72.7 ± 13.8 |
| A1 | gated | Learned-1L (pretrained) | S1–S3 | NeuroKit | 74.0 ± 2.6 | 27.3 ± 3.5 | 27.0 ± 2.6 | 0.731 ± 0.020 | 0.733 ± 0.026 | 0.731 ± 0.010 | 0.527 ± 0.028 | 13.7 ± 1.5 |
| A1 | baseline | Learned-1L (supervised-only) | S1–S3 | – | 63.7 ± 4.0 | 45.0 ± 4.6 | 37.3 ± 4.0 | 0.586 ± 0.035 | 0.630 ± 0.040 | 0.607 ± 0.035 | 0.471 ± 0.025 | 22.3 ± 3.8 |
| A1 | artifact | Learned-1L (supervised-only) | S1–S3 | – | 61.7 ± 4.7 | 62.0 ± 5.0 | 39.3 ± 4.7 | 0.499 ± 0.030 | 0.611 ± 0.047 | 0.549 ± 0.035 | 0.369 ± 0.038 | 121.0 ± 10.8 |
| A1 | gated | Learned-1L (supervised-only) | S1–S3 | NeuroKit | 62.0 ± 4.4 | 26.7 ± 1.2 | 39.0 ± 4.4 | 0.699 ± 0.020 | 0.614 ± 0.043 | 0.653 ± 0.032 | 0.421 ± 0.037 | 13.7 ± 3.1 |
| A1 | baseline | Learned-2L (pretrained) | S1–S3 | – | 77.3 ± 1.5 | 29.7 ± 2.3 | 23.7 ± 1.5 | 0.723 ± 0.016 | 0.766 ± 0.015 | 0.744 ± 0.011 | 0.546 ± 0.033 | 20.3 ± 0.6 |
| A1 | artifact | Learned-2L (pretrained) | S1–S3 | – | 73.3 ± 2.1 | 66.7 ± 18.1 | 27.7 ± 2.1 | 0.530 ± 0.061 | 0.726 ± 0.021 | 0.610 ± 0.034 | 0.402 ± 0.027 | 109.7 ± 1.5 |
| A1 | gated | Learned-2L (pretrained) | S1–S3 | NeuroKit | 74.3 ± 1.5 | 25.7 ± 1.5 | 26.7 ± 1.5 | 0.743 ± 0.008 | 0.736 ± 0.015 | 0.740 ± 0.005 | 0.498 ± 0.022 | 18.0 ± 1.7 |
| A1 | baseline | Learned-2L (supervised-only) | S1–S3 | – | 64.3 ± 2.5 | 30.3 ± 7.0 | 36.7 ± 2.5 | 0.682 ± 0.055 | 0.637 ± 0.025 | 0.658 ± 0.033 | 0.369 ± 0.024 | 20.7 ± 5.0 |
| A1 | artifact | Learned-2L (supervised-only) | S1–S3 | – | 62.3 ± 3.2 | 45.7 ± 2.5 | 38.7 ± 3.2 | 0.577 ± 0.019 | 0.617 ± 0.032 | 0.596 ± 0.023 | 0.321 ± 0.030 | 75.7 ± 8.6 |
| A1 | gated | Learned-2L (supervised-only) | S1–S3 | NeuroKit | 63.0 ± 3.5 | 22.3 ± 2.1 | 38.0 ± 3.5 | 0.738 ± 0.018 | 0.624 ± 0.034 | 0.676 ± 0.023 | 0.349 ± 0.034 | 15.0 ± 3.5 |

### T10d. A4b: SQI threshold sweep (NeuroKit gate)

Every 5 dB and the main threshold shown; all 46 thresholds (−20 to +25 dB, 1 dB steps) in `Tasks/final/runs/nk_detector/step7_t10/T10_A4b_sweep.csv`. Gated MAE: artifact predictions against the baseline labels on the set A windows the gate keeps.

| threshold (dB) | pipeline | TP | FP | FN | F1 | II kept % | II MAE (mV) | V2 kept % | V2 MAE (mV) |
|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|
| -20 | Learned-1L (pretrained, S1) | 74 | 49 | 27 | 0.661 | 100.0 | 0.0352 | 100.0 | 0.0355 |
| -20 | Learned-2L (pretrained, S1) | 75 | 86 | 26 | 0.573 | 100.0 | 0.0368 | 100.0 | 0.0315 |
| -15 | Learned-1L (pretrained, S1) | 74 | 49 | 27 | 0.661 | 100.0 | 0.0352 | 100.0 | 0.0355 |
| -15 | Learned-2L (pretrained, S1) | 75 | 86 | 26 | 0.573 | 100.0 | 0.0368 | 100.0 | 0.0314 |
| -10 | Learned-1L (pretrained, S1) | 74 | 49 | 27 | 0.661 | 99.6 | 0.0349 | 99.9 | 0.0355 |
| -10 | Learned-2L (pretrained, S1) | 75 | 86 | 26 | 0.573 | 99.6 | 0.0366 | 99.9 | 0.0314 |
| -5 | Learned-1L (pretrained, S1) | 74 | 39 | 27 | 0.692 | 91.6 | 0.0318 | 99.7 | 0.0355 |
| -5 | Learned-2L (pretrained, S1) | 75 | 62 | 26 | 0.630 | 91.6 | 0.0339 | 99.7 | 0.0314 |
| +0 | Learned-1L (pretrained, S1) | 74 | 36 | 27 | 0.701 | 86.0 | 0.0299 | 89.7 | 0.0354 |
| +0 | Learned-2L (pretrained, S1) | 75 | 44 | 26 | 0.682 | 86.0 | 0.0320 | 89.7 | 0.0313 |
| +5 | Learned-1L (pretrained, S1) | 76 | 31 | 25 | 0.731 | 83.3 | 0.0291 | 79.5 | 0.0357 |
| +5 | Learned-2L (pretrained, S1) | 76 | 30 | 25 | 0.734 | 83.3 | 0.0310 | 79.5 | 0.0308 |
| +6 (main) | Learned-1L (pretrained, S1) | 77 | 31 | 24 | 0.737 | 82.8 | 0.0290 | 76.8 | 0.0358 |
| +6 (main) | Learned-2L (pretrained, S1) | 76 | 27 | 25 | 0.745 | 82.8 | 0.0309 | 76.8 | 0.0308 |
| +10 | Learned-1L (pretrained, S1) | 74 | 23 | 27 | 0.747 | 79.0 | 0.0288 | 63.3 | 0.0352 |
| +10 | Learned-2L (pretrained, S1) | 74 | 20 | 27 | 0.759 | 79.0 | 0.0306 | 63.3 | 0.0303 |
| +15 | Learned-1L (pretrained, S1) | 57 | 2 | 44 | 0.713 | 33.6 | 0.0269 | 20.0 | 0.0289 |
| +15 | Learned-2L (pretrained, S1) | 63 | 5 | 38 | 0.746 | 33.6 | 0.0304 | 20.0 | 0.0249 |
| +20 | Learned-1L (pretrained, S1) | 5 | 0 | 96 | 0.094 | 0.5 | 0.0148 | 0.0 | 0.0202 |
| +20 | Learned-2L (pretrained, S1) | 3 | 0 | 98 | 0.058 | 0.5 | 0.0229 | 0.0 | 0.0150 |
| +25 | Learned-1L (pretrained, S1) | 0 | 0 | 101 | 0.000 | 0.0 | nan | 0.0 | nan |
| +25 | Learned-2L (pretrained, S1) | 0 | 0 | 101 | 0.000 | 0.0 | nan | 0.0 | nan |
<!-- /t10 -->

<!-- comparison -->
## Comparison: rodrigues2021 vs NeuroKit R-peaks (gated, seed 42)

rodrigues2021 = the final pipeline (`RESULTS_FINAL.md`, current outputs); NeuroKit = this analysis. Learned systems: same predictions, only the gate differs; Fiducial: delineation and gate both differ. Mean ± SD over S1–S3 for learned systems. Gated MAE (mV): set A windows the gate keeps, artifact predictions against baseline labels, excluded pairs left out, each system on its own windows (as T7). Check: the NeuroKit gated MAE values here equal the current T7 A / B values (16 / 16).

| system | R-peaks | F1 | FP | IoU | duration Se | duration +P | MAE II | MAE V2 |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| Fiducial | rodrigues2021 | 0.702 | 21.0 | 0.452 | 0.526 | 0.763 | 0.0341 | 0.0439 |
| Fiducial (NeuroKit peaks) | NeuroKit | 0.663 | 30.0 | 0.432 | 0.510 | 0.739 | 0.0358 | 0.0441 |
| Learned-1L (pretrained) | rodrigues2021 | 0.752 ± 0.006 | 24.0 ± 4.6 | 0.528 ± 0.025 | 0.724 ± 0.020 | 0.660 ± 0.023 | 0.0288 ± 0.0004 | 0.0359 ± 0.0003 |
| Learned-1L (pretrained) | NeuroKit | 0.731 ± 0.010 | 27.3 ± 3.5 | 0.527 ± 0.028 | 0.697 ± 0.018 | 0.682 ± 0.031 | 0.0287 ± 0.0003 | 0.0359 ± 0.0004 |
| Learned-2L (pretrained) | rodrigues2021 | 0.770 ± 0.021 | 20.0 ± 3.5 | 0.503 ± 0.019 | 0.670 ± 0.016 | 0.668 ± 0.022 | 0.0292 ± 0.0018 | 0.0303 ± 0.0010 |
| Learned-2L (pretrained) | NeuroKit | 0.740 ± 0.005 | 25.7 ± 1.5 | 0.498 ± 0.022 | 0.641 ± 0.007 | 0.692 ± 0.041 | 0.0291 ± 0.0017 | 0.0293 ± 0.0013 |
| Learned-1L (supervised-only) | rodrigues2021 | 0.685 ± 0.036 | 21.7 ± 1.5 | 0.439 ± 0.043 | 0.577 ± 0.047 | 0.647 ± 0.034 | 0.0367 ± 0.0016 | 0.0338 ± 0.0013 |
| Learned-1L (supervised-only) | NeuroKit | 0.653 ± 0.032 | 26.7 ± 1.2 | 0.421 ± 0.037 | 0.541 ± 0.035 | 0.653 ± 0.038 | 0.0365 ± 0.0015 | 0.0340 ± 0.0012 |
| Learned-2L (supervised-only) | rodrigues2021 | 0.698 ± 0.019 | 17.0 ± 3.0 | 0.346 ± 0.039 | 0.453 ± 0.056 | 0.595 ± 0.020 | 0.0366 ± 0.0010 | 0.0357 ± 0.0017 |
| Learned-2L (supervised-only) | NeuroKit | 0.676 ± 0.023 | 22.3 ± 2.1 | 0.349 ± 0.034 | 0.445 ± 0.048 | 0.618 ± 0.016 | 0.0363 ± 0.0010 | 0.0356 ± 0.0016 |

Ranking of systems (1 = best; F1, IoU, duration Se / +P: higher is better; FP, MAE: lower is better; ties share a rank on the shown precision):

| metric | rodrigues2021 | NeuroKit |
|---|---|---|
| F1 | Learned-2L (pretrained) (0.770) > Learned-1L (pretrained) (0.752) > Fiducial (0.702) > Learned-2L (supervised-only) (0.698) > Learned-1L (supervised-only) (0.685) | Learned-2L (pretrained) (0.740) > Learned-1L (pretrained) (0.731) > Learned-2L (supervised-only) (0.676) > Fiducial (NeuroKit peaks) (0.663) > Learned-1L (supervised-only) (0.653) |
| FP | Learned-2L (supervised-only) (17.0) > Learned-2L (pretrained) (20.0) > Fiducial (21.0) > Learned-1L (supervised-only) (21.7) > Learned-1L (pretrained) (24.0) | Learned-2L (supervised-only) (22.3) > Learned-2L (pretrained) (25.7) > Learned-1L (supervised-only) (26.7) > Learned-1L (pretrained) (27.3) > Fiducial (NeuroKit peaks) (30.0) |
| IoU | Learned-1L (pretrained) (0.528) > Learned-2L (pretrained) (0.503) > Fiducial (0.452) > Learned-1L (supervised-only) (0.439) > Learned-2L (supervised-only) (0.346) | Learned-1L (pretrained) (0.527) > Learned-2L (pretrained) (0.498) > Fiducial (NeuroKit peaks) (0.432) > Learned-1L (supervised-only) (0.421) > Learned-2L (supervised-only) (0.349) |
| duration Se | Learned-1L (pretrained) (0.724) > Learned-2L (pretrained) (0.670) > Learned-1L (supervised-only) (0.577) > Fiducial (0.526) > Learned-2L (supervised-only) (0.453) | Learned-1L (pretrained) (0.697) > Learned-2L (pretrained) (0.641) > Learned-1L (supervised-only) (0.541) > Fiducial (NeuroKit peaks) (0.510) > Learned-2L (supervised-only) (0.445) |
| duration +P | Fiducial (0.763) > Learned-2L (pretrained) (0.668) > Learned-1L (pretrained) (0.660) > Learned-1L (supervised-only) (0.647) > Learned-2L (supervised-only) (0.595) | Fiducial (NeuroKit peaks) (0.739) > Learned-2L (pretrained) (0.692) > Learned-1L (pretrained) (0.682) > Learned-1L (supervised-only) (0.653) > Learned-2L (supervised-only) (0.618) |
| gated MAE II | Learned-1L (pretrained) (0.0288) > Learned-2L (pretrained) (0.0292) > Fiducial (0.0341) > Learned-2L (supervised-only) (0.0366) > Learned-1L (supervised-only) (0.0367) | Learned-1L (pretrained) (0.0287) > Learned-2L (pretrained) (0.0291) > Fiducial (NeuroKit peaks) (0.0358) > Learned-2L (supervised-only) (0.0363) > Learned-1L (supervised-only) (0.0365) |
| gated MAE V2 | Learned-2L (pretrained) (0.0303) > Learned-1L (supervised-only) (0.0338) > Learned-2L (supervised-only) (0.0357) > Learned-1L (pretrained) (0.0359) > Fiducial (0.0439) | Learned-2L (pretrained) (0.0293) > Learned-1L (supervised-only) (0.0340) > Learned-2L (supervised-only) (0.0356) > Learned-1L (pretrained) (0.0359) > Fiducial (NeuroKit peaks) (0.0441) |
<!-- /comparison -->
