# Final thesis results

Frozen setup: `docs/instructions_final_results.md` and `docs/DECISIONS.md`. Provenance: `Tasks/final/runs/step6/provenance.csv` (VM). Run log: `docs/reports/2026-11-21_vm_steps4_7.md`.

**Naming (DECISIONS.md 2026-11-24):** thesis names throughout: Monitor; Fiducial (paper rule on rodrigues2021 beats, 5-sample ST level); Learned-1L (pretrained) / Learned-2L (pretrained); Learned-1L (supervised-only) / Learned-2L (supervised-only) = the end-to-end runs (0 + 90 epochs); Learned-1L (published); baseline / artifact / gated; ischemic episodes; excluded record–lead pairs. The fixed-point fiducial variants and ablation A3 are not reported (archived).

<!-- tier1 -->
## Tier 1 (T1, T5, T7)

Generated 2026-11-24 04:16:08 by `src/scripts/final/fin_step7_tier1.py` (VM). 15 records, 101 ischemic episodes (Monitor: 99, as published). Learned rows: mean ± SD (ddof 1) over training seeds S1–S3; per-seed values in `Tasks/final/runs/step7/`. Noise: NSTDB `em`, seed 42. Gate: the paper's SQI from rodrigues2021 peaks on the artifact signal, 6 dB.

Control (published R1 predictions through this alarm path, `.atr` gate): all 6 conditions reproduce the paper.

### T1. Regression, all windows (baseline)

Set A: the 10 s grid windows, label = median `.16a` `ee` of the window's beats; excluded pairs not scored; each pipeline on its own windows with a value (coverage = share of labelled windows with a value). Slope = OLS of prediction on label.

| lead | pipeline | coverage % | n | MAE (mV) | bias (mV) | RMSE (mV) | slope | r | p100 % | R² |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| II | Learned-1L (pretrained) | 100.0 ± 0.0 | 110783 ± 0 | 0.0288 ± 0.0003 | 0.0033 ± 0.0010 | 0.0429 ± 0.0005 | 0.702 ± 0.016 | 0.928 ± 0.002 | 4.7 ± 0.8 | 0.830 ± 0.004 |
| II | Learned-2L (pretrained) | 100.0 ± 0.0 | 110783 ± 0 | 0.0290 ± 0.0018 | 0.0020 ± 0.0023 | 0.0444 ± 0.0016 | 0.661 ± 0.011 | 0.931 ± 0.008 | 5.1 ± 0.3 | 0.817 ± 0.013 |
| II | Fiducial | 80.7 | 89372 | 0.0346 | -0.0309 | 0.0638 | 0.935 | 0.851 | 7.5 | 0.561 |
| V2 | Learned-1L (pretrained) | 100.0 ± 0.0 | 94475 ± 0 | 0.0355 ± 0.0003 | 0.0077 ± 0.0006 | 0.0444 ± 0.0002 | 0.374 ± 0.012 | 0.502 ± 0.006 | 2.6 ± 0.4 | 0.168 ± 0.006 |
| V2 | Learned-2L (pretrained) | 100.0 ± 0.0 | 94475 ± 0 | 0.0290 ± 0.0011 | 0.0020 ± 0.0007 | 0.0368 ± 0.0011 | 0.389 ± 0.037 | 0.659 ± 0.027 | 0.7 ± 0.3 | 0.427 ± 0.036 |
| V2 | Fiducial | 75.0 | 70883 | 0.0441 | -0.0415 | 0.0587 | 0.670 | 0.663 | 8.7 | -0.358 |

### T5. Alarms, main table

Alarms of both leads, each scored against the gold-standard episodes of its own lead; counts pooled over the 26 evaluated record–lead pairs. Precision (P) = TP/(TP+FP); recall (R) = TP/(TP+FN). Duration Se / +P = time sensitivity / time PPV; redundant = Ignored (extra alarms inside an already-detected episode). Monitor copied from the paper (episode counts only).

| condition | pipeline | TP | FP | FN | precision | recall | F1 | IoU | duration Se | duration +P | redundant |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| baseline | Monitor | 78 | 66 | 21 | 0.542 | 0.788 | 0.642 | – | – | – | n/a |
| baseline | Fiducial | 72.0 | 26.0 | 29.0 | 0.735 | 0.713 | 0.724 | 0.445 | 0.523 | 0.749 | 12.0 |
| baseline | Learned-1L (pretrained) | 74.7 ± 0.6 | 37.7 ± 3.2 | 26.3 ± 0.6 | 0.665 ± 0.018 | 0.739 ± 0.006 | 0.700 ± 0.007 | 0.552 ± 0.030 | 0.738 ± 0.022 | 0.687 ± 0.028 | 18.0 ± 2.6 |
| baseline | Learned-2L (pretrained) | 77.3 ± 1.5 | 29.7 ± 2.3 | 23.7 ± 1.5 | 0.723 ± 0.016 | 0.766 ± 0.015 | 0.744 ± 0.011 | 0.546 ± 0.033 | 0.694 ± 0.034 | 0.720 ± 0.051 | 20.3 ± 0.6 |
| artifact | Monitor | 77 | 171 | 22 | 0.310 | 0.778 | 0.444 | – | – | – | n/a |
| artifact | Fiducial | 67.0 | 51.0 | 34.0 | 0.568 | 0.663 | 0.612 | 0.392 | 0.462 | 0.719 | 13.0 |
| artifact | Learned-1L (pretrained) | 73.0 ± 1.0 | 46.3 ± 2.5 | 28.0 ± 1.0 | 0.612 ± 0.010 | 0.723 ± 0.010 | 0.663 ± 0.002 | 0.491 ± 0.021 | 0.614 ± 0.021 | 0.709 ± 0.019 | 72.7 ± 13.8 |
| artifact | Learned-2L (pretrained) | 73.3 ± 2.1 | 66.7 ± 18.1 | 27.7 ± 2.1 | 0.530 ± 0.061 | 0.726 ± 0.021 | 0.610 ± 0.034 | 0.402 ± 0.027 | 0.454 ± 0.022 | 0.780 ± 0.074 | 109.7 ± 1.5 |
| gated | Monitor | 76 | 54 | 23 | 0.585 | 0.768 | 0.664 | – | – | – | n/a |
| gated | Fiducial | 66.0 | 21.0 | 35.0 | 0.759 | 0.653 | 0.702 | 0.452 | 0.526 | 0.763 | 7.0 |
| gated | Learned-1L (pretrained) | 75.3 ± 2.3 | 24.0 ± 4.6 | 25.7 ± 2.3 | 0.760 ± 0.029 | 0.746 ± 0.023 | 0.752 ± 0.006 | 0.528 ± 0.025 | 0.724 ± 0.020 | 0.660 ± 0.023 | 11.7 ± 2.5 |
| gated | Learned-2L (pretrained) | 75.7 ± 1.2 | 20.0 ± 3.5 | 25.3 ± 1.2 | 0.791 ± 0.032 | 0.749 ± 0.011 | 0.770 ± 0.021 | 0.503 ± 0.019 | 0.670 ± 0.016 | 0.668 ± 0.022 | 14.7 ± 1.2 |

### T7. Paired differences (gated, seed 42)

Record-clustered paired bootstrap, 5,000 resamples (seed 20260805); training seeds averaged inside each resample. dMAE: set A windows the gate keeps (gate at the learned anchor, same for both), artifact predictions against the baseline labels, excluded pairs left out, each pipeline on its own windows. * = 95 % CI excludes 0.

| comparison | metric | A | B | A − B | 95 % CI |
|---|---|--:|--:|--:|---|
| Learned-2L (pretrained) - Learned-1L (pretrained) | dF1 (union) | 0.770 | 0.752 | +0.018 | [-0.039, +0.078] |
| Learned-2L (pretrained) - Learned-1L (pretrained) | dFP (union) | 20.0 | 24.0 | -4.0 | [-14.3, +7.3] |
| Learned-2L (pretrained) - Learned-1L (pretrained) | dMAE II (mV) | 0.0292 | 0.0288 | +0.0004 | [-0.0027, +0.0038] |
| Learned-2L (pretrained) - Learned-1L (pretrained) | dMAE V2 (mV) | 0.0303 | 0.0359 | -0.0056 | [-0.0118, +0.0007] |
| Learned-2L (pretrained) - Fiducial | dF1 (union) | 0.770 | 0.702 | +0.068 | [-0.085, +0.204] |
| Learned-2L (pretrained) - Fiducial | dFP (union) | 20.0 | 21.0 | -1.0 | [-19.3, +25.0] |
| Learned-2L (pretrained) - Fiducial | dMAE II (mV) | 0.0292 | 0.0341 | -0.0049 | [-0.0318, +0.0182] |
| Learned-2L (pretrained) - Fiducial | dMAE V2 (mV) | 0.0303 | 0.0439 | -0.0137 | [-0.0276, +0.0004] |
| Learned-1L (pretrained) - Learned-1L (supervised-only) | dF1 (union) | 0.752 | 0.685 | +0.067 * | [+0.018, +0.130] |
| Learned-1L (pretrained) - Learned-1L (supervised-only) | dFP (union) | 24.0 | 21.7 | +2.3 | [-2.3, +7.0] |
| Learned-1L (pretrained) - Learned-1L (supervised-only) | dMAE II (mV) | 0.0288 | 0.0367 | -0.0079 * | [-0.0125, -0.0040] |
| Learned-1L (pretrained) - Learned-1L (supervised-only) | dMAE V2 (mV) | 0.0359 | 0.0338 | +0.0021 | [-0.0025, +0.0085] |
| Learned-2L (pretrained) - Learned-2L (supervised-only) | dF1 (union) | 0.770 | 0.698 | +0.072 * | [+0.001, +0.148] |
| Learned-2L (pretrained) - Learned-2L (supervised-only) | dFP (union) | 20.0 | 17.0 | +3.0 | [-4.7, +11.7] |
| Learned-2L (pretrained) - Learned-2L (supervised-only) | dMAE II (mV) | 0.0292 | 0.0366 | -0.0074 * | [-0.0144, -0.0024] |
| Learned-2L (pretrained) - Learned-2L (supervised-only) | dMAE V2 (mV) | 0.0303 | 0.0357 | -0.0054 * | [-0.0100, -0.0007] |
<!-- /tier1 -->

<!-- t5_temporal -->
### T5 note: temporal metrics, Learned-1L (pretrained) vs Learned-2L (pretrained) (written by hand, 2026-11-22)

From the T5 rows above (mean ± SD over S1–S3). Temporal metrics: IoU, duration Se, duration +P.

| condition | IoU Learned-1L (pretrained) / Learned-2L (pretrained) | duration Se Learned-1L (pretrained) / Learned-2L (pretrained) | duration +P Learned-1L (pretrained) / Learned-2L (pretrained) |
|---|---|---|---|
| baseline | 0.552 ± 0.030 / 0.546 ± 0.033 | 0.738 ± 0.022 / 0.694 ± 0.034 | 0.687 ± 0.028 / 0.720 ± 0.051 |
| artifact | 0.491 ± 0.021 / 0.402 ± 0.027 | 0.614 ± 0.021 / 0.454 ± 0.022 | 0.709 ± 0.019 / 0.780 ± 0.074 |
| gated | 0.528 ± 0.025 / 0.503 ± 0.019 | 0.724 ± 0.020 / 0.670 ± 0.016 | 0.660 ± 0.023 / 0.668 ± 0.022 |

- Learned-1L (pretrained) covers more of each true episode in time: higher duration Se in every condition, and higher IoU (tie on baseline).
- Learned-2L (pretrained)'s alarms are more conservative: higher duration +P (about equal when gated).
- No significance test was run on any temporal metric (T7 covers F1, FP and MAE only). Gated, the IoU gap (0.025) is about one seed SD,
  so Learned-1L (pretrained)'s temporal advantage is not established there; the artifact-condition gaps are several SDs. On episode F1, Learned-2L (pretrained) is ahead (gated 0.770 vs 0.752,
  95 % CI of the difference includes 0, T7).
<!-- /t5_temporal -->

<!-- t5c -->
### T5c. Alarms per lead (lead II and lead V2 separately)

Generated 2026-11-25 10:55:39 by `src/scripts/final/fin_step7_t5c.py` (VM) from tier 1's stored alarm files (no reruns). Each lead's alarms scored against that lead's ischemic episodes (own-lead scope): lead II 69 episodes in 14 record–lead pairs, lead V2 32 episodes in 12 pairs (excluded pairs left out). Same scorer and metrics as T5; noise seed 42; gate as T5. Learned rows: mean ± SD (ddof 1) over S1–S3; per-seed values in `Tasks/final/runs/step7_t5c/`. Monitor: not available per lead. Check: II + V2 = the T5 union TP, FP, FN and redundant in every seed row (`Tasks/final/runs/step7_t5c/CHECKS.txt`, 111 checks passed).

| lead | condition | pipeline | TP | FP | FN | precision | recall | F1 | IoU | duration Se | duration +P | redundant |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| II | baseline | Fiducial | 64.0 | 23.0 | 5.0 | 0.736 | 0.928 | 0.821 | 0.673 | 0.920 | 0.715 | 4.0 |
| II | baseline | Learned-1L (pretrained) | 54.0 ± 1.0 | 27.3 ± 4.0 | 15.0 ± 1.0 | 0.665 ± 0.032 | 0.783 ± 0.014 | 0.719 ± 0.018 | 0.751 ± 0.059 | 0.851 ± 0.040 | 0.863 ± 0.038 | 13.7 ± 1.2 |
| II | baseline | Learned-2L (pretrained) | 56.0 ± 2.0 | 21.3 ± 1.5 | 13.0 ± 2.0 | 0.724 ± 0.011 | 0.812 ± 0.029 | 0.765 ± 0.013 | 0.663 ± 0.041 | 0.788 ± 0.038 | 0.807 ± 0.045 | 10.0 ± 2.0 |
| II | artifact | Fiducial | 61.0 | 48.0 | 8.0 | 0.560 | 0.884 | 0.685 | 0.659 | 0.908 | 0.706 | 7.0 |
| II | artifact | Learned-1L (pretrained) | 52.7 ± 1.2 | 35.7 ± 2.3 | 16.3 ± 1.2 | 0.596 ± 0.014 | 0.763 ± 0.017 | 0.670 ± 0.010 | 0.603 ± 0.030 | 0.663 ± 0.029 | 0.869 ± 0.028 | 65.7 ± 14.5 |
| II | artifact | Learned-2L (pretrained) | 54.3 ± 2.5 | 46.7 ± 11.7 | 14.7 ± 2.5 | 0.542 ± 0.049 | 0.787 ± 0.036 | 0.641 ± 0.024 | 0.513 ± 0.006 | 0.578 ± 0.027 | 0.825 ± 0.045 | 86.3 ± 2.3 |
| II | gated | Fiducial | 59.0 | 18.0 | 10.0 | 0.766 | 0.855 | 0.808 | 0.678 | 0.906 | 0.729 | 3.0 |
| II | gated | Learned-1L (pretrained) | 55.3 ± 2.3 | 19.0 ± 2.6 | 13.7 ± 2.3 | 0.745 ± 0.018 | 0.802 ± 0.033 | 0.772 ± 0.006 | 0.717 ± 0.039 | 0.829 ± 0.022 | 0.841 ± 0.031 | 9.0 ± 1.0 |
| II | gated | Learned-2L (pretrained) | 55.0 ± 1.0 | 16.7 ± 3.1 | 14.0 ± 1.0 | 0.769 ± 0.029 | 0.797 ± 0.014 | 0.782 ± 0.009 | 0.645 ± 0.024 | 0.776 ± 0.021 | 0.794 ± 0.035 | 8.0 ± 1.0 |
| V2 | baseline | Fiducial | 8.0 | 3.0 | 24.0 | 0.727 | 0.250 | 0.372 | 0.172 | 0.173 | 0.965 | 8.0 |
| V2 | baseline | Learned-1L (pretrained) | 20.7 ± 1.2 | 10.3 ± 1.2 | 11.3 ± 1.2 | 0.667 ± 0.022 | 0.646 ± 0.036 | 0.656 ± 0.021 | 0.422 ± 0.026 | 0.638 ± 0.017 | 0.555 ± 0.032 | 4.3 ± 2.1 |
| V2 | baseline | Learned-2L (pretrained) | 21.3 ± 0.6 | 8.3 ± 1.5 | 10.7 ± 0.6 | 0.721 ± 0.031 | 0.667 ± 0.018 | 0.692 ± 0.007 | 0.455 ± 0.025 | 0.611 ± 0.032 | 0.642 ± 0.052 | 10.3 ± 2.1 |
| V2 | artifact | Fiducial | 6.0 | 3.0 | 26.0 | 0.667 | 0.188 | 0.293 | 0.069 | 0.070 | 0.917 | 6.0 |
| V2 | artifact | Learned-1L (pretrained) | 20.3 ± 0.6 | 10.7 ± 1.5 | 11.7 ± 0.6 | 0.657 ± 0.039 | 0.635 ± 0.018 | 0.646 ± 0.028 | 0.412 ± 0.015 | 0.571 ± 0.015 | 0.597 ± 0.015 | 7.0 ± 1.7 |
| V2 | artifact | Learned-2L (pretrained) | 19.0 ± 1.0 | 20.0 ± 7.2 | 13.0 ± 1.0 | 0.499 ± 0.104 | 0.594 ± 0.031 | 0.539 ± 0.065 | 0.306 ± 0.053 | 0.346 ± 0.043 | 0.724 ± 0.121 | 23.3 ± 2.5 |
| V2 | gated | Fiducial | 7.0 | 3.0 | 25.0 | 0.700 | 0.219 | 0.333 | 0.188 | 0.190 | 0.952 | 4.0 |
| V2 | gated | Learned-1L (pretrained) | 20.0 ± 0.0 | 5.0 ± 2.0 | 12.0 ± 0.0 | 0.803 ± 0.064 | 0.625 ± 0.000 | 0.702 ± 0.025 | 0.405 ± 0.028 | 0.632 ± 0.026 | 0.529 ± 0.030 | 2.7 ± 1.5 |
| V2 | gated | Learned-2L (pretrained) | 20.7 ± 2.1 | 3.3 ± 2.3 | 11.3 ± 2.1 | 0.865 ± 0.083 | 0.646 ± 0.065 | 0.738 ± 0.061 | 0.399 ± 0.019 | 0.577 ± 0.024 | 0.563 ± 0.017 | 6.7 ± 0.6 |
<!-- /t5c -->

<!-- t10 -->
## T10. Ablations A1, A2 and A4 (A3 not reported, DECISIONS.md 2026-11-24)

Generated 2026-11-24 04:18:47 by `src/scripts/final/fin_step7_t10_fig1.py` (VM). Noise seed 42. Same alarm path, scorer, labels and gate tables as tier 1; rows marked S1–S3 are mean ± SD over the training seeds (A1, and Learned-1L (pretrained) in A2), others one run. Each ablation row sits under the row it is compared with. L1-rebuilt (A2, optional) was not run: step 2b was not submitted.

Controls: published M1 and M2-R through this alarm path reproduce phase 1's stored counts (5 / 5); the 6 dB point of the sweep equals tier 1 (3 / 3).

### T10a. Regression (T1 metrics, baseline)

| ablation | lead | pipeline | seeds | coverage % | MAE (mV) | bias (mV) | RMSE (mV) | slope | r | p100 % | R² |
|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| A1 | II | Learned-1L (pretrained) | S1–S3 | 100.0 ± 0.0 | 0.0288 ± 0.0003 | 0.0033 ± 0.0010 | 0.0429 ± 0.0005 | 0.702 ± 0.016 | 0.928 ± 0.002 | 4.7 ± 0.8 | 0.830 ± 0.004 |
| A1 | II | Learned-1L (supervised-only) | S1–S3 | 100.0 ± 0.0 | 0.0365 ± 0.0015 | 0.0068 ± 0.0028 | 0.0556 ± 0.0017 | 0.626 ± 0.011 | 0.858 ± 0.014 | 8.0 ± 0.7 | 0.714 ± 0.018 |
| A1 | II | Learned-2L (pretrained) | S1–S3 | 100.0 ± 0.0 | 0.0290 ± 0.0018 | 0.0020 ± 0.0023 | 0.0444 ± 0.0016 | 0.661 ± 0.011 | 0.931 ± 0.008 | 5.1 ± 0.3 | 0.817 ± 0.013 |
| A1 | II | Learned-2L (supervised-only) | S1–S3 | 100.0 ± 0.0 | 0.0361 ± 0.0010 | 0.0034 ± 0.0017 | 0.0586 ± 0.0027 | 0.560 ± 0.014 | 0.848 ± 0.023 | 7.0 ± 0.2 | 0.682 ± 0.029 |
| A2 | II | Learned-1L (pretrained) | S1–S3 | 100.0 ± 0.0 | 0.0288 ± 0.0003 | 0.0033 ± 0.0010 | 0.0429 ± 0.0005 | 0.702 ± 0.016 | 0.928 ± 0.002 | 4.7 ± 0.8 | 0.830 ± 0.004 |
| A2 | II | Learned-1L (published) | published | 100.0 | 0.0307 | 0.0014 | 0.0465 | 0.655 | 0.918 | 6.4 | 0.801 |
| A1 | V2 | Learned-1L (pretrained) | S1–S3 | 100.0 ± 0.0 | 0.0355 ± 0.0003 | 0.0077 ± 0.0006 | 0.0444 ± 0.0002 | 0.374 ± 0.012 | 0.502 ± 0.006 | 2.6 ± 0.4 | 0.168 ± 0.006 |
| A1 | V2 | Learned-1L (supervised-only) | S1–S3 | 100.0 ± 0.0 | 0.0336 ± 0.0013 | 0.0050 ± 0.0021 | 0.0426 ± 0.0009 | 0.429 ± 0.028 | 0.550 ± 0.006 | 2.2 ± 0.2 | 0.236 ± 0.031 |
| A1 | V2 | Learned-2L (pretrained) | S1–S3 | 100.0 ± 0.0 | 0.0290 ± 0.0011 | 0.0020 ± 0.0007 | 0.0368 ± 0.0011 | 0.389 ± 0.037 | 0.659 ± 0.027 | 0.7 ± 0.3 | 0.427 ± 0.036 |
| A1 | V2 | Learned-2L (supervised-only) | S1–S3 | 100.0 ± 0.0 | 0.0349 ± 0.0016 | 0.0004 ± 0.0035 | 0.0436 ± 0.0019 | 0.358 ± 0.035 | 0.498 ± 0.046 | 2.3 ± 0.7 | 0.197 ± 0.068 |
| A2 | V2 | Learned-1L (pretrained) | S1–S3 | 100.0 ± 0.0 | 0.0355 ± 0.0003 | 0.0077 ± 0.0006 | 0.0444 ± 0.0002 | 0.374 ± 0.012 | 0.502 ± 0.006 | 2.6 ± 0.4 | 0.168 ± 0.006 |
| A2 | V2 | Learned-1L (published) | published | 100.0 | 0.0384 | 0.0154 | 0.0466 | 0.316 | 0.473 | 2.6 | 0.085 |

### T10b. Alarms (T5 metrics, union, FULL)

Gate: rodrigues2021 peaks, 6 dB, except the A4a `.atr` rows. Alarms of both leads, each scored against the gold-standard episodes of its own lead; counts pooled over the 26 evaluated record–lead pairs. Precision (P) = TP/(TP+FP); recall (R) = TP/(TP+FN).

| ablation | condition | pipeline | seeds | gate | TP | FP | FN | precision | recall | F1 | IoU | redundant |
|---|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| A1 | baseline | Learned-1L (pretrained) | S1–S3 | – | 74.7 ± 0.6 | 37.7 ± 3.2 | 26.3 ± 0.6 | 0.665 ± 0.018 | 0.739 ± 0.006 | 0.700 ± 0.007 | 0.552 ± 0.030 | 18.0 ± 2.6 |
| A1 | artifact | Learned-1L (pretrained) | S1–S3 | – | 73.0 ± 1.0 | 46.3 ± 2.5 | 28.0 ± 1.0 | 0.612 ± 0.010 | 0.723 ± 0.010 | 0.663 ± 0.002 | 0.491 ± 0.021 | 72.7 ± 13.8 |
| A1 | gated | Learned-1L (pretrained) | S1–S3 | rodrigues2021 | 75.3 ± 2.3 | 24.0 ± 4.6 | 25.7 ± 2.3 | 0.760 ± 0.029 | 0.746 ± 0.023 | 0.752 ± 0.006 | 0.528 ± 0.025 | 11.7 ± 2.5 |
| A1 | baseline | Learned-1L (supervised-only) | S1–S3 | – | 63.7 ± 4.0 | 45.0 ± 4.6 | 37.3 ± 4.0 | 0.586 ± 0.035 | 0.630 ± 0.040 | 0.607 ± 0.035 | 0.471 ± 0.025 | 22.3 ± 3.8 |
| A1 | artifact | Learned-1L (supervised-only) | S1–S3 | – | 61.7 ± 4.7 | 62.0 ± 5.0 | 39.3 ± 4.7 | 0.499 ± 0.030 | 0.611 ± 0.047 | 0.549 ± 0.035 | 0.369 ± 0.038 | 121.0 ± 10.8 |
| A1 | gated | Learned-1L (supervised-only) | S1–S3 | rodrigues2021 | 64.0 ± 4.4 | 21.7 ± 1.5 | 37.0 ± 4.4 | 0.747 ± 0.026 | 0.634 ± 0.043 | 0.685 ± 0.036 | 0.439 ± 0.043 | 13.0 ± 2.6 |
| A1 | baseline | Learned-2L (pretrained) | S1–S3 | – | 77.3 ± 1.5 | 29.7 ± 2.3 | 23.7 ± 1.5 | 0.723 ± 0.016 | 0.766 ± 0.015 | 0.744 ± 0.011 | 0.546 ± 0.033 | 20.3 ± 0.6 |
| A1 | artifact | Learned-2L (pretrained) | S1–S3 | – | 73.3 ± 2.1 | 66.7 ± 18.1 | 27.7 ± 2.1 | 0.530 ± 0.061 | 0.726 ± 0.021 | 0.610 ± 0.034 | 0.402 ± 0.027 | 109.7 ± 1.5 |
| A1 | gated | Learned-2L (pretrained) | S1–S3 | rodrigues2021 | 75.7 ± 1.2 | 20.0 ± 3.5 | 25.3 ± 1.2 | 0.791 ± 0.032 | 0.749 ± 0.011 | 0.770 ± 0.021 | 0.503 ± 0.019 | 14.7 ± 1.2 |
| A1 | baseline | Learned-2L (supervised-only) | S1–S3 | – | 64.3 ± 2.5 | 30.3 ± 7.0 | 36.7 ± 2.5 | 0.682 ± 0.055 | 0.637 ± 0.025 | 0.658 ± 0.033 | 0.369 ± 0.024 | 20.7 ± 5.0 |
| A1 | artifact | Learned-2L (supervised-only) | S1–S3 | – | 62.3 ± 3.2 | 45.7 ± 2.5 | 38.7 ± 3.2 | 0.577 ± 0.019 | 0.617 ± 0.032 | 0.596 ± 0.023 | 0.321 ± 0.030 | 75.7 ± 8.6 |
| A1 | gated | Learned-2L (supervised-only) | S1–S3 | rodrigues2021 | 63.3 ± 4.0 | 17.0 ± 3.0 | 37.7 ± 4.0 | 0.789 ± 0.021 | 0.627 ± 0.040 | 0.698 ± 0.019 | 0.346 ± 0.039 | 15.0 ± 4.6 |
| A2 | baseline | Learned-1L (pretrained) | S1–S3 | – | 74.7 ± 0.6 | 37.7 ± 3.2 | 26.3 ± 0.6 | 0.665 ± 0.018 | 0.739 ± 0.006 | 0.700 ± 0.007 | 0.552 ± 0.030 | 18.0 ± 2.6 |
| A2 | artifact | Learned-1L (pretrained) | S1–S3 | – | 73.0 ± 1.0 | 46.3 ± 2.5 | 28.0 ± 1.0 | 0.612 ± 0.010 | 0.723 ± 0.010 | 0.663 ± 0.002 | 0.491 ± 0.021 | 72.7 ± 13.8 |
| A2 | gated | Learned-1L (pretrained) | S1–S3 | rodrigues2021 | 75.3 ± 2.3 | 24.0 ± 4.6 | 25.7 ± 2.3 | 0.760 ± 0.029 | 0.746 ± 0.023 | 0.752 ± 0.006 | 0.528 ± 0.025 | 11.7 ± 2.5 |
| A2 | baseline | Learned-1L (published) | published | – | 75.0 | 40.0 | 26.0 | 0.652 | 0.743 | 0.694 | 0.538 | 21.0 |
| A2 | artifact | Learned-1L (published) | published | – | 73.0 | 57.0 | 28.0 | 0.562 | 0.723 | 0.632 | 0.491 | 99.0 |
| A2 | gated | Learned-1L (published) | published | rodrigues2021 | 75.0 | 27.0 | 26.0 | 0.735 | 0.743 | 0.739 | 0.539 | 14.0 |

### T10c. A4a: gate peaks, `.atr` vs rodrigues2021 (gated, 6 dB)

Gated MAE: artifact predictions against the baseline labels on the set A windows each gate keeps (gate at the learned grid anchor), excluded pairs left out.

| pipeline | gate | TP | FP | FN | F1 | II kept % | II MAE (mV) | V2 kept % | V2 MAE (mV) |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Learned-1L (pretrained, S1) | rodrigues2021 | 78 | 29 | 23 | 0.750 | 78.3 | 0.0291 | 77.0 | 0.0360 |
| Learned-1L (pretrained, S1) | .atr | 76 | 25 | 25 | 0.752 | 72.5 | 0.0299 | 78.0 | 0.0360 |
| Learned-2L (pretrained, S1) | rodrigues2021 | 75 | 22 | 26 | 0.758 | 78.3 | 0.0311 | 77.0 | 0.0314 |
| Learned-2L (pretrained, S1) | .atr | 75 | 24 | 26 | 0.750 | 72.5 | 0.0320 | 78.0 | 0.0318 |

### T10d. A4b: SQI threshold sweep (rodrigues2021 gate)

Every 5 dB shown; all 46 thresholds (−20 to +25 dB, 1 dB steps) in `Tasks/final/runs/step7_t10/T10_A4b_sweep.csv` and `docs/thesis_figures/FigA4b_gate_threshold_sweep.pdf`.

| threshold (dB) | pipeline | TP | FP | FN | F1 | II kept % | II MAE (mV) | V2 kept % | V2 MAE (mV) |
|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|
| -20 | Learned-1L (pretrained, S1) | 74 | 49 | 27 | 0.661 | 100.0 | 0.0352 | 100.0 | 0.0355 |
| -20 | Learned-2L (pretrained, S1) | 75 | 86 | 26 | 0.573 | 100.0 | 0.0368 | 100.0 | 0.0315 |
| -15 | Learned-1L (pretrained, S1) | 74 | 49 | 27 | 0.661 | 100.0 | 0.0351 | 99.9 | 0.0355 |
| -15 | Learned-2L (pretrained, S1) | 75 | 86 | 26 | 0.573 | 100.0 | 0.0368 | 99.9 | 0.0314 |
| -10 | Learned-1L (pretrained, S1) | 74 | 45 | 27 | 0.673 | 98.5 | 0.0344 | 99.9 | 0.0355 |
| -10 | Learned-2L (pretrained, S1) | 75 | 84 | 26 | 0.577 | 98.5 | 0.0361 | 99.9 | 0.0314 |
| -5 | Learned-1L (pretrained, S1) | 74 | 39 | 27 | 0.692 | 91.7 | 0.0318 | 99.4 | 0.0355 |
| -5 | Learned-2L (pretrained, S1) | 75 | 61 | 26 | 0.633 | 91.7 | 0.0339 | 99.4 | 0.0314 |
| +0 | Learned-1L (pretrained, S1) | 76 | 35 | 25 | 0.717 | 86.2 | 0.0298 | 96.9 | 0.0353 |
| +0 | Learned-2L (pretrained, S1) | 75 | 41 | 26 | 0.691 | 86.2 | 0.0319 | 96.9 | 0.0312 |
| +5 | Learned-1L (pretrained, S1) | 77 | 29 | 24 | 0.744 | 81.7 | 0.0290 | 82.5 | 0.0360 |
| +5 | Learned-2L (pretrained, S1) | 76 | 25 | 25 | 0.752 | 81.7 | 0.0311 | 82.5 | 0.0314 |
| +6 (main) | Learned-1L (pretrained, S1) | 78 | 29 | 23 | 0.750 | 78.3 | 0.0291 | 77.0 | 0.0360 |
| +6 (main) | Learned-2L (pretrained, S1) | 75 | 22 | 26 | 0.758 | 78.3 | 0.0311 | 77.0 | 0.0314 |
| +10 | Learned-1L (pretrained, S1) | 66 | 10 | 35 | 0.746 | 41.9 | 0.0278 | 49.6 | 0.0355 |
| +10 | Learned-2L (pretrained, S1) | 68 | 10 | 33 | 0.760 | 41.9 | 0.0265 | 49.6 | 0.0305 |
| +15 | Learned-1L (pretrained, S1) | 45 | 1 | 56 | 0.612 | 10.9 | 0.0237 | 12.6 | 0.0326 |
| +15 | Learned-2L (pretrained, S1) | 43 | 1 | 58 | 0.593 | 10.9 | 0.0247 | 12.6 | 0.0298 |
| +20 | Learned-1L (pretrained, S1) | 3 | 0 | 98 | 0.058 | 2.5 | 0.0160 | 0.1 | 0.0275 |
| +20 | Learned-2L (pretrained, S1) | 7 | 0 | 94 | 0.130 | 2.5 | 0.0253 | 0.1 | 0.0398 |
| +25 | Learned-1L (pretrained, S1) | 0 | 0 | 101 | 0.000 | 0.0 | nan | 0.0 | nan |
| +25 | Learned-2L (pretrained, S1) | 0 | 0 | 101 | 0.000 | 0.0 | nan | 0.0 | nan |
<!-- /t10 -->

<!-- fig1 -->
## Fig. 1. Bland–Altman (baseline, DMY beats)

Generated 2026-11-24 04:18:48 by `src/scripts/final/fin_step7_t10_fig1.py` (VM). Figure: `docs/thesis_figures/Fig1_bland_altman.pdf`. Label = the DMY beat's expert ST deviation; estimate = the 10 s window containing the beat (as phase 1's set B and C §9); excluded pairs left out. LoA = bias ± 1.96 SD of the difference; slope = OLS of the difference on the mean (negative = compression of large deviations).

| lead | pipeline | n beats | bias (mV) | SD (mV) | 95 % LoA (mV) | slope (diff on mean) | MAE (mV) |
|---|---|--:|--:|--:|---|--:|--:|
| II | Learned-1L (pretrained, S1) | 1702 | +0.0013 | 0.0465 | [-0.0898, +0.0924] | -0.253 | 0.0310 |
| II | Learned-2L (pretrained, S1) | 1702 | +0.0002 | 0.0495 | [-0.0968, +0.0971] | -0.337 | 0.0334 |
| V2 | Learned-1L (pretrained, S1) | 1425 | +0.0106 | 0.0399 | [-0.0677, +0.0889] | -0.342 | 0.0324 |
| V2 | Learned-2L (pretrained, S1) | 1425 | +0.0033 | 0.0368 | [-0.0689, +0.0754] | -0.498 | 0.0295 |
<!-- /fig1 -->

<!-- t2 -->
## T2. Regression, DMY beats (baseline)

Generated 2026-11-24 04:18:51 by `src/scripts/final/fin_step7_rest.py` (VM). DMY beats (label = the beat's expert ST deviation); estimate = the 10 s window containing the beat (C §9, phase 1's set B); excluded pairs not scored; T1's metrics; coverage = share of DMY beats with a value. Learned-1L (pretrained), Learned-2L (pretrained): mean ± SD over S1–S3.

| lead | pipeline | coverage % | n | MAE (mV) | bias (mV) | RMSE (mV) | slope | r | p100 % | R² |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| II | Learned-1L (pretrained) | 100.0 ± 0.0 | 1702 ± 0 | 0.0303 ± 0.0008 | 0.0030 ± 0.0017 | 0.0464 ± 0.0014 | 0.704 ± 0.016 | 0.915 ± 0.006 | 4.4 ± 0.4 | 0.814 ± 0.011 |
| II | Learned-2L (pretrained) | 100.0 ± 0.0 | 1702 ± 0 | 0.0311 ± 0.0020 | 0.0020 ± 0.0019 | 0.0483 ± 0.0015 | 0.664 ± 0.009 | 0.914 ± 0.008 | 4.5 ± 0.3 | 0.799 ± 0.012 |
| II | Fiducial | 83.5 | 1421 | 0.0382 | -0.0345 | 0.0700 | 0.939 | 0.851 | 8.4 | 0.552 |
| V2 | Learned-1L (pretrained) | 100.0 ± 0.0 | 1425 ± 0 | 0.0322 ± 0.0003 | 0.0101 ± 0.0005 | 0.0410 ± 0.0002 | 0.445 ± 0.008 | 0.578 ± 0.005 | 1.8 ± 0.3 | 0.252 ± 0.009 |
| V2 | Learned-2L (pretrained) | 100.0 ± 0.0 | 1425 ± 0 | 0.0283 ± 0.0010 | 0.0037 ± 0.0004 | 0.0360 ± 0.0011 | 0.430 ± 0.030 | 0.656 ± 0.028 | 1.0 ± 0.5 | 0.424 ± 0.036 |
| V2 | Fiducial | 75.2 | 1071 | 0.0450 | -0.0420 | 0.0582 | 0.731 | 0.674 | 9.0 | -0.487 |

DMY beats per lead (excluded pairs left out): II 1,702, V2 1,425.
<!-- /t2 -->

<!-- t3 -->
## T3. Error by true ST band (baseline)

Generated 2026-11-24 04:18:58 by `src/scripts/final/fin_step7_rest.py` (VM). Set A windows (as T1), excluded pairs not scored, banded by |label| (lower bound inclusive). Bias = estimate − label; shrinkage = mean of −sign(label) × (estimate − label), positive when the estimate is closer to 0 than the label. Bands partition the labelled windows: yes. Learned-1L (pretrained), Learned-2L (pretrained): mean ± SD over S1–S3.

| lead | \|ST\| band (mV) | windows (% of lead) | pipeline | n with value | MAE (mV) | bias (mV) | shrinkage (mV) |
|---|---|--:|---|--:|--:|--:|--:|
| II | < 0.05 | 46,966 (42.4 %) | Learned-1L (pretrained) | 46966 ± 0 | 0.0147 ± 0.0004 | -0.0019 ± 0.0006 | -0.0009 ± 0.0006 |
|  |  |  | Learned-2L (pretrained) | 46966 ± 0 | 0.0137 ± 0.0020 | -0.0068 ± 0.0036 | 0.0013 ± 0.0003 |
|  |  |  | Fiducial | 37724 | 0.0234 | -0.0203 | -0.0042 |
| II | 0.05–0.10 | 35,237 (31.8 %) | Learned-1L (pretrained) | 35237 ± 0 | 0.0259 ± 0.0009 | -0.0131 ± 0.0010 | 0.0069 ± 0.0010 |
|  |  |  | Learned-2L (pretrained) | 35237 ± 0 | 0.0259 ± 0.0023 | -0.0160 ± 0.0032 | 0.0086 ± 0.0020 |
|  |  |  | Fiducial | 28225 | 0.0355 | -0.0312 | -0.0128 |
| II | 0.10–0.20 | 19,252 (17.4 %) | Learned-1L (pretrained) | 19252 ± 0 | 0.0323 ± 0.0042 | 0.0086 ± 0.0020 | 0.0193 ± 0.0024 |
|  |  |  | Learned-2L (pretrained) | 19252 ± 0 | 0.0312 ± 0.0005 | 0.0112 ± 0.0021 | 0.0207 ± 0.0014 |
|  |  |  | Fiducial | 17114 | 0.0494 | -0.0458 | -0.0291 |
| II | ≥ 0.20 | 9,328 (8.4 %) | Learned-1L (pretrained) | 9328 ± 0 | 0.1033 ± 0.0075 | 0.0807 ± 0.0093 | 0.1026 ± 0.0076 |
|  |  |  | Learned-2L (pretrained) | 9328 ± 0 | 0.1128 ± 0.0032 | 0.0953 ± 0.0029 | 0.1115 ± 0.0030 |
|  |  |  | Fiducial | 6309 | 0.0577 | -0.0523 | 0.0203 |
| V2 | < 0.05 | 17,948 (19.0 %) | Learned-1L (pretrained) | 17948 ± 0 | 0.0416 ± 0.0012 | 0.0406 ± 0.0013 | -0.0148 ± 0.0008 |
|  |  |  | Learned-2L (pretrained) | 17948 ± 0 | 0.0396 ± 0.0019 | 0.0379 ± 0.0034 | -0.0155 ± 0.0021 |
|  |  |  | Fiducial | 13461 | 0.0255 | -0.0218 | 0.0180 |
| V2 | 0.05–0.10 | 38,283 (40.5 %) | Learned-1L (pretrained) | 38283 ± 0 | 0.0275 ± 0.0005 | 0.0196 ± 0.0008 | -0.0194 ± 0.0008 |
|  |  |  | Learned-2L (pretrained) | 38283 ± 0 | 0.0202 ± 0.0013 | 0.0132 ± 0.0012 | -0.0130 ± 0.0011 |
|  |  |  | Fiducial | 27562 | 0.0395 | -0.0360 | 0.0357 |
| V2 | 0.10–0.20 | 35,661 (37.7 %) | Learned-1L (pretrained) | 35661 ± 0 | 0.0359 ± 0.0014 | -0.0134 ± 0.0014 | 0.0135 ± 0.0014 |
|  |  |  | Learned-2L (pretrained) | 35661 ± 0 | 0.0293 ± 0.0015 | -0.0220 ± 0.0016 | 0.0220 ± 0.0016 |
|  |  |  | Fiducial | 27542 | 0.0528 | -0.0515 | 0.0515 |
| V2 | ≥ 0.20 | 2,583 (2.7 %) | Learned-1L (pretrained) | 2583 ± 0 | 0.1049 ± 0.0040 | -0.1045 ± 0.0040 | 0.1049 ± 0.0040 |
|  |  |  | Learned-2L (pretrained) | 2583 ± 0 | 0.0834 ± 0.0030 | -0.0831 ± 0.0030 | 0.0834 ± 0.0030 |
|  |  |  | Fiducial | 2318 | 0.1027 | -0.1017 | 0.1018 |
<!-- /t3 -->

<!-- t4 -->
## T4. Noise robustness (NSTDB `em`, seed 42)

Generated 2026-11-24 04:19:08 by `src/scripts/final/fin_step7_rest.py` (VM). Artifact estimates against the baseline labels, set A windows, excluded pairs not scored. Gated = windows the 6 dB SQI gate (rodrigues2021 peaks, at the learned grid anchor) keeps, the same windows for every pipeline (as T7). Bursts = windows entirely inside a burst of the seed-42 contamination log. n = windows with a value. Learned-1L (pretrained), Learned-2L (pretrained): mean ± SD over S1–S3.

| lead | pipeline | ungated MAE (mV) | n | ungated burst MAE (mV) | n | gated MAE (mV) | n | gated burst MAE (mV) | n |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| II | Learned-1L (pretrained) | 0.0349 ± 0.0003 | 110,783 | 0.0729 ± 0.0012 | 14,754 | 0.0288 ± 0.0004 | 86,707 | 0.0613 ± 0.0029 | 11 |
| II | Learned-2L (pretrained) | 0.0352 ± 0.0015 | 110,783 | 0.0742 ± 0.0006 | 14,754 | 0.0292 ± 0.0018 | 86,707 | 0.0607 ± 0.0023 | 11 |
| II | Fiducial | 0.0666 | 91,875 | 0.2339 | 14,202 | 0.0341 | 69,532 | 0.1238 | 8 |
| V2 | Learned-1L (pretrained) | 0.0354 ± 0.0002 | 94,475 | 0.0349 ± 0.0007 | 12,586 | 0.0359 ± 0.0003 | 72,704 | 0.0417 ± 0.0014 | 1,801 |
| V2 | Learned-2L (pretrained) | 0.0304 ± 0.0009 | 94,475 | 0.0391 ± 0.0012 | 12,586 | 0.0303 ± 0.0010 | 72,704 | 0.0571 ± 0.0021 | 1,801 |
| V2 | Fiducial | 0.0462 | 73,823 | 0.0564 | 12,147 | 0.0439 | 53,999 | 0.0701 | 1,620 |

Labelled windows: II 110,783 (bursts 14,754), gate keeps 86,707 (bursts 11); V2 94,475 (bursts 12,586), gate keeps 72,704 (bursts 1,801).
<!-- /t4 -->

<!-- t6 -->
## T6. Alarm robustness across noise seeds (gated)

Generated 2026-11-24 04:19:23 by `src/scripts/final/fin_step7_rest.py` (VM). NSTDB `em` seeds 42, 43, 44, each with its own artifact signal, predictions, NeuroKit values and SQI gate (rodrigues2021 peaks, 6 dB). Alarms of both leads, each scored against the gold-standard episodes of its own lead; counts pooled over the 26 evaluated record–lead pairs. Precision (P) = TP/(TP+FP); recall (R) = TP/(TP+FN). Mean ± SD (ddof 1) over the three noise seeds; Learned-1L (pretrained), Learned-2L (pretrained): training seed S1. Check: seed 42 equals the tier-1 gated rows (3 / 3).

| pipeline | TP | FP | FN | F1 | per seed 42 / 43 / 44: TP / FP / FN |
|---|--:|--:|--:|--:|---|
| Learned-1L (pretrained, S1) | 75.7 ± 2.1 | 29.0 ± 3.0 | 25.3 ± 2.1 | 0.736 ± 0.018 | 78/29/23; 74/32/27; 75/26/26 |
| Learned-2L (pretrained, S1) | 75.3 ± 0.6 | 20.7 ± 1.2 | 25.7 ± 0.6 | 0.765 ± 0.007 | 75/22/26; 76/20/25; 75/20/26 |
| Fiducial | 68.3 ± 2.1 | 21.0 ± 0.0 | 32.7 ± 2.1 | 0.718 ± 0.014 | 66/21/35; 69/21/32; 70/21/31 |
<!-- /t6 -->

<!-- data -->
## Data

Generated 2026-11-24 04:23:16 by `src/scripts/final/fin_step7_data_reference.py` (VM). Pre-training: Chapman–Shaoxing and CinC 2020 (`Unified_Dataset_No_PTB_Segment_v2`, 58,942 10 s windows at 100 Hz from Chapman and CinC 2020, md5 `ac56fd0e…`); rows where a selected lead is blank are removed. Fine-tuning: the fold dataset CSVs (`phase1_folds/`), one split for every learned model; a window is a 10 s segment of the median LTST signal with both targets (every row has both). Excluded record–lead pairs are in the training rows (their targets are present) and are excluded from scoring; gold-standard episodes: 69 lead II + 32 lead V2 = 101, none on a excluded pair.

### Pre-training set

| backbone | leads | used by | rows | train | validation | Chapman | CinC 2020 |
|---|---|---|--:|--:|--:|--:|--:|
| `patch_ecg_unified_ii_lossfix` | II | Learned-1L (pretrained) lead II model | 58,942 | 47,154 | 11,788 | 40,507 | 18,435 |
| `patch_ecg_unified_v2_lossfix` | V2 | Learned-1L (pretrained) lead V2 model | 57,843 | 46,274 | 11,569 | 39,415 | 18,428 |
| `patch_ecg_unified_ii_v2_rebuilt` | II + V2 | Learned-2L (pretrained) | 57,843 | 46,274 | 11,569 | 39,415 | 18,428 |

The two-lead backbone's counts are from a read-only check on Narval (2026-11-22: its `pretrain_split.csv` and `data_source.txt`, `_best.pt` sha256 `f3554f14…`; the same check reproduced the two single-lead rows above). It holds the same 57,843 windows as the V2 backbone (lead II is never blank, so the II + V2 filter equals the V2 filter), with its own random 80/20 train / validation draw: the totals per split and per source are equal, the assignment differs (39,179 of 57,843 windows, 68 %, share a split; Narval's count).

### Fine-tuning folds

| fold | dataset | split | records | windows | II windows (no excluded) | V2 windows (no excluded) | II episodes | V2 episodes | record IDs (excluded: II / V2) |
|--:|---|---|--:|--:|--:|--:|--:|--:|---|
| 1 | `cv5_optB_leadV2_opt2p_fold01` | train | 10 | 78,797 | 63,201 | 62,892 | 42 | 20 | s20011 s20061 s20071 s20091 s20111 s20121 s20131 s20141 s20201 s20241 (excluded: s20091 s20121 / s20121 s20241) |
| 1 | `cv5_optB_leadV2_opt2p_fold01` | validation | 2 | 15,609 | 15,609 | 15,609 | 12 | 4 | s20101 s20231 |
| 1 | `cv5_optB_leadV2_opt2p_fold01` | test | 3 | 23,754 | 23,754 | 15,959 | 10 | 8 | s20051 s20211 s20221 (excluded: – / s20221) |
| 1 | `cv5_optB_leadV2_opt2p_fold01` | unused | 1 | 8,204 | 8,204 | 0 | 5 | 0 | s20081 (excluded: – / s20081) |
| 2 | `cv5_optB_fold02` | train | 11 | 86,485 | 70,889 | 62,785 | 47 | 23 | s20051 s20061 s20071 s20091 s20111 s20121 s20131 s20201 s20211 s20221 s20241 (excluded: s20091 s20121 / s20121 s20221 s20241) |
| 2 | `cv5_optB_fold02` | validation | 2 | 16,636 | 16,636 | 16,636 | 6 | 6 | s20011 s20231 |
| 2 | `cv5_optB_fold02` | test | 3 | 23,243 | 23,243 | 15,039 | 16 | 3 | s20081 s20101 s20141 (excluded: – / s20081) |
| 3 | `cv5_optB_fold03` | train | 11 | 85,631 | 78,130 | 62,131 | 56 | 24 | s20051 s20071 s20081 s20101 s20111 s20121 s20131 s20201 s20211 s20221 s20231 (excluded: s20121 / s20081 s20121 s20221) |
| 3 | `cv5_optB_fold03` | validation | 2 | 16,066 | 16,066 | 16,066 | 5 | 5 | s20011 s20141 |
| 3 | `cv5_optB_fold03` | test | 3 | 24,667 | 16,572 | 16,263 | 8 | 3 | s20061 s20091 s20241 (excluded: s20091 / s20241) |
| 4 | `cv5_optB_leadV2_opt2p_fold04` | train | 10 | 78,565 | 62,969 | 54,865 | 40 | 18 | s20011 s20051 s20091 s20101 s20121 s20141 s20201 s20211 s20221 s20241 (excluded: s20091 s20121 / s20121 s20221 s20241) |
| 4 | `cv5_optB_leadV2_opt2p_fold04` | validation | 2 | 15,751 | 15,751 | 15,751 | 7 | 5 | s20061 s20071 |
| 4 | `cv5_optB_leadV2_opt2p_fold04` | test | 3 | 23,844 | 23,844 | 23,844 | 17 | 9 | s20111 s20131 s20231 |
| 4 | `cv5_optB_leadV2_opt2p_fold04` | unused | 1 | 8,204 | 8,204 | 0 | 5 | 0 | s20081 (excluded: – / s20081) |
| 5 | `cv5_optB_leadV2_opt2p_fold05` | train | 10 | 79,310 | 63,714 | 55,810 | 40 | 20 | s20051 s20061 s20081 s20091 s20101 s20111 s20121 s20211 s20221 s20231 (excluded: s20091 s20121 / s20081 s20121 s20221) |
| 5 | `cv5_optB_leadV2_opt2p_fold05` | validation | 2 | 15,295 | 15,295 | 15,295 | 9 | 3 | s20131 s20141 |
| 5 | `cv5_optB_leadV2_opt2p_fold05` | test | 3 | 23,355 | 23,355 | 23,355 | 18 | 9 | s20011 s20071 s20201 |
| 5 | `cv5_optB_leadV2_opt2p_fold05` | unused | 1 | 8,404 | 8,404 | 0 | 2 | 0 | s20241 (excluded: – / s20241) |

Checks: test records over the 5 folds = the 15 scored records, each once: yes; fold 1: episodes over splits = 69 II / 32 V2: yes; fold 1: 16 records over splits: yes; fold 2: episodes over splits = 69 II / 32 V2: yes; fold 2: 16 records over splits: yes; fold 3: episodes over splits = 69 II / 32 V2: yes; fold 3: 16 records over splits: yes; fold 4: episodes over splits = 69 II / 32 V2: yes; fold 4: 16 records over splits: yes; fold 5: episodes over splits = 69 II / 32 V2: yes; fold 5: 16 records over splits: yes; pre-training total rows in the cluster report = 58,942 (Chapman–Shaoxing and CinC 2020): yes.
Note: the CSVs hold the windows the trainer used (step 6 reproduced every saved test MSE on them); the prediction grid of the trainer's H5 has 263 more 10 s segments over the 15 records (119,126 vs 118,863), which have no CSV row. The scored set A grid (T1) is a separate 10 s grid from sample 0.
<!-- /data -->

<!-- reference_window -->
## Reference-window benchmark (baseline)

Generated 2026-11-24 04:20:34 by `src/scripts/final/fin_step7_data_reference.py` (VM). The reference window values (set A: median `.16a` `ee` of each 10 s grid window, anchors 2500k + 2499) through the same FSM and scorer as T5, baseline condition (no noise, no gate), excluded pairs not scored. Alarms of both leads, each scored against the gold-standard episodes of its own lead; counts pooled over the 26 evaluated record–lead pairs. Precision (P) = TP/(TP+FP); recall (R) = TP/(TP+FN). It is the score of a perfect window-level estimator under this FSM. Control: equals phase 1's oracle union (yes).

| pipeline | TP | FP | FN | precision | recall | F1 | IoU | duration Se | duration +P | redundant |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| reference window values | 100 | 9 | 1 | 0.917 | 0.990 | 0.952 | 0.920 | 0.997 | 0.923 | 3 |
| Fiducial (T5) | 72.0 | 26.0 | 29.0 | 0.735 | 0.713 | 0.724 | 0.445 | 0.523 | 0.749 | 12.0 |
| Learned-1L (pretrained) (T5) | 74.7 ± 0.6 | 37.7 ± 3.2 | 26.3 ± 0.6 | 0.665 ± 0.018 | 0.739 ± 0.006 | 0.700 ± 0.007 | 0.552 ± 0.030 | 0.738 ± 0.022 | 0.687 ± 0.028 | 18.0 ± 2.6 |
| Learned-2L (pretrained) (T5) | 77.3 ± 1.5 | 29.7 ± 2.3 | 23.7 ± 1.5 | 0.723 ± 0.016 | 0.766 ± 0.015 | 0.744 ± 0.011 | 0.546 ± 0.033 | 0.694 ± 0.034 | 0.720 ± 0.051 | 20.3 ± 0.6 |

With the true labels as input, the 1 missed episode and 9 false alarms reflect differences between the FSM on 10 s window medians and the way the gold-standard episodes were built; their cause was not examined.
<!-- /reference_window -->

<!-- reference_window_inputs -->
### Reference-window note: how each system feeds the FSM (written by hand, 2026-11-22; updated 2026-11-24)

Checked in the code (`src/scripts/final/fin_step5_nk.py`, `Tasks/C_neurokit/c13_fp_gap.segments`, `c20b_paper_rule.paper_beats`,
`ltst_pipeline/old_fsm_gs.run_fsm_on_record`). Every final system feeds the FSM **one value per 10 s window, never per beat**, on the same grid
(windows [2500k, 2500k + 2500)), so the reference-window benchmark applies to all three.

| | Fiducial | learned systems (pretrained and supervised-only) | Reference window values |
|---|---|---|---|
| per-beat value | median of 5 samples (±8 ms) at J+60 in every condition minus the median of the PR segment (P offset to R onset); rodrigues2021 delineation | – (one prediction per window) | `.16a` `ee` of each annotated beat |
| beat → window | J+60 sample | – | J+60 sample |
| window value | median | model output | median (rounded to 4 decimals) |
| minimum beats | ≥ 5 usable beats (finite ST and baseline), else no value | – | ≥ 1 beat, else no value |
| FSM anchor | 2500k + 2500 | 2500k + 2499 | 2500k + 2499 |

- A window with no value is skipped by the FSM: its state is frozen and the skipped time does not count toward warm-up durations (the same for
  gated windows). The reference window value is the learned models' training target (phase 1's oracle control).
- What Ch4 should state for the fiducial system: (1) it needs ≥ 5 usable detected beats per window, the reference windows ≥ 1 annotated beat; on the
  baseline signal, Fiducial has a value on 80.7 % (II) / 75.0 % (V2) of labelled windows (T1); (2) it uses detected beats
  (rodrigues2021), not annotated ones; (3) its anchor is one sample (4 ms) later, which does
  not change the window a beat belongs to.
- Not measured: how much the ≥ 5-beat rule alone would change the reference-window benchmark (it would need a benchmark run with ≥ 5 annotated beats per window).
<!-- /reference_window_inputs -->

<!-- t14_accuracy -->
## T14 Table 6.4. Accuracy and fit (baseline)

Generated 2026-12-02 12:44:39 by `src/scripts/final/fin_step7_t14.py` (VM) from `step7/T1_regression_per_seed.csv` (coverage, n, MAE, RMSE, bias, slope, r) and `step7_t12/partA_fit_all.csv` (intercept). Thesis label `tab:r-baseline-accuracy-fit`.

Set A: the 10 s grid windows, label = median `.16a` `ee` of the window's beats; excluded pairs not scored; 15 records. Each pipeline on its own windows with a value (coverage = share of labelled windows with a value; n = windows with a value). Slope and intercept: OLS of estimate on label (slope and r = T1, intercept = T12a). Learned: mean ± SD over S1–S3.

| Lead | Pipeline | Coverage (%) | n | MAE (mV) | RMSE (mV) | Bias (mV) | Slope | Intercept (mV) | r |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| II | Learned-1L (pretrained) | 100.0 ± 0.0 | 110,783 | 0.0288 ± 0.0003 | 0.0429 ± 0.0005 | 0.0033 ± 0.0010 | 0.702 ± 0.016 | -0.0107 ± 0.0005 | 0.928 ± 0.002 |
| II | Learned-2L (pretrained) | 100.0 ± 0.0 | 110,783 | 0.0290 ± 0.0018 | 0.0444 ± 0.0016 | 0.0020 ± 0.0023 | 0.661 ± 0.011 | -0.0140 ± 0.0028 | 0.931 ± 0.008 |
| II | Fiducial | 80.7 | 89,372 | 0.0346 | 0.0638 | -0.0309 | 0.935 | -0.0338 | 0.851 |
| V2 | Learned-1L (pretrained) | 100.0 ± 0.0 | 94,475 | 0.0355 ± 0.0003 | 0.0444 ± 0.0002 | 0.0077 ± 0.0006 | 0.374 ± 0.012 | 0.0649 ± 0.0017 | 0.502 ± 0.006 |
| V2 | Learned-2L (pretrained) | 100.0 ± 0.0 | 94,475 | 0.0290 ± 0.0011 | 0.0368 ± 0.0011 | 0.0020 ± 0.0007 | 0.389 ± 0.037 | 0.0578 ± 0.0039 | 0.659 ± 0.027 |
| V2 | Fiducial | 75.0 | 70,883 | 0.0441 | 0.0587 | -0.0415 | 0.670 | -0.0110 | 0.663 |
<!-- /t14_accuracy -->

<!-- t14_artifact_mae -->
## T14 Table 6.5. Artifact condition: ungated vs gated MAE

Generated 2026-12-02 12:44:39 by `src/scripts/final/fin_step7_t14.py` (VM) from `step7_rest/T4_noise_per_seed.csv` (table, burst line) and `step7_t13/partA3_basegate_x_artgate.csv` (gate line). Thesis label `tab:t4_noise_ug`.

Artifact estimates (NSTDB `em`, seed 42) against the baseline labels, set A windows, excluded pairs not scored. Gated = windows the 6 dB SQI gate (rodrigues2021 R-peaks of the artifact signal, at the learned grid anchor) keeps, the same windows for every pipeline. n = windows with a value. Learned: mean ± SD over S1–S3 (n the same for every seed). = T4 columns 1 and 3.

| Lead | Pipeline | Ungated MAE (mV) | n | Gated MAE (mV) | n |
|---|---|--:|--:|--:|--:|
| II | Learned-1L (pretrained) | 0.0349 ± 0.0003 | 110,783 | 0.0288 ± 0.0004 | 86,707 |
| II | Learned-2L (pretrained) | 0.0352 ± 0.0015 | 110,783 | 0.0292 ± 0.0018 | 86,707 |
| II | Fiducial | 0.0666 | 91,875 | 0.0341 | 69,532 |
| V2 | Learned-1L (pretrained) | 0.0354 ± 0.0002 | 94,475 | 0.0359 ± 0.0003 | 72,704 |
| V2 | Learned-2L (pretrained) | 0.0304 ± 0.0009 | 94,475 | 0.0303 ± 0.0010 | 72,704 |
| V2 | Fiducial | 0.0462 | 73,823 | 0.0439 | 53,999 |

Text line (below the table):

- Burst-full windows, ungated (windows entirely inside a noise burst; T4 column 2): II Learned-1L (pretrained) 0.0729 ± 0.0012 mV (n 14,754); II Learned-2L (pretrained) 0.0742 ± 0.0006 mV (n 14,754); II Fiducial 0.2339 mV (n 14,202); V2 Learned-1L (pretrained) 0.0349 ± 0.0007 mV (n 12,586); V2 Learned-2L (pretrained) 0.0391 ± 0.0012 mV (n 12,586); V2 Fiducial 0.0564 mV (n 12,147).
- Baseline-gate rejections (the same SQI gate on the baseline signal with its own rodrigues2021 R-peaks; T13c): lead II 7,285 windows; lead V2 10,921 windows.
- Share of all artifact-gate rejections that the baseline gate also rejects (T13c): lead II 7,285 of 24,076 (30.3 %); lead V2 10,920 of 21,771 (50.2 %).
<!-- /t14_artifact_mae -->

<!-- t14_inside_outside -->
## T14 §5.6 table 1. Error inside vs outside gold-standard episodes (baseline)

Generated 2026-12-02 12:44:39 by `src/scripts/final/fin_step7_t14.py` (VM) from `step7_t12/partC_inside_outside_all.csv` (condition clean). Thesis label `tab:r-inside-outside`.

Baseline, set A windows with a value (inside + outside = T1 n), excluded pairs not scored. Inside = window centre within a gold-standard episode of the same lead, [onset_breach_s, end_actual_s]. Bias = estimate − label; shrinkage = mean of −sign(label) × (estimate − label), positive when the estimate is closer to 0 than the label. Learned: mean ± SD over S1–S3. = T12e baseline rows.

| Lead | Pipeline | n inside | MAE inside (mV) | Bias inside (mV) | Shrinkage inside (mV) | n outside | MAE outside (mV) | Bias outside (mV) | Shrinkage outside (mV) |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| II | Learned-1L (pretrained) | 33,382 | 0.0484 ± 0.0013 | 0.0286 ± 0.0021 | 0.0390 ± 0.0016 | 77,401 | 0.0203 ± 0.0003 | -0.0076 ± 0.0006 | 0.0029 ± 0.0007 |
| II | Learned-2L (pretrained) | 33,382 | 0.0511 ± 0.0010 | 0.0356 ± 0.0014 | 0.0435 ± 0.0010 | 77,401 | 0.0194 ± 0.0022 | -0.0125 ± 0.0036 | 0.0045 ± 0.0010 |
| II | Fiducial | 27,020 | 0.0490 | -0.0453 | -0.0198 | 62,352 | 0.0284 | -0.0247 | -0.0057 |
| V2 | Learned-1L (pretrained) | 39,132 | 0.0398 ± 0.0010 | -0.0175 ± 0.0012 | 0.0175 ± 0.0012 | 55,343 | 0.0324 ± 0.0008 | 0.0256 ± 0.0011 | -0.0170 ± 0.0010 |
| V2 | Learned-2L (pretrained) | 39,132 | 0.0319 ± 0.0013 | -0.0242 ± 0.0018 | 0.0242 ± 0.0018 | 55,343 | 0.0270 ± 0.0010 | 0.0205 ± 0.0019 | -0.0131 ± 0.0015 |
| V2 | Fiducial | 29,286 | 0.0551 | -0.0535 | 0.0535 | 41,597 | 0.0363 | -0.0330 | 0.0316 |
<!-- /t14_inside_outside -->

<!-- t14_near_threshold -->
## T14 §5.6 table 2. Near-threshold crossings (baseline)

Generated 2026-12-02 12:44:39 by `src/scripts/final/fin_step7_t14.py` (VM) from `step7_t11/part1_near_all.csv` (a; = T11c baseline) and `step7_t11/part1_crossing_all.csv` (b; region all, = T11a baseline). Thesis label `tab:r-near-threshold`.

Instantaneous comparison of each window's estimate and label with the threshold (no duration); set A windows, excluded pairs not scored. Past = the label meets the threshold; wrong = missed on the past side, false on the not-past side. Label distance from the threshold, lower bound inclusive. n = windows with a value (Fiducial: its own). Learned: mean ± SD over S1–S3.

### (a) By label distance from the threshold

| Criterion | Side | Label distance (mV) | n (learned) | n (Fiducial) | Learned-1L (pretrained): wrong (%) | Learned-2L (pretrained): wrong (%) | Fiducial: wrong (%) |
|---|---|---|--:|--:|--:|--:|--:|
| lead II, ≤ −0.1 mV | past | 0–0.025 | 7,790 | 6,789 | 43.2 ± 3.6 | 51.0 ± 3.6 | 7.4 |
| lead II, ≤ −0.1 mV | past | 0.025–0.05 | 5,859 | 5,366 | 28.1 ± 14.4 | 30.6 ± 1.4 | 0.4 |
| lead II, ≤ −0.1 mV | past | ≥ 0.05 | 12,292 | 8,946 | 4.2 ± 4.2 | 3.2 ± 0.4 | 0.1 |
| lead II, ≤ −0.1 mV | not past | 0–0.025 | 11,411 | 9,639 | 29.8 ± 4.1 | 34.0 ± 6.7 | 42.9 |
| lead II, ≤ −0.1 mV | not past | 0.025–0.05 | 11,212 | 9,203 | 9.4 ± 1.0 | 10.5 ± 4.6 | 23.4 |
| lead II, ≤ −0.1 mV | not past | ≥ 0.05 | 62,219 | 49,429 | 0.2 ± 0.0 | 0.2 ± 0.1 | 2.9 |
| lead V2, ≥ +0.1 mV | past | 0–0.025 | 17,211 | 13,568 | 37.6 ± 2.9 | 42.3 ± 4.1 | 87.2 |
| lead V2, ≥ +0.1 mV | past | 0.025–0.05 | 10,637 | 8,394 | 37.9 ± 3.2 | 39.8 ± 4.3 | 51.7 |
| lead V2, ≥ +0.1 mV | past | ≥ 0.05 | 10,393 | 7,895 | 20.1 ± 4.0 | 15.7 ± 2.8 | 37.6 |
| lead V2, ≥ +0.1 mV | not past | 0–0.025 | 21,030 | 16,227 | 58.3 ± 2.7 | 46.6 ± 2.5 | 5.6 |
| lead V2, ≥ +0.1 mV | not past | 0.025–0.05 | 16,659 | 10,908 | 33.1 ± 3.6 | 20.9 ± 1.0 | 2.4 |
| lead V2, ≥ +0.1 mV | not past | ≥ 0.05 | 18,545 | 13,891 | 12.1 ± 0.3 | 8.9 ± 1.9 | 0.1 |

### (b) All windows: missed and false rates

Missed = missed / n past; false = false / (n − n past). Past, no value: labelled windows past the threshold without a Fiducial value (skipped by the FSM, not counted as missed).

| Criterion | Pipeline | n | n past | Missed (%) | False (%) | Past, no value |
|---|---|--:|--:|--:|--:|--:|
| lead II, ≤ −0.1 mV | Learned-1L (pretrained) | 110,783 | 25,941 | 21.3 ± 4.4 | 5.4 ± 0.7 | – |
| lead II, ≤ −0.1 mV | Learned-2L (pretrained) | 110,783 | 25,941 | 23.7 ± 1.1 | 6.1 ± 1.6 | – |
| lead II, ≤ −0.1 mV | Fiducial | 89,372 | 21,101 | 2.5 | 11.3 | 4,840 |
| lead V2, ≥ +0.1 mV | Learned-1L (pretrained) | 94,475 | 38,241 | 32.9 ± 1.6 | 35.6 ± 2.1 | – |
| lead V2, ≥ +0.1 mV | Learned-2L (pretrained) | 94,475 | 38,241 | 34.4 ± 3.3 | 26.5 ± 1.2 | – |
| lead V2, ≥ +0.1 mV | Fiducial | 70,883 | 29,857 | 64.1 | 2.9 | 8,384 |
<!-- /t14_near_threshold -->

<!-- t14_tp_fn -->
## T14 §5.6 table 3. Detected vs missed episodes (baseline)

Generated 2026-12-02 12:44:39 by `src/scripts/final/fin_step7_t14.py` (VM) from `step7_t11/part2a_episodes_all.csv` (TP, FN, label persists, persistence; = T11d) and `step7_t12/partD1_summary.csv` (criterion columns; = T12f). Thesis label `tab:r-tp-fn`.

Baseline. All 101 gold-standard episodes (II 69, V2 32), outcome from the stored tier-1 alarm files (= T5c). FN, label persists: FN episodes in which the window labels stay past the episode's threshold for the criterion's duration (T11d "FN where label reaches"). FN persistence: median over FN episodes of the estimate's longest run past the threshold inside the episode, 10 s × (consecutive windows − 1), windows without a value skipped. Right part: the dominant criterion only (lead II ≤ −0.1 mV · 1 min, 65 episodes; lead V2 ≥ +0.1 mV · 10 min, 30 episodes): TP / FN count, median depth = median over episodes of the median signed label distance past the threshold (positive = past), median near share = share of the episode's labelled windows within 0.025 mV of the threshold. Learned: per-seed value, mean ± SD over S1–S3 (one number when the seeds agree).

| Lead | Pipeline | TP | FN | FN, label persists | FN persistence (s) | Criterion TP / FN | Depth TP (mV) | Depth FN (mV) | Near share TP | Near share FN |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| II | Learned-1L (pretrained) | 54.0 ± 1.0 | 15.0 ± 1.0 | 13.0 ± 1.0 | 22 ± 3 | 51.0 ± 1.0 / 14.0 ± 1.0 | 0.008 | 0.001 ± 0.002 | 0.55 ± 0.00 | 0.60 ± 0.02 |
| II | Learned-2L (pretrained) | 56.0 ± 2.0 | 13.0 ± 2.0 | 12.0 ± 2.0 | 10 ± 10 | 53.0 ± 2.0 / 12.0 ± 2.0 | 0.008 | 0.000 ± 0.003 | 0.56 ± 0.01 | 0.55 ± 0.02 |
| II | Fiducial | 64.0 | 5.0 | 5.0 | 0 | 63.0 / 2.0 | 0.008 | -0.006 | 0.56 | 0.75 |
| V2 | Learned-1L (pretrained) | 20.7 ± 1.2 | 11.3 ± 1.2 | 11.3 ± 1.2 | 42 ± 25 | 18.7 ± 1.2 / 11.3 ± 1.2 | 0.026 ± 0.000 | 0.006 | 0.44 ± 0.01 | 0.74 |
| V2 | Learned-2L (pretrained) | 21.3 ± 0.6 | 10.7 ± 0.6 | 10.7 ± 0.6 | 107 ± 60 | 19.3 ± 0.6 / 10.7 ± 0.6 | 0.026 | 0.011 ± 0.004 | 0.47 ± 0.02 | 0.65 ± 0.07 |
| V2 | Fiducial | 8.0 | 24.0 | 24.0 | 20 | 7.0 / 23.0 | 0.036 | 0.021 | 0.25 | 0.55 |

### Note: estimate persistence in missed episodes (Table 6 check, 2026-12-03)

Definition (as T11d): for each missed (FN) gold-standard episode in the baseline condition, all three criteria, the estimate's longest run past the episode's own threshold inside the episode = 10 s × (consecutive windows whose estimate meets the criterion − 1); windows without a value are skipped (they neither count nor reset). Episode = FSM windows whose centre (k × 10 s + 5 s) lies in [`onset_breach_s`, `end_actual_s`] (first breach to the actual end of the gold-standard episode). Meets = longest run ≥ the criterion's required duration (60 s for ≤ −0.1 mV · 1 min and ≥ +0.2 mV · 1 min; 600 s for ≥ +0.1 mV · 10 min). Outcome from the stored tier-1 alarm files (= T5c). Source: `step7_t11/part2a_episodes_all.csv` (`est_persist_s`, `required_s`; T11, commit bc607f8); script `src/scripts/final/fin_step7_t14_fn_persist.py`. FN counts = T12g and T5c in every row.

| lead | pipeline | seed | FN | meeting | max longest run (s) | max run, ≤ −0.1 mV · 1 min (s) | max run, ≥ +0.1 mV · 10 min (s) | max run, ≥ +0.2 mV · 1 min (s) |
|---|---|---|--:|--:|--:|--:|--:|--:|
| II | Fiducial | – | 5 | 0 | 40 | 40 (2) | 0 (2) | 0 (1) |
| II | Learned-1L (pretrained) | S1 | 14 | 0 | 50 | 50 (13) | 0 (1) | – (0) |
| II | Learned-1L (pretrained) | S2 | 16 | 0 | 50 | 50 (15) | 0 (1) | – (0) |
| II | Learned-1L (pretrained) | S3 | 15 | 0 | 50 | 50 (14) | 0 (1) | – (0) |
| II | Learned-2L (pretrained) | S1 | 11 | 0 | 40 | 40 (10) | 0 (1) | – (0) |
| II | Learned-2L (pretrained) | S2 | 15 | 0 | 50 | 50 (14) | 0 (1) | – (0) |
| II | Learned-2L (pretrained) | S3 | 13 | 0 | 50 | 50 (12) | 0 (1) | – (0) |
| V2 | Fiducial | – | 24 | 0 | 280 | – (0) | 280 (23) | 0 (1) |
| V2 | Learned-1L (pretrained) | S1 | 12 | 0 | 440 | – (0) | 440 (12) | – (0) |
| V2 | Learned-1L (pretrained) | S2 | 10 | 0 | 220 | – (0) | 220 (10) | – (0) |
| V2 | Learned-1L (pretrained) | S3 | 12 | 0 | 190 | – (0) | 190 (12) | – (0) |
| V2 | Learned-2L (pretrained) | S1 | 11 | 0 | 550 | – (0) | 550 (11) | – (0) |
| V2 | Learned-2L (pretrained) | S2 | 10 | 0 | 520 | – (0) | 520 (10) | – (0) |
| V2 | Learned-2L (pretrained) | S3 | 11 | 0 | 550 | – (0) | 550 (11) | – (0) |

Per-criterion columns: maximum longest run (FN episodes with that criterion in brackets). Meeting = 0 in all 14 groups: in no missed episode does the estimate stay past the threshold for the required duration.
<!-- /t14_tp_fn -->

<!-- t14_fp -->
## T14 §5.6 text numbers: false positives and the ≥ +0.2 mV criterion (baseline)

Generated 2026-12-02 12:44:39 by `src/scripts/final/fin_step7_t14.py` (VM). Text numbers only (no thesis table). Learned: mean ± SD over S1–S3 (one number when the seeds agree).

### FP alarms (T11f)

Source: `step7_t11/part2b_fp_alarms_all.csv` (condition clean). Share = fraction of the alarm's labelled windows whose baseline label meets the alarm's criterion; per-seed median over the FP alarms.

| lead | pipeline | FP | median share label meets |
|---|---|--:|--:|
| II | Learned-1L (pretrained) | 27.3 ± 4.0 | 0.032 ± 0.029 |
| II | Learned-2L (pretrained) | 21.3 ± 1.5 | 0.042 ± 0.025 |
| II | Fiducial | 23.0 | 0.033 |
| V2 | Learned-1L (pretrained) | 10.3 ± 1.2 | 0.001 ± 0.001 |
| V2 | Learned-2L (pretrained) | 8.3 ± 1.5 | 0.016 ± 0.026 |
| V2 | Fiducial | 3.0 | 0.000 |

### s20061 lead V2 (no gold-standard episode; T12h)

Source: `step7_t12/partD3_fp_per_pair_all.csv` (condition clean; a seed with no FP row counts as 0).

| pipeline | FP | total FP duration (s) |
|---|--:|--:|
| Learned-1L (pretrained) | 8.0 ± 1.0 | 50250 ± 8829 |
| Learned-2L (pretrained) | 6.7 ± 1.2 | 49677 ± 19946 |
| Fiducial | 0.0 | 0 |

### The ≥ +0.2 mV · 1 min criterion (T11a; T11 part 2c)

Crossing windows: source `step7_t11/part1_crossing_all.csv` (condition clean, region all, threshold ge0.2). Missed rate = windows with a value whose label is ≥ +0.2 mV and whose estimate is not, over windows with a value whose label is ≥ +0.2 mV.

| lead | pipeline | windows with label ≥ +0.2 mV (with a value) | missed rate % | label ≥ +0.2 mV, no value |
|---|---|--:|--:|--:|
| II | Learned-1L (pretrained) | 1,005 | 100.0 | – |
| II | Learned-2L (pretrained) | 1,005 | 100.0 | – |
| II | Fiducial | 975 | 100.0 | 30 |
| V2 | Learned-1L (pretrained) | 2,582 | 99.7 ± 0.1 | – |
| V2 | Learned-2L (pretrained) | 2,582 | 100.0 ± 0.0 | – |
| V2 | Fiducial | 2,317 | 99.7 | 265 |

Episodes with the ≥ +0.2 mV · 1 min criterion and their credited alarm (source `step7_t11/part2c_tp_alarms_all.csv`, condition clean; episode counts from `part2a_episodes_all.csv`). Onset delay = alarm onset − episode onset (s), range over the credited alarms of all seeds.

| lead | episodes | pipeline | detected (per seed) | criterion of the credited alarm | onset delay range (s) |
|---|--:|---|---|---|---|
| II | 1 | Learned-1L (pretrained) | 1 / 1 / 1 | ≥ +0.1 mV · 10 min | 1,797 to 2,547 |
| II | 1 | Learned-2L (pretrained) | 1 / 1 / 1 | ≥ +0.1 mV · 10 min | 377 to 2,547 |
| II | 1 | Fiducial | 0 | – | – |
| V2 | 2 | Learned-1L (pretrained) | 2 / 2 / 2 | ≥ +0.1 mV · 10 min | 240 to 30,477 |
| V2 | 2 | Learned-2L (pretrained) | 2 / 2 / 2 | ≥ +0.1 mV · 10 min | 150 to 1,007 |
| V2 | 2 | Fiducial | 1 | ≥ +0.1 mV · 10 min | 1,257 to 1,257 |
<!-- /t14_fp -->

<!-- t14_text -->
## T14 single numbers quoted in the text (baseline)

Generated 2026-12-02 12:44:39 by `src/scripts/final/fin_step7_t14.py` (VM). Learned: mean ± SD over S1–S3 (one number when the seeds agree).

### Pretrained vs supervised-only, lead II ≤ −0.1 mV (T11a, T11d)

Sources: `step7_t11/part1_crossing_all.csv` (clean, region all, II, le-0.1; missed rate = missed / windows with label ≤ −0.1 mV) and `step7_t11/part2a_episodes_all.csv` (clean, lead II, all 69 episodes).

| pipeline | missed rate % (≤ −0.1 mV windows) | lead II FN (of 69) |
|---|--:|--:|
| Learned-1L (pretrained) | 21.3 ± 4.4 | 15.0 ± 1.0 |
| Learned-1L (supervised-only) | 26.7 ± 2.6 | 22.3 ± 3.8 |
| Learned-2L (pretrained) | 23.7 ± 1.1 | 13.0 ± 2.0 |
| Learned-2L (supervised-only) | 34.7 ± 1.2 | 19.3 ± 2.1 |

### Fiducial lead V2 timing (T11g)

Source: `step7_t11/part2c_tp_alarms_all.csv` (clean, Fiducial, V2): the credited alarm of each detected episode.

- Detected V2 episodes: 8; median onset delay (alarm onset − episode onset) +1,120 s; median offset difference (alarm end − episode end) -8,473 s.

### Where the |ref| ≥ 0.20 mV windows are (T12b)

Source: `step7_t12/partB_ge020_share_by_record.csv`. Top 3 records per lead.

| lead | record | windows with \|ref\| ≥ 0.20 mV | share of the lead's % |
|---|---|--:|--:|
| II | s20221 | 6,512 | 69.8 |
| II | s20131 | 1,320 | 14.2 |
| II | s20201 | 1,062 | 11.4 |
| II | top 3 together | 8,894 of 9,328 | 95.3 |
| V2 | s20141 | 2,393 | 92.6 |
| V2 | s20201 | 143 | 5.5 |
| V2 | s20211 | 34 | 1.3 |
| V2 | top 3 together | 2,570 of 2,583 | 99.5 |

### Detection of the s20221 lead II and s20141 lead V2 episodes (T12d)

Source: `step7_t12/partB_per_pair_all.csv` (baseline). TP / FN per seed.

| pair | GS episodes | pipeline | TP (S1 / S2 / S3) | FN (S1 / S2 / S3) |
|---|--:|---|---|---|
| s20221 II | 5 | Learned-1L (pretrained) | 5 / 5 / 5 | 0 / 0 / 0 |
| s20221 II | 5 | Learned-2L (pretrained) | 5 / 5 / 5 | 0 / 0 / 0 |
| s20221 II | 5 | Fiducial | 5 | 0 |
| s20141 V2 | 3 | Learned-1L (pretrained) | 3 / 3 / 3 | 0 / 0 / 0 |
| s20141 V2 | 3 | Learned-2L (pretrained) | 3 / 3 / 3 | 0 / 0 / 0 |
| s20141 V2 | 3 | Fiducial | 2 | 1 |
<!-- /t14_text -->

<!-- t14_appendix_gating -->
## T14 Appendix: gating 2 × 2 (supplementary)

Generated 2026-12-02 12:44:39 by `src/scripts/final/fin_step7_t14.py` (VM) from `Tasks/final/runs/step7_t13/` (T13). Supplementary analysis for the appendix only (DECISIONS.md 2026-12-02): the "baseline gated" condition appears in no main-text alarm table. Seed-42 contamination log; gates at the learned grid anchor in the window tables (one window set for every pipeline).

### T13a. Burst overlap (`tab:appx-gating-burst`)

Labelled set A windows, excluded record–lead pairs not scored, 15 records (II 14 pairs, V2 12). Full = the 10 s window lies entirely inside an added burst; partial = 0 < overlap < 10 s; none = no overlap. Source `partA1_burst_overlap.csv` (= T13a).

| Lead | Windows | Full | Partial | None |
|---|--:|--:|--:|--:|
| II | 110,783 | 14,754 (13.3 %) | 2,152 (1.9 %) | 93,877 (84.7 %) |
| V2 | 94,475 | 12,586 (13.3 %) | 1,834 (1.9 %) | 80,055 (84.7 %) |

### T13b. Burst overlap × artifact gate (`tab:appx-gating-burst-artgate`)

Labelled set A windows, excluded record–lead pairs not scored, 15 records (II 14 pairs, V2 12). Artifact gate = the thesis gate (6 dB SQI from rodrigues2021 R-peaks of the artifact signal, learned grid anchor; no SQI = not kept). Source `partA2_burst_x_artgate.csv` (= T13b).

| Lead | Burst overlap | Windows | Kept | Rejected | Rejected (%) |
|---|---|--:|--:|--:|--:|
| II | full | 14,754 | 11 | 14,743 | 99.9 |
| II | partial | 2,152 | 528 | 1,624 | 75.5 |
| II | none | 93,877 | 86,168 | 7,709 | 8.2 |
| II | all | 110,783 | 86,707 | 24,076 | 21.7 |
| V2 | full | 12,586 | 1,801 | 10,785 | 85.7 |
| V2 | partial | 1,834 | 770 | 1,064 | 58.0 |
| V2 | none | 80,055 | 70,133 | 9,922 | 12.4 |
| V2 | all | 94,475 | 72,704 | 21,771 | 23.0 |

### T13c. Baseline gate × artifact gate (`tab:appx-gating-base-artgate`)

Labelled set A windows, excluded record–lead pairs not scored, 15 records (II 14 pairs, V2 12). Baseline gate = the same SQI and threshold on the baseline (original) signal with the rodrigues2021 R-peaks of the baseline signal, same anchor. Sources `partA3_basegate_x_artgate.csv` (all) and `partA3_by_burst.csv` (= T13c).

| Lead | Burst overlap | Windows | Base kept, art kept | Base kept, art rejected | Base rejected, art kept | Base rejected, art rejected | Baseline gate rejects |
|---|---|--:|--:|--:|--:|--:|--:|
| II | all | 110,783 | 86,707 | 16,791 | 0 | 7,285 | 7,285 (6.6 %) |
| II | full | 14,754 | 11 | 13,854 | 0 | 889 | 889 (6.0 %) |
| II | partial | 2,152 | 528 | 1,492 | 0 | 132 | 132 (6.1 %) |
| II | none | 93,877 | 86,168 | 1,445 | 0 | 6,264 | 6,264 (6.7 %) |
| V2 | all | 94,475 | 72,703 | 10,851 | 1 | 10,920 | 10,921 (11.6 %) |
| V2 | full | 12,586 | 1,800 | 9,277 | 1 | 1,508 | 1,509 (12.0 %) |
| V2 | partial | 1,834 | 770 | 856 | 0 | 208 | 208 (11.3 %) |
| V2 | none | 80,055 | 70,133 | 718 | 0 | 9,204 | 9,204 (11.5 %) |

### T13d. Per record–lead pair (`tab:appx-gating-per-pair`)

Labelled set A windows, excluded record–lead pairs not scored, 15 records (II 14 pairs, V2 12). No SQI = the baseline SQI is undefined (fewer than 3 usable beats in the 30 s look-back, or the look-back starts before the record); those windows are rejected. Source `partA4_per_pair.csv` (= T13d).

| Lead | Record | Windows | Baseline gate rejects | % | Of which no SQI | Artifact gate rejects | %  |
|---|---|--:|--:|--:|--:|--:|--:|
| II | s20011 | 8,229 | 1 | 0.0 | 0 | 1,288 | 15.7 |
| II | s20051 | 7,668 | 272 | 3.5 | 0 | 1,488 | 19.4 |
| II | s20061 | 8,166 | 74 | 0.9 | 0 | 1,388 | 17.0 |
| II | s20071 | 7,583 | 45 | 0.6 | 0 | 1,260 | 16.6 |
| II | s20081 | 8,205 | 1,490 | 18.2 | 0 | 2,627 | 32.0 |
| II | s20101 | 7,212 | 2,118 | 29.4 | 0 | 2,994 | 41.5 |
| II | s20111 | 7,979 | 476 | 6.0 | 0 | 1,704 | 21.4 |
| II | s20131 | 7,458 | 26 | 0.3 | 0 | 1,210 | 16.2 |
| II | s20141 | 7,839 | 106 | 1.4 | 0 | 1,364 | 17.4 |
| II | s20201 | 7,545 | 615 | 8.2 | 0 | 1,769 | 23.4 |
| II | s20211 | 8,292 | 940 | 11.3 | 0 | 2,115 | 25.5 |
| II | s20221 | 7,794 | 929 | 11.9 | 0 | 2,045 | 26.2 |
| II | s20231 | 8,409 | 167 | 2.0 | 0 | 1,474 | 17.5 |
| II | s20241 | 8,404 | 26 | 0.3 | 0 | 1,350 | 16.1 |
| V2 | s20011 | 8,229 | 200 | 2.4 | 0 | 948 | 11.5 |
| V2 | s20051 | 7,668 | 15 | 0.2 | 0 | 1,214 | 15.8 |
| V2 | s20061 | 8,166 | 2,566 | 31.4 | 0 | 3,482 | 42.6 |
| V2 | s20071 | 7,582 | 1,175 | 15.5 | 0 | 2,134 | 28.1 |
| V2 | s20091 | 8,096 | 563 | 7.0 | 0 | 1,521 | 18.8 |
| V2 | s20101 | 7,213 | 1,954 | 27.1 | 0 | 2,620 | 36.3 |
| V2 | s20111 | 7,979 | 255 | 3.2 | 0 | 1,450 | 18.2 |
| V2 | s20131 | 7,458 | 2,178 | 29.2 | 0 | 3,011 | 40.4 |
| V2 | s20141 | 7,839 | 513 | 6.5 | 0 | 1,343 | 17.1 |
| V2 | s20201 | 7,545 | 34 | 0.5 | 0 | 569 | 7.5 |
| V2 | s20211 | 8,292 | 1,082 | 13.0 | 0 | 2,173 | 26.2 |
| V2 | s20231 | 8,408 | 386 | 4.6 | 0 | 1,306 | 15.5 |

### T13f. Estimation error, 2 × 2 (`tab:appx-gating-mae`)

Labelled set A windows, excluded record–lead pairs not scored, 15 records (II 14 pairs, V2 12). Estimates against the baseline labels. Baseline ungated = T1; artifact ungated, gated and burst full = T4. Baseline gated: baseline estimates on the windows the baseline gate keeps. Supplementary last row: baseline estimates on the windows the artifact gate keeps. n = windows with a value (Fiducial: its own). Learned: mean ± SD over S1–S3 (one number when the seeds agree). Source `partB_error_2x2_all.csv` (= T13f).

| Lead | Pipeline | Signal | Condition | Windows | n | MAE (mV) | Bias (mV) | RMSE (mV) |
|---|---|---|---|--:|--:|--:|--:|--:|
| II | Fiducial | baseline | ungated | 110,783 | 89,372 | 0.0346 | -0.0309 | 0.0638 |
| II | Fiducial | baseline | gated (baseline gate) | 103,498 | 82,985 | 0.0340 | -0.0307 | 0.0624 |
| II | Fiducial | artifact | ungated | 110,783 | 91,875 | 0.0666 | -0.0444 | 0.1419 |
| II | Fiducial | artifact | gated | 86,707 | 69,532 | 0.0341 | -0.0307 | 0.0626 |
| II | Fiducial | artifact | ungated, burst full | 14,754 | 14,202 | 0.2339 | -0.1158 | 0.3228 |
| II | Fiducial | artifact | ungated, burst partial | 2,152 | 1,934 | 0.0921 | -0.0503 | 0.1775 |
| II | Fiducial | artifact | ungated, burst none | 93,877 | 75,739 | 0.0346 | -0.0309 | 0.0640 |
| II | Fiducial | baseline | on artifact-gate-kept windows (supplementary) | 86,707 | 69,506 | 0.0340 | -0.0307 | 0.0624 |
| II | Learned-1L (pretrained) | baseline | ungated | 110,783 | 110,783 | 0.0288 ± 0.0003 | 0.0033 ± 0.0010 | 0.0429 ± 0.0005 |
| II | Learned-1L (pretrained) | baseline | gated (baseline gate) | 103,498 | 103,498 | 0.0287 ± 0.0004 | 0.0026 ± 0.0009 | 0.0430 ± 0.0005 |
| II | Learned-1L (pretrained) | artifact | ungated | 110,783 | 110,783 | 0.0349 ± 0.0003 | 0.0015 ± 0.0018 | 0.0529 ± 0.0003 |
| II | Learned-1L (pretrained) | artifact | gated | 86,707 | 86,707 | 0.0288 ± 0.0004 | 0.0026 ± 0.0009 | 0.0431 ± 0.0005 |
| II | Learned-1L (pretrained) | artifact | ungated, burst full | 14,754 | 14,754 | 0.0729 ± 0.0012 | -0.0101 ± 0.0073 | 0.0937 ± 0.0009 |
| II | Learned-1L (pretrained) | artifact | ungated, burst partial | 2,152 | 2,152 | 0.0403 ± 0.0003 | 0.0037 ± 0.0035 | 0.0577 ± 0.0007 |
| II | Learned-1L (pretrained) | artifact | ungated, burst none | 93,877 | 93,877 | 0.0288 ± 0.0003 | 0.0033 ± 0.0010 | 0.0429 ± 0.0005 |
| II | Learned-1L (pretrained) | baseline | on artifact-gate-kept windows (supplementary) | 86,707 | 86,707 | 0.0287 ± 0.0004 | 0.0026 ± 0.0009 | 0.0431 ± 0.0005 |
| II | Learned-2L (pretrained) | baseline | ungated | 110,783 | 110,783 | 0.0290 ± 0.0018 | 0.0020 ± 0.0023 | 0.0444 ± 0.0016 |
| II | Learned-2L (pretrained) | baseline | gated (baseline gate) | 103,498 | 103,498 | 0.0292 ± 0.0018 | 0.0021 ± 0.0022 | 0.0449 ± 0.0016 |
| II | Learned-2L (pretrained) | artifact | ungated | 110,783 | 110,783 | 0.0352 ± 0.0015 | 0.0044 ± 0.0022 | 0.0544 ± 0.0010 |
| II | Learned-2L (pretrained) | artifact | gated | 86,707 | 86,707 | 0.0292 ± 0.0018 | 0.0022 ± 0.0022 | 0.0450 ± 0.0016 |
| II | Learned-2L (pretrained) | artifact | ungated, burst full | 14,754 | 14,754 | 0.0742 ± 0.0006 | 0.0193 ± 0.0022 | 0.0958 ± 0.0007 |
| II | Learned-2L (pretrained) | artifact | ungated, burst partial | 2,152 | 2,152 | 0.0406 ± 0.0010 | 0.0073 ± 0.0033 | 0.0593 ± 0.0004 |
| II | Learned-2L (pretrained) | artifact | ungated, burst none | 93,877 | 93,877 | 0.0289 ± 0.0018 | 0.0020 ± 0.0023 | 0.0444 ± 0.0016 |
| II | Learned-2L (pretrained) | baseline | on artifact-gate-kept windows (supplementary) | 86,707 | 86,707 | 0.0292 ± 0.0018 | 0.0021 ± 0.0022 | 0.0449 ± 0.0016 |
| V2 | Fiducial | baseline | ungated | 94,475 | 70,883 | 0.0441 | -0.0415 | 0.0587 |
| V2 | Fiducial | baseline | gated (baseline gate) | 83,554 | 61,682 | 0.0429 | -0.0411 | 0.0560 |
| V2 | Fiducial | artifact | ungated | 94,475 | 73,823 | 0.0462 | -0.0419 | 0.0608 |
| V2 | Fiducial | artifact | gated | 72,704 | 53,999 | 0.0439 | -0.0420 | 0.0574 |
| V2 | Fiducial | artifact | ungated, burst full | 12,586 | 12,147 | 0.0564 | -0.0439 | 0.0717 |
| V2 | Fiducial | artifact | ungated, burst partial | 1,834 | 1,615 | 0.0486 | -0.0417 | 0.0639 |
| V2 | Fiducial | artifact | ungated, burst none | 80,055 | 60,061 | 0.0440 | -0.0415 | 0.0582 |
| V2 | Fiducial | baseline | on artifact-gate-kept windows (supplementary) | 72,704 | 53,496 | 0.0434 | -0.0417 | 0.0567 |
| V2 | Learned-1L (pretrained) | baseline | ungated | 94,475 | 94,475 | 0.0355 ± 0.0003 | 0.0077 ± 0.0006 | 0.0444 ± 0.0002 |
| V2 | Learned-1L (pretrained) | baseline | gated (baseline gate) | 83,554 | 83,554 | 0.0357 ± 0.0003 | 0.0064 ± 0.0007 | 0.0442 ± 0.0001 |
| V2 | Learned-1L (pretrained) | artifact | ungated | 94,475 | 94,475 | 0.0354 ± 0.0002 | 0.0067 ± 0.0005 | 0.0447 ± 0.0000 |
| V2 | Learned-1L (pretrained) | artifact | gated | 72,704 | 72,704 | 0.0359 ± 0.0003 | 0.0052 ± 0.0006 | 0.0445 ± 0.0001 |
| V2 | Learned-1L (pretrained) | artifact | ungated, burst full | 12,586 | 12,586 | 0.0349 ± 0.0007 | 0.0005 ± 0.0007 | 0.0458 ± 0.0007 |
| V2 | Learned-1L (pretrained) | artifact | ungated, burst partial | 1,834 | 1,834 | 0.0348 ± 0.0003 | 0.0050 ± 0.0003 | 0.0444 ± 0.0003 |
| V2 | Learned-1L (pretrained) | artifact | ungated, burst none | 80,055 | 80,055 | 0.0355 ± 0.0003 | 0.0078 ± 0.0007 | 0.0445 ± 0.0002 |
| V2 | Learned-1L (pretrained) | baseline | on artifact-gate-kept windows (supplementary) | 72,704 | 72,704 | 0.0357 ± 0.0003 | 0.0054 ± 0.0006 | 0.0444 ± 0.0001 |
| V2 | Learned-2L (pretrained) | baseline | ungated | 94,475 | 94,475 | 0.0290 ± 0.0011 | 0.0020 ± 0.0007 | 0.0368 ± 0.0011 |
| V2 | Learned-2L (pretrained) | baseline | gated (baseline gate) | 83,554 | 83,554 | 0.0295 ± 0.0011 | 0.0012 ± 0.0007 | 0.0373 ± 0.0012 |
| V2 | Learned-2L (pretrained) | artifact | ungated | 94,475 | 94,475 | 0.0304 ± 0.0009 | -0.0007 ± 0.0005 | 0.0388 ± 0.0011 |
| V2 | Learned-2L (pretrained) | artifact | gated | 72,704 | 72,704 | 0.0303 ± 0.0010 | -0.0004 ± 0.0006 | 0.0385 ± 0.0012 |
| V2 | Learned-2L (pretrained) | artifact | ungated, burst full | 12,586 | 12,586 | 0.0391 ± 0.0012 | -0.0177 ± 0.0026 | 0.0496 ± 0.0015 |
| V2 | Learned-2L (pretrained) | artifact | ungated, burst partial | 1,834 | 1,834 | 0.0321 ± 0.0009 | -0.0005 ± 0.0004 | 0.0408 ± 0.0011 |
| V2 | Learned-2L (pretrained) | artifact | ungated, burst none | 80,055 | 80,055 | 0.0290 ± 0.0011 | 0.0020 ± 0.0007 | 0.0368 ± 0.0011 |
| V2 | Learned-2L (pretrained) | baseline | on artifact-gate-kept windows (supplementary) | 72,704 | 72,704 | 0.0298 ± 0.0011 | 0.0002 ± 0.0006 | 0.0376 ± 0.0012 |

### T13g. Alarms, both leads (`tab:appx-gating-alarms`)

PROSE FSM, alarms of both leads, each scored against the gold-standard episodes of its own lead; counts pooled over the 26 evaluated record–lead pairs; 101 episodes. Baseline, artifact and gated: the stored tier-1 alarm files (= T5). Baseline gated (supplementary): baseline estimates through the same FSM call with each pipeline's own gate computed on the baseline signal. Learned: mean ± SD over S1–S3 (one number when the seeds agree). Source `partC_alarms_all.csv` scope union (= T13g).

| Pipeline | Condition | TP | FP | FN | Redundant | P | R | F1 | Dur. Se | Dur. +P | IoU |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Fiducial | baseline | 72.0 | 26.0 | 29.0 | 12.0 | 0.735 | 0.713 | 0.724 | 0.523 | 0.749 | 0.445 |
| Fiducial | artifact | 67.0 | 51.0 | 34.0 | 13.0 | 0.568 | 0.663 | 0.612 | 0.462 | 0.719 | 0.392 |
| Fiducial | gated | 66.0 | 21.0 | 35.0 | 7.0 | 0.759 | 0.653 | 0.702 | 0.526 | 0.763 | 0.452 |
| Fiducial | baseline gated (supplementary) | 69.0 | 25.0 | 32.0 | 7.0 | 0.734 | 0.683 | 0.708 | 0.538 | 0.754 | 0.458 |
| Learned-1L (pretrained) | baseline | 74.7 ± 0.6 | 37.7 ± 3.2 | 26.3 ± 0.6 | 18.0 ± 2.6 | 0.665 ± 0.018 | 0.739 ± 0.006 | 0.700 ± 0.007 | 0.738 ± 0.022 | 0.687 ± 0.028 | 0.552 ± 0.030 |
| Learned-1L (pretrained) | artifact | 73.0 ± 1.0 | 46.3 ± 2.5 | 28.0 ± 1.0 | 72.7 ± 13.8 | 0.612 ± 0.010 | 0.723 ± 0.010 | 0.663 ± 0.002 | 0.614 ± 0.021 | 0.709 ± 0.019 | 0.491 ± 0.021 |
| Learned-1L (pretrained) | gated | 75.3 ± 2.3 | 24.0 ± 4.6 | 25.7 ± 2.3 | 11.7 ± 2.5 | 0.760 ± 0.029 | 0.746 ± 0.023 | 0.752 ± 0.006 | 0.724 ± 0.020 | 0.660 ± 0.023 | 0.528 ± 0.025 |
| Learned-1L (pretrained) | baseline gated (supplementary) | 75.7 ± 1.2 | 29.0 ± 4.6 | 25.3 ± 1.2 | 13.0 ± 3.5 | 0.724 ± 0.030 | 0.749 ± 0.011 | 0.736 ± 0.012 | 0.741 ± 0.022 | 0.654 ± 0.020 | 0.532 ± 0.024 |
| Learned-2L (pretrained) | baseline | 77.3 ± 1.5 | 29.7 ± 2.3 | 23.7 ± 1.5 | 20.3 ± 0.6 | 0.723 ± 0.016 | 0.766 ± 0.015 | 0.744 ± 0.011 | 0.694 ± 0.034 | 0.720 ± 0.051 | 0.546 ± 0.033 |
| Learned-2L (pretrained) | artifact | 73.3 ± 2.1 | 66.7 ± 18.1 | 27.7 ± 2.1 | 109.7 ± 1.5 | 0.530 ± 0.061 | 0.726 ± 0.021 | 0.610 ± 0.034 | 0.454 ± 0.022 | 0.780 ± 0.074 | 0.402 ± 0.027 |
| Learned-2L (pretrained) | gated | 75.7 ± 1.2 | 20.0 ± 3.5 | 25.3 ± 1.2 | 14.7 ± 1.2 | 0.791 ± 0.032 | 0.749 ± 0.011 | 0.770 ± 0.021 | 0.670 ± 0.016 | 0.668 ± 0.022 | 0.503 ± 0.019 |
| Learned-2L (pretrained) | baseline gated (supplementary) | 76.7 ± 0.6 | 21.7 ± 2.5 | 24.3 ± 0.6 | 13.7 ± 2.5 | 0.780 ± 0.020 | 0.759 ± 0.006 | 0.769 ± 0.011 | 0.709 ± 0.032 | 0.680 ± 0.023 | 0.532 ± 0.024 |
| Learned-1L (supervised-only) | baseline | 63.7 ± 4.0 | 45.0 ± 4.6 | 37.3 ± 4.0 | 22.3 ± 3.8 | 0.586 ± 0.035 | 0.630 ± 0.040 | 0.607 ± 0.035 | 0.599 ± 0.014 | 0.689 ± 0.041 | 0.471 ± 0.025 |
| Learned-1L (supervised-only) | artifact | 61.7 ± 4.7 | 62.0 ± 5.0 | 39.3 ± 4.7 | 121.0 ± 10.8 | 0.499 ± 0.030 | 0.611 ± 0.047 | 0.549 ± 0.035 | 0.442 ± 0.042 | 0.689 ± 0.033 | 0.369 ± 0.038 |
| Learned-1L (supervised-only) | gated | 64.0 ± 4.4 | 21.7 ± 1.5 | 37.0 ± 4.4 | 13.0 ± 2.6 | 0.747 ± 0.026 | 0.634 ± 0.043 | 0.685 ± 0.036 | 0.577 ± 0.047 | 0.647 ± 0.034 | 0.439 ± 0.043 |
| Learned-1L (supervised-only) | baseline gated (supplementary) | 66.3 ± 4.2 | 28.0 ± 2.6 | 34.7 ± 4.2 | 16.3 ± 2.1 | 0.703 ± 0.023 | 0.657 ± 0.041 | 0.679 ± 0.029 | 0.617 ± 0.018 | 0.656 ± 0.027 | 0.467 ± 0.023 |
| Learned-2L (supervised-only) | baseline | 64.3 ± 2.5 | 30.3 ± 7.0 | 36.7 ± 2.5 | 20.7 ± 5.0 | 0.682 ± 0.055 | 0.637 ± 0.025 | 0.658 ± 0.033 | 0.465 ± 0.035 | 0.641 ± 0.019 | 0.369 ± 0.024 |
| Learned-2L (supervised-only) | artifact | 62.3 ± 3.2 | 45.7 ± 2.5 | 38.7 ± 3.2 | 75.7 ± 8.6 | 0.577 ± 0.019 | 0.617 ± 0.032 | 0.596 ± 0.023 | 0.387 ± 0.041 | 0.656 ± 0.013 | 0.321 ± 0.030 |
| Learned-2L (supervised-only) | gated | 63.3 ± 4.0 | 17.0 ± 3.0 | 37.7 ± 4.0 | 15.0 ± 4.6 | 0.789 ± 0.021 | 0.627 ± 0.040 | 0.698 ± 0.019 | 0.453 ± 0.056 | 0.595 ± 0.020 | 0.346 ± 0.039 |
| Learned-2L (supervised-only) | baseline gated (supplementary) | 64.3 ± 3.2 | 19.7 ± 4.2 | 36.7 ± 3.2 | 16.3 ± 3.5 | 0.767 ± 0.035 | 0.637 ± 0.032 | 0.695 ± 0.019 | 0.470 ± 0.036 | 0.607 ± 0.012 | 0.360 ± 0.024 |

### T13h. Alarms per lead (`tab:appx-gating-alarms-per-lead`)

As T13g, per lead: lead II 69 episodes (14 pairs), lead V2 32 episodes (12 pairs). Source `partC_alarms_all.csv` scope II / V2 (= T13h).

| Lead | Pipeline | Condition | TP | FP | FN | Redundant | P | R | F1 | Dur. Se | Dur. +P | IoU |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| II | Fiducial | baseline | 64.0 | 23.0 | 5.0 | 4.0 | 0.736 | 0.928 | 0.821 | 0.920 | 0.715 | 0.673 |
| II | Fiducial | artifact | 61.0 | 48.0 | 8.0 | 7.0 | 0.560 | 0.884 | 0.685 | 0.908 | 0.706 | 0.659 |
| II | Fiducial | gated | 59.0 | 18.0 | 10.0 | 3.0 | 0.766 | 0.855 | 0.808 | 0.906 | 0.729 | 0.678 |
| II | Fiducial | baseline gated (supplementary) | 61.0 | 22.0 | 8.0 | 3.0 | 0.735 | 0.884 | 0.803 | 0.910 | 0.715 | 0.667 |
| II | Learned-1L (pretrained) | baseline | 54.0 ± 1.0 | 27.3 ± 4.0 | 15.0 ± 1.0 | 13.7 ± 1.2 | 0.665 ± 0.032 | 0.783 ± 0.014 | 0.719 ± 0.018 | 0.851 ± 0.040 | 0.863 ± 0.038 | 0.751 ± 0.059 |
| II | Learned-1L (pretrained) | artifact | 52.7 ± 1.2 | 35.7 ± 2.3 | 16.3 ± 1.2 | 65.7 ± 14.5 | 0.596 ± 0.014 | 0.763 ± 0.017 | 0.670 ± 0.010 | 0.663 ± 0.029 | 0.869 ± 0.028 | 0.603 ± 0.030 |
| II | Learned-1L (pretrained) | gated | 55.3 ± 2.3 | 19.0 ± 2.6 | 13.7 ± 2.3 | 9.0 ± 1.0 | 0.745 ± 0.018 | 0.802 ± 0.033 | 0.772 ± 0.006 | 0.829 ± 0.022 | 0.841 ± 0.031 | 0.717 ± 0.039 |
| II | Learned-1L (pretrained) | baseline gated (supplementary) | 55.3 ± 1.5 | 24.0 ± 2.6 | 13.7 ± 1.5 | 9.7 ± 1.5 | 0.698 ± 0.022 | 0.802 ± 0.022 | 0.746 ± 0.015 | 0.856 ± 0.042 | 0.840 ± 0.039 | 0.738 ± 0.060 |
| II | Learned-2L (pretrained) | baseline | 56.0 ± 2.0 | 21.3 ± 1.5 | 13.0 ± 2.0 | 10.0 ± 2.0 | 0.724 ± 0.011 | 0.812 ± 0.029 | 0.765 ± 0.013 | 0.788 ± 0.038 | 0.807 ± 0.045 | 0.663 ± 0.041 |
| II | Learned-2L (pretrained) | artifact | 54.3 ± 2.5 | 46.7 ± 11.7 | 14.7 ± 2.5 | 86.3 ± 2.3 | 0.542 ± 0.049 | 0.787 ± 0.036 | 0.641 ± 0.024 | 0.578 ± 0.027 | 0.825 ± 0.045 | 0.513 ± 0.006 |
| II | Learned-2L (pretrained) | gated | 55.0 ± 1.0 | 16.7 ± 3.1 | 14.0 ± 1.0 | 8.0 ± 1.0 | 0.769 ± 0.029 | 0.797 ± 0.014 | 0.782 ± 0.009 | 0.776 ± 0.021 | 0.794 ± 0.035 | 0.645 ± 0.024 |
| II | Learned-2L (pretrained) | baseline gated (supplementary) | 55.0 ± 1.0 | 19.0 ± 3.0 | 14.0 ± 1.0 | 7.7 ± 2.5 | 0.744 ± 0.027 | 0.797 ± 0.014 | 0.769 ± 0.008 | 0.798 ± 0.040 | 0.798 ± 0.039 | 0.664 ± 0.041 |
| V2 | Fiducial | baseline | 8.0 | 3.0 | 24.0 | 8.0 | 0.727 | 0.250 | 0.372 | 0.173 | 0.965 | 0.172 |
| V2 | Fiducial | artifact | 6.0 | 3.0 | 26.0 | 6.0 | 0.667 | 0.188 | 0.293 | 0.070 | 0.917 | 0.069 |
| V2 | Fiducial | gated | 7.0 | 3.0 | 25.0 | 4.0 | 0.700 | 0.219 | 0.333 | 0.190 | 0.952 | 0.188 |
| V2 | Fiducial | baseline gated (supplementary) | 8.0 | 3.0 | 24.0 | 4.0 | 0.727 | 0.250 | 0.372 | 0.211 | 0.956 | 0.209 |
| V2 | Learned-1L (pretrained) | baseline | 20.7 ± 1.2 | 10.3 ± 1.2 | 11.3 ± 1.2 | 4.3 ± 2.1 | 0.667 ± 0.022 | 0.646 ± 0.036 | 0.656 ± 0.021 | 0.638 ± 0.017 | 0.555 ± 0.032 | 0.422 ± 0.026 |
| V2 | Learned-1L (pretrained) | artifact | 20.3 ± 0.6 | 10.7 ± 1.5 | 11.7 ± 0.6 | 7.0 ± 1.7 | 0.657 ± 0.039 | 0.635 ± 0.018 | 0.646 ± 0.028 | 0.571 ± 0.015 | 0.597 ± 0.015 | 0.412 ± 0.015 |
| V2 | Learned-1L (pretrained) | gated | 20.0 | 5.0 ± 2.0 | 12.0 | 2.7 ± 1.5 | 0.803 ± 0.064 | 0.625 | 0.702 ± 0.025 | 0.632 ± 0.026 | 0.529 ± 0.030 | 0.405 ± 0.028 |
| V2 | Learned-1L (pretrained) | baseline gated (supplementary) | 20.3 ± 0.6 | 5.0 ± 2.0 | 11.7 ± 0.6 | 3.3 ± 2.1 | 0.806 ± 0.064 | 0.635 ± 0.018 | 0.710 ± 0.028 | 0.639 ± 0.026 | 0.518 ± 0.034 | 0.401 ± 0.030 |
| V2 | Learned-2L (pretrained) | baseline | 21.3 ± 0.6 | 8.3 ± 1.5 | 10.7 ± 0.6 | 10.3 ± 2.1 | 0.721 ± 0.031 | 0.667 ± 0.018 | 0.692 ± 0.007 | 0.611 ± 0.032 | 0.642 ± 0.052 | 0.455 ± 0.025 |
| V2 | Learned-2L (pretrained) | artifact | 19.0 ± 1.0 | 20.0 ± 7.2 | 13.0 ± 1.0 | 23.3 ± 2.5 | 0.499 ± 0.104 | 0.594 ± 0.031 | 0.539 ± 0.065 | 0.346 ± 0.043 | 0.724 ± 0.121 | 0.306 ± 0.053 |
| V2 | Learned-2L (pretrained) | gated | 20.7 ± 2.1 | 3.3 ± 2.3 | 11.3 ± 2.1 | 6.7 ± 0.6 | 0.865 ± 0.083 | 0.646 ± 0.065 | 0.738 ± 0.061 | 0.577 ± 0.024 | 0.563 ± 0.017 | 0.399 ± 0.019 |
| V2 | Learned-2L (pretrained) | baseline gated (supplementary) | 21.7 ± 1.2 | 2.7 ± 0.6 | 10.3 ± 1.2 | 6.0 | 0.891 ± 0.020 | 0.677 ± 0.036 | 0.769 ± 0.022 | 0.631 ± 0.027 | 0.584 ± 0.011 | 0.435 ± 0.014 |
<!-- /t14_appendix_gating -->

<!-- t14_appendix_records -->
## T14 Appendix: per record–lead pair (baseline)

Generated 2026-12-02 12:44:39 by `src/scripts/final/fin_step7_t14.py` (VM) from `Tasks/final/runs/step7_t12/` (T12, baseline rows only). The 26 evaluated record–lead pairs (II 14, V2 12); excluded pairs not scored. Learned: mean ± SD over S1–S3 (one number when the seeds agree).

### T12b. Reference and gold standard (`tab:appx-records-reference`)

Reference = the window label (median expert ST of the window's beats); |ref| statistics over the labelled windows. Share = the pair's share of all the lead's |ref| ≥ 0.20 mV windows. Fiducial coverage = share of labelled windows with a Fiducial value (learned: 100 %). Sources `partB_per_pair_all.csv` and `partB_ge020_share_by_record.csv` (= T12b).

| Lead | Record | Labelled windows | \|ref\| median (mV) | \|ref\| p95 (mV) | \|ref\| max (mV) | n \|ref\| ≥ 0.10 | n \|ref\| ≥ 0.20 | Share of lead's \|ref\| ≥ 0.20 (%) | GS episodes | Fiducial coverage (%) |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| II | s20011 | 8,229 | 0.097 | 0.170 | 0.357 | 3,906 | 154 | 1.7 | 4 | 72.0 |
| II | s20051 | 7,668 | 0.032 | 0.094 | 0.211 | 225 | 1 | 0.0 | 3 | 98.4 |
| II | s20061 | 8,166 | 0.022 | 0.096 | 0.218 | 351 | 1 | 0.0 | 6 | 97.3 |
| II | s20071 | 7,583 | 0.027 | 0.054 | 0.191 | 70 | 0 | 0.0 | 1 | 82.6 |
| II | s20081 | 8,205 | 0.094 | 0.160 | 0.265 | 3,732 | 35 | 0.4 | 5 | 88.8 |
| II | s20101 | 7,212 | 0.077 | 0.113 | 0.202 | 985 | 1 | 0.0 | 10 | 98.9 |
| II | s20111 | 7,979 | 0.043 | 0.125 | 0.318 | 768 | 53 | 0.6 | 7 | 22.4 |
| II | s20131 | 7,458 | 0.140 | 0.283 | 0.832 | 6,102 | 1,320 | 14.2 | 8 | 98.6 |
| II | s20141 | 7,839 | 0.081 | 0.109 | 0.223 | 1,073 | 2 | 0.0 | 1 | 88.2 |
| II | s20201 | 7,545 | 0.088 | 0.232 | 0.285 | 3,096 | 1,062 | 11.4 | 13 | 70.2 |
| II | s20211 | 8,292 | 0.042 | 0.087 | 0.192 | 121 | 0 | 0.0 | 2 | 98.9 |
| II | s20221 | 7,794 | 0.301 | 0.404 | 0.487 | 7,488 | 6,512 | 69.8 | 5 | 60.4 |
| II | s20231 | 8,409 | 0.020 | 0.141 | 0.365 | 492 | 187 | 2.0 | 2 | 99.0 |
| II | s20241 | 8,404 | 0.035 | 0.081 | 0.192 | 171 | 0 | 0.0 | 2 | 55.9 |
| V2 | s20011 | 8,229 | 0.060 | 0.104 | 0.240 | 577 | 4 | 0.2 | 2 | 95.8 |
| V2 | s20051 | 7,668 | 0.023 | 0.048 | 0.059 | 0 | 0 | 0.0 | 0 | 79.7 |
| V2 | s20061 | 8,166 | 0.071 | 0.103 | 0.130 | 636 | 0 | 0.0 | 0 | 98.0 |
| V2 | s20071 | 7,582 | 0.110 | 0.143 | 0.179 | 6,294 | 0 | 0.0 | 5 | 73.0 |
| V2 | s20091 | 8,096 | 0.092 | 0.131 | 0.229 | 2,332 | 7 | 0.3 | 3 | 98.9 |
| V2 | s20101 | 7,213 | 0.055 | 0.093 | 0.143 | 178 | 0 | 0.0 | 0 | 59.7 |
| V2 | s20111 | 7,979 | 0.085 | 0.124 | 0.202 | 1,935 | 1 | 0.0 | 5 | 62.5 |
| V2 | s20131 | 7,458 | 0.065 | 0.099 | 0.182 | 367 | 0 | 0.0 | 0 | 34.5 |
| V2 | s20141 | 7,839 | 0.175 | 0.234 | 0.288 | 7,271 | 2,393 | 92.6 | 3 | 91.2 |
| V2 | s20201 | 7,545 | 0.129 | 0.183 | 0.242 | 5,367 | 143 | 5.5 | 2 | 22.0 |
| V2 | s20211 | 8,292 | 0.119 | 0.175 | 0.675 | 5,905 | 34 | 1.3 | 8 | 84.8 |
| V2 | s20231 | 8,408 | 0.123 | 0.160 | 0.240 | 7,382 | 1 | 0.0 | 4 | 90.9 |

### T12c (1). Error: MAE and bias (`tab:appx-records-error`)

Windows with a value. Slope = OLS of estimate on reference; r = Pearson. No pair has an undefined slope or r. Source `partB_per_pair_all.csv` (= T12c).

| Lead | Record | ref SD (mV) | Fiducial: MAE (mV) | Fiducial: bias (mV) | Learned-1L (pretrained): MAE (mV) | Learned-1L (pretrained): bias (mV) | Learned-2L (pretrained): MAE (mV) | Learned-2L (pretrained): bias (mV) |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| II | s20011 | 0.038 | 0.0354 | -0.0305 | 0.0131 ± 0.0012 | -0.0053 ± 0.0049 | 0.0201 ± 0.0023 | 0.0126 ± 0.0053 |
| II | s20051 | 0.051 | 0.0269 | -0.0262 | 0.0343 ± 0.0044 | 0.0087 ± 0.0097 | 0.0236 ± 0.0049 | -0.0197 ± 0.0059 |
| II | s20061 | 0.035 | 0.0072 | -0.0053 | 0.0132 ± 0.0004 | 0.0022 ± 0.0033 | 0.0131 ± 0.0015 | -0.0062 ± 0.0033 |
| II | s20071 | 0.027 | 0.0089 | -0.0040 | 0.0085 ± 0.0020 | 0.0057 ± 0.0048 | 0.0077 ± 0.0009 | 0.0010 ± 0.0009 |
| II | s20081 | 0.049 | 0.0165 | -0.0141 | 0.0167 ± 0.0023 | 0.0128 ± 0.0031 | 0.0164 ± 0.0025 | 0.0118 ± 0.0041 |
| II | s20101 | 0.024 | 0.0108 | 0.0009 | 0.0308 ± 0.0006 | -0.0084 ± 0.0012 | 0.0249 ± 0.0071 | -0.0219 ± 0.0093 |
| II | s20111 | 0.060 | 0.0917 | -0.0913 | 0.0165 ± 0.0006 | -0.0036 ± 0.0031 | 0.0155 ± 0.0041 | -0.0016 ± 0.0102 |
| II | s20131 | 0.079 | 0.0335 | -0.0320 | 0.0496 ± 0.0138 | 0.0477 ± 0.0150 | 0.0498 ± 0.0025 | 0.0492 ± 0.0029 |
| II | s20141 | 0.033 | 0.0406 | -0.0396 | 0.0533 ± 0.0014 | -0.0531 ± 0.0015 | 0.0561 ± 0.0057 | -0.0561 ± 0.0058 |
| II | s20201 | 0.122 | 0.2072 | -0.2072 | 0.0347 ± 0.0047 | -0.0269 ± 0.0075 | 0.0291 ± 0.0018 | -0.0246 ± 0.0023 |
| II | s20211 | 0.036 | 0.0177 | -0.0123 | 0.0124 ± 0.0013 | -0.0036 ± 0.0013 | 0.0191 ± 0.0016 | -0.0125 ± 0.0030 |
| II | s20221 | 0.088 | 0.0153 | -0.0092 | 0.0943 ± 0.0110 | 0.0942 ± 0.0110 | 0.1086 ± 0.0037 | 0.1075 ± 0.0041 |
| II | s20231 | 0.045 | 0.0261 | -0.0224 | 0.0113 ± 0.0018 | -0.0014 ± 0.0046 | 0.0107 ± 0.0001 | -0.0013 ± 0.0034 |
| II | s20241 | 0.042 | 0.0315 | -0.0253 | 0.0204 ± 0.0020 | -0.0191 ± 0.0026 | 0.0158 ± 0.0044 | -0.0095 ± 0.0094 |
| V2 | s20011 | 0.028 | 0.0347 | -0.0347 | 0.0162 ± 0.0004 | 0.0035 ± 0.0038 | 0.0220 ± 0.0013 | 0.0155 ± 0.0007 |
| V2 | s20051 | 0.024 | 0.0085 | -0.0031 | 0.0558 ± 0.0024 | 0.0546 ± 0.0026 | 0.0484 ± 0.0042 | 0.0484 ± 0.0042 |
| V2 | s20061 | 0.023 | 0.0372 | -0.0372 | 0.0453 ± 0.0025 | 0.0452 ± 0.0026 | 0.0419 ± 0.0050 | 0.0419 ± 0.0050 |
| V2 | s20071 | 0.019 | 0.0606 | -0.0606 | 0.0195 ± 0.0008 | 0.0016 ± 0.0056 | 0.0151 ± 0.0011 | -0.0047 ± 0.0035 |
| V2 | s20091 | 0.022 | 0.0384 | -0.0384 | 0.0323 ± 0.0024 | 0.0318 ± 0.0026 | 0.0221 ± 0.0047 | 0.0209 ± 0.0055 |
| V2 | s20101 | 0.025 | 0.0725 | -0.0724 | 0.0151 ± 0.0007 | -0.0018 ± 0.0025 | 0.0166 ± 0.0037 | -0.0016 ± 0.0128 |
| V2 | s20111 | 0.019 | 0.0433 | -0.0433 | 0.0213 ± 0.0005 | 0.0015 ± 0.0042 | 0.0162 ± 0.0017 | 0.0033 ± 0.0033 |
| V2 | s20131 | 0.021 | 0.0196 | 0.0150 | 0.0292 ± 0.0061 | 0.0278 ± 0.0067 | 0.0164 ± 0.0004 | 0.0077 ± 0.0037 |
| V2 | s20141 | 0.044 | 0.0918 | -0.0918 | 0.0699 ± 0.0025 | -0.0665 ± 0.0029 | 0.0546 ± 0.0013 | -0.0483 ± 0.0018 |
| V2 | s20201 | 0.039 | 0.1061 | -0.1061 | 0.0300 ± 0.0010 | -0.0084 ± 0.0019 | 0.0425 ± 0.0061 | -0.0279 ± 0.0035 |
| V2 | s20211 | 0.032 | 0.0204 | -0.0136 | 0.0417 ± 0.0018 | 0.0395 ± 0.0021 | 0.0154 ± 0.0004 | 0.0010 ± 0.0009 |
| V2 | s20231 | 0.026 | 0.0395 | -0.0380 | 0.0470 ± 0.0050 | -0.0362 ± 0.0047 | 0.0366 ± 0.0075 | -0.0331 ± 0.0075 |

### T12c (2). Fit: slope and r (`tab:appx-records-fit`)

Windows with a value. Slope = OLS of estimate on reference; r = Pearson. No pair has an undefined slope or r. Source `partB_per_pair_all.csv` (= T12c).

| Lead | Record | ref SD (mV) | Fiducial: slope | Fiducial: r | Learned-1L (pretrained): slope | Learned-1L (pretrained): r | Learned-2L (pretrained): slope | Learned-2L (pretrained): r |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| II | s20011 | 0.038 | 1.334 | 0.746 | 1.108 ± 0.036 | 0.931 ± 0.001 | 1.097 ± 0.062 | 0.910 ± 0.004 |
| II | s20051 | 0.051 | 0.779 | 0.942 | 1.532 ± 0.018 | 0.932 ± 0.019 | 1.221 ± 0.055 | 0.956 ± 0.007 |
| II | s20061 | 0.035 | 1.100 | 0.969 | 1.315 ± 0.065 | 0.957 ± 0.006 | 1.324 ± 0.013 | 0.969 ± 0.003 |
| II | s20071 | 0.027 | 1.024 | 0.916 | 0.822 ± 0.012 | 0.953 ± 0.004 | 0.726 ± 0.073 | 0.922 ± 0.017 |
| II | s20081 | 0.049 | 1.063 | 0.932 | 0.920 ± 0.029 | 0.943 ± 0.010 | 0.821 ± 0.052 | 0.940 ± 0.010 |
| II | s20101 | 0.024 | 0.909 | 0.817 | 0.980 ± 0.017 | 0.528 ± 0.013 | 0.974 ± 0.007 | 0.772 ± 0.016 |
| II | s20111 | 0.060 | 1.099 | 0.790 | 0.709 ± 0.005 | 0.957 ± 0.004 | 0.757 ± 0.042 | 0.969 ± 0.006 |
| II | s20131 | 0.079 | 0.947 | 0.924 | 0.486 ± 0.063 | 0.911 ± 0.014 | 0.480 ± 0.038 | 0.931 ± 0.004 |
| II | s20141 | 0.033 | 1.035 | 0.788 | 0.653 ± 0.052 | 0.923 ± 0.008 | 0.871 ± 0.055 | 0.920 ± 0.007 |
| II | s20201 | 0.122 | 0.873 | 0.856 | 0.719 ± 0.007 | 0.977 ± 0.001 | 0.810 ± 0.010 | 0.982 ± 0.001 |
| II | s20211 | 0.036 | 1.106 | 0.908 | 0.761 ± 0.002 | 0.902 ± 0.024 | 0.635 ± 0.011 | 0.835 ± 0.006 |
| II | s20221 | 0.088 | 1.053 | 0.975 | 0.586 ± 0.083 | 0.967 ± 0.003 | 0.434 ± 0.018 | 0.969 ± 0.005 |
| II | s20231 | 0.045 | 0.886 | 0.862 | 0.927 ± 0.035 | 0.939 ± 0.013 | 1.104 ± 0.023 | 0.958 ± 0.002 |
| II | s20241 | 0.042 | 1.045 | 0.849 | 0.962 ± 0.048 | 0.933 ± 0.001 | 0.936 ± 0.148 | 0.932 ± 0.015 |
| V2 | s20011 | 0.028 | 0.845 | 0.654 | 0.383 ± 0.039 | 0.721 ± 0.020 | 0.365 ± 0.057 | 0.614 ± 0.076 |
| V2 | s20051 | 0.024 | 1.046 | 0.922 | -0.049 ± 0.020 | -0.058 ± 0.023 | 0.093 ± 0.068 | 0.234 ± 0.172 |
| V2 | s20061 | 0.023 | 0.804 | 0.716 | 0.563 ± 0.044 | 0.665 ± 0.023 | 0.466 ± 0.046 | 0.673 ± 0.044 |
| V2 | s20071 | 0.019 | 0.922 | 0.485 | 0.456 ± 0.017 | 0.411 ± 0.008 | 0.508 ± 0.030 | 0.526 ± 0.035 |
| V2 | s20091 | 0.022 | 0.346 | 0.390 | 0.776 ± 0.037 | 0.723 ± 0.011 | 0.683 ± 0.043 | 0.751 ± 0.031 |
| V2 | s20101 | 0.025 | 1.055 | 0.643 | 0.411 ± 0.010 | 0.694 ± 0.030 | 0.458 ± 0.086 | 0.723 ± 0.055 |
| V2 | s20111 | 0.019 | 0.903 | 0.645 | 0.311 ± 0.016 | 0.277 ± 0.015 | 0.489 ± 0.057 | 0.503 ± 0.041 |
| V2 | s20131 | 0.021 | 0.799 | 0.754 | 0.843 ± 0.030 | 0.645 ± 0.027 | 0.450 ± 0.044 | 0.528 ± 0.044 |
| V2 | s20141 | 0.044 | 0.799 | 0.616 | 0.178 ± 0.022 | 0.424 ± 0.041 | 0.290 ± 0.032 | 0.575 ± 0.036 |
| V2 | s20201 | 0.039 | 0.058 | 0.053 | 0.170 ± 0.032 | 0.469 ± 0.090 | 0.011 ± 0.133 | 0.059 ± 0.322 |
| V2 | s20211 | 0.032 | 0.849 | 0.492 | 0.637 ± 0.021 | 0.617 ± 0.008 | 0.587 ± 0.022 | 0.740 ± 0.013 |
| V2 | s20231 | 0.026 | 0.830 | 0.670 | -0.136 ± 0.049 | -0.122 ± 0.038 | 0.265 ± 0.072 | 0.443 ± 0.117 |

### T12d. Alarms (`tab:appx-records-alarms`)

From the stored tier-1 alarm files; TP / FN per gold-standard episode, FP = alarms on that pair overlapping no episode; summed per lead = T5c. Source `partB_per_pair_all.csv` (= T12d).

| Lead | Record | GS episodes | Fiducial: TP | Fiducial: FN | Fiducial: FP | Learned-1L (pretrained): TP | Learned-1L (pretrained): FN | Learned-1L (pretrained): FP | Learned-2L (pretrained): TP | Learned-2L (pretrained): FN | Learned-2L (pretrained): FP |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| II | s20011 | 4 | 4.0 | 0.0 | 3.0 | 3.3 ± 0.6 | 0.7 ± 0.6 | 0.3 ± 0.6 | 3.0 | 1.0 | 0.0 |
| II | s20051 | 3 | 3.0 | 0.0 | 0.0 | 3.0 | 0.0 | 3.0 ± 1.0 | 3.0 | 0.0 | 0.3 ± 0.6 |
| II | s20061 | 6 | 6.0 | 0.0 | 1.0 | 6.0 | 0.0 | 5.3 ± 1.5 | 6.0 | 0.0 | 9.0 ± 1.0 |
| II | s20071 | 1 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 |
| II | s20081 | 5 | 5.0 | 0.0 | 0.0 | 4.0 | 1.0 | 0.0 | 4.0 | 1.0 | 0.0 |
| II | s20101 | 10 | 8.0 | 2.0 | 4.0 | 7.0 | 3.0 | 12.3 ± 1.2 | 9.7 ± 0.6 | 0.3 ± 0.6 | 7.0 |
| II | s20111 | 7 | 7.0 | 0.0 | 4.0 | 4.3 ± 0.6 | 2.7 ± 0.6 | 0.0 | 5.0 ± 1.7 | 2.0 ± 1.7 | 0.3 ± 0.6 |
| II | s20131 | 8 | 8.0 | 0.0 | 0.0 | 4.7 ± 0.6 | 3.3 ± 0.6 | 0.0 | 3.3 ± 0.6 | 4.7 ± 0.6 | 0.0 |
| II | s20141 | 1 | 0.0 | 1.0 | 1.0 | 0.0 | 1.0 | 0.0 | 0.0 | 1.0 | 1.0 |
| II | s20201 | 13 | 11.0 | 2.0 | 1.0 | 11.7 ± 1.2 | 1.3 ± 1.2 | 0.0 | 12.0 | 1.0 | 0.0 |
| II | s20211 | 2 | 2.0 | 0.0 | 2.0 | 0.0 | 2.0 | 0.0 | 0.0 | 2.0 | 0.0 |
| II | s20221 | 5 | 5.0 | 0.0 | 0.0 | 5.0 | 0.0 | 0.0 | 5.0 | 0.0 | 0.0 |
| II | s20231 | 2 | 2.0 | 0.0 | 2.0 | 2.0 | 0.0 | 1.0 | 2.0 | 0.0 | 0.0 |
| II | s20241 | 2 | 2.0 | 0.0 | 5.0 | 2.0 | 0.0 | 5.3 ± 1.2 | 2.0 | 0.0 | 3.7 ± 1.2 |
| V2 | s20011 | 2 | 0.0 | 2.0 | 1.0 | 0.0 | 2.0 | 0.0 | 0.0 | 2.0 | 0.3 ± 0.6 |
| V2 | s20051 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| V2 | s20061 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 8.0 ± 1.0 | 0.0 | 0.0 | 6.7 ± 1.2 |
| V2 | s20071 | 5 | 0.0 | 5.0 | 0.0 | 3.3 ± 0.6 | 1.7 ± 0.6 | 0.0 | 3.7 ± 0.6 | 1.3 ± 0.6 | 0.3 ± 0.6 |
| V2 | s20091 | 3 | 0.0 | 3.0 | 0.0 | 3.0 | 0.0 | 0.0 | 3.0 | 0.0 | 0.3 ± 0.6 |
| V2 | s20101 | 0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| V2 | s20111 | 5 | 0.0 | 5.0 | 0.0 | 0.3 ± 0.6 | 4.7 ± 0.6 | 1.0 ± 1.0 | 1.7 ± 0.6 | 3.3 ± 0.6 | 0.3 ± 0.6 |
| V2 | s20131 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.3 ± 0.6 | 0.0 | 0.0 | 0.0 |
| V2 | s20141 | 3 | 2.0 | 1.0 | 1.0 | 3.0 | 0.0 | 0.0 | 3.0 | 0.0 | 0.0 |
| V2 | s20201 | 2 | 0.0 | 2.0 | 0.0 | 2.0 | 0.0 | 0.0 | 1.0 | 1.0 | 0.0 |
| V2 | s20211 | 8 | 5.0 | 3.0 | 0.0 | 8.0 | 0.0 | 0.0 | 8.0 | 0.0 | 0.3 ± 0.6 |
| V2 | s20231 | 4 | 1.0 | 3.0 | 0.0 | 1.0 | 3.0 | 0.0 | 1.0 ± 1.0 | 3.0 ± 1.0 | 0.0 |

### T12g. FN episodes (`tab:appx-records-fn`)

Pairs with at least one gold-standard episode. Source `partD2_fn_per_pair_all.csv` (condition clean; = T12g baseline columns).

| Lead | Record | GS episodes | Fiducial | Learned-1L (pretrained): S1 / S2 / S3 (mean) | Learned-2L (pretrained): S1 / S2 / S3 (mean) |
|---|---|--:|--:|--:|--:|
| II | s20011 | 4 | 0 | 0 / 1 / 1 (0.7) | 1 / 1 / 1 (1.0) |
| II | s20051 | 3 | 0 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) |
| II | s20061 | 6 | 0 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) |
| II | s20071 | 1 | 0 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) |
| II | s20081 | 5 | 0 | 1 / 1 / 1 (1.0) | 1 / 1 / 1 (1.0) |
| II | s20101 | 10 | 2 | 3 / 3 / 3 (3.0) | 0 / 1 / 0 (0.3) |
| II | s20111 | 7 | 0 | 3 / 3 / 2 (2.7) | 0 / 3 / 3 (2.0) |
| II | s20131 | 8 | 0 | 4 / 3 / 3 (3.3) | 5 / 5 / 4 (4.7) |
| II | s20141 | 1 | 1 | 1 / 1 / 1 (1.0) | 1 / 1 / 1 (1.0) |
| II | s20201 | 13 | 2 | 0 / 2 / 2 (1.3) | 1 / 1 / 1 (1.0) |
| II | s20211 | 2 | 0 | 2 / 2 / 2 (2.0) | 2 / 2 / 2 (2.0) |
| II | s20221 | 5 | 0 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) |
| II | s20231 | 2 | 0 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) |
| II | s20241 | 2 | 0 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) |
| V2 | s20011 | 2 | 2 | 2 / 2 / 2 (2.0) | 2 / 2 / 2 (2.0) |
| V2 | s20071 | 5 | 5 | 2 / 1 / 2 (1.7) | 1 / 2 / 1 (1.3) |
| V2 | s20091 | 3 | 3 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) |
| V2 | s20111 | 5 | 5 | 5 / 4 / 5 (4.7) | 3 / 3 / 4 (3.3) |
| V2 | s20141 | 3 | 1 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) |
| V2 | s20201 | 2 | 2 | 0 / 0 / 0 (0.0) | 1 / 1 / 1 (1.0) |
| V2 | s20211 | 8 | 3 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) |
| V2 | s20231 | 4 | 3 | 3 / 3 / 3 (3.0) | 4 / 2 / 3 (3.0) |

### T12h (1). FP alarms (`tab:appx-records-fp`)

Count and total duration (s) of FP alarms (stored tier-1 alarm files). Pairs with no FP in any pipeline omitted. A seed with no FP on a pair counts as 0. Source `partD3_fp_per_pair_all.csv` (condition clean; = T12h baseline rows).

| Lead | Record | Fiducial: FP | Fiducial: total (s) | Learned-1L (pretrained): FP | Learned-1L (pretrained): total (s) | Learned-2L (pretrained): FP | Learned-2L (pretrained): total (s) |
|---|---|--:|--:|--:|--:|--:|--:|
| II | s20011 | 3.0 | 7560 | 0.3 ± 0.6 | 447 ± 774 | 0.0 | 0 |
| II | s20051 | 0.0 | 0 | 3.0 ± 1.0 | 3190 ± 2213 | 0.3 ± 0.6 | 123 ± 214 |
| II | s20061 | 1.0 | 730 | 5.3 ± 1.5 | 1897 ± 1077 | 9.0 ± 1.0 | 4437 ± 1366 |
| II | s20101 | 4.0 | 2560 | 12.3 ± 1.2 | 8520 ± 105 | 7.0 | 13983 ± 5170 |
| II | s20111 | 4.0 | 14060 | 0.0 | 0 | 0.3 ± 0.6 | 380 ± 658 |
| II | s20141 | 1.0 | 670 | 0.0 | 0 | 1.0 | 620 ± 40 |
| II | s20201 | 1.0 | 15540 | 0.0 | 0 | 0.0 | 0 |
| II | s20211 | 2.0 | 820 | 0.0 | 0 | 0.0 | 0 |
| II | s20231 | 2.0 | 740 | 1.0 | 470 ± 80 | 0.0 | 0 |
| II | s20241 | 5.0 | 4470 | 5.3 ± 1.2 | 3187 ± 624 | 3.7 ± 1.2 | 2230 ± 2173 |
| V2 | s20011 | 1.0 | 820 | 0.0 | 0 | 0.3 ± 0.6 | 2540 ± 4399 |
| V2 | s20061 | 0.0 | 0 | 8.0 ± 1.0 | 50250 ± 8829 | 6.7 ± 1.2 | 49677 ± 19946 |
| V2 | s20071 | 0.0 | 0 | 0.0 | 0 | 0.3 ± 0.6 | 650 ± 1126 |
| V2 | s20091 | 0.0 | 0 | 0.0 | 0 | 0.3 ± 0.6 | 4933 ± 8545 |
| V2 | s20101 | 1.0 | 970 | 0.0 | 0 | 0.0 | 0 |
| V2 | s20111 | 0.0 | 0 | 1.0 ± 1.0 | 6447 ± 7376 | 0.3 ± 0.6 | 2103 ± 3643 |
| V2 | s20131 | 0.0 | 0 | 1.3 ± 0.6 | 39993 ± 20773 | 0.0 | 0 |
| V2 | s20141 | 1.0 | 580 | 0.0 | 0 | 0.0 | 0 |
| V2 | s20211 | 0.0 | 0 | 0.0 | 0 | 0.3 ± 0.6 | 100 ± 173 |

### T12h (2). FP alarms longer than 3,600 s (`tab:appx-records-fp-long`)

Every baseline FP alarm longer than 3,600 s. Mean label over the alarm's labelled windows; mean estimate over the windows the FSM used (with a value). Source `partD3_fp_longer_3600s.csv` (condition clean; = T12h baseline rows).

| Lead | Record | Pipeline | Seed | Criterion | Onset (s) | Duration (s) | Mean label (mV) | Mean estimate (mV) |
|---|---|---|---|---|--:|--:|--:|--:|
| II | s20011 | Fiducial | – | ≤ −0.1 mV · 1 min | 2,270 | 4,120 | -0.053 | -0.140 |
| II | s20101 | Learned-2L (pretrained) | S1 | ≤ −0.1 mV · 1 min | 8,180 | 10,000 | -0.074 | -0.114 |
| II | s20101 | Learned-2L (pretrained) | S3 | ≤ −0.1 mV · 1 min | 13,360 | 4,820 | -0.076 | -0.112 |
| II | s20111 | Fiducial | – | ≤ −0.1 mV · 1 min | 51,710 | 6,190 | +0.040 | -0.114 |
| II | s20111 | Fiducial | – | ≤ −0.1 mV · 1 min | 70,050 | 7,280 | -0.031 | -0.092 |
| II | s20201 | Fiducial | – | ≤ −0.1 mV · 1 min | 27,520 | 15,540 | -0.059 | -0.229 |
| V2 | s20011 | Learned-2L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 28,260 | 7,620 | +0.055 | +0.085 |
| V2 | s20061 | Learned-1L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 3,650 | 4,820 | +0.084 | +0.118 |
| V2 | s20061 | Learned-1L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 19,380 | 16,490 | +0.090 | +0.122 |
| V2 | s20061 | Learned-1L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 37,120 | 5,870 | +0.083 | +0.123 |
| V2 | s20061 | Learned-1L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 70,980 | 10,910 | +0.069 | +0.116 |
| V2 | s20061 | Learned-1L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 4,540 | 3,930 | +0.083 | +0.118 |
| V2 | s20061 | Learned-1L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 11,640 | 6,170 | +0.077 | +0.107 |
| V2 | s20061 | Learned-1L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 18,820 | 24,170 | +0.088 | +0.123 |
| V2 | s20061 | Learned-1L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 69,000 | 12,890 | +0.065 | +0.116 |
| V2 | s20061 | Learned-1L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 4,540 | 5,250 | +0.079 | +0.118 |
| V2 | s20061 | Learned-1L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 20,280 | 22,710 | +0.088 | +0.127 |
| V2 | s20061 | Learned-1L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 44,280 | 9,080 | +0.047 | +0.105 |
| V2 | s20061 | Learned-1L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 66,910 | 14,980 | +0.062 | +0.117 |
| V2 | s20061 | Learned-2L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 3,650 | 6,150 | +0.080 | +0.117 |
| V2 | s20061 | Learned-2L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 11,170 | 31,820 | +0.086 | +0.123 |
| V2 | s20061 | Learned-2L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 44,150 | 8,710 | +0.047 | +0.105 |
| V2 | s20061 | Learned-2L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 56,870 | 25,020 | +0.053 | +0.114 |
| V2 | s20061 | Learned-2L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 4,390 | 4,080 | +0.084 | +0.111 |
| V2 | s20061 | Learned-2L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 22,750 | 13,120 | +0.092 | +0.117 |
| V2 | s20061 | Learned-2L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 37,120 | 5,870 | +0.083 | +0.117 |
| V2 | s20061 | Learned-2L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 74,040 | 7,320 | +0.074 | +0.109 |
| V2 | s20061 | Learned-2L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 4,400 | 4,070 | +0.084 | +0.112 |
| V2 | s20061 | Learned-2L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 13,180 | 4,630 | +0.077 | +0.103 |
| V2 | s20061 | Learned-2L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 23,090 | 19,900 | +0.089 | +0.116 |
| V2 | s20061 | Learned-2L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 73,150 | 8,740 | +0.073 | +0.113 |
| V2 | s20091 | Learned-2L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 4,610 | 14,800 | +0.091 | +0.114 |
| V2 | s20111 | Learned-1L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 65,200 | 4,850 | +0.071 | +0.109 |
| V2 | s20111 | Learned-1L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 63,490 | 6,560 | +0.073 | +0.111 |
| V2 | s20111 | Learned-1L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 71,940 | 7,930 | +0.076 | +0.104 |
| V2 | s20111 | Learned-2L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 45,260 | 6,310 | +0.086 | +0.103 |
| V2 | s20131 | Learned-1L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 2,290 | 53,570 | +0.071 | +0.109 |
| V2 | s20131 | Learned-1L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 2,300 | 50,330 | +0.072 | +0.101 |
| V2 | s20131 | Learned-1L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 17,620 | 12,590 | +0.079 | +0.099 |
<!-- /t14_appendix_records -->

<!-- t15_error_sets -->
## T15 §5.3. Error per window set (baseline)

Generated 2026-12-12 22:46:45 by `src/scripts/final/fin_step7_t15_promote.py` (VM) from `docs/reports/2026-12-12_t15_window_sets.md` at commit `8d28d28` (tables by `src/scripts/final/fin_step7_t15_report.py` from `Tasks/final/runs/step7_t15/` partAB_error_all.csv; every number checked by the writing chat 2026-12-12). Driver checks, independent check: `Tasks/final/runs/step7_t15/CHECKS.txt`, `INDEPENDENT_CHECKS.txt` (all pass).

Definitions: `docs/analysis_definitions_2026-12-12.md` (confirmed by Youss 2026-12-12). Set A windows (labelled 10 s grid windows, reference = median `.16a` `ee` of the window's beats); excluded record–lead pairs not scored; 15 records. Learned: mean ± SD (ddof 1) over S1–S3; Fiducial one run.

Set A windows with a value; sets by the reference value. own = each estimator on its own windows with a value (all/own = T1 = Table 5.3); common = the windows where Fiducial has a value (Fiducial: common = own, not repeated). Bias = mean of (estimate − reference). MAE, bias, RMSE in mV. Learned: mean ± SD over S1–S3 (n the same for every seed).

| lead | set | estimator | basis | n | MAE | bias | RMSE |
|---|---|---|---|--:|--:|--:|--:|
| II | all | Fiducial | own | 89,372 | 0.0346 | -0.0309 | 0.0638 |
|  |  | Learned-1L (pretrained) | own | 110,783 | 0.0288 ± 0.0003 | 0.0033 ± 0.0010 | 0.0429 ± 0.0005 |
|  |  | Learned-2L (pretrained) | own | 110,783 | 0.0290 ± 0.0018 | 0.0020 ± 0.0023 | 0.0444 ± 0.0016 |
|  |  | Learned-1L (pretrained) | common | 89,372 | 0.0279 ± 0.0008 | 0.0027 ± 0.0009 | 0.0410 ± 0.0012 |
|  |  | Learned-2L (pretrained) | common | 89,372 | 0.0277 ± 0.0017 | -0.0004 ± 0.0021 | 0.0407 ± 0.0015 |
| II | ≤ −0.1 (past) | Fiducial | own | 21,101 | 0.0396 | -0.0352 | 0.0694 |
|  |  | Learned-1L (pretrained) | own | 25,941 | 0.0531 ± 0.0015 | 0.0433 ± 0.0021 | 0.0697 ± 0.0031 |
|  |  | Learned-2L (pretrained) | own | 25,941 | 0.0573 ± 0.0012 | 0.0490 ± 0.0009 | 0.0768 ± 0.0019 |
|  |  | Learned-1L (pretrained) | common | 21,101 | 0.0469 ± 0.0026 | 0.0371 ± 0.0019 | 0.0626 ± 0.0020 |
|  |  | Learned-2L (pretrained) | common | 21,101 | 0.0489 ± 0.0014 | 0.0403 ± 0.0011 | 0.0654 ± 0.0016 |
| II | > −0.1 (not past) | Fiducial | own | 68,271 | 0.0331 | -0.0296 | 0.0620 |
|  |  | Learned-1L (pretrained) | own | 84,842 | 0.0213 ± 0.0004 | -0.0089 ± 0.0007 | 0.0302 ± 0.0013 |
|  |  | Learned-2L (pretrained) | own | 84,842 | 0.0203 ± 0.0020 | -0.0124 ± 0.0032 | 0.0278 ± 0.0018 |
|  |  | Learned-1L (pretrained) | common | 68,271 | 0.0220 ± 0.0005 | -0.0079 ± 0.0008 | 0.0314 ± 0.0016 |
|  |  | Learned-2L (pretrained) | common | 68,271 | 0.0211 ± 0.0018 | -0.0130 ± 0.0028 | 0.0290 ± 0.0018 |
| II | ≥ +0.2 | Fiducial | own | 975 | 0.2350 | -0.2350 | 0.2368 |
|  |  | Learned-1L (pretrained) | own | 1,005 | 0.1016 ± 0.0085 | -0.1016 ± 0.0085 | 0.1050 ± 0.0082 |
|  |  | Learned-2L (pretrained) | own | 1,005 | 0.0753 ± 0.0021 | -0.0753 ± 0.0021 | 0.0817 ± 0.0021 |
|  |  | Learned-1L (pretrained) | common | 975 | 0.1014 ± 0.0085 | -0.1014 ± 0.0085 | 0.1048 ± 0.0082 |
|  |  | Learned-2L (pretrained) | common | 975 | 0.0751 ± 0.0021 | -0.0751 ± 0.0021 | 0.0815 ± 0.0021 |
| V2 | all | Fiducial | own | 70,883 | 0.0441 | -0.0415 | 0.0587 |
|  |  | Learned-1L (pretrained) | own | 94,475 | 0.0355 ± 0.0003 | 0.0077 ± 0.0006 | 0.0444 ± 0.0002 |
|  |  | Learned-2L (pretrained) | own | 94,475 | 0.0290 ± 0.0011 | 0.0020 ± 0.0007 | 0.0368 ± 0.0011 |
|  |  | Learned-1L (pretrained) | common | 70,883 | 0.0379 ± 0.0007 | 0.0072 ± 0.0003 | 0.0472 ± 0.0003 |
|  |  | Learned-2L (pretrained) | common | 70,883 | 0.0302 ± 0.0018 | 0.0029 ± 0.0006 | 0.0380 ± 0.0016 |
| V2 | ≥ +0.1 (past) | Fiducial | own | 29,857 | 0.0567 | -0.0554 | 0.0730 |
|  |  | Learned-1L (pretrained) | own | 38,241 | 0.0405 ± 0.0010 | -0.0196 ± 0.0010 | 0.0493 ± 0.0006 |
|  |  | Learned-2L (pretrained) | own | 38,241 | 0.0329 ± 0.0015 | -0.0261 ± 0.0017 | 0.0415 ± 0.0015 |
|  |  | Learned-1L (pretrained) | common | 29,857 | 0.0433 ± 0.0013 | -0.0207 ± 0.0007 | 0.0523 ± 0.0006 |
|  |  | Learned-2L (pretrained) | common | 29,857 | 0.0324 ± 0.0022 | -0.0250 ± 0.0021 | 0.0409 ± 0.0021 |
| V2 | < +0.1 (not past) | Fiducial | own | 41,026 | 0.0349 | -0.0314 | 0.0457 |
|  |  | Learned-1L (pretrained) | own | 56,234 | 0.0320 ± 0.0007 | 0.0263 ± 0.0009 | 0.0408 ± 0.0006 |
|  |  | Learned-2L (pretrained) | own | 56,234 | 0.0264 ± 0.0008 | 0.0211 ± 0.0019 | 0.0333 ± 0.0009 |
|  |  | Learned-1L (pretrained) | common | 41,026 | 0.0340 ± 0.0004 | 0.0275 ± 0.0009 | 0.0432 ± 0.0003 |
|  |  | Learned-2L (pretrained) | common | 41,026 | 0.0286 ± 0.0015 | 0.0231 ± 0.0017 | 0.0357 ± 0.0013 |
| V2 | ≥ +0.2 | Fiducial | own | 2,317 | 0.1027 | -0.1018 | 0.1163 |
|  |  | Learned-1L (pretrained) | own | 2,582 | 0.1048 ± 0.0040 | -0.1047 ± 0.0040 | 0.1069 ± 0.0041 |
|  |  | Learned-2L (pretrained) | own | 2,582 | 0.0833 ± 0.0030 | -0.0833 ± 0.0030 | 0.0859 ± 0.0028 |
|  |  | Learned-1L (pretrained) | common | 2,317 | 0.1072 ± 0.0044 | -0.1071 ± 0.0044 | 0.1090 ± 0.0044 |
|  |  | Learned-2L (pretrained) | common | 2,317 | 0.0837 ± 0.0030 | -0.0837 ± 0.0030 | 0.0859 ± 0.0030 |
<!-- /t15_error_sets -->

<!-- t15_fits -->
## T15 §5.3. Fits per window set (baseline)

Generated 2026-12-12 22:46:45 by `src/scripts/final/fin_step7_t15_promote.py` (VM) from `docs/reports/2026-12-12_t15_window_sets.md` at commit `8d28d28` (tables by `src/scripts/final/fin_step7_t15_report.py` from `Tasks/final/runs/step7_t15/` partF_fit_all.csv; every number checked by the writing chat 2026-12-12). Driver checks, independent check: `Tasks/final/runs/step7_t15/CHECKS.txt`, `INDEPENDENT_CHECKS.txt` (all pass).

Definitions: `docs/analysis_definitions_2026-12-12.md` (confirmed by Youss 2026-12-12). Set A windows (labelled 10 s grid windows, reference = median `.16a` `ee` of the window's beats); excluded record–lead pairs not scored; 15 records. Learned: mean ± SD (ddof 1) over S1–S3; Fiducial one run.

OLS of estimate on reference per set (np.polyfit, as T1). Fitted at t = slope × t + intercept, with t = the lead's main threshold (II −0.1, V2 +0.1) for all / past / not past and +0.2 mV for ≥ +0.2. A cut on the reference does not bias the slope but lowers r, so r is not comparable across sets. Learned: mean ± SD over S1–S3. Intercepts are in `partF_fit_all.csv`.

| lead | set | estimator | n | slope | r | t (mV) | fitted at t (mV) |
|---|---|---|--:|--:|--:|--:|--:|
| II | all | Fiducial | 89,372 | 0.935 | 0.851 | -0.10 | -0.1273 |
|  |  | Learned-1L (pretrained) | 110,783 | 0.702 ± 0.016 | 0.928 ± 0.002 | -0.10 | -0.0809 ± 0.0018 |
|  |  | Learned-2L (pretrained) | 110,783 | 0.661 ± 0.011 | 0.931 ± 0.008 | -0.10 | -0.0800 ± 0.0017 |
| II | ≤ −0.1 (past) | Fiducial | 21,101 | 0.879 | 0.746 | -0.10 | -0.1438 |
|  |  | Learned-1L (pretrained) | 25,941 | 0.494 ± 0.067 | 0.835 ± 0.007 | -0.10 | -0.1011 ± 0.0044 |
|  |  | Learned-2L (pretrained) | 25,941 | 0.418 ± 0.027 | 0.811 ± 0.024 | -0.10 | -0.1021 ± 0.0028 |
| II | > −0.1 (not past) | Fiducial | 68,271 | 0.795 | 0.683 | -0.10 | -0.1101 |
|  |  | Learned-1L (pretrained) | 84,842 | 0.813 ± 0.004 | 0.883 ± 0.010 | -0.10 | -0.0909 ± 0.0011 |
|  |  | Learned-2L (pretrained) | 84,842 | 0.811 ± 0.015 | 0.915 ± 0.006 | -0.10 | -0.0942 ± 0.0045 |
| II | ≥ +0.2 | Fiducial | 975 | 0.935 | 0.576 | +0.20 | -0.0333 |
|  |  | Learned-1L (pretrained) | 1,005 | 0.064 ± 0.007 | 0.088 ± 0.012 | +0.20 | 0.1233 ± 0.0085 |
|  |  | Learned-2L (pretrained) | 1,005 | -0.047 ± 0.060 | -0.047 ± 0.059 | +0.20 | 0.1526 ± 0.0024 |
| V2 | all | Fiducial | 70,883 | 0.670 | 0.663 | +0.10 | 0.0560 |
|  |  | Learned-1L (pretrained) | 94,475 | 0.374 ± 0.012 | 0.502 ± 0.006 | +0.10 | 0.1023 ± 0.0006 |
|  |  | Learned-2L (pretrained) | 94,475 | 0.389 ± 0.037 | 0.659 ± 0.027 | +0.10 | 0.0967 ± 0.0005 |
| V2 | ≥ +0.1 (past) | Fiducial | 29,857 | 0.465 | 0.336 | +0.10 | 0.0648 |
|  |  | Learned-1L (pretrained) | 38,241 | 0.071 ± 0.054 | 0.068 ± 0.048 | +0.10 | 0.1149 ± 0.0030 |
|  |  | Learned-2L (pretrained) | 38,241 | 0.265 ± 0.014 | 0.374 ± 0.021 | +0.10 | 0.1012 ± 0.0014 |
| V2 | < +0.1 (not past) | Fiducial | 41,026 | 0.783 | 0.603 | +0.10 | 0.0599 |
|  |  | Learned-1L (pretrained) | 56,234 | 0.550 ± 0.017 | 0.497 ± 0.011 | +0.10 | 0.1084 ± 0.0006 |
|  |  | Learned-2L (pretrained) | 56,234 | 0.503 ± 0.049 | 0.574 ± 0.007 | +0.10 | 0.1014 ± 0.0010 |
| V2 | ≥ +0.2 | Fiducial | 2,317 | 0.147 | 0.050 | +0.20 | 0.1154 |
|  |  | Learned-1L (pretrained) | 2,582 | 0.115 ± 0.043 | 0.161 ± 0.063 | +0.20 | 0.1126 ± 0.0033 |
|  |  | Learned-2L (pretrained) | 2,582 | 0.101 ± 0.018 | 0.152 ± 0.020 | +0.20 | 0.1343 ± 0.0029 |

Fiducial lead II slopes to six decimals: all 0.934880, ≥ +0.2 0.934585, past 0.878985, not past 0.794730 (all and ≥ +0.2 agree to three decimals only).
<!-- /t15_fits -->

<!-- t15_episodes_inside -->
## T15 §5.5. Inside gold-standard episodes: estimate vs reference time past

Generated 2026-12-12 22:46:45 by `src/scripts/final/fin_step7_t15_promote.py` (VM) from `docs/reports/2026-12-12_t15_window_sets.md` at commit `8d28d28` (tables by `src/scripts/final/fin_step7_t15_report.py` from `Tasks/final/runs/step7_t15/` partD_episodes_all.csv (summary: partD_summary_per_seed.csv); every number checked by the writing chat 2026-12-12). Driver checks, independent check: `Tasks/final/runs/step7_t15/CHECKS.txt`, `INDEPENDENT_CHECKS.txt` (all pass).

Definitions: `docs/analysis_definitions_2026-12-12.md` (confirmed by Youss 2026-12-12). Set A windows (labelled 10 s grid windows, reference = median `.16a` `ee` of the window's beats); excluded record–lead pairs not scored; 15 records. Learned: mean ± SD (ddof 1) over S1–S3; Fiducial one run.

Per episode, threshold = the episode's own criterion. Estimate: its FSM input windows with centre in [onset_breach_s, end_actual_s] (gated: its own FSM gate, as T11 part 2); reference: the labelled windows in the same span (always the baseline labels). Windows without a value (gated: or rejected by the gate) neither count nor end a run. Time past = 10 s × windows past. Alarm-capable run: ≥ 7 windows (≤ −0.1), ≥ 61 windows (≥ +0.1). Outcome (TP/FN) from the stored alarm files (= T5c). Pooled ratio = Σ estimate time past ÷ Σ reference time past; median ratio [IQR] over the episodes with reference time past > 0 (those with 0 counted in 'ref = 0'). Runs and alarm-capable runs: median over episodes, estimate / reference. Learned: each statistic per seed, then mean ± SD over S1–S3 (the episode split by outcome can differ by seed; IQR bounds are seed means).

**Lead II, ≤ −0.1 mV · 1 min** (65 episodes)

| condition | estimator | outcome | episodes | Σ est time past (s) | Σ ref time past (s) | pooled ratio | median ratio [IQR] | ref = 0 | median runs est / ref | median alarm-capable runs est / ref | share with ≥ 1 alarm-capable est run |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| baseline | Fiducial | TP | 63 | 221,890 | 246,630 | 0.90 | 1.07 [0.94–1.46] | 0 | 4.0 / 4.0 | 2.0 / 2.0 | 95 % |
| baseline | Fiducial | FN | 2 | 210 | 180 | 1.17 | 1.15 [1.07–1.23] | 0 | 6.5 / 3.0 | 0.0 / 1.0 | 0 % |
| baseline | Learned-1L (pretrained) | TP | 51.0 ± 1.0 | 206,127 ± 9,313 | 243,603 ± 996 | 0.85 ± 0.04 | 0.99 ± 0.02 [0.76–1.19] | 0.0 | 10.0 ± 1.3 / 5.0 | 2.0 / 2.5 ± 0.5 | 97 ± 1 % |
| baseline | Learned-1L (pretrained) | FN | 14.0 ± 1.0 | 1,000 ± 178 | 3,207 ± 996 | 0.33 ± 0.08 | 0.39 ± 0.12 [0.17–0.75] | 0.0 | 2.7 ± 0.6 / 2.0 | 0.0 / 1.0 | 0 % |
| baseline | Learned-2L (pretrained) | TP | 53.0 ± 2.0 | 197,830 ± 3,405 | 243,347 ± 972 | 0.81 ± 0.01 | 1.01 ± 0.01 [0.75–1.39] | 0.0 | 6.3 ± 1.2 / 5.0 | 2.0 / 2.0 | 98 ± 2 % |
| baseline | Learned-2L (pretrained) | FN | 12.0 ± 2.0 | 757 ± 386 | 3,463 ± 972 | 0.21 ± 0.06 | 0.21 ± 0.05 [0.08–0.33] | 0.0 | 1.8 ± 0.3 / 2.7 ± 0.3 | 0.0 / 1.0 | 0 % |
| gated | Fiducial | TP | 59 | 169,270 | 244,770 | 0.69 | 0.92 [0.52–1.23] | 0 | 3.0 / 4.0 | 1.0 / 2.0 | 95 % |
| gated | Fiducial | FN | 6 | 1,240 | 2,040 | 0.61 | 0.72 [0.61–0.95] | 0 | 3.0 / 2.5 | 0.0 / 1.0 | 0 % |
| gated | Learned-1L (pretrained) | TP | 52.3 ± 2.3 | 160,133 ± 7,399 | 243,440 ± 1,247 | 0.66 ± 0.03 | 0.70 ± 0.07 [0.48–0.97] | 0.0 | 6.7 ± 1.2 / 5.0 | 1.3 ± 0.6 / 2.0 | 93 ± 2 % |
| gated | Learned-1L (pretrained) | FN | 12.7 ± 2.3 | 850 ± 505 | 3,370 ± 1,247 | 0.24 ± 0.08 | 0.26 ± 0.14 [0.14–0.59] | 0.0 | 2.0 ± 1.0 / 2.0 | 0.0 / 1.0 | 0 % |
| gated | Learned-2L (pretrained) | TP | 52.0 ± 1.0 | 152,493 ± 2,206 | 243,227 ± 556 | 0.63 ± 0.01 | 0.75 ± 0.02 [0.51–1.04] | 0.0 | 4.3 ± 0.6 / 5.0 | 1.7 ± 0.6 / 2.0 | 94 ± 2 % |
| gated | Learned-2L (pretrained) | FN | 13.0 ± 1.0 | 587 ± 143 | 3,583 ± 556 | 0.16 ± 0.03 | 0.14 ± 0.02 [0.07–0.23] | 0.0 | 1.8 ± 0.3 / 2.5 ± 0.5 | 0.0 / 1.0 | 0 % |

**Lead V2, ≥ +0.1 mV · 10 min** (30 episodes)

| condition | estimator | outcome | episodes | Σ est time past (s) | Σ ref time past (s) | pooled ratio | median ratio [IQR] | ref = 0 | median runs est / ref | median alarm-capable runs est / ref | share with ≥ 1 alarm-capable est run |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| baseline | Fiducial | TP | 7 | 64,580 | 102,960 | 0.63 | 0.83 [0.65–0.86] | 0 | 55.0 / 10.0 | 2.0 / 2.0 | 100 % |
| baseline | Fiducial | FN | 23 | 18,120 | 187,080 | 0.10 | 0.07 [0.01–0.19] | 0 | 11.0 / 7.0 | 0.0 / 2.0 | 0 % |
| baseline | Learned-1L (pretrained) | TP | 18.7 ± 1.2 | 217,940 ± 8,424 | 223,790 ± 3,966 | 0.97 ± 0.02 | 1.05 ± 0.01 [0.96–1.12] | 0.0 | 11.5 ± 1.5 / 8.5 | 1.8 ± 0.3 / 2.0 | 95 ± 0 % |
| baseline | Learned-1L (pretrained) | FN | 11.3 ± 1.2 | 10,320 ± 2,775 | 66,250 ± 3,966 | 0.16 ± 0.04 | 0.14 ± 0.07 [0.04–0.34] | 0.0 | 21.5 ± 3.8 / 9.0 ± 0.9 | 0.0 / 2.0 | 0 % |
| baseline | Learned-2L (pretrained) | TP | 19.3 ± 0.6 | 188,890 ± 9,910 | 217,733 ± 22,405 | 0.87 ± 0.06 | 1.01 ± 0.02 [0.97–1.12] | 0.0 | 18.7 ± 5.8 / 10.0 | 2.0 / 2.0 | 98 ± 3 % |
| baseline | Learned-2L (pretrained) | FN | 10.7 ± 0.6 | 15,700 ± 3,677 | 72,307 ± 22,405 | 0.24 ± 0.14 | 0.29 ± 0.18 [0.17–0.49] | 0.0 | 25.5 ± 16.6 / 6.0 ± 1.0 | 0.0 / 2.0 | 0 % |
| gated | Fiducial | TP | 6 | 40,670 | 79,000 | 0.51 | 0.65 [0.56–0.69] | 0 | 28.0 / 11.5 | 1.0 / 2.0 | 100 % |
| gated | Fiducial | FN | 24 | 28,500 | 211,040 | 0.14 | 0.07 [0.03–0.19] | 0 | 14.5 / 7.0 | 0.0 / 2.0 | 0 % |
| gated | Learned-1L (pretrained) | TP | 18.0 | 176,780 ± 2,463 | 202,970 | 0.87 ± 0.01 | 0.79 ± 0.02 [0.70–0.95] | 0.0 | 6.3 ± 2.3 / 8.5 | 1.8 ± 0.3 / 2.0 | 91 ± 3 % |
| gated | Learned-1L (pretrained) | FN | 12.0 | 11,330 ± 4,898 | 87,070 | 0.13 ± 0.06 | 0.09 ± 0.03 [0.05–0.24] | 0.0 | 19.2 ± 2.9 / 7.5 | 0.0 / 2.0 | 0 % |
| gated | Learned-2L (pretrained) | TP | 18.7 ± 2.1 | 146,710 ± 10,063 | 209,823 ± 31,455 | 0.71 ± 0.06 | 0.75 ± 0.02 [0.60–0.90] | 0.0 | 15.5 ± 8.2 / 11.0 ± 1.0 | 1.5 ± 0.5 / 2.0 | 86 ± 9 % |
| gated | Learned-2L (pretrained) | FN | 11.3 ± 2.1 | 18,173 ± 3,197 | 80,217 ± 31,455 | 0.25 ± 0.09 | 0.24 ± 0.15 [0.12–0.43] | 0.0 | 20.2 ± 2.5 / 5.7 ± 1.5 | 0.0 / 2.0 | 0 % |

Text line, lead II ≥ +0.2 mV · 1 min episodes (1). Per episode: reference time past / longest run / alarm-capable runs; then each estimator (baseline; gated in brackets) time past, longest run, alarm-capable runs, outcome (learned: mean ± SD; outcome TP in n of 3 seeds):

- s20201 (onset 57093 s, 3508 s to end): reference 3410 s / 1180 s / 7; Fiducial 0 s, 0 s, 0, FN (0 s, 0 s, 0, FN); Learned-1L (pretrained) 0 s, 0 s, 0.0, TP 3/3 (0 s, 0 s, 0.0, TP 3/3); Learned-2L (pretrained) 0 s, 0 s, 0.0, TP 3/3 (0 s, 0 s, 0.0, TP 3/3).

Text line, lead V2 ≥ +0.2 mV · 1 min episodes (2). Per episode: reference time past / longest run / alarm-capable runs; then each estimator (baseline; gated in brackets) time past, longest run, alarm-capable runs, outcome (learned: mean ± SD; outcome TP in n of 3 seeds):

- s20141 (onset 192 s, 33918 s to end): reference 18070 s / 1330 s / 53; Fiducial 50 s, 10 s, 0, TP (90 s, 10 s, 0, TP); Learned-1L (pretrained) 0 s, 0 s, 0.0, TP 3/3 (0 s, 0 s, 0.0, TP 3/3); Learned-2L (pretrained) 0 s, 0 s, 0.0, TP 3/3 (0 s, 0 s, 0.0, TP 3/3).
- s20141 (onset 72800 s, 5651 s to end): reference 2600 s / 1310 s / 12; Fiducial 0 s, 0 s, 0, FN (10 s, 0 s, 0, FN); Learned-1L (pretrained) 0 s, 0 s, 0.0, TP 3/3 (0 s, 0 s, 0.0, TP 3/3); Learned-2L (pretrained) 0 s, 0 s, 0.0, TP 3/3 (0 s, 0 s, 0.0, TP 3/3).

Text line, lead II ≥ +0.1 mV · 10 min episodes (3). Per episode: reference time past / longest run / alarm-capable runs; then each estimator (baseline; gated in brackets) time past, longest run, alarm-capable runs, outcome (learned: mean ± SD; outcome TP in n of 3 seeds):

- s20141 (onset 49268 s, 7388 s to end): reference 1850 s / 950 s / 1; Fiducial 80 s, 0 s, 0, FN (80 s, 0 s, 0, FN); Learned-1L (pretrained) 0 s, 0 s, 0.0, TP 0/3 (0 s, 0 s, 0.0, TP 0/3); Learned-2L (pretrained) 0 s, 0 s, 0.0, TP 0/3 (0 s, 0 s, 0.0, TP 0/3).
- s20201 (onset 42765 s, 1973 s to end): reference 1920 s / 1910 s / 1; Fiducial 0 s, 0 s, 0, FN (0 s, 0 s, 0, FN); Learned-1L (pretrained) 1,863 ± 47 s, 1,660 ± 218 s, 1.0, TP 3/3 (1,450 ± 26 s, 1,217 ± 58 s, 1.0, TP 3/3); Learned-2L (pretrained) 1,883 ± 6 s, 1,790 s, 1.0, TP 3/3 (1,480 s, 1,470 s, 1.0, TP 3/3).
- s20201 (onset 44883 s, 11308 s to end): reference 8840 s / 4790 s / 3; Fiducial 50 s, 0 s, 0, TP (40 s, 0 s, 0, FN); Learned-1L (pretrained) 8,543 ± 150 s, 1,350 s, 5.3 ± 0.6, TP 3/3 (7,067 ± 127 s, 1,787 ± 400 s, 4.3 ± 0.6, TP 3/3); Learned-2L (pretrained) 8,633 ± 35 s, 1,897 ± 473 s, 5.3 ± 0.6, TP 3/3 (7,127 ± 23 s, 2,790 s, 3.7 ± 0.6, TP 3/3).
<!-- /t15_episodes_inside -->

<!-- t15_outside_runs -->
## T15 §5.5. Outside gold-standard episodes: runs past each threshold

Generated 2026-12-12 22:46:45 by `src/scripts/final/fin_step7_t15_promote.py` (VM) from `docs/reports/2026-12-12_t15_window_sets.md` at commit `8d28d28` (tables by `src/scripts/final/fin_step7_t15_report.py` from `Tasks/final/runs/step7_t15/` partE_summary_all.csv, partE_runs_all.csv, partE_runs_reference.csv, partE_fp_crosstab.csv, partD_episodes_all.csv (footnote); every number checked by the writing chat 2026-12-12). Driver checks, independent check: `Tasks/final/runs/step7_t15/CHECKS.txt`, `INDEPENDENT_CHECKS.txt` (all pass).

Definitions: `docs/analysis_definitions_2026-12-12.md` (confirmed by Youss 2026-12-12). Set A windows (labelled 10 s grid windows, reference = median `.16a` `ee` of the window's beats); excluded record–lead pairs not scored; 15 records. Learned: mean ± SD (ddof 1) over S1–S3; Fiducial one run.

Runs over each record–lead's full series (estimate: its FSM input windows, gated with its own FSM gate; reference: the labelled windows), then classified by span: touching if [first window centre, last window centre] overlaps an episode of the same lead ([onset_breach_s, end_actual_s]), else outside. Columns describe the outside runs only; touching runs are counted in the last column (they belong to T15d). Run length = 10 s × (windows − 1); time past = 10 s × windows. Alarm-capable: ≥ 7 windows (≤ −0.1, ≥ +0.2), ≥ 61 (≥ +0.1). Ref share past = share of the run's labelled windows whose reference meets the threshold (median over the estimate's outside alarm-capable runs; as T11f). The reference rows use the baseline labels and are the same in both conditions. Learned: mean ± SD over S1–S3.

| lead | threshold | condition | series | outside runs | outside alarm-capable runs | time past (s) | median run length (s) | max run length (s) | median ref share past in alarm-capable runs | touching runs |
|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|
| II | ≤ −0.1 mV | both | reference | 521 | 16 | 12,200 | 10 | 140 | – | 736 |
| | | baseline | Fiducial | 1,435 | 134 | 44,430 | 0 | 1,330 | 0.00 | 799 |
| | | baseline | Learned-1L (pretrained) | 1,501.7 ± 60.6 | 87.0 ± 18.7 | 38,817 ± 1,708 | 0 | 1,830 ± 357 | 0.17 ± 0.05 | 1,731.3 ± 263.7 |
| | | baseline | Learned-2L (pretrained) | 1,386.7 ± 105.1 | 139.3 ± 65.5 | 46,500 ± 12,221 | 7 ± 6 | 2,700 ± 89 | 0.12 ± 0.05 | 1,554.7 ± 173.9 |
| | | gated | Fiducial | 1,023 | 97 | 31,790 | 0 | 1,160 | 0.00 | 594 |
| | | gated | Learned-1L (pretrained) | 1,012.7 ± 38.0 | 60.3 ± 14.0 | 27,073 ± 1,001 | 0 | 1,603 ± 619 | 0.13 ± 0.04 | 1,259.3 ± 201.5 |
| | | gated | Learned-2L (pretrained) | 876.7 ± 94.0 | 86.0 ± 31.4 | 29,063 ± 7,235 | 3 ± 6 | 2,293 ± 78 | 0.10 ± 0.05 | 1,151.3 ± 138.6 |
| II | ≥ +0.1 mV | both | reference | 291 | 0 | 9,900 | 10 | 270 | – | 44 |
| | | baseline | Fiducial | 138 | 0 | 1,680 | 0 | 40 | – | 31 |
| | | baseline | Learned-1L (pretrained) | 270.0 ± 69.5 | 3.7 ± 0.6 | 12,357 ± 3,199 | 0 | 1,373 ± 98 | 0.00 | 47.0 ± 21.9 |
| | | baseline | Learned-2L (pretrained) | 23.0 ± 20.2 | 0.0 | 533 ± 353 | 0 | 210 | – | 29.0 ± 3.6 |
| | | gated | Fiducial | 111 | 0 | 1,290 | 0 | 40 | – | 29 |
| | | gated | Learned-1L (pretrained) | 218.0 ± 60.9 | 3.7 ± 1.5 | 10,210 ± 2,600 | 3 ± 6 | 1,227 ± 110 | 0.00 ± 0.00 | 31.7 ± 20.1 |
| | | gated | Learned-2L (pretrained) | 19.7 ± 18.0 | 0.0 | 257 ± 273 | 0 | 20 ± 26 | – | 15.3 ± 4.2 |
| II | ≥ +0.2 mV | both | reference | 0 | 0 | 0 | – | – | – | 19 |
| | | baseline | Fiducial | 7 | 0 | 70 | 0 | 0 | – | 0 |
| | | baseline | Learned-1L (pretrained) | 3.7 ± 3.1 | 0.0 | 37 ± 31 | 0 | 0 | – | 0.0 |
| | | baseline | Learned-2L (pretrained) | 0.0 | 0.0 | 0 | – | – | – | 0.0 |
| | | gated | Fiducial | 4 | 0 | 40 | 0 | 0 | – | 1 |
| | | gated | Learned-1L (pretrained) | 3.3 ± 2.5 | 0.0 | 33 ± 25 | 0 | 0 | – | 0.0 |
| | | gated | Learned-2L (pretrained) | 0.0 | 0.0 | 0 | – | – | – | 0.0 |
| V2 | ≤ −0.1 mV | both | reference | 2 | 0 | 20 | 0 | 0 | – | 1 |
| | | baseline | Fiducial | 189 | 5 | 3,270 | 0 | 180 | 0.00 | 38 |
| | | baseline | Learned-1L (pretrained) | 3.3 ± 2.1 | 0.0 | 33 ± 21 | 0 | 0 | – | 0.0 |
| | | baseline | Learned-2L (pretrained) | 0.0 | 0.0 | 0 | – | – | – | 0.0 |
| | | gated | Fiducial¹ | 93 | 3 | 1,610 | 0 | 160 | 0.00 | 20 |
| | | gated | Learned-1L (pretrained) | 1.7 ± 0.6 | 0.0 | 17 ± 6 | 0 | 0 | – | 0.0 |
| | | gated | Learned-2L (pretrained) | 0.0 | 0.0 | 0 | – | – | – | 0.0 |
| V2 | ≥ +0.1 mV | both | reference | 887 | 7 | 50,630 | 10 | 1,030 | – | 556 |
| | | baseline | Fiducial | 532 | 0 | 15,660 | 0 | 540 | – | 2,041 |
| | | baseline | Learned-1L (pretrained) | 2,417.3 ± 173.9 | 53.3 ± 2.3 | 191,927 ± 12,883 | 10 | 7,020 ± 672 | 0.09 ± 0.02 | 2,176.3 ± 335.3 |
| | | baseline | Learned-2L (pretrained) | 2,396.3 ± 626.4 | 41.3 ± 13.1 | 157,427 ± 5,696 | 10 | 4,317 ± 1,631 | 0.13 ± 0.10 | 2,509.3 ± 303.7 |
| | | gated | Fiducial | 276 | 0 | 8,630 | 0 | 410 | – | 1,757 |
| | | gated | Learned-1L (pretrained) | 1,670.3 ± 125.1 | 37.7 ± 2.1 | 128,690 ± 8,504 | 7 ± 6 | 4,227 ± 944 | 0.10 ± 0.03 | 1,924.0 ± 298.7 |
| | | gated | Learned-2L (pretrained) | 1,733.3 ± 434.5 | 29.7 ± 13.0 | 107,260 ± 3,483 | 10 | 3,223 ± 1,082 | 0.18 ± 0.12 | 2,195.0 ± 249.4 |
| V2 | ≥ +0.2 mV | both | reference | 5 | 0 | 150 | 20 | 40 | – | 236 |
| | | baseline | Fiducial | 11 | 0 | 120 | 0 | 10 | – | 13 |
| | | baseline | Learned-1L (pretrained) | 110.7 ± 12.9 | 2.0 | 1,967 ± 283 | 0 | 110 | 0.00 | 475.3 ± 53.0 |
| | | baseline | Learned-2L (pretrained) | 9.3 ± 4.2 | 0.0 | 137 ± 76 | 0 | 17 ± 6 | – | 0.0 |
| | | gated | Fiducial | 3 | 0 | 30 | 0 | 0 | – | 23 |
| | | gated | Learned-1L (pretrained) | 37.0 ± 5.6 | 0.0 | 570 ± 161 | 0 | 40 ± 17 | – | 374.0 ± 35.8 |
| | | gated | Learned-2L (pretrained) | 0.7 ± 0.6 | 0.0 | 7 ± 6 | 0 (2 seeds) | 0 (2 seeds) | – | 0.3 ± 0.6 |

¹ Gated Fiducial, s20141 V2: one false-positive alarm (≤ −0.1 mV · 1 min, 34,170–34,930 s) comes from a run counted under touching runs, not outside. The 19-window run (window centres 34,105–34,425 s) touches the ≥ +0.2 mV · 1 min episode that ends at 34,109.8 s; the alarm starts after the episode end, once the warm-up completes, so the scorer counts it as a false positive. The span rule is kept (Youss 2026-12-12).

Span rule vs window rule (touching if any counted window's centre is inside an episode): the two disagree on 0 of 96,676 estimate runs (all conditions, estimators and seeds) and 0 of 3,298 reference runs.

Alarm-capable run counts are not alarm counts: several runs can fall into one alarm (for example Learned-2L lead II ≤ −0.1 mV, baseline: 139.3 ± 65.5 outside alarm-capable runs against 21.3 ± 1.5 false-positive alarms per seed, T11 part 2b). The one-to-one result is only that every false-positive alarm contains such a run (T15e-x).

#### T15e-x. False-positive alarms against the outside alarm-capable runs of their criterion

FP alarms: T11 part 2b (estimators) and the reference-window benchmark's alarms (`step7_extra/ceiling_alarms_baseline.csv`, FP by the scorer's matcher). An alarm contains a run when the run's window span ([first centre − 5 s, last centre + 5 s]) overlaps the alarm span [onset_actual_s, end_actual_s], boundaries included, in the same record, lead and criterion threshold (combined criteria: ≥ +0.1). Boundaries are included because the alarm onset is the anchor of the window that completes the warm-up, and Fiducial anchors lie on the window's end edge. Counts pooled over seeds.

| condition | series | FP alarms | with an outside alarm-capable run | with only a touching alarm-capable run | with no alarm-capable run |
|---|---|--:|--:|--:|--:|
| baseline | Fiducial | 26 | 26 | 0 | 0 |
| baseline | Learned-1L (pretrained) (3 seeds pooled) | 113 | 113 | 0 | 0 |
| baseline | Learned-2L (pretrained) (3 seeds pooled) | 89 | 89 | 0 | 0 |
| gated | Fiducial | 21 | 20 | 1 | 0 |
| gated | Learned-1L (pretrained) (3 seeds pooled) | 72 | 72 | 0 | 0 |
| gated | Learned-2L (pretrained) (3 seeds pooled) | 60 | 60 | 0 | 0 |
| baseline | reference | 9 | 9 | 0 | 0 |
<!-- /t15_outside_runs -->

<!-- t15_ref_distribution -->
## T15 §5.5. Reference values inside vs outside episodes (baseline)

Generated 2026-12-12 22:46:45 by `src/scripts/final/fin_step7_t15_promote.py` (VM) from `docs/reports/2026-12-12_t15_window_sets.md` at commit `8d28d28` (tables by `src/scripts/final/fin_step7_t15_report.py` from `Tasks/final/runs/step7_t15/` partG_n_per_set.csv; histogram docs/figdata/ref_hist_inside_outside.csv; every number checked by the writing chat 2026-12-12). Driver checks, independent check: `Tasks/final/runs/step7_t15/CHECKS.txt`, `INDEPENDENT_CHECKS.txt` (all pass).

Definitions: `docs/analysis_definitions_2026-12-12.md` (confirmed by Youss 2026-12-12). Set A windows (labelled 10 s grid windows, reference = median `.16a` `ee` of the window's beats); excluded record–lead pairs not scored; 15 records. Learned: mean ± SD (ddof 1) over S1–S3; Fiducial one run.

All labelled set A windows (the reference does not depend on the estimator). Histogram (0.01 mV bins, left edge, −0.60 to +0.89 mV; values outside the range in the end bins): `docs/figdata/ref_hist_inside_outside.csv` (= `Tasks/final/runs/step7_t15/partG_ref_hist_inside_outside.csv`).

| lead | set | n inside | n outside | n total | share inside (%) |
|---|---|--:|--:|--:|--:|
| II | all | 33,382 | 77,401 | 110,783 | 30.1 |
| II | ≤ −0.1 (past) | 24,684 | 1,257 | 25,941 | 95.2 |
| II | > −0.1 (not past) | 8,698 | 76,144 | 84,842 | 10.3 |
| II | ≥ +0.2 | 1,005 | 0 | 1,005 | 100.0 |
| V2 | all | 39,132 | 55,343 | 94,475 | 41.4 |
| V2 | ≥ +0.1 (past) | 32,918 | 5,323 | 38,241 | 86.1 |
| V2 | < +0.1 (not past) | 6,214 | 50,020 | 56,234 | 11.1 |
| V2 | ≥ +0.2 | 2,562 | 20 | 2,582 | 99.2 |
<!-- /t15_ref_distribution -->

<!-- t15_t10d_fiducial -->
## T15 H.1. T10d with Fiducial added: SQI threshold sweep (rodrigues2021 gate)

Generated 2026-12-12 22:46:45 by `src/scripts/final/fin_step7_t15_promote.py` (VM) from `docs/reports/2026-12-12_t15_window_sets.md` at commit `8d28d28` (tables by `src/scripts/final/fin_step7_t15_report.py` from `Tasks/final/runs/step7_t15/` Tasks/final/runs/step7_t10/T10_A4b_sweep.csv (learned, S1); Tasks/final/runs/step7_t14/T14_fiducial_sweep.csv (Fiducial); every number checked by the writing chat 2026-12-12). Driver checks, independent check: `Tasks/final/runs/step7_t15/CHECKS.txt`, `INDEPENDENT_CHECKS.txt` (all pass).

Definitions: `docs/analysis_definitions_2026-12-12.md` (confirmed by Youss 2026-12-12). Set A windows (labelled 10 s grid windows, reference = median `.16a` `ee` of the window's beats); excluded record–lead pairs not scored; 15 records. Learned: mean ± SD (ddof 1) over S1–S3; Fiducial one run.

Every 5 dB from −20 to +25 plus 6 (main), 8 and 9 dB (the existing T10d shows −20 to +20 and 6 dB; +25, 8 and 9 dB are added here). Learned rows: `step7_t10/T10_A4b_sweep.csv` (S1, as T10d); Fiducial rows: `step7_t14/T14_fiducial_sweep.csv` (= the Fiducial rows of `docs/figdata/sqi_sweep.csv`). Kept %: share of the labelled windows the gate keeps; learned rows at the learned grid anchor (sqi_grid), Fiducial rows with its own gate at the NeuroKit anchor (sqi_nk), so the two kept % columns are not computed on the same anchors (the gate decisions differ on 7 of 238,490 NeuroKit windows, T15 CHECKS). Fiducial gated MAE was never computed: –. Expected values confirmed (TP/FP/FN, F1): 6 dB 66/21/35, 0.702; 8 dB 71/13/30, 0.768; 10 dB 66/5/35, 0.767.

| threshold (dB) | estimator | TP | FP | FN | F1 | II kept % | II MAE (mV) | V2 kept % | V2 MAE (mV) |
|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|
| -20 | Learned-1L (pretrained), S1 | 74 | 49 | 27 | 0.661 | 100.0 | 0.0352 | 100.0 | 0.0355 |
| -20 | Learned-2L (pretrained), S1 | 75 | 86 | 26 | 0.573 | 100.0 | 0.0368 | 100.0 | 0.0315 |
| -20 | Fiducial | 67 | 51 | 34 | 0.612 | 100.0 | – | 100.0 | – |
| -15 | Learned-1L (pretrained), S1 | 74 | 49 | 27 | 0.661 | 100.0 | 0.0351 | 99.9 | 0.0355 |
| -15 | Learned-2L (pretrained), S1 | 75 | 86 | 26 | 0.573 | 100.0 | 0.0368 | 99.9 | 0.0314 |
| -15 | Fiducial | 67 | 51 | 34 | 0.612 | 100.0 | – | 99.9 | – |
| -10 | Learned-1L (pretrained), S1 | 74 | 45 | 27 | 0.673 | 98.5 | 0.0344 | 99.9 | 0.0355 |
| -10 | Learned-2L (pretrained), S1 | 75 | 84 | 26 | 0.577 | 98.5 | 0.0361 | 99.9 | 0.0314 |
| -10 | Fiducial | 67 | 49 | 34 | 0.618 | 98.5 | – | 99.9 | – |
| -5 | Learned-1L (pretrained), S1 | 74 | 39 | 27 | 0.692 | 91.7 | 0.0318 | 99.4 | 0.0355 |
| -5 | Learned-2L (pretrained), S1 | 75 | 61 | 26 | 0.633 | 91.7 | 0.0339 | 99.4 | 0.0314 |
| -5 | Fiducial | 68 | 29 | 33 | 0.687 | 91.7 | – | 99.4 | – |
| +0 | Learned-1L (pretrained), S1 | 76 | 35 | 25 | 0.717 | 86.2 | 0.0298 | 96.9 | 0.0353 |
| +0 | Learned-2L (pretrained), S1 | 75 | 41 | 26 | 0.691 | 86.2 | 0.0319 | 96.9 | 0.0312 |
| +0 | Fiducial | 66 | 24 | 35 | 0.691 | 86.2 | – | 96.9 | – |
| +5 | Learned-1L (pretrained), S1 | 77 | 29 | 24 | 0.744 | 81.7 | 0.0290 | 82.5 | 0.0360 |
| +5 | Learned-2L (pretrained), S1 | 76 | 25 | 25 | 0.752 | 81.7 | 0.0311 | 82.5 | 0.0314 |
| +5 | Fiducial | 67 | 22 | 34 | 0.705 | 81.7 | – | 82.5 | – |
| +6 (main) | Learned-1L (pretrained), S1 | 78 | 29 | 23 | 0.750 | 78.3 | 0.0291 | 77.0 | 0.0360 |
| +6 (main) | Learned-2L (pretrained), S1 | 75 | 22 | 26 | 0.758 | 78.3 | 0.0311 | 77.0 | 0.0314 |
| +6 (main) | Fiducial | 66 | 21 | 35 | 0.702 | 78.3 | – | 77.0 | – |
| +8 | Learned-1L (pretrained), S1 | 71 | 18 | 30 | 0.747 | 62.8 | 0.0272 | 64.1 | 0.0357 |
| +8 | Learned-2L (pretrained), S1 | 73 | 15 | 28 | 0.772 | 62.8 | 0.0275 | 64.1 | 0.0311 |
| +8 | Fiducial | 71 | 13 | 30 | 0.768 | 62.8 | – | 64.1 | – |
| +9 | Learned-1L (pretrained), S1 | 69 | 15 | 32 | 0.746 | 52.8 | 0.0274 | 57.1 | 0.0355 |
| +9 | Learned-2L (pretrained), S1 | 73 | 14 | 28 | 0.777 | 52.8 | 0.0269 | 57.1 | 0.0307 |
| +9 | Fiducial | 68 | 11 | 33 | 0.756 | 52.8 | – | 57.1 | – |
| +10 | Learned-1L (pretrained), S1 | 66 | 10 | 35 | 0.746 | 41.9 | 0.0278 | 49.6 | 0.0355 |
| +10 | Learned-2L (pretrained), S1 | 68 | 10 | 33 | 0.760 | 41.9 | 0.0265 | 49.6 | 0.0305 |
| +10 | Fiducial | 66 | 5 | 35 | 0.767 | 41.9 | – | 49.6 | – |
| +15 | Learned-1L (pretrained), S1 | 45 | 1 | 56 | 0.612 | 10.9 | 0.0237 | 12.6 | 0.0326 |
| +15 | Learned-2L (pretrained), S1 | 43 | 1 | 58 | 0.593 | 10.9 | 0.0247 | 12.6 | 0.0298 |
| +15 | Fiducial | 33 | 3 | 68 | 0.482 | 10.9 | – | 12.6 | – |
| +20 | Learned-1L (pretrained), S1 | 3 | 0 | 98 | 0.058 | 2.5 | 0.0160 | 0.1 | 0.0275 |
| +20 | Learned-2L (pretrained), S1 | 7 | 0 | 94 | 0.130 | 2.5 | 0.0253 | 0.1 | 0.0398 |
| +20 | Fiducial | 4 | 0 | 97 | 0.076 | 2.5 | – | 0.1 | – |
| +25 | Learned-1L (pretrained), S1 | 0 | 0 | 101 | 0.000 | 0.0 | – | 0.0 | – |
| +25 | Learned-2L (pretrained), S1 | 0 | 0 | 101 | 0.000 | 0.0 | – | 0.0 | – |
| +25 | Fiducial | 0 | 0 | 101 | 0.000 | 0.0 | – | 0.0 | – |
<!-- /t15_t10d_fiducial -->

<!-- t15_near_mean_error -->
## T15 H.2. Near-threshold mean error by label distance (baseline)

Generated 2026-12-12 22:46:45 by `src/scripts/final/fin_step7_t15_promote.py` (VM) from `docs/reports/2026-12-12_t15_window_sets.md` at commit `8d28d28` (tables by `src/scripts/final/fin_step7_t15_report.py` from `Tasks/final/runs/step7_t15/` Tasks/final/runs/step7_t11/part1_near_all.csv (clean); every number checked by the writing chat 2026-12-12). Driver checks, independent check: `Tasks/final/runs/step7_t15/CHECKS.txt`, `INDEPENDENT_CHECKS.txt` (all pass).

Definitions: `docs/analysis_definitions_2026-12-12.md` (confirmed by Youss 2026-12-12). Set A windows (labelled 10 s grid windows, reference = median `.16a` `ee` of the window's beats); excluded record–lead pairs not scored; 15 records. Learned: mean ± SD (ddof 1) over S1–S3; Fiducial one run.

New block (the t14 block stays unchanged). Source `step7_t11/part1_near_all.csv`, condition clean (= T11c baseline). Mean error = estimate − label (mV), on the windows of each bin with a value; n as in `t14_near_threshold` (a). As in T11c: for ≥ conditions a positive error moves the estimate toward meeting the threshold; for ≤ −0.1 a negative error does. Learned: mean ± SD over S1–S3.

| criterion | side | label distance (mV) | n (learned) | n (Fiducial) | Learned-1L (pretrained): mean error | Learned-2L (pretrained): mean error | Fiducial: mean error |
|---|---|---|--:|--:|--:|--:|--:|
| lead II, ≤ −0.1 mV | past | 0–0.025 | 7,790 | 6,789 | 0.0054 ± 0.0008 | 0.0087 ± 0.0022 | -0.0416 |
| lead II, ≤ −0.1 mV | past | 0.025–0.05 | 5,859 | 5,366 | 0.0209 ± 0.0051 | 0.0222 ± 0.0015 | -0.0416 |
| lead II, ≤ −0.1 mV | past | ≥ 0.05 | 12,292 | 8,946 | 0.0780 ± 0.0055 | 0.0873 ± 0.0020 | -0.0264 |
| lead II, ≤ −0.1 mV | not past | 0–0.025 | 11,411 | 9,639 | -0.0023 ± 0.0021 | -0.0019 ± 0.0034 | -0.0326 |
| lead II, ≤ −0.1 mV | not past | 0.025–0.05 | 11,212 | 9,203 | -0.0070 ± 0.0011 | -0.0092 ± 0.0044 | -0.0325 |
| lead II, ≤ −0.1 mV | not past | ≥ 0.05 | 62,219 | 49,429 | -0.0104 ± 0.0005 | -0.0149 ± 0.0030 | -0.0284 |
| lead V2, ≥ +0.1 mV | past | 0–0.025 | 17,211 | 13,568 | 0.0033 ± 0.0022 | -0.0060 ± 0.0015 | -0.0444 |
| lead V2, ≥ +0.1 mV | past | 0.025–0.05 | 10,637 | 8,394 | -0.0183 ± 0.0017 | -0.0272 ± 0.0020 | -0.0483 |
| lead V2, ≥ +0.1 mV | past | ≥ 0.05 | 10,393 | 7,895 | -0.0589 ± 0.0016 | -0.0584 ± 0.0020 | -0.0817 |
| lead V2, ≥ +0.1 mV | not past | 0–0.025 | 21,030 | 16,227 | 0.0175 ± 0.0005 | 0.0098 ± 0.0008 | -0.0351 |
| lead V2, ≥ +0.1 mV | not past | 0.025–0.05 | 16,659 | 10,908 | 0.0219 ± 0.0012 | 0.0171 ± 0.0019 | -0.0373 |
| lead V2, ≥ +0.1 mV | not past | ≥ 0.05 | 18,545 | 13,891 | 0.0403 ± 0.0013 | 0.0376 ± 0.0034 | -0.0224 |
<!-- /t15_near_mean_error -->
