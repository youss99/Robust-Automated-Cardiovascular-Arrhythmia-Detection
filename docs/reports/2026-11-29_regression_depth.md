# T12. Regression depth: scatter, per record, inside vs outside episodes, missed-episode depth

2026-11-29, VM. Descriptive analysis, not part of `RESULTS_FINAL.md`. No retraining, no inference and no FSM re-run. The inputs are the stored step-6 predictions, the step-5 NeuroKit values and gate table, the oracle window labels and the tier-1 alarm files. They are read through `fin_step7_t11.py` and `fin_step7_tier1.py` (imported, unchanged), so windows, labels, anchors, the gate and the episode outcomes are those of T1, T3, T4, T5c and T11.

- Driver: `src/scripts/final/fin_step7_t12.py`
- Tables: `src/scripts/final/fin_step7_t12_report.py`
- Independent check: `src/scripts/final/check_t12_independent.py`
- Outputs: `Tasks/final/runs/step7_t12/`
  - one CSV per part per pipeline and seed, plus `*_all.csv`;
  - `partA_scatter_quicklook.png`;
  - `partD1_episode_depth.csv` (one row per episode);
  - `partD3_fp_longer_3600s.csv`;
  - `CHECKS.txt` and `INDEPENDENT_CHECKS.txt`.

Setup:
- **Pipelines:** Fiducial, Learned-1L (pretrained), Learned-2L (pretrained). Learned values are computed per training seed (S1–S3) and shown as mean ± SD (ddof 1). When all three seeds give the same value, a single number is shown.
- **Windows:** set A, excluded record–lead pairs not scored, 15 records, 26 evaluated record–lead pairs (II 14, V2 12).
- **Conditions:** baseline unless stated. Gated = artifact estimates (noise seed 42) against the baseline labels, on the windows the 6 dB rodrigues2021 gate keeps at the learned grid anchor (as T4/T7).
- **Undefined slope or r:** none occurred. No pair has a reference or estimate without spread. The reference SD per pair is in T12c.

## Observations

These are descriptive only and hand-written. Each number is taken from the tables below. Baseline unless stated.

1. **Overall fit (T12a).**
   - **Lead II:** Fiducial follows the reference most closely in slope (0.935), but with an offset (intercept −0.034 mV) and the lowest r (0.851). The learned systems have slopes 0.702 ± 0.016 (1L) and 0.661 ± 0.011 (2L), intercepts near zero (−0.011, −0.014 mV) and r 0.928 and 0.931.
   - **Lead V2:** the learned slopes are 0.374 ± 0.012 and 0.389 ± 0.037, with positive intercepts (+0.065 and +0.058 mV). Their fit lines therefore cross the identity line at a reference of about 0.10 mV. Above it they read low; below it they read high (about +0.06 mV at a reference of 0). Fiducial: slope 0.670, intercept −0.011 mV.
   - **Outside the plotted range** (±0.6 mV): at most 35 windows per lead.
2. **Where the large deviations are (T12b).**
   - **Lead II:** three records hold 95.4 % of the |ref| ≥ 0.20 mV windows: s20221 69.8 %, s20131 14.2 %, s20201 11.4 %.
   - **Lead V2:** one record holds 92.6 % (s20141).
   - So the ≥ 0.20 mV band of T3 mostly describes s20221 lead II and s20141 V2.
     - **s20221 II:** the learned systems read closer to zero than the reference: bias +0.094 and +0.108 mV, slope 0.586 and 0.434. Fiducial: bias −0.009 mV, slope 1.053.
     - **s20141 V2:** bias −0.067 (1L), −0.048 (2L) and −0.092 (Fiducial) mV.
   - **No missed episodes:** all 5 s20221 II episodes are detected by every pipeline and seed (T12d), and every s20141 V2 episode by both learned systems.
3. **Per-pair errors (T12c).**
   - **Fiducial's largest errors are offsets on a few pairs:**
     - s20201 II: bias −0.207 mV, coverage 70.2 %;
     - s20111 II: −0.091 mV, coverage 22.4 %;
     - s20201 V2: −0.106 mV, r 0.053, coverage 22.0 %;
     - s20141 V2: −0.092 mV;
     - s20101 V2: −0.072 mV.
   - **The learned systems' largest V2 over-reads:**
     - s20051: bias +0.055 (1L) and +0.048 (2L) mV;
     - s20061: +0.045 and +0.042 mV;
     - s20211: +0.040 mV (1L only).
   - **Negative within-pair slopes:** Learned-1L has them on V2 s20051 (−0.049) and s20231 (−0.136), both with a reference SD of 0.024–0.026 mV.
4. **Inside vs outside gold-standard episodes (T12e).**
   - **Lead II, learned:** the error is concentrated inside episodes. MAE inside 0.048 and 0.051 mV, outside 0.020 and 0.019 mV. Shrinkage inside +0.039 and +0.044 mV, outside +0.003 and +0.005 mV.
   - **Lead V2, learned:** the two T3 patterns separate by region.
     - Inside episodes they under-read: bias −0.018 (1L) and −0.024 (2L) mV, shrinkage +0.018 and +0.024 mV.
     - Outside episodes they over-read: bias +0.026 and +0.021 mV, shrinkage −0.017 and −0.013 mV.
   - **Fiducial** reads low in both regions and on both leads (II −0.045 inside vs −0.025 mV outside; V2 −0.054 vs −0.033 mV).
   - **Gated:** the same pattern, within 0.002 mV of the baseline MAE inside and outside.
5. **Depth of missed episodes (T12f).**
   - **The gold-standard episodes are shallow** in the window labels. For lead II ≤ −0.1 mV, detected episodes have a median label only 0.008 mV past the threshold, and about 55 % of their windows lie within 0.025 mV of it.
   - **Missed episodes are shallower still:**
     - lead II ≤ −0.1 mV: median depth −0.006 (Fiducial), +0.001 (1L) and +0.000 (2L) mV;
     - V2 ≥ +0.1 mV: median depth 0.006 (1L) and 0.011 (2L) mV vs 0.026 mV for detected episodes;
     - V2 near-threshold share 0.65–0.74 in missed episodes vs 0.44–0.47 in detected ones;
     - Fiducial on V2: 0.021 mV missed vs 0.036 mV detected.
   - **Comparison with T11:** a median at or just inside the threshold is still compatible with the label run reaching the required duration (T11d). The episodes are past the threshold for part of their length, not throughout.
6. **Missed episodes by record (T12g).** For the learned systems they cluster in a few pairs:
   - **Lead II:**
     - s20131: 3.3 (1L) and 4.7 (2L) of 8 episodes. Two of them, missed by every learned seed, last 66 s and 103 s and lie just before a 58,244 s episode that is detected (`partD1_episodes_all.csv`).
     - s20101: 3.0 of 10 (1L).
     - s20111: 2.7 and 2.0 of 7.
     - s20211: 2 of 2.
   - **Lead V2:** s20111 4.7 and 3.3 of 5; s20231 3.0 of 4; s20011 2 of 2.
   - **Fiducial's 24 missed V2 episodes** are spread over all 8 V2 pairs that have episodes.
7. **False positives by record (T12h).**
   - **Learned V2 false positives are mostly one record without episodes:** s20061 V2 accounts for 8.0 of 10.3 (1L) and 6.7 of 8.3 (2L) baseline FP alarms, about 50,000 s each in total. Over those alarms the mean label is +0.047 to +0.092 mV and the mean estimate +0.103 to +0.127 mV (FP alarms > 3,600 s): labels just below +0.1 mV, estimates just above.
   - **Learned lead II false positives** are mostly in s20101 (12.3 and 7.0), s20061 (5.3 and 9.0) and s20241 (5.3 and 3.7).
   - **Fiducial's longest false positive** is s20201 II, 15,540 s: mean label −0.059 mV, mean estimate −0.229 mV. This is the offset in point 3.

**Limit:** the depth measures use the window labels (median of a window's beats), not the beat-level series the gold standard was built from (as in T11).

**Nothing in this analysis disagrees with the existing tables:**
- n, slope and r equal T1 for every seed;
- the per-pair sums equal T1 and T5c;
- inside + outside equal T1 and T4;
- the episode outcomes equal T11d and T5c;
- the FP rows equal the scorer's FP counts.

<!-- tables -->
## Tables

### T12a. Estimate vs reference: OLS fit (baseline)

Set A windows with a value, excluded pairs not scored, 15 records. OLS of estimate on reference (as T1), Pearson r. Fiducial: one run; learned: each seed and mean ± SD. Outside = windows with reference or estimate outside [−0.6, +0.6] mV (not in the 2D histogram). Histogram: `partA_hist2d_all.csv` (0.01 mV bins, non-empty bins only; Fiducial and S1); quick-look figure: `Tasks/final/runs/step7_t12/partA_scatter_quicklook.png`.

| lead | pipeline | n | slope S1 / S2 / S3 | slope | intercept (mV) | r | outside range |
|---|---|--:|---|---|---|---|--:|
| II | Fiducial | 89,372 | – | 0.935 | -0.0338 | 0.851 | 35 |
|  | Learned-1L (pretrained) | 110,783 | 0.721 / 0.690 / 0.696 | 0.702 ± 0.016 | -0.0107 ± 0.0005 | 0.928 ± 0.002 | 34 |
|  | Learned-2L (pretrained) | 110,783 | 0.651 / 0.673 / 0.657 | 0.661 ± 0.011 | -0.0140 ± 0.0028 | 0.931 ± 0.008 | 34 |
| V2 | Fiducial | 70,883 | – | 0.670 | -0.0110 | 0.663 | 7 |
|  | Learned-1L (pretrained) | 94,475 | 0.361 / 0.378 / 0.383 | 0.374 ± 0.012 | 0.0649 ± 0.0017 | 0.502 ± 0.006 | 1 |
|  | Learned-2L (pretrained) | 94,475 | 0.366 / 0.369 / 0.431 | 0.389 ± 0.037 | 0.0578 ± 0.0039 | 0.659 ± 0.027 | 1 |

### T12b. Per record–lead pair: reference and gold standard (baseline)

The 26 evaluated record–lead pairs. Reference = the window label (median expert ST of the window's beats); |ref| statistics over the labelled windows. Fiducial coverage = share of labelled windows with a Fiducial value (learned: 100 %).

| lead | record | labelled windows | \|ref\| median (mV) | \|ref\| p95 | \|ref\| max | n \|ref\| ≥ 0.10 | n \|ref\| ≥ 0.20 | GS episodes | Fiducial coverage % |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| II | s20011 | 8,229 | 0.097 | 0.170 | 0.357 | 3,906 | 154 | 4 | 72.0 |
| II | s20051 | 7,668 | 0.032 | 0.094 | 0.211 | 225 | 1 | 3 | 98.4 |
| II | s20061 | 8,166 | 0.022 | 0.096 | 0.218 | 351 | 1 | 6 | 97.3 |
| II | s20071 | 7,583 | 0.027 | 0.054 | 0.191 | 70 | 0 | 1 | 82.6 |
| II | s20081 | 8,205 | 0.094 | 0.160 | 0.265 | 3,732 | 35 | 5 | 88.8 |
| II | s20101 | 7,212 | 0.077 | 0.113 | 0.202 | 985 | 1 | 10 | 98.9 |
| II | s20111 | 7,979 | 0.043 | 0.125 | 0.318 | 768 | 53 | 7 | 22.4 |
| II | s20131 | 7,458 | 0.140 | 0.283 | 0.832 | 6,102 | 1,320 | 8 | 98.6 |
| II | s20141 | 7,839 | 0.081 | 0.109 | 0.223 | 1,073 | 2 | 1 | 88.2 |
| II | s20201 | 7,545 | 0.088 | 0.232 | 0.285 | 3,096 | 1,062 | 13 | 70.2 |
| II | s20211 | 8,292 | 0.042 | 0.087 | 0.192 | 121 | 0 | 2 | 98.9 |
| II | s20221 | 7,794 | 0.301 | 0.404 | 0.487 | 7,488 | 6,512 | 5 | 60.4 |
| II | s20231 | 8,409 | 0.020 | 0.141 | 0.365 | 492 | 187 | 2 | 99.0 |
| II | s20241 | 8,404 | 0.035 | 0.081 | 0.192 | 171 | 0 | 2 | 55.9 |
| V2 | s20011 | 8,229 | 0.060 | 0.104 | 0.240 | 577 | 4 | 2 | 95.8 |
| V2 | s20051 | 7,668 | 0.023 | 0.048 | 0.059 | 0 | 0 | 0 | 79.7 |
| V2 | s20061 | 8,166 | 0.071 | 0.103 | 0.130 | 636 | 0 | 0 | 98.0 |
| V2 | s20071 | 7,582 | 0.110 | 0.143 | 0.179 | 6,294 | 0 | 5 | 73.0 |
| V2 | s20091 | 8,096 | 0.092 | 0.131 | 0.229 | 2,332 | 7 | 3 | 98.9 |
| V2 | s20101 | 7,213 | 0.055 | 0.093 | 0.143 | 178 | 0 | 0 | 59.7 |
| V2 | s20111 | 7,979 | 0.085 | 0.124 | 0.202 | 1,935 | 1 | 5 | 62.5 |
| V2 | s20131 | 7,458 | 0.065 | 0.099 | 0.182 | 367 | 0 | 0 | 34.5 |
| V2 | s20141 | 7,839 | 0.175 | 0.234 | 0.288 | 7,271 | 2,393 | 3 | 91.2 |
| V2 | s20201 | 7,545 | 0.129 | 0.183 | 0.242 | 5,367 | 143 | 2 | 22.0 |
| V2 | s20211 | 8,292 | 0.119 | 0.175 | 0.675 | 5,905 | 34 | 8 | 84.8 |
| V2 | s20231 | 8,408 | 0.123 | 0.160 | 0.240 | 7,382 | 1 | 4 | 90.9 |

Share of all |ref| ≥ 0.20 mV windows by record (records with none omitted):

| lead | record | windows | share % |
|---|---|--:|--:|
| II | s20221 | 6,512 | 69.8 |
| II | s20131 | 1,320 | 14.2 |
| II | s20201 | 1,062 | 11.4 |
| II | s20231 | 187 | 2.0 |
| II | s20011 | 154 | 1.7 |
| II | s20111 | 53 | 0.6 |
| II | s20081 | 35 | 0.4 |
| II | s20141 | 2 | 0.0 |
| II | s20051 | 1 | 0.0 |
| II | s20061 | 1 | 0.0 |
| II | s20101 | 1 | 0.0 |
| V2 | s20141 | 2,393 | 92.6 |
| V2 | s20201 | 143 | 5.5 |
| V2 | s20211 | 34 | 1.3 |
| V2 | s20091 | 7 | 0.3 |
| V2 | s20011 | 4 | 0.2 |
| V2 | s20111 | 1 | 0.0 |
| V2 | s20231 | 1 | 0.0 |

Totals: II 9,328, V2 2,583 windows.

### T12c. Per record–lead pair: error (baseline)

Windows with a value. MAE and bias in mV. Slope = OLS of estimate on reference; r = Pearson. “undef.” = slope / r not defined (no spread in the reference or estimate, or n < 3); the reference SD is given so low-spread pairs can be judged. Learned: mean ± SD over S1–S3.

| lead | record | ref SD (mV) | Fiducial: MAE | bias | slope | r | Learned-1L (pretrained): MAE | bias | slope | r | Learned-2L (pretrained): MAE | bias | slope | r |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| II | s20011 | 0.038 | 0.0354 | -0.0305 | 1.334 | 0.746 | 0.0131 ± 0.0012 | -0.0053 ± 0.0049 | 1.108 ± 0.036 | 0.931 ± 0.001 | 0.0201 ± 0.0023 | 0.0126 ± 0.0053 | 1.097 ± 0.062 | 0.910 ± 0.004 |
| II | s20051 | 0.051 | 0.0269 | -0.0262 | 0.779 | 0.942 | 0.0343 ± 0.0044 | 0.0087 ± 0.0097 | 1.532 ± 0.018 | 0.932 ± 0.019 | 0.0236 ± 0.0049 | -0.0197 ± 0.0059 | 1.221 ± 0.055 | 0.956 ± 0.007 |
| II | s20061 | 0.035 | 0.0072 | -0.0053 | 1.100 | 0.969 | 0.0132 ± 0.0004 | 0.0022 ± 0.0033 | 1.315 ± 0.065 | 0.957 ± 0.006 | 0.0131 ± 0.0015 | -0.0062 ± 0.0033 | 1.324 ± 0.013 | 0.969 ± 0.003 |
| II | s20071 | 0.027 | 0.0089 | -0.0040 | 1.024 | 0.916 | 0.0085 ± 0.0020 | 0.0057 ± 0.0048 | 0.822 ± 0.012 | 0.953 ± 0.004 | 0.0077 ± 0.0009 | 0.0010 ± 0.0009 | 0.726 ± 0.073 | 0.922 ± 0.017 |
| II | s20081 | 0.049 | 0.0165 | -0.0141 | 1.063 | 0.932 | 0.0167 ± 0.0023 | 0.0128 ± 0.0031 | 0.920 ± 0.029 | 0.943 ± 0.010 | 0.0164 ± 0.0025 | 0.0118 ± 0.0041 | 0.821 ± 0.052 | 0.940 ± 0.010 |
| II | s20101 | 0.024 | 0.0108 | 0.0009 | 0.909 | 0.817 | 0.0308 ± 0.0006 | -0.0084 ± 0.0012 | 0.980 ± 0.017 | 0.528 ± 0.013 | 0.0249 ± 0.0071 | -0.0219 ± 0.0093 | 0.974 ± 0.007 | 0.772 ± 0.016 |
| II | s20111 | 0.060 | 0.0917 | -0.0913 | 1.099 | 0.790 | 0.0165 ± 0.0006 | -0.0036 ± 0.0031 | 0.709 ± 0.005 | 0.957 ± 0.004 | 0.0155 ± 0.0041 | -0.0016 ± 0.0102 | 0.757 ± 0.042 | 0.969 ± 0.006 |
| II | s20131 | 0.079 | 0.0335 | -0.0320 | 0.947 | 0.924 | 0.0496 ± 0.0138 | 0.0477 ± 0.0150 | 0.486 ± 0.063 | 0.911 ± 0.014 | 0.0498 ± 0.0025 | 0.0492 ± 0.0029 | 0.480 ± 0.038 | 0.931 ± 0.004 |
| II | s20141 | 0.033 | 0.0406 | -0.0396 | 1.035 | 0.788 | 0.0533 ± 0.0014 | -0.0531 ± 0.0015 | 0.653 ± 0.052 | 0.923 ± 0.008 | 0.0561 ± 0.0057 | -0.0561 ± 0.0058 | 0.871 ± 0.055 | 0.920 ± 0.007 |
| II | s20201 | 0.122 | 0.2072 | -0.2072 | 0.873 | 0.856 | 0.0347 ± 0.0047 | -0.0269 ± 0.0075 | 0.719 ± 0.007 | 0.977 ± 0.001 | 0.0291 ± 0.0018 | -0.0246 ± 0.0023 | 0.810 ± 0.010 | 0.982 ± 0.001 |
| II | s20211 | 0.036 | 0.0177 | -0.0123 | 1.106 | 0.908 | 0.0124 ± 0.0013 | -0.0036 ± 0.0013 | 0.761 ± 0.002 | 0.902 ± 0.024 | 0.0191 ± 0.0016 | -0.0125 ± 0.0030 | 0.635 ± 0.011 | 0.835 ± 0.006 |
| II | s20221 | 0.088 | 0.0153 | -0.0092 | 1.053 | 0.975 | 0.0943 ± 0.0110 | 0.0942 ± 0.0110 | 0.586 ± 0.083 | 0.967 ± 0.003 | 0.1086 ± 0.0037 | 0.1075 ± 0.0041 | 0.434 ± 0.018 | 0.969 ± 0.005 |
| II | s20231 | 0.045 | 0.0261 | -0.0224 | 0.886 | 0.862 | 0.0113 ± 0.0018 | -0.0014 ± 0.0046 | 0.927 ± 0.035 | 0.939 ± 0.013 | 0.0107 ± 0.0001 | -0.0013 ± 0.0034 | 1.104 ± 0.023 | 0.958 ± 0.002 |
| II | s20241 | 0.042 | 0.0315 | -0.0253 | 1.045 | 0.849 | 0.0204 ± 0.0020 | -0.0191 ± 0.0026 | 0.962 ± 0.048 | 0.933 ± 0.001 | 0.0158 ± 0.0044 | -0.0095 ± 0.0094 | 0.936 ± 0.148 | 0.932 ± 0.015 |
| V2 | s20011 | 0.028 | 0.0347 | -0.0347 | 0.845 | 0.654 | 0.0162 ± 0.0004 | 0.0035 ± 0.0038 | 0.383 ± 0.039 | 0.721 ± 0.020 | 0.0220 ± 0.0013 | 0.0155 ± 0.0007 | 0.365 ± 0.057 | 0.614 ± 0.076 |
| V2 | s20051 | 0.024 | 0.0085 | -0.0031 | 1.046 | 0.922 | 0.0558 ± 0.0024 | 0.0546 ± 0.0026 | -0.049 ± 0.020 | -0.058 ± 0.023 | 0.0484 ± 0.0042 | 0.0484 ± 0.0042 | 0.093 ± 0.068 | 0.234 ± 0.172 |
| V2 | s20061 | 0.023 | 0.0372 | -0.0372 | 0.804 | 0.716 | 0.0453 ± 0.0025 | 0.0452 ± 0.0026 | 0.563 ± 0.044 | 0.665 ± 0.023 | 0.0419 ± 0.0050 | 0.0419 ± 0.0050 | 0.466 ± 0.046 | 0.673 ± 0.044 |
| V2 | s20071 | 0.019 | 0.0606 | -0.0606 | 0.922 | 0.485 | 0.0195 ± 0.0008 | 0.0016 ± 0.0056 | 0.456 ± 0.017 | 0.411 ± 0.008 | 0.0151 ± 0.0011 | -0.0047 ± 0.0035 | 0.508 ± 0.030 | 0.526 ± 0.035 |
| V2 | s20091 | 0.022 | 0.0384 | -0.0384 | 0.346 | 0.390 | 0.0323 ± 0.0024 | 0.0318 ± 0.0026 | 0.776 ± 0.037 | 0.723 ± 0.011 | 0.0221 ± 0.0047 | 0.0209 ± 0.0055 | 0.683 ± 0.043 | 0.751 ± 0.031 |
| V2 | s20101 | 0.025 | 0.0725 | -0.0724 | 1.055 | 0.643 | 0.0151 ± 0.0007 | -0.0018 ± 0.0025 | 0.411 ± 0.010 | 0.694 ± 0.030 | 0.0166 ± 0.0037 | -0.0016 ± 0.0128 | 0.458 ± 0.086 | 0.723 ± 0.055 |
| V2 | s20111 | 0.019 | 0.0433 | -0.0433 | 0.903 | 0.645 | 0.0213 ± 0.0005 | 0.0015 ± 0.0042 | 0.311 ± 0.016 | 0.277 ± 0.015 | 0.0162 ± 0.0017 | 0.0033 ± 0.0033 | 0.489 ± 0.057 | 0.503 ± 0.041 |
| V2 | s20131 | 0.021 | 0.0196 | 0.0150 | 0.799 | 0.754 | 0.0292 ± 0.0061 | 0.0278 ± 0.0067 | 0.843 ± 0.030 | 0.645 ± 0.027 | 0.0164 ± 0.0004 | 0.0077 ± 0.0037 | 0.450 ± 0.044 | 0.528 ± 0.044 |
| V2 | s20141 | 0.044 | 0.0918 | -0.0918 | 0.799 | 0.616 | 0.0699 ± 0.0025 | -0.0665 ± 0.0029 | 0.178 ± 0.022 | 0.424 ± 0.041 | 0.0546 ± 0.0013 | -0.0483 ± 0.0018 | 0.290 ± 0.032 | 0.575 ± 0.036 |
| V2 | s20201 | 0.039 | 0.1061 | -0.1061 | 0.058 | 0.053 | 0.0300 ± 0.0010 | -0.0084 ± 0.0019 | 0.170 ± 0.032 | 0.469 ± 0.090 | 0.0425 ± 0.0061 | -0.0279 ± 0.0035 | 0.011 ± 0.133 | 0.059 ± 0.322 |
| V2 | s20211 | 0.032 | 0.0204 | -0.0136 | 0.849 | 0.492 | 0.0417 ± 0.0018 | 0.0395 ± 0.0021 | 0.637 ± 0.021 | 0.617 ± 0.008 | 0.0154 ± 0.0004 | 0.0010 ± 0.0009 | 0.587 ± 0.022 | 0.740 ± 0.013 |
| V2 | s20231 | 0.026 | 0.0395 | -0.0380 | 0.830 | 0.670 | 0.0470 ± 0.0050 | -0.0362 ± 0.0047 | -0.136 ± 0.049 | -0.122 ± 0.038 | 0.0366 ± 0.0075 | -0.0331 ± 0.0075 | 0.265 ± 0.072 | 0.443 ± 0.117 |

Pairs with an undefined slope or r: none.

### T12d. Per record–lead pair: alarms (baseline)

From the stored tier-1 alarm files (scorer's matcher); TP / FN per gold-standard episode, FP = alarms on that pair overlapping no episode. Summed per lead they equal T5c. Learned: mean ± SD over S1–S3.

| lead | record | GS episodes | Fiducial: TP | FN | FP | Learned-1L (pretrained): TP | FN | FP | Learned-2L (pretrained): TP | FN | FP |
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

### T12e. Error inside vs outside gold-standard episodes

Inside = window centre within a gold-standard episode of the same lead, [onset_breach_s, end_actual_s] (as T11). Baseline: all set A windows with a value (sums to T1 n). Gated: artifact estimates (noise seed 42) against the baseline labels on the windows the 6 dB rodrigues2021 gate keeps at the learned grid anchor (sums to T4 gated n). Shrinkage = mean of −sign(ref) × (estimate − ref), positive when the estimate is closer to 0 than the reference. mV. Learned: mean ± SD over S1–S3.

| condition | lead | pipeline | n inside | MAE inside | bias inside | shrinkage inside | RMSE inside | n outside | MAE outside | bias outside | shrinkage outside | RMSE outside |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| baseline | II | Fiducial | 27,020 | 0.0490 | -0.0453 | -0.0198 | 0.0862 | 62,352 | 0.0284 | -0.0247 | -0.0057 | 0.0512 |
|  |  | Learned-1L (pretrained) | 33,382 | 0.0484 ± 0.0013 | 0.0286 ± 0.0021 | 0.0390 ± 0.0016 | 0.0654 ± 0.0021 | 77,401 | 0.0203 ± 0.0003 | -0.0076 ± 0.0006 | 0.0029 ± 0.0007 | 0.0280 ± 0.0010 |
|  |  | Learned-2L (pretrained) | 33,382 | 0.0511 ± 0.0010 | 0.0356 ± 0.0014 | 0.0435 ± 0.0010 | 0.0702 ± 0.0016 | 77,401 | 0.0194 ± 0.0022 | -0.0125 ± 0.0036 | 0.0045 ± 0.0010 | 0.0264 ± 0.0021 |
|  | V2 | Fiducial | 29,286 | 0.0551 | -0.0535 | 0.0535 | 0.0719 | 41,597 | 0.0363 | -0.0330 | 0.0316 | 0.0473 |
|  |  | Learned-1L (pretrained) | 39,132 | 0.0398 ± 0.0010 | -0.0175 ± 0.0012 | 0.0175 ± 0.0012 | 0.0489 ± 0.0006 | 55,343 | 0.0324 ± 0.0008 | 0.0256 ± 0.0011 | -0.0170 ± 0.0010 | 0.0410 ± 0.0007 |
|  |  | Learned-2L (pretrained) | 39,132 | 0.0319 ± 0.0013 | -0.0242 ± 0.0018 | 0.0242 ± 0.0018 | 0.0408 ± 0.0013 | 55,343 | 0.0270 ± 0.0010 | 0.0205 ± 0.0019 | -0.0131 ± 0.0015 | 0.0337 ± 0.0010 |
| gated | II | Fiducial | 20,797 | 0.0501 | -0.0469 | -0.0198 | 0.0874 | 48,735 | 0.0272 | -0.0238 | -0.0047 | 0.0484 |
|  |  | Learned-1L (pretrained) | 26,019 | 0.0493 ± 0.0014 | 0.0288 ± 0.0020 | 0.0398 ± 0.0015 | 0.0665 ± 0.0020 | 60,688 | 0.0200 ± 0.0003 | -0.0086 ± 0.0006 | 0.0027 ± 0.0007 | 0.0275 ± 0.0011 |
|  |  | Learned-2L (pretrained) | 26,019 | 0.0522 ± 0.0010 | 0.0366 ± 0.0016 | 0.0448 ± 0.0012 | 0.0715 ± 0.0016 | 60,688 | 0.0193 ± 0.0021 | -0.0126 ± 0.0035 | 0.0052 ± 0.0007 | 0.0264 ± 0.0020 |
|  | V2 | Fiducial | 24,291 | 0.0557 | -0.0542 | 0.0542 | 0.0701 | 29,708 | 0.0343 | -0.0319 | 0.0305 | 0.0444 |
|  |  | Learned-1L (pretrained) | 32,684 | 0.0407 ± 0.0010 | -0.0194 ± 0.0012 | 0.0194 ± 0.0012 | 0.0496 ± 0.0006 | 40,020 | 0.0319 ± 0.0007 | 0.0253 ± 0.0010 | -0.0156 ± 0.0008 | 0.0399 ± 0.0007 |
|  |  | Learned-2L (pretrained) | 32,684 | 0.0337 ± 0.0014 | -0.0266 ± 0.0017 | 0.0266 ± 0.0017 | 0.0430 ± 0.0015 | 40,020 | 0.0275 ± 0.0008 | 0.0210 ± 0.0016 | -0.0125 ± 0.0012 | 0.0343 ± 0.0010 |

### T12f. Episode depth: TP vs FN

Per gold-standard episode, from the window labels inside it ([onset_breach_s, end_actual_s]): depth = median signed distance past the episode's threshold (positive = past it; mV), near share = share of its labelled windows within 0.025 mV of the threshold. Outcome per pipeline and seed from the stored alarm files (= T11d). Median [IQR] over the episodes; learned: per-seed median and quartiles, median as mean ± SD over S1–S3, quartiles averaged; n as mean ± SD. Per-episode values (median and extreme reference, duration): `partD1_episode_depth.csv`.

| condition | lead | criterion | pipeline | n TP | n FN | depth TP | depth FN | near share TP | near share FN |
|---|---|---|---|--:|--:|---|---|---|---|
| baseline | II | ≤ −0.1 mV · 1 min | Fiducial | 63.0 | 2.0 | 0.008 [-0.002, 0.023] | -0.006 [-0.008, -0.004] | 0.56 [0.39, 0.67] | 0.75 [0.72, 0.78] |
|  |  |  | Learned-1L (pretrained) | 51.0 ± 1.0 | 14.0 ± 1.0 | 0.008 [-0.000, 0.025] | 0.001 ± 0.002 [-0.008, 0.011] | 0.55 ± 0.00 [0.40, 0.68] | 0.60 ± 0.02 [0.44, 0.71] |
|  |  |  | Learned-2L (pretrained) | 53.0 ± 2.0 | 12.0 ± 2.0 | 0.008 [-0.001, 0.024] | 0.000 ± 0.003 [-0.008, 0.012] | 0.56 ± 0.01 [0.41, 0.69] | 0.55 ± 0.02 [0.37, 0.61] |
| baseline | II | ≥ +0.1 mV · 10 min | Fiducial | 1.0 | 2.0 | 0.094 [0.094, 0.094] | 0.049 [0.020, 0.077] | 0.00 [0.00, 0.00] | 0.44 [0.22, 0.66] |
|  |  |  | Learned-1L (pretrained) | 2.0 | 1.0 | 0.100 [0.097, 0.103] | -0.008 [-0.008, -0.008] | 0.00 [0.00, 0.00] | 0.87 [0.87, 0.87] |
|  |  |  | Learned-2L (pretrained) | 2.0 | 1.0 | 0.100 [0.097, 0.103] | -0.008 [-0.008, -0.008] | 0.00 [0.00, 0.00] | 0.87 [0.87, 0.87] |
| baseline | II | ≥ +0.2 mV · 1 min | Fiducial | 0.0 | 1.0 | – | 0.030 [0.030, 0.030] | – | 0.35 [0.35, 0.35] |
|  |  |  | Learned-1L (pretrained) | 1.0 | 0.0 | 0.030 [0.030, 0.030] | – | 0.35 [0.35, 0.35] | – |
|  |  |  | Learned-2L (pretrained) | 1.0 | 0.0 | 0.030 [0.030, 0.030] | – | 0.35 [0.35, 0.35] | – |
| baseline | V2 | ≥ +0.1 mV · 10 min | Fiducial | 7.0 | 23.0 | 0.036 [0.023, 0.048] | 0.021 [0.006, 0.031] | 0.25 [0.22, 0.48] | 0.55 [0.35, 0.77] |
|  |  |  | Learned-1L (pretrained) | 18.7 ± 1.2 | 11.3 ± 1.2 | 0.026 ± 0.000 [0.020, 0.041] | 0.006 [0.002, 0.024] | 0.44 ± 0.01 [0.25, 0.53] | 0.74 [0.50, 0.80] |
|  |  |  | Learned-2L (pretrained) | 19.3 ± 0.6 | 10.7 ± 0.6 | 0.026 [0.014, 0.033] | 0.011 ± 0.004 [0.002, 0.031] | 0.47 ± 0.02 [0.28, 0.59] | 0.65 ± 0.07 [0.33, 0.79] |
| baseline | V2 | ≥ +0.2 mV · 1 min | Fiducial | 1.0 | 1.0 | 0.002 [0.002, 0.002] | -0.007 [-0.007, -0.007] | 0.61 [0.61, 0.61] | 0.58 [0.58, 0.58] |
|  |  |  | Learned-1L (pretrained) | 2.0 | 0.0 | -0.003 [-0.005, -0.001] | – | 0.60 [0.59, 0.60] | – |
|  |  |  | Learned-2L (pretrained) | 2.0 | 0.0 | -0.003 [-0.005, -0.001] | – | 0.60 [0.59, 0.60] | – |
| gated | II | ≤ −0.1 mV · 1 min | Fiducial | 59.0 | 6.0 | 0.008 [0.000, 0.026] | -0.005 [-0.009, -0.002] | 0.55 [0.36, 0.67] | 0.69 [0.66, 0.78] |
|  |  |  | Learned-1L (pretrained) | 52.3 ± 2.3 | 12.7 ± 2.3 | 0.008 ± 0.000 [-0.001, 0.023] | 0.002 ± 0.001 [-0.007, 0.019] | 0.56 ± 0.01 [0.41, 0.68] | 0.57 ± 0.02 [0.38, 0.66] |
|  |  |  | Learned-2L (pretrained) | 52.0 ± 1.0 | 13.0 ± 1.0 | 0.008 [-0.001, 0.025] | 0.001 ± 0.001 [-0.008, 0.013] | 0.57 ± 0.01 [0.41, 0.69] | 0.55 ± 0.02 [0.32, 0.63] |
| gated | II | ≥ +0.1 mV · 10 min | Fiducial | 0.0 | 3.0 | – | 0.094 [0.043, 0.100] | – | 0.01 [0.00, 0.44] |
|  |  |  | Learned-1L (pretrained) | 2.0 | 1.0 | 0.100 [0.097, 0.103] | -0.008 [-0.008, -0.008] | 0.00 [0.00, 0.00] | 0.87 [0.87, 0.87] |
|  |  |  | Learned-2L (pretrained) | 2.0 | 1.0 | 0.100 [0.097, 0.103] | -0.008 [-0.008, -0.008] | 0.00 [0.00, 0.00] | 0.87 [0.87, 0.87] |
| gated | II | ≥ +0.2 mV · 1 min | Fiducial | 0.0 | 1.0 | – | 0.030 [0.030, 0.030] | – | 0.35 [0.35, 0.35] |
|  |  |  | Learned-1L (pretrained) | 1.0 | 0.0 | 0.030 [0.030, 0.030] | – | 0.35 [0.35, 0.35] | – |
|  |  |  | Learned-2L (pretrained) | 1.0 | 0.0 | 0.030 [0.030, 0.030] | – | 0.35 [0.35, 0.35] | – |
| gated | V2 | ≥ +0.1 mV · 10 min | Fiducial | 6.0 | 24.0 | 0.031 [0.022, 0.048] | 0.021 [0.006, 0.032] | 0.35 [0.21, 0.51] | 0.52 [0.33, 0.76] |
|  |  |  | Learned-1L (pretrained) | 18.0 | 12.0 | 0.026 [0.020, 0.035] | 0.006 [0.002, 0.030] | 0.45 [0.26, 0.54] | 0.74 [0.36, 0.81] |
|  |  |  | Learned-2L (pretrained) | 18.7 ± 2.1 | 11.3 ± 2.1 | 0.026 [0.017, 0.032] | 0.008 ± 0.002 [0.002, 0.032] | 0.47 ± 0.02 [0.29, 0.62] | 0.63 ± 0.12 [0.32, 0.77] |
| gated | V2 | ≥ +0.2 mV · 1 min | Fiducial | 1.0 | 1.0 | 0.002 [0.002, 0.002] | -0.007 [-0.007, -0.007] | 0.61 [0.61, 0.61] | 0.58 [0.58, 0.58] |
|  |  |  | Learned-1L (pretrained) | 2.0 | 0.0 | -0.003 [-0.005, -0.001] | – | 0.60 [0.59, 0.60] | – |
|  |  |  | Learned-2L (pretrained) | 2.0 | 0.0 | -0.003 [-0.005, -0.001] | – | 0.60 [0.59, 0.60] | – |

### T12g. FN episodes by record–lead pair

Pairs with at least one gold-standard episode. Learned: S1 / S2 / S3 (mean).

| lead | record | GS episodes | Fiducial: baseline | Learned-1L (pretrained): baseline | Learned-2L (pretrained): baseline | Fiducial: gated | Learned-1L (pretrained): gated | Learned-2L (pretrained): gated |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| II | s20011 | 4 | 0 | 0 / 1 / 1 (0.7) | 1 / 1 / 1 (1.0) | 0 | 0 / 1 / 1 (0.7) | 1 / 1 / 1 (1.0) |
| II | s20051 | 3 | 0 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) | 0 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) |
| II | s20061 | 6 | 0 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) | 0 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) |
| II | s20071 | 1 | 0 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) | 0 | 0 / 0 / 0 (0.0) | 1 / 0 / 0 (0.3) |
| II | s20081 | 5 | 0 | 1 / 1 / 1 (1.0) | 1 / 1 / 1 (1.0) | 0 | 1 / 1 / 1 (1.0) | 1 / 1 / 1 (1.0) |
| II | s20101 | 10 | 2 | 3 / 3 / 3 (3.0) | 0 / 1 / 0 (0.3) | 6 | 1 / 2 / 2 (1.7) | 0 / 1 / 1 (0.7) |
| II | s20111 | 7 | 0 | 3 / 3 / 2 (2.7) | 0 / 3 / 3 (2.0) | 0 | 2 / 3 / 3 (2.7) | 1 / 3 / 2 (2.0) |
| II | s20131 | 8 | 0 | 4 / 3 / 3 (3.3) | 5 / 5 / 4 (4.7) | 0 | 4 / 3 / 3 (3.3) | 5 / 5 / 5 (5.0) |
| II | s20141 | 1 | 1 | 1 / 1 / 1 (1.0) | 1 / 1 / 1 (1.0) | 1 | 1 / 1 / 1 (1.0) | 1 / 1 / 1 (1.0) |
| II | s20201 | 13 | 2 | 0 / 2 / 2 (1.3) | 1 / 1 / 1 (1.0) | 3 | 0 / 2 / 2 (1.3) | 1 / 1 / 1 (1.0) |
| II | s20211 | 2 | 0 | 2 / 2 / 2 (2.0) | 2 / 2 / 2 (2.0) | 0 | 2 / 2 / 2 (2.0) | 2 / 2 / 2 (2.0) |
| II | s20221 | 5 | 0 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) | 0 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) |
| II | s20231 | 2 | 0 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) | 0 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) |
| II | s20241 | 2 | 0 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) | 0 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) |
| V2 | s20011 | 2 | 2 | 2 / 2 / 2 (2.0) | 2 / 2 / 2 (2.0) | 2 | 2 / 2 / 2 (2.0) | 2 / 2 / 2 (2.0) |
| V2 | s20071 | 5 | 5 | 2 / 1 / 2 (1.7) | 1 / 2 / 1 (1.3) | 5 | 1 / 1 / 1 (1.0) | 1 / 1 / 1 (1.0) |
| V2 | s20091 | 3 | 3 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) | 3 | 0 / 0 / 0 (0.0) | 0 / 1 / 0 (0.3) |
| V2 | s20111 | 5 | 5 | 5 / 4 / 5 (4.7) | 3 / 3 / 4 (3.3) | 5 | 5 / 5 / 5 (5.0) | 5 / 2 / 4 (3.7) |
| V2 | s20141 | 3 | 1 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) | 1 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) |
| V2 | s20201 | 2 | 2 | 0 / 0 / 0 (0.0) | 1 / 1 / 1 (1.0) | 2 | 0 / 0 / 0 (0.0) | 1 / 1 / 1 (1.0) |
| V2 | s20211 | 8 | 3 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) | 3 | 0 / 0 / 0 (0.0) | 0 / 0 / 0 (0.0) |
| V2 | s20231 | 4 | 3 | 3 / 3 / 3 (3.0) | 4 / 2 / 3 (3.0) | 4 | 4 / 4 / 4 (4.0) | 4 / 2 / 4 (3.3) |

### T12h. FP alarms by record–lead pair

Count and total duration (s) of FP alarms (stored tier-1 alarm files). Pairs with no FP in any pipeline omitted. Learned: mean ± SD over S1–S3 (a seed with no FP on a pair counts as 0).

| condition | lead | record | Fiducial: FP | total s | Learned-1L (pretrained): FP | total s | Learned-2L (pretrained): FP | total s |
|---|---|---|--:|--:|--:|--:|--:|--:|
| baseline | II | s20011 | 3.0 | 7560 | 0.3 ± 0.6 | 447 ± 774 | 0.0 | 0 |
| baseline | II | s20051 | 0.0 | 0 | 3.0 ± 1.0 | 3190 ± 2213 | 0.3 ± 0.6 | 123 ± 214 |
| baseline | II | s20061 | 1.0 | 730 | 5.3 ± 1.5 | 1897 ± 1077 | 9.0 ± 1.0 | 4437 ± 1366 |
| baseline | II | s20101 | 4.0 | 2560 | 12.3 ± 1.2 | 8520 ± 105 | 7.0 | 13983 ± 5170 |
| baseline | II | s20111 | 4.0 | 14060 | 0.0 | 0 | 0.3 ± 0.6 | 380 ± 658 |
| baseline | II | s20141 | 1.0 | 670 | 0.0 | 0 | 1.0 | 620 ± 40 |
| baseline | II | s20201 | 1.0 | 15540 | 0.0 | 0 | 0.0 | 0 |
| baseline | II | s20211 | 2.0 | 820 | 0.0 | 0 | 0.0 | 0 |
| baseline | II | s20231 | 2.0 | 740 | 1.0 | 470 ± 80 | 0.0 | 0 |
| baseline | II | s20241 | 5.0 | 4470 | 5.3 ± 1.2 | 3187 ± 624 | 3.7 ± 1.2 | 2230 ± 2173 |
| baseline | V2 | s20011 | 1.0 | 820 | 0.0 | 0 | 0.3 ± 0.6 | 2540 ± 4399 |
| baseline | V2 | s20061 | 0.0 | 0 | 8.0 ± 1.0 | 50250 ± 8829 | 6.7 ± 1.2 | 49677 ± 19946 |
| baseline | V2 | s20071 | 0.0 | 0 | 0.0 | 0 | 0.3 ± 0.6 | 650 ± 1126 |
| baseline | V2 | s20091 | 0.0 | 0 | 0.0 | 0 | 0.3 ± 0.6 | 4933 ± 8545 |
| baseline | V2 | s20101 | 1.0 | 970 | 0.0 | 0 | 0.0 | 0 |
| baseline | V2 | s20111 | 0.0 | 0 | 1.0 ± 1.0 | 6447 ± 7376 | 0.3 ± 0.6 | 2103 ± 3643 |
| baseline | V2 | s20131 | 0.0 | 0 | 1.3 ± 0.6 | 39993 ± 20773 | 0.0 | 0 |
| baseline | V2 | s20141 | 1.0 | 580 | 0.0 | 0 | 0.0 | 0 |
| baseline | V2 | s20211 | 0.0 | 0 | 0.0 | 0 | 0.3 ± 0.6 | 100 ± 173 |
| gated | II | s20011 | 3.0 | 7480 | 0.7 ± 0.6 | 1433 ± 1482 | 0.0 | 0 |
| gated | II | s20051 | 0.0 | 0 | 2.7 ± 0.6 | 3963 ± 1605 | 0.3 ± 0.6 | 153 ± 266 |
| gated | II | s20061 | 0.0 | 0 | 4.0 ± 1.7 | 1353 ± 922 | 8.3 ± 1.2 | 4467 ± 1426 |
| gated | II | s20101 | 3.0 | 1410 | 6.3 ± 0.6 | 8400 ± 819 | 3.7 ± 1.5 | 12520 ± 6808 |
| gated | II | s20111 | 2.0 | 2210 | 0.0 | 0 | 0.3 ± 0.6 | 380 ± 658 |
| gated | II | s20141 | 1.0 | 670 | 0.0 | 0 | 1.0 | 620 ± 40 |
| gated | II | s20201 | 1.0 | 15670 | 0.0 | 0 | 0.0 | 0 |
| gated | II | s20211 | 1.0 | 500 | 0.0 | 0 | 0.0 | 0 |
| gated | II | s20231 | 2.0 | 740 | 1.0 | 520 ± 104 | 0.0 | 0 |
| gated | II | s20241 | 5.0 | 4230 | 4.3 ± 1.2 | 2917 ± 1125 | 3.0 ± 1.7 | 2217 ± 2108 |
| gated | V2 | s20011 | 1.0 | 630 | 0.0 | 0 | 0.0 | 0 |
| gated | V2 | s20061 | 0.0 | 0 | 2.7 ± 1.2 | 74427 ± 7577 | 1.7 ± 0.6 | 78453 ± 2024 |
| gated | V2 | s20091 | 0.0 | 0 | 0.0 | 0 | 1.0 ± 1.7 | 13283 ± 23007 |
| gated | V2 | s20101 | 1.0 | 970 | 0.0 | 0 | 0.0 | 0 |
| gated | V2 | s20111 | 0.0 | 0 | 1.0 ± 1.0 | 5973 ± 6714 | 0.3 ± 0.6 | 2027 ± 3510 |
| gated | V2 | s20131 | 0.0 | 0 | 1.3 ± 0.6 | 27873 ± 14172 | 0.0 | 0 |
| gated | V2 | s20141 | 1.0 | 760 | 0.0 | 0 | 0.0 | 0 |
| gated | V2 | s20211 | 0.0 | 0 | 0.0 | 0 | 0.3 ± 0.6 | 47 ± 81 |

FP alarms longer than 3,600 s. Mean label over the alarm's labelled windows; mean estimate over the windows the FSM used (with a value; gated: passing that pipeline's gate). mV.

| condition | lead | record | pipeline | seed | criterion | onset (s) | duration (s) | mean label | mean estimate |
|---|---|---|---|---|---|--:|--:|--:|--:|
| baseline | II | s20011 | Fiducial | - | ≤ −0.1 mV · 1 min | 2,270 | 4,120 | -0.053 | -0.140 |
| baseline | II | s20101 | Learned-2L (pretrained) | S1 | ≤ −0.1 mV · 1 min | 8,180 | 10,000 | -0.074 | -0.114 |
| baseline | II | s20101 | Learned-2L (pretrained) | S3 | ≤ −0.1 mV · 1 min | 13,360 | 4,820 | -0.076 | -0.112 |
| baseline | II | s20111 | Fiducial | - | ≤ −0.1 mV · 1 min | 51,710 | 6,190 | +0.040 | -0.114 |
| baseline | II | s20111 | Fiducial | - | ≤ −0.1 mV · 1 min | 70,050 | 7,280 | -0.031 | -0.092 |
| baseline | II | s20201 | Fiducial | - | ≤ −0.1 mV · 1 min | 27,520 | 15,540 | -0.059 | -0.229 |
| baseline | V2 | s20011 | Learned-2L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 28,260 | 7,620 | +0.055 | +0.085 |
| baseline | V2 | s20061 | Learned-1L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 3,650 | 4,820 | +0.084 | +0.118 |
| baseline | V2 | s20061 | Learned-1L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 19,380 | 16,490 | +0.090 | +0.122 |
| baseline | V2 | s20061 | Learned-1L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 37,120 | 5,870 | +0.083 | +0.123 |
| baseline | V2 | s20061 | Learned-1L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 70,980 | 10,910 | +0.069 | +0.116 |
| baseline | V2 | s20061 | Learned-1L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 4,540 | 3,930 | +0.083 | +0.118 |
| baseline | V2 | s20061 | Learned-1L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 11,640 | 6,170 | +0.077 | +0.107 |
| baseline | V2 | s20061 | Learned-1L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 18,820 | 24,170 | +0.088 | +0.123 |
| baseline | V2 | s20061 | Learned-1L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 69,000 | 12,890 | +0.065 | +0.116 |
| baseline | V2 | s20061 | Learned-1L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 4,540 | 5,250 | +0.079 | +0.118 |
| baseline | V2 | s20061 | Learned-1L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 20,280 | 22,710 | +0.088 | +0.127 |
| baseline | V2 | s20061 | Learned-1L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 44,280 | 9,080 | +0.047 | +0.105 |
| baseline | V2 | s20061 | Learned-1L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 66,910 | 14,980 | +0.062 | +0.117 |
| baseline | V2 | s20061 | Learned-2L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 3,650 | 6,150 | +0.080 | +0.117 |
| baseline | V2 | s20061 | Learned-2L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 11,170 | 31,820 | +0.086 | +0.123 |
| baseline | V2 | s20061 | Learned-2L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 44,150 | 8,710 | +0.047 | +0.105 |
| baseline | V2 | s20061 | Learned-2L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 56,870 | 25,020 | +0.053 | +0.114 |
| baseline | V2 | s20061 | Learned-2L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 4,390 | 4,080 | +0.084 | +0.111 |
| baseline | V2 | s20061 | Learned-2L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 22,750 | 13,120 | +0.092 | +0.117 |
| baseline | V2 | s20061 | Learned-2L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 37,120 | 5,870 | +0.083 | +0.117 |
| baseline | V2 | s20061 | Learned-2L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 74,040 | 7,320 | +0.074 | +0.109 |
| baseline | V2 | s20061 | Learned-2L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 4,400 | 4,070 | +0.084 | +0.112 |
| baseline | V2 | s20061 | Learned-2L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 13,180 | 4,630 | +0.077 | +0.103 |
| baseline | V2 | s20061 | Learned-2L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 23,090 | 19,900 | +0.089 | +0.116 |
| baseline | V2 | s20061 | Learned-2L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 73,150 | 8,740 | +0.073 | +0.113 |
| baseline | V2 | s20091 | Learned-2L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 4,610 | 14,800 | +0.091 | +0.114 |
| baseline | V2 | s20111 | Learned-1L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 65,200 | 4,850 | +0.071 | +0.109 |
| baseline | V2 | s20111 | Learned-1L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 63,490 | 6,560 | +0.073 | +0.111 |
| baseline | V2 | s20111 | Learned-1L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 71,940 | 7,930 | +0.076 | +0.104 |
| baseline | V2 | s20111 | Learned-2L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 45,260 | 6,310 | +0.086 | +0.103 |
| baseline | V2 | s20131 | Learned-1L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 2,290 | 53,570 | +0.071 | +0.109 |
| baseline | V2 | s20131 | Learned-1L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 2,300 | 50,330 | +0.072 | +0.101 |
| baseline | V2 | s20131 | Learned-1L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 17,620 | 12,590 | +0.079 | +0.099 |
| gated | II | s20011 | Fiducial | - | ≤ −0.1 mV · 1 min | 2,270 | 4,120 | -0.053 | -0.137 |
| gated | II | s20051 | Learned-1L (pretrained) | S1 | ≤ −0.1 mV · 1 min | 41,840 | 3,850 | -0.087 | -0.100 |
| gated | II | s20101 | Learned-2L (pretrained) | S1 | ≤ −0.1 mV · 1 min | 8,180 | 13,390 | -0.071 | -0.113 |
| gated | II | s20101 | Learned-2L (pretrained) | S2 | ≤ −0.1 mV · 1 min | 13,050 | 5,100 | -0.076 | -0.107 |
| gated | II | s20101 | Learned-2L (pretrained) | S3 | ≤ −0.1 mV · 1 min | 13,040 | 5,110 | -0.076 | -0.116 |
| gated | II | s20101 | Learned-2L (pretrained) | S3 | ≤ −0.1 mV · 1 min | 57,080 | 4,550 | -0.057 | -0.084 |
| gated | II | s20201 | Fiducial | - | ≤ −0.1 mV · 1 min | 27,520 | 15,670 | -0.056 | -0.226 |
| gated | V2 | s20061 | Learned-1L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 1,210 | 8,590 | +0.080 | +0.115 |
| gated | V2 | s20061 | Learned-1L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 23,050 | 29,940 | +0.075 | +0.115 |
| gated | V2 | s20061 | Learned-1L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 57,140 | 24,750 | +0.053 | +0.106 |
| gated | V2 | s20061 | Learned-1L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 1,230 | 8,640 | +0.079 | +0.115 |
| gated | V2 | s20061 | Learned-1L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 11,910 | 69,980 | +0.067 | +0.114 |
| gated | V2 | s20061 | Learned-1L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 1,120 | 8,680 | +0.080 | +0.124 |
| gated | V2 | s20061 | Learned-1L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 11,590 | 70,300 | +0.067 | +0.115 |
| gated | V2 | s20061 | Learned-2L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 1,100 | 80,790 | +0.068 | +0.115 |
| gated | V2 | s20061 | Learned-2L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 1,150 | 8,650 | +0.080 | +0.110 |
| gated | V2 | s20061 | Learned-2L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 13,300 | 68,590 | +0.066 | +0.107 |
| gated | V2 | s20061 | Learned-2L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 1,130 | 8,670 | +0.080 | +0.112 |
| gated | V2 | s20061 | Learned-2L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 13,230 | 68,660 | +0.067 | +0.108 |
| gated | V2 | s20091 | Learned-2L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 810 | 18,930 | +0.092 | +0.121 |
| gated | V2 | s20091 | Learned-2L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 23,660 | 15,200 | +0.093 | +0.119 |
| gated | V2 | s20091 | Learned-2L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 39,700 | 5,720 | +0.081 | +0.113 |
| gated | V2 | s20111 | Learned-1L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 65,460 | 4,680 | +0.070 | +0.108 |
| gated | V2 | s20111 | Learned-1L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 63,490 | 6,650 | +0.073 | +0.110 |
| gated | V2 | s20111 | Learned-1L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 73,280 | 6,590 | +0.077 | +0.103 |
| gated | V2 | s20111 | Learned-2L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 45,510 | 6,080 | +0.086 | +0.104 |
| gated | V2 | s20131 | Learned-1L (pretrained) | S1 | ≥ +0.1 mV · 10 min | 18,270 | 37,590 | +0.068 | +0.103 |
| gated | V2 | s20131 | Learned-1L (pretrained) | S2 | ≥ +0.1 mV · 10 min | 18,570 | 34,200 | +0.069 | +0.097 |
| gated | V2 | s20131 | Learned-1L (pretrained) | S3 | ≥ +0.1 mV · 10 min | 18,570 | 11,640 | +0.078 | +0.097 |

## Checks

`Tasks/final/runs/step7_t12/CHECKS.txt` (fin_step7_t12.py, run before any output is written):

```
PASS  Part A: n per lead, pipeline and seed = T1 n (14/14)
PASS  Part A: slope and r = per-seed T1 values, every seed (max |difference| 1.11e-16, tolerance 1e-6)
PASS  Part A: histogram counts + windows outside [-0.6, 0.6] = n (Fiducial, S1)
PASS  Part B: per-pair n summed = T1 n and windows; 14 II + 12 V2 pairs (14 pipeline-seed-lead rows)
PASS  Part B: TP/FN/FP summed per lead = T5c baseline, every seed (14 rows)
PASS  Part D: outcomes per lead = T5c, baseline and gated, every seed (28 rows)
PASS  Part C: inside + outside = T1 n (baseline), 14/14
PASS  Part C: inside + outside = T4 gated n (gated), 14/14
PASS  Part D: 101 episodes per pipeline-seed-condition (14 sets)
PASS  Part D: episode outcomes = T11d per episode (1414/1414)
PASS  Part D: FP alarm rows = scorer FP (every set); D3 counts sum to it
PASS  Part D: every episode has labelled windows (min 7)
```

`Tasks/final/runs/step7_t12/INDEPENDENT_CHECKS.txt` (check_t12_independent.py: separate code, imports none of the drivers or the scorer):

```
PASS  Part B MAE and slope for 3 pairs x every pipeline/seed (21 rows): max |difference| 3.6e-16
PASS  fault injection: a 1e-4 mV change in one Part B MAE is detected
PASS  Part C n and MAE inside/outside, both leads, every pipeline/seed, baseline + gated (56 rows): max |MAE difference| 9.4e-17
PASS  D1 summary, Learned-1L (pretrained), baseline: n, median depth and median near share per lead x criterion x outcome x seed (24 cells): max |difference| 1.1e-16
PASS  fault injection: a 0.001 mV change in one D1 summary cell is detected
ALL PASS
```
