# M4 analysis: confirmed definitions (2026-12-12)

Confirmed by Youss on 2026-12-12, before planning the VM run. This replaces handover §3 (`claude/handover_2026-12-12.md`) wherever the two differ. The VM driver should extend `src/scripts/final/fin_step7_t11.py`, reusing its windows, labels, anchors, gate and episode spans. All new tables go into `RESULTS_FINAL.md`.

## Common to all steps

- **Windows:** set A, i.e. the labelled 10-s grid windows. The reference is the median `.16a` `ee` value of the window's beats. Excluded record–lead pairs are not scored; 15 records.
- **Episodes:** inside = window centre in `[onset_breach_s, end_actual_s]` of a gold-standard episode of the same lead (as in T11 and §4.6.4).
- **Estimators:** Fiducial, Learned-1L and Learned-2L (pretrained). Learned values are the mean ± SD (ddof 1) over S1–S3.
- **Conditions:** baseline everywhere. Gated (NSTDB `em`, noise seed 42, 6 dB gate as in T11) for steps C–E only.
- **Window basis:**
  - B: each estimator on its own windows (matches Table 5.3), plus one extra row computed on the windows where Fiducial has a value (common windows), to check for coverage effects.
  - C–E: own windows only, as the FSM saw them. Windows without a value, or rejected by the gate, neither count nor reset a run.
- **Terminology:** "bias" = mean signed error (estimate − reference), as defined in Setup §4.6.3.

## A. Window sets (per lead, by reference value)

- All windows.
- Past the main threshold, and not past it:
  - lead II: ≤ −0.1 mV vs > −0.1 mV;
  - V2: ≥ +0.1 mV vs < +0.1 mV.
- ≥ +0.2 mV.

Dropped:
- **≥ 0 mV:** it holds 97.0 % of V2 windows, so it is close to "all"; on lead II it holds 35.6 % (counts from `figdata/scatter_hist2d_baseline.csv`, seed S1 grid).
- **V2 ≤ −0.1 mV:** only 3 labelled windows.
- **Lead II ≥ +0.1 mV:** only 3 episodes.

These last two pairs come back in step E.

## B. Error per set

MAE, bias and RMSE per set and lead, with n.

## C. Window-level crossings

- Missed and false crossings (instantaneous, no duration) for the two main pairs: II ≤ −0.1 and V2 ≥ +0.1.
- ≥ +0.2 mV as a text line.
- Most of this already exists as T11a/T11b; reuse it and do not recompute.

## D. Inside gold-standard episodes

Threshold = the episode's own criterion. Main pairs in the tables; the ≥ +0.2 mV episodes in the text.

Per episode, for the estimate **and** the reference:
- windows past the threshold;
- number of runs;
- time past = 10 s × windows past;
- longest run = 10 s × (consecutive windows − 1);
- alarm-capable runs, counted separately: ≥ 7 consecutive windows for ≤ −0.1 and ≥ +0.2; ≥ 61 for ≥ +0.1.

Summaries, split by detected (TP) and missed (FN) episodes:
- ratio of estimate to reference time past, pooled (Σ estimate ÷ Σ reference);
- median ratio per episode.

## E. Outside gold-standard episodes

All six lead–threshold pairs (II and V2 × ≤ −0.1, ≥ +0.1, ≥ +0.2). The near-empty pairs matter here because false-positive alarms come from them:
- Learned-1L: 2.3 of its lead II false-positive alarms are ≥ +0.1 mV · 10 min alarms.
- Fiducial: all 3 of its V2 false-positive alarms are ≤ −0.1 mV alarms (T11f).

Rules:
- **Outside stretches:** the maximal intervals of each record–lead pair between episodes.
- **Runs counted:** only runs lying entirely outside episodes. A run touching an episode belongs to D, since an alarm overlapping an episode cannot be a false positive.
- **Measures per pair:** the same as in D (windows past, runs, time past, alarm-capable runs), for the estimate, with the reference's own runs over the same stretches for comparison. The reference itself gives 9 false-positive alarms in the benchmark, so the comparison point is not zero.

## F. Fits

**Both:**
- Per-set OLS of estimate on reference: slope, r, and the fitted estimate at the threshold, in place of the intercept.
- The full-range scatter (existing figure) with the sets shaded.

Notes for the text:
- A cut on the reference is selection on the regressor, so it does not bias the slope.
- It does lower r, so r is not comparable across sets.
- The intercept at 0 mV is an extrapolation for the ≥ +0.1 and ≥ +0.2 sets.

## G. Distribution

- Histogram of reference values per lead: 0.01 mV bins, threshold lines, inside vs outside episodes.
- Table of n per set, inside and outside.

## Corrections to handover §3 (recorded)

1. "No estimator ever reads past +0.2 mV" holds on lead II only. On V2, Learned-1L reads ≥ +0.2 on 1,086 windows where the reference does not (false rate 1.2 %, T11a); this produced no ≥ +0.2 alarm (T11f).
2. The F caveat was wrong for the slope; see F.
3. Global vs local fit:
   - The full-range Learned-1L lead II line (slope 0.702, intercept −0.0107) predicts −0.081 mV at a reference of −0.1 mV.
   - The mean error just past −0.1 is only +0.005 mV (T11c).
   - So the global line misdescribes the threshold region, which supports the per-set fits.
