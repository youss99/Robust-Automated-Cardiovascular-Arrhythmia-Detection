# T15. Window sets (M4 analysis): error, episode runs and outside-episode runs by reference value

2026-12-12, VM. Descriptive analysis. This is the report-first step: Youss decides what is promoted into `RESULTS_FINAL.md` as `t15_*` blocks. No retraining, no inference and no FSM re-run.

- **Definitions:** `docs/analysis_definitions_2026-12-12.md` (confirmed by Youss 2026-12-12). Where the VM plan (`vm_plan_m4_2026-12-12.md`) differs, the definitions win.
- **Inputs:** stored step-6 predictions; step-5 NeuroKit values and gate table; the set A labels; the gold-standard episodes; the tier-1 alarm files.
- **Shared code:** `fin_step7_tier1.py` and `fin_step7_t11.py`, imported unchanged, so windows, labels, anchors, gates, episode spans and the run rule are T11's.
- **Driver:** `src/scripts/final/fin_step7_t15.py`
- **Tables:** `src/scripts/final/fin_step7_t15_report.py`
- **Independent check:** `src/scripts/final/check_t15_independent.py`
- **Outputs:** `Tasks/final/runs/step7_t15/`:
  - per estimator and seed: `partAB_error_*`, `partD_episodes_*_<cond>`, `partE_runs_*_<cond>`, `partF_fit_*`;
  - combined `*_all.csv`;
  - `partE_runs_reference.csv`, `partE_summary_all.csv`, `partE_fp_crosstab.csv`, `partD_summary_per_seed.csv`, `partG_*`;
  - `CHECKS.txt`, `INDEPENDENT_CHECKS.txt`;
  - `run_t15.sh` and `T15_STATUS.md`: symlinks to `src/scripts/final/run_t15.sh` (reruns the whole chain detached) and `src/scripts/final/T15_STATUS.md` (resume point).
- **Figure data:** `docs/figdata/ref_hist_inside_outside.csv`.
- **Commit:** first committed as `8a62028`, before the writing chat's check. This version, with the check's fixes, is the commit named in the `t15_*` blocks of `RESULTS_FINAL.md`.

Estimators: Fiducial, Learned-1L (pretrained) and Learned-2L (pretrained). Learned rows are computed per seed (S1–S3) and reported as mean ± SD (ddof 1).

Conditions:
- **Baseline:** every part.
- **Gated:** parts D and E only. Artifact estimates (NSTDB `em`, noise seed 42) against the baseline labels, with each estimator's own FSM gate (6 dB) as in T11 part 2: learned at the learned grid anchor, Fiducial at the NeuroKit anchor.

## Decisions taken in the T15 chat (Youss, 2026-12-12)

- **Part E check:** gated Fiducial is report-only, and the check counts labelled windows only. The FSM series also holds windows without a label: 72,641 FSM windows vs 72,514 labelled ones inside episodes, Learned-1L S1.
- **Lead II ≥ +0.1 mV episodes:** the 3 episodes get their own text line, next to the ≥ +0.2 line.
- **Outside vs touching:** span rule. A run whose span from first to last window centre overlaps an episode is touching, even if it crossed the episode over skipped windows. The window rule (a run touches only if one of its counted windows is inside) is kept for comparison; the two rules disagree on 0 runs.
- **H.1:** every 5 dB plus 6, 8 and 9 dB, for all three estimators (learned at S1), from `T14_fiducial_sweep.csv`. Keep the note on the kept % anchors. Fiducial gated MAE stays "–".
- **H.2:** a new block; `t14_near_threshold` is unchanged.
- **Second reader:** none. The writing chat checks every number against the tables.

## Revisions after the writing chat's check (2026-12-12)

The writing chat confirmed every number in observations 1–20 against the tables, and H.1 and H.2 against their sources. Changes made after that check:
1. **Observation 6:** reworded. Within-set slopes are flatter in the past and ≥ +0.2 sets only; the learned not-past slopes are steeper. A new line under T15f gives Fiducial's lead II slopes to six decimals: ≥ +0.2 and all agree to three decimals only.
2. **Independent check:** now also recomputes part F (slope, intercept, r, fitted value at t) per set, with its own closed-form OLS.
3. **H.2:** T11c's sign note added to the header.
4. **Observation 13:** "matches" → "consistent with". New sentence under T15e: alarm-capable run counts are not alarm counts.
5. **Observation 11:** "inside this episode" added.
6. **H.1:** +25 dB row added; the header says which rows are new against T10d.
7. **Commit line:** updated.
8. **Observation 17 (optional check):** rewritten. Learned-1L's two outside V2 ≥ +0.2 runs do start a ≥ +0.2 alarm, one per seed at baseline. It is scored TP because it lasts into a V2 ≥ +0.1 episode. This contradicts correction 1 of the definitions.

## Definitions in short

- **Windows:** set A, i.e. the labelled 10 s grid windows. Reference = median `.16a` `ee` of the window's beats. Excluded record–lead pairs are not scored; 15 records. Window centre = 10 k + 5 s.
- **Thresholds:** inclusive, past at ≤ −0.10, ≥ +0.10 or ≥ +0.20 mV. Values ≥ +0.20 are also past +0.10.
- **Inside an episode:** window centre in `[onset_breach_s, end_actual_s]` of an episode of the same lead.
- **Run:** a maximal sequence of past windows.
  - A window with a value that is not past ends the run.
  - A window without a value, or rejected by the gate, neither counts nor ends it.
- **Measures:**
  - time past = 10 s × windows past;
  - longest run = 10 s × (windows − 1);
  - alarm-capable run = ≥ 7 windows (≤ −0.1, ≥ +0.2) or ≥ 61 windows (≥ +0.1).
- **Bias:** mean of (estimate − reference).

## Observations

Descriptive and hand-written. Each number is taken from the tables below. Baseline unless stated.

### B. Error per set (T15b)

1. **Lead II: the learned models' small overall bias combines two opposite-signed sets.**
   - Overall: Learned-1L +0.0033 ± 0.0010 mV, Learned-2L +0.0020 ± 0.0023 mV.
   - Past set (reference ≤ −0.1): +0.0433 ± 0.0021 and +0.0490 ± 0.0009 mV, so the estimates are shallower than the reference.
   - Not past: −0.0089 ± 0.0007 and −0.0124 ± 0.0032 mV.
   - Fiducial is negative in both sets: −0.0352 (past) and −0.0296 mV (not past).
   - On the Fiducial windows (common basis), the learned past-set bias is +0.0371 ± 0.0019 and +0.0403 ± 0.0011 mV. Coverage changes the size of the bias, not its sign.
2. **Lead V2: signs differ by set for the learned models only.**
   - Past set (≥ +0.1), all three negative: Learned-1L −0.0196 ± 0.0010, Learned-2L −0.0261 ± 0.0017, Fiducial −0.0554 mV.
   - Not past: learned positive (+0.0263 ± 0.0009 and +0.0211 ± 0.0019 mV), Fiducial negative (−0.0314 mV).
   - On the common basis the signs are the same (past −0.0207 ± 0.0007 and −0.0250 ± 0.0021; not past +0.0275 ± 0.0009 and +0.0231 ± 0.0017 mV).
3. **≥ +0.2 mV set: every estimator reads below the reference.**
   - Lead II: Learned-1L −0.1016 ± 0.0085, Learned-2L −0.0753 ± 0.0021, Fiducial −0.2350 mV.
   - V2: −0.1047 ± 0.0040, −0.0833 ± 0.0030, −0.1018 mV.
   - For the learned models MAE and |bias| differ by at most 0.0001 mV, so almost every window is read below its reference.
   - These windows lie almost entirely inside episodes (T15g): all 1,005 on lead II, and 2,562 of 2,582 on V2.

### F. Fits per set (T15f)

4. **Fitted estimate at the lead II threshold (−0.1 mV):**
   - Full-range line: −0.0809 ± 0.0018 (Learned-1L) and −0.0800 ± 0.0017 mV (Learned-2L).
   - Past-set fit: −0.1011 ± 0.0044 and −0.1021 ± 0.0028 mV.
   - Not-past fit: −0.0909 ± 0.0011 and −0.0942 ± 0.0045 mV.
   - Fiducial: −0.1273 (all), −0.1438 (past), −0.1101 mV (not past).
   - This agrees with correction 3 of the definitions: the full-range line misdescribes the threshold region.
5. **Fitted estimate at the V2 threshold (+0.1 mV):**
   - Full-range line: 0.1023 ± 0.0006 (Learned-1L), 0.0967 ± 0.0005 (Learned-2L), 0.0560 mV (Fiducial).
   - Past-set fit: 0.1149 ± 0.0030, 0.1012 ± 0.0014, 0.0648 mV.
6. **Within-set slopes against the full-range slope** (r is lowered by the cut, so it is not comparable across sets):
   - **Past sets, flatter for every estimator.** Lead II: Learned-1L 0.494 ± 0.067 vs 0.702 ± 0.016, Learned-2L 0.418 ± 0.027 vs 0.661 ± 0.011, Fiducial 0.879 vs 0.935. V2: 0.071 ± 0.054 vs 0.374 ± 0.012, 0.265 ± 0.014 vs 0.389 ± 0.037, Fiducial 0.465 vs 0.670.
   - **≥ +0.2 sets, flatter.** Lead II: 0.064 ± 0.007, −0.047 ± 0.060, Fiducial 0.935. V2: 0.115 ± 0.043, 0.101 ± 0.018, Fiducial 0.147.
     - Fiducial's lead II ≥ +0.2 slope (0.934585) matches its full-range slope (0.934880) to three decimals only; to six decimals they differ (line under T15f).
   - **Not-past sets, steeper for the learned models.** Lead II 0.813 ± 0.004 and 0.811 ± 0.015 vs 0.702 and 0.661; V2 0.550 ± 0.017 and 0.503 ± 0.049 vs 0.374 and 0.389.
     - Fiducial's not-past slope is flatter on lead II (0.795 vs 0.935) and steeper on V2 (0.783 vs 0.670).

### D. Inside gold-standard episodes (T15d)

7. **Lead II, ≤ −0.1 mV · 1 min (65 episodes).**
   - **Detected (TP):** estimate time past is close to the reference's. Pooled ratio Fiducial 0.90, Learned-1L 0.85 ± 0.04, Learned-2L 0.81 ± 0.01; median per-episode ratio 1.07, 0.99 ± 0.02, 1.01 ± 0.01.
   - **Missed (FN), learned:** the estimate is past for much less time. Learned-1L 14.0 ± 1.0 episodes, pooled 0.33 ± 0.08; Learned-2L 12.0 ± 2.0 episodes, pooled 0.21 ± 0.06.
   - **Missed (FN), Fiducial (2 episodes):** the estimate is past longer than the reference (pooled 1.17), but split into more runs (median 6.5 vs 3.0), none of them alarm-capable.
8. **Missed episodes: no estimator ever had a long enough run.**
   - In every FN group (both leads, both conditions, all estimators), 0 % of episodes have an alarm-capable estimate run.
   - The reference in the same episodes has a median of 1.0 (lead II) or 2.0 (V2) alarm-capable runs.
9. **V2, ≥ +0.1 mV · 10 min (30 episodes).**
   - **Detected (TP):** pooled ratio Fiducial 0.63 (7 episodes), Learned-1L 0.97 ± 0.02 (18.7 ± 1.2 episodes), Learned-2L 0.87 ± 0.06 (19.3 ± 0.6 episodes).
   - **Missed (FN):**
     - Fiducial: 23 episodes. Σ estimate time past 18,120 s against Σ reference 187,080 s (pooled 0.10, median 0.07).
     - Learned-1L: 11.3 ± 1.2 episodes, pooled 0.16 ± 0.04.
     - Learned-2L: 10.7 ± 0.6 episodes, pooled 0.24 ± 0.14.
   - **Fragmentation in missed episodes:** the estimate's past windows split into more runs than the reference's. Median Fiducial 11.0 vs 7.0; Learned-1L 21.5 ± 3.8 vs 9.0 ± 0.9; Learned-2L 25.5 ± 16.6 vs 6.0 ± 1.0.
10. **Gated: pooled ratios for detected episodes are lower.**
    - Lead II: Fiducial 0.69, Learned-1L 0.66 ± 0.03, Learned-2L 0.63 ± 0.01.
    - V2: 0.51, 0.87 ± 0.01, 0.71 ± 0.06.
    - Gated estimate time counts only the windows the gate keeps, while reference time counts every labelled window, so these ratios include the gate's coverage.
11. **Minor criteria** (text lines below T15d).
    - **Credit by another criterion:** the scorer matches an alarm to an episode by overlap, whatever the alarm's criterion. Which alarm credited each episode is in T11 part 2c.
    - **Lead II ≥ +0.2 (s20201):**
      - Reference: past 3,410 s, longest run 1,180 s.
      - No estimator has a single window past +0.2 inside this episode, in either condition. Outside episodes some do (T15e).
      - The learned models are TP in 3 of 3 seeds through ≥ +0.1 mV · 10 min alarms; Fiducial is FN.
    - **V2 ≥ +0.2 (2 episodes, s20141):**
      - Learned: 0 s past in both episodes, TP in 3 of 3 seeds, again through ≥ +0.1 alarms.
      - Fiducial: 50 s past and TP in the first episode (through a ≥ +0.1 alarm); 0 s and FN in the second.
    - **Lead II ≥ +0.1 (3 episodes):**
      - s20141: every estimator FN; learned 0 s past against the reference's 1,850 s.
      - s20201, first episode: learned time past is close to the reference's (1,863 ± 47 and 1,883 ± 6 s vs 1,920 s), TP in 3 of 3 seeds; Fiducial 0 s, FN.
      - s20201, second episode: again close (8,543 ± 150 and 8,633 ± 35 s vs 8,840 s), TP; Fiducial 50 s, TP at baseline through a ≤ −0.1 mV alarm (54,550–54,900 s), FN when gated.

### E. Outside gold-standard episodes (T15e, T15e-x)

12. **The reference itself:**
    - Outside alarm-capable runs: 16 on lead II at ≤ −0.1 and 7 on V2 at ≥ +0.1; 0 for the other four pairs.
    - Each of the 9 false-positive alarms of the reference-window benchmark contains one of these runs (T15e-x).
13. **Lead II, ≥ +0.1 mV:**
    - Learned-1L has 3.7 ± 0.6 outside alarm-capable runs (gated 3.7 ± 1.5), with a longest outside run of 1,373 ± 98 s.
    - Learned-2L, Fiducial and the reference have none; the reference's longest outside run is 270 s.
    - In Learned-1L's alarm-capable runs the median share of reference windows past +0.1 is 0.00. This is consistent with its 2.3 lead II ≥ +0.1 · 10 min false-positive alarms per seed (T11f). The counts differ (3.7 runs, 2.3 alarms) because several runs can fall into one alarm: alarm-capable runs are not alarms (sentence under T15e).
14. **V2, ≤ −0.1 mV:**
    - Fiducial: 189 outside runs, 5 of them alarm-capable (gated 93 and 3).
    - Reference: 2 runs, none alarm-capable. Learned: at most 3.3 ± 2.1 runs, none alarm-capable.
    - Fiducial's 3 V2 false-positive alarms (all ≤ −0.1, T11f) each contain one of these outside alarm-capable runs at baseline (T15e-x). For the one gated exception, see 18.
15. **V2, ≥ +0.1 mV:**
    - Outside alarm-capable runs: Learned-1L 53.3 ± 2.3, Learned-2L 41.3 ± 13.1, Fiducial 0, reference 7.
    - Time past outside: 191,927 ± 12,883 s, 157,427 ± 5,696 s, 15,660 s and 50,630 s respectively.
    - Longest outside run: Learned-1L 7,020 ± 672 s, Learned-2L 4,317 ± 1,631 s, reference 1,030 s.
    - In the learned alarm-capable runs, a median of 0.09 ± 0.02 (Learned-1L) and 0.13 ± 0.10 (Learned-2L) of the labelled windows have a reference ≥ +0.1.
16. **Lead II, ≤ −0.1 mV:**
    - Outside alarm-capable runs: Fiducial 134, Learned-1L 87.0 ± 18.7, Learned-2L 139.3 ± 65.5, reference 16.
    - Median reference share past in those runs: 0.00, 0.17 ± 0.05 and 0.12 ± 0.05.
17. **V2, ≥ +0.2 mV:**
    - Learned-1L has 2.0 outside alarm-capable runs in every seed (longest 110 s), both in s20231 V2: window centres 18,435–18,545 s, then 18,885/18,895–18,975 s. Learned-2L, Fiducial and the reference have none.
    - At baseline, the first run starts a ≥ +0.2 mV · 1 min alarm at 18,500 s in every seed, and the second run falls inside it.
      - The alarm lasts until 32,300 s (S1) or 31,740 s (S2, S3) and overlaps the V2 ≥ +0.1 episode that breaches at 20,706 s.
      - The scorer credits it as the TP for that episode (T11 part 2c), so it is not a false positive. This is why T11f lists no ≥ +0.2 false-positive alarm.
      - It is Learned-1L's only ≥ +0.2 alarm in each seed. Gated: no ≥ +0.2 alarm and no outside alarm-capable ≥ +0.2 run.
    - This corrects correction 1 of the definitions ("this produced no ≥ +0.2 alarm (T11f)"): it produced one ≥ +0.2 alarm per seed, scored TP, and no false positive.

18. **Nearly every false-positive alarm contains an outside alarm-capable run of its own criterion (T15e-x):**
    - Baseline: Fiducial 26/26, Learned-1L 113/113, Learned-2L 89/89 (seeds pooled), reference 9/9.
    - Gated: Learned-1L 72/72, Learned-2L 60/60, Fiducial 20/21.
    - **The one exception:** gated Fiducial, s20141 V2 ≤ −0.1, alarm 34,170–34,930 s. Its 19-window run touches the V2 ≥ +0.2 episode that ends at 34,109.8 s, so under the span rule the run is touching. The alarm itself starts once the 60 s warm-up completes, after the episode end, so the scorer counts it as a false positive.
    - So an alarm that overlaps an episode cannot be a false positive, but a run that touches an episode can still produce one. The span rule is kept; footnote ¹ under T15e.
19. **Span rule vs window rule:** they disagree on 0 of 96,676 estimate runs and 0 of 3,298 reference runs.

### G. Distribution (T15g)

20. **Windows past the main threshold lie mostly inside episodes:**
    - Lead II past (≤ −0.1): 24,684 of 25,941 (95.2 %).
    - V2 past (≥ +0.1): 32,918 of 38,241 (86.1 %).
    - ≥ +0.2: lead II 1,005 of 1,005, V2 2,562 of 2,582 (99.2 %).
    - The not-past sets are 10.3 % (lead II, 8,698 windows) and 11.1 % (V2, 6,214) inside.

### Checks (in full below)

- **Driver (`CHECKS.txt`):** all pass.
  - B all/own and F all/own reproduce T1 and T12a exactly. (This needs round-trip float parsing of the CSVs; with pandas' default parser, values come back up to 1 ulp off.)
  - Past and ≥ +0.2 n equal T11a; common n equals the Fiducial n.
  - D longest runs equal T11 `est_persist_s` and `label_persist_s` for all 1,414 episode rows; TP/FN equal T5c.
  - E outside past windows equal T11 part1 n_E (78 rows), and the reference equals n_L.
  - G totals and inside n equal T1 and `t14_inside_outside`.
- **Gated Fiducial (report-only):** the difference from T11 part1 n_E is 0 in all six pairs. The gate decisions at the NeuroKit anchor and at the learned grid anchor (one sample apart) differ on only 7 of 238,490 NeuroKit windows.
- **Independent check:** 0 differences.
  - A/B: 112 rows (max |MAE diff| 9.7e-17 mV).
  - F (added after the writing chat's check; closed-form OLS): 56 rows, max |diff| 1.6e-15 (slope, intercept, r, fitted at t).
  - D: 1,414 episode rows.
  - E: 90 rows.
  - All three fault injections are caught (a changed label changes B and F; a flipped window changes a run count).
- **Fixed during the run:** the overlap test between FP alarms and runs is now inclusive at the boundary. Fiducial anchors sit on the window's end edge, so the alarm onset coincides with the run's last window edge. With the strict test, one baseline Fiducial alarm (s20101 II) had wrongly appeared as an exception.

<!-- tables -->

## Tables

Generated by `src/scripts/final/fin_step7_t15_report.py` from `Tasks/final/runs/step7_t15/`.

### T15a/c. Window sets and window-level crossings

The part-A sets and their n are in T15b (n columns) and T15g (inside vs outside). Part C (missed and false window-level crossings, instantaneous, no duration) is not recomputed: it is T11a (all windows) and T11b (inside vs outside), both conditions, in `docs/reports/2026-11-27_threshold_crossing.md`; for the two main pairs, baseline, also `t14_near_threshold` (b) in RESULTS_FINAL.md. ≥ +0.2 mV: T11a rows ≥ +0.2.

### T15b. Error per window set (baseline)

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

### T15d. Inside gold-standard episodes: estimate vs reference time past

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

### T15e. Outside gold-standard episodes: runs past each threshold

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

### T15e-x. False-positive alarms against the outside alarm-capable runs of their criterion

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

Exceptions (FP alarms without an outside alarm-capable run):

| condition | series | seed | record | lead | criterion | alarm onset (s) | alarm end (s) | touching alarm-capable run | any overlapping run | longest overlapping run (windows) |
|---|---|---|---|---|---|--:|--:|---|---|--:|
| gated | Fiducial | - | s20141 | V2 | ≤ −0.1 mV · 1 min | 34170.0 | 34930.0 | yes | yes | 19 |

### T15f. Fits per window set (baseline, own windows)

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

### T15g. Reference values inside vs outside episodes (baseline)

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

## Previews of the bundled RESULTS_FINAL additions (H.1, H.2; existing data, nothing computed)

### H.1. T10d with Fiducial added: SQI threshold sweep (rodrigues2021 gate)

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

### H.2. T11c mean error by label distance (baseline), next to `t14_near_threshold` (a)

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

## Checks

`CHECKS.txt` (driver, written before the outputs):

```
PASS  B all/own n, MAE, bias, RMSE = T1 exactly (14/14 estimator-seed-lead rows)
PASS  B past + not past = all in n (exact) and in the sums of absolute and signed error (|diff| <= 1e-8 mV), every estimator-seed-lead-basis (28 rows)
PASS  B past and >= +0.2 n (own) = T11a n with L and = plan (II 25,941 / Fiducial 21,101; V2 38,241 / 29,857; >= +0.2: II 1,005 / 975, V2 2,582 / 2,317) (28/28)
PASS  B common n = Fiducial n for every estimator (II 89,372; V2 70,883)
PASS  B Fiducial common = own (every set)
PASS  F all/own slope and r = T1, intercept = T12a (the source of t14_accuracy), exactly (14/14)
PASS  G totals = T1 n (II 110,783; V2 94,475)
PASS  G inside n = t14_inside_outside (II 33,382; V2 39,132)
PASS  G n per set: all = histogram total, per lead
PASS  D 101 episodes in every condition-estimator-seed set, keys = T11 part 2a (1414 rows = 14 x 101)
PASS  D estimate longest run = T11 est_persist_s, every episode (1414/1414)
PASS  D reference longest run = T11 label_persist_s, and gives T11d label reaches (1414/1414)
PASS  D outcome, FSM windows, valid windows and labelled windows per episode = T11 part 2a
PASS  D TP / FN per lead = T5c (28/28 condition-estimator-seed-lead rows)
PASS  D identities: past <= valid windows; time past = 10 s x past
PASS  E estimate past windows outside episodes, labelled windows only (outside runs + outside windows of touching runs) = T11 part1 n_E outside: baseline every estimator, gated learned (78/78 rows)
NOTE  gate decisions at the NeuroKit anchor (sqi_nk) vs the learned grid anchor (sqi_grid, one sample earlier) differ on 7 of 238,490 NeuroKit windows (both leads, masked pairs included)
NOTE  E gated Fiducial (own gate at the NeuroKit anchor) vs T11 part1 n_E outside (gate at the learned grid anchor), report only: II le-0.1: 4345 vs 4345 (diff +0); II ge0.1: 129 vs 129 (diff +0); II ge0.2: 4 vs 4 (diff +0); V2 le-0.1: 178 vs 178 (diff +0); V2 ge0.1: 874 vs 874 (diff +0); V2 ge0.2: 3 vs 3 (diff +0)
PASS  E reference past windows outside episodes = T11 part1 n_L outside (baseline, learned row: every labelled window has a value), 6 pairs
PASS  E identities: every run >= 1 window; labelled outside + labelled inside <= windows (estimate), = windows (reference); a run touching by the window rule also touches by the span rule
NOTE  E runs where the span rule and the window rule disagree: estimate 0 of 96676 runs (alarm-capable: 0); reference 0 of 3298
NOTE  E FP alarms (clean, L1, all seeds pooled) containing an outside alarm-capable run of their criterion: 113 of 113 (exceptions with a touching alarm-capable run: 0; with no alarm-capable run: 0)
NOTE  E FP alarms (clean, L2, all seeds pooled) containing an outside alarm-capable run of their criterion: 89 of 89 (exceptions with a touching alarm-capable run: 0; with no alarm-capable run: 0)
NOTE  E FP alarms (clean, NK-PR, all seeds pooled) containing an outside alarm-capable run of their criterion: 26 of 26 (exceptions with a touching alarm-capable run: 0; with no alarm-capable run: 0)
NOTE  E FP alarms (clean, reference, all seeds pooled) containing an outside alarm-capable run of their criterion: 9 of 9 (exceptions with a touching alarm-capable run: 0; with no alarm-capable run: 0)
NOTE  E FP alarms (gated, L1, all seeds pooled) containing an outside alarm-capable run of their criterion: 72 of 72 (exceptions with a touching alarm-capable run: 0; with no alarm-capable run: 0)
NOTE  E FP alarms (gated, L2, all seeds pooled) containing an outside alarm-capable run of their criterion: 60 of 60 (exceptions with a touching alarm-capable run: 0; with no alarm-capable run: 0)
NOTE  E FP alarms (gated, NK-PR, all seeds pooled) containing an outside alarm-capable run of their criterion: 20 of 21 (exceptions with a touching alarm-capable run: 1; with no alarm-capable run: 0)
PASS  E reference-window benchmark FP alarms re-matched with the scorer's matcher = 9 (9)
ALL PASS
```

`INDEPENDENT_CHECKS.txt` (`check_t15_independent.py`):

```
PASS  F per set (slope, intercept, r, fitted at t) recomputed with closed-form OLS: 56 rows; n identical; max |diff| slope 7.8e-16, intercept 1.4e-16, r 1.6e-15, fitted_at_t 1.9e-16 (tolerance 1e-9)
PASS  A/B n and MAE recomputed: 112 rows; n differences 0; max |MAE diff| 9.7e-17 mV
PASS  D per episode, estimate and reference: windows past, runs, time past, longest run, alarm-capable runs recomputed: 1414 episode rows, rows with a difference: 0
PASS  E outside runs and outside alarm-capable runs (span rule) recomputed: 90 rows, differences: 0
PASS  fault injection: one changed lead II label changes part-B values (56 rows differ)
PASS  fault injection: the same changed label changes part-F values (28 rows differ)
PASS  fault injection: one flipped reference window (s20011 II, k 53) changes the outside run count against the driver (521 -> 520)
ALL PASS
```
