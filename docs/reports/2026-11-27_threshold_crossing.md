# T11. Threshold crossing: does ST-estimation error change alarm decisions? (RQ3)

2026-11-27, VM. Descriptive analysis, not part of `RESULTS_FINAL.md` (the user decides what goes in). No retraining, no inference and no FSM re-run. Inputs are the stored step-6 predictions, the step-5 NeuroKit values and gate table, the oracle window labels and the tier-1 alarm files (`Tasks/final/runs/step7/alarms/`). They are read through `fin_step7_tier1.py` (imported, unchanged), so windows, labels, anchors and the gate are those of T1, T3, T4, T5 and T5c.

- Driver: `src/scripts/final/fin_step7_t11.py`
- Tables: `src/scripts/final/fin_step7_t11_report.py`
- Independent check: `src/scripts/final/check_t11_independent.py`
- Outputs: `Tasks/final/runs/step7_t11/`. There is one CSV per part per pipeline and seed (`part1_crossing_*`, `part1_near_*`, `part2a_episodes_*`, `part2b_fp_alarms_*`, `part2c_tp_alarms_*`), plus combined `*_all.csv`, `CHECKS.txt` and `INDEPENDENT_CHECKS.txt`.

Pipelines:
- Fiducial
- Learned-1L (pretrained)
- Learned-2L (pretrained)
- Extra rows in T11a and T11d, and in every CSV: Learned-1L and Learned-2L (supervised-only), which are the end-to-end runs used in A1.

Learned rows are computed per training seed (S1–S3) and reported as mean ± SD (ddof 1).

Conditions:
- **Baseline** (primary).
- **Gated** (secondary): artifact estimates (NSTDB `em`, noise seed 42) against the baseline labels. In Part 1, the windows are those the 6 dB rodrigues2021 gate keeps at the learned grid anchor, the same for every pipeline (T4/T7). In Part 2, each pipeline's own FSM gate is used, exactly as when its alarms were made (learned: SQI at the learned anchor; Fiducial: SQI at the NeuroKit anchor).

## Thresholds in the FSM code

These are taken from `ltst_pipeline/old_fsm_gs.run_fsm_on_record` and the constants `T_WU_01, T_WU_02, T_WU_NEG, T_CD = 600, 60, 60, 30`. The same thresholds apply to both leads: the lead tag is used only for labelling.

**Criteria, as you expected:**

| criterion | start (from REST) | continues while | duration |
|---|---|---|---|
| ST ≤ −0.1 mV · 1 min | `st <= -0.10` | `st <= -0.10` | 60 s (`T_WU_NEG`) |
| ST ≥ +0.1 mV · 10 min | `st >= 0.10` (and `< 0.20`) | `st >= 0.10` (values ≥ 0.20 keep this timer running) | 600 s (`T_WU_01`) |
| ST ≥ +0.2 mV · 1 min | `st >= 0.20` | `st >= 0.20` (a value in [0.10, 0.20) resets this timer; the 10-min timer continues) | 60 s (`T_WU_02`) |

How a duration builds up:
- **Timer:** it starts at 0 at the first qualifying window, and each later qualifying window adds the time since the previous FSM sample (10 s).
- **1-min criterion:** needs 7 consecutive qualifying windows.
- **10-min criterion:** needs 61.

Skipped windows:
- **No value (NaN):** the window updates the previous-sample time and is otherwise skipped, so it neither counts nor resets.
- **SQI not good (gated):** the warm-up does not start, and a running warm-up is frozen in the same way.

**Alarm end (not asked, but it matters for offsets):**
- ALARM → COOLDOWN when `|st| <= 0.05`.
- COOLDOWN → ALARM when `|st| >= 0.10`.
- The alarm ends after 30 s of cooldown (`T_CD`).

## Definitions

- **Windows (Part 1):** set A, i.e. the labelled 10 s grid windows (label = median `.16a` `ee` of the window's beats). Excluded record–lead pairs are not scored; 15 records.
- **Inside a gold-standard episode:** the window centre falls within an episode of the same lead, from its first breach to its end (`[onset_breach_s, end_actual_s]`).
- **Part 2 episode windows:** the FSM input windows, centre in the same span.
- **Persistence:** 10 s × (consecutive meeting windows − 1), as the FSM counts it, skipping windows without a value or rejected by the gate.
- **Part 2 outcomes:** from the stored alarm files through the scorer's matcher (`nk_core.match_episodes`). Nothing else is scored again, and the outcomes reproduce T5c exactly (checks below).

## Observations

These are descriptive only and hand-written. Each number is taken from the tables below. Baseline unless stated.

1. **Lead II, ≤ −0.1 mV** (the criterion of 65 of the 69 lead II episodes), T11a and T11c.
   - **Missed crossings:** the learned systems miss 21.3 ± 4.4 % (Learned-1L) and 23.7 ± 1.1 % (Learned-2L) of the labelled crossing windows. Fiducial misses 2.5 %.
   - **Where the learned misses are:** mostly within 0.025 mV of the threshold (43.2 % and 51.0 % missed there; 3–4 % at ≥ 0.05 mV beyond it). On the crossing side the learned mean error is positive, so the estimates sit closer to zero than the label. It grows from about +0.005–0.009 mV near the threshold to +0.078–0.087 mV further out. This is the shrinkage seen in T3.
   - **Fiducial** reads low in every bin (mean error −0.026 to −0.042 mV). It therefore misses few crossings, but its false-crossing rate is about twice as high: 11.3 % vs 5.4 % and 6.1 %, and 42.9 % within 0.025 mV on the non-crossing side.
2. **Lead II, ≥ +0.2 mV.**
   - **No crossing is reproduced:** no pipeline reads ≥ 0.2 mV on any of the 1,005 labelled windows that cross it (all in s20201). Every pipeline has a missed rate of 100 %.
   - **Size of the under-read:** learned mean error −0.06 to −0.14 mV; Fiducial about −0.23 to −0.24 mV.
   - **The episode is still detected:** the 1 lead II episode with this criterion is detected by every learned seed, but only through a ≥ +0.1 mV · 10 min alarm, with an onset delay of 377–2,547 s (`part2c_tp_alarms_*`). The same holds for the 2 V2 episodes: no credited alarm uses the ≥ +0.2 mV criterion.
3. **Lead V2, ≥ +0.1 mV** (the criterion of 30 of the 32 V2 episodes).
   - **Learned false crossings:** 35.6 ± 2.1 % (Learned-1L) and 26.5 ± 1.2 % (Learned-2L) of the non-crossing windows read above the threshold. On the non-crossing side the learned mean error is positive in every bin (+0.010 to +0.040 mV). This is the small-|ST| over-read seen in T3.
   - **Learned missed crossings:** 32.9 % and 34.4 %.
   - **Fiducial** misses 64.1 % of the crossing windows it has a value for (mean error −0.044 to −0.082 mV on the crossing side). A further 8,384 crossing windows have no Fiducial value. Its false-crossing rate is 2.9 %.
4. **Episodes (T11d, T11e).**
   - **FN episodes never reach the required duration:** in every FN episode, for every pipeline, seed and condition, the estimate never stays past the episode's threshold for the required duration inside the episode.
   - **The window labels do reach it** in almost all of these FN episodes. Baseline examples:
     - Learned-1L: lead II 13.0 of 15.0, V2 11.3 of 11.3.
     - Learned-2L: lead II 12.0 of 13.0, V2 10.7 of 10.7.
     - Fiducial: lead II 5 of 5, V2 24 of 24.
   - **Share of windows past the threshold:** low in FN episodes (median 0.01–0.17) and high in TP episodes (0.60–0.94).
   - **Longest run in V2 FN episodes:** median 20–107 s, against the 600 s that the ≥ +0.1 mV criterion requires.
   - **So FN episodes coincide with estimates that do not stay past the threshold long enough while the window labels do.** On lead II this is the ≤ −0.1 mV criterion for the learned systems (14.0 and 12.0 FN). On V2 it is the ≥ +0.1 mV criterion, mostly for Fiducial (23 FN vs 11.3 and 10.7).
5. **False-positive alarms (T11f).**
   - **The label rarely meets the criterion:** the median share of an FP alarm's windows where the label meets the alarm's criterion is 0.000–0.042 (baseline). In 3.3–11 alarms per pipeline and lead that share is exactly 0. At most 0.7 alarms per seed have a share ≥ 0.5. So the FP alarms come from estimates crossing where the window label does not, not from labels past the threshold without a gold-standard episode.
   - **Lead II FPs** are ≤ −0.1 mV alarms (Fiducial 23 of 23; Learned-2L 21.3 of 21.3; Learned-1L 25.0 of 27.3).
   - **V2 learned FPs** are all ≥ +0.1 mV · 10 min alarms (10.3 and 8.3), and they are long (median about 4,800–5,100 s). This matches the V2 false crossings in point 3.
   - **Fiducial's 3 V2 FPs** are ≤ −0.1 mV alarms.
   - **Gated:** the same pattern, with fewer but longer V2 learned FPs (5.0 and 3.3).
6. **Timing of TP alarms (T11g).**
   - **Lead II, learned:** no systematic late onset or early offset. Median onset delay +10 s (Learned-1L) and −28 s (Learned-2L); median offset difference +8 s and +16 s. About half of the onsets are late (29.3 of 54.0; 25.7 of 56.0).
   - **V2, Fiducial:** all 8 detected episodes start late (median +1,120 s), and 7 of 8 end early (median −8,473 s). This coincides with its under-reading on V2 (point 3).
   - **Large negative delays** (Fiducial lead II; learned V2) are alarms that start before the episode and cover several episodes.
7. **Gated vs baseline:** the window-level rates change little (T11a gated vs baseline: at most 2.5 percentage points for any main pipeline and threshold). The episode and FP patterns are the same.

**Limits:**
- **Window labels vs the gold standard:** the window labels (the median of a window's beats) are not the beat-level series the gold standard was built from. That is why the labels do not reach the duration in a few FN episodes.
- **Persistence is per criterion:** it ignores the FSM's interactions (another criterion's warm-up, a running alarm, cooldown). It is what the estimates allow, not a re-run of the FSM.
- **Small V2 ≤ −0.1 mV set:** only 3 labelled windows cross this threshold, so its rates are not informative.

**Nothing in this analysis disagrees with the existing tables:**
- the window counts equal T1 and T3, and the gated counts equal T4;
- the episode outcomes and FP counts equal T5c (per lead) and T5 (union) for every seed, the supervised-only runs included.

<!-- tables -->
## Tables

### T11a (baseline). Window-level crossings, all windows

Window set: baseline: clean estimates and clean labels, all labelled set A windows; excluded record–lead pairs not scored; 15 records. L = label meets the condition, E = estimate meets it (instantaneous comparison, no duration). Counts on windows with a value. Missed rate = missed / n with L; false rate = false / n without L. Fiducial: labelled windows with L but no Fiducial value (the FSM skips them) are counted separately, not as missed. Learned: mean ± SD over S1–S3 (n and n with L are the same for every seed).

| lead | threshold | pipeline | n with value | n with L | n with E | missed | missed rate % | false | false rate % | L, no value |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| II | ≤ −0.1 mV | Fiducial | 89372 | 21101 | 28306.0 | 532.0 | 2.5 | 7737.0 | 11.3 | 4840 |
|  |  | Learned-1L (pretrained) | 110783 | 25941 | 24978.0 ± 773.5 | 5521.3 ± 1137.6 | 21.3 ± 4.4 | 4558.3 ± 565.3 | 5.4 ± 0.7 | – |
|  |  | Learned-2L (pretrained) | 110783 | 25941 | 24955.7 ± 1618.4 | 6157.0 ± 290.1 | 23.7 ± 1.1 | 5171.7 ± 1335.1 | 6.1 ± 1.6 | – |
|  |  | Learned-1L (supervised-only) | 110783 | 25941 | 25788.7 ± 1399.7 | 6925.3 ± 684.5 | 26.7 ± 2.6 | 6773.0 ± 791.7 | 8.0 ± 0.9 | – |
|  |  | Learned-2L (supervised-only) | 110783 | 25941 | 22211.3 ± 908.4 | 8996.7 ± 298.6 | 34.7 ± 1.2 | 5267.0 ± 641.1 | 6.2 ± 0.8 | – |
| II | ≥ +0.1 mV | Fiducial | 89372 | 2322 | 192.0 | 2234.0 | 96.2 | 104.0 | 0.1 | 317 |
|  |  | Learned-1L (pretrained) | 110783 | 2639 | 2595.3 ± 289.8 | 1209.0 ± 40.0 | 45.8 ± 1.5 | 1165.3 ± 327.3 | 1.1 ± 0.3 | – |
|  |  | Learned-2L (pretrained) | 110783 | 2639 | 1457.0 ± 33.9 | 1210.7 ± 0.6 | 45.9 ± 0.0 | 28.7 ± 34.1 | 0.0 ± 0.0 | – |
|  |  | Learned-1L (supervised-only) | 110783 | 2639 | 2419.7 ± 902.9 | 2546.3 ± 4.9 | 96.5 ± 0.2 | 2327.0 ± 898.9 | 2.2 ± 0.8 | – |
|  |  | Learned-2L (supervised-only) | 110783 | 2639 | 463.0 ± 269.5 | 2619.7 ± 11.4 | 99.3 ± 0.4 | 443.7 ± 258.2 | 0.4 ± 0.2 | – |
| II | ≥ +0.2 mV | Fiducial | 89372 | 975 | 3.0 | 975.0 | 100.0 | 3.0 | 0.0 | 30 |
|  |  | Learned-1L (pretrained) | 110783 | 1005 | 3.7 ± 3.1 | 1005.0 | 100.0 | 3.7 ± 3.1 | 0.0 ± 0.0 | – |
|  |  | Learned-2L (pretrained) | 110783 | 1005 | 0.0 | 1005.0 | 100.0 | 0.0 | 0.0 | – |
|  |  | Learned-1L (supervised-only) | 110783 | 1005 | 17.7 ± 30.6 | 1005.0 | 100.0 | 17.7 ± 30.6 | 0.0 ± 0.0 | – |
|  |  | Learned-2L (supervised-only) | 110783 | 1005 | 0.0 | 1005.0 | 100.0 | 0.0 | 0.0 | – |
| V2 | ≤ −0.1 mV | Fiducial | 70883 | 3 | 392.0 | 1.0 | 33.3 | 390.0 | 0.6 | 0 |
|  |  | Learned-1L (pretrained) | 94475 | 3 | 3.3 ± 2.1 | 3.0 | 100.0 | 3.3 ± 2.1 | 0.0 ± 0.0 | – |
|  |  | Learned-2L (pretrained) | 94475 | 3 | 0.0 | 3.0 | 100.0 | 0.0 | 0.0 | – |
|  |  | Learned-1L (supervised-only) | 94475 | 3 | 0.0 | 3.0 | 100.0 | 0.0 | 0.0 | – |
|  |  | Learned-2L (supervised-only) | 94475 | 3 | 0.0 | 3.0 | 100.0 | 0.0 | 0.0 | – |
| V2 | ≥ +0.1 mV | Fiducial | 70883 | 29857 | 11903.0 | 19135.0 | 64.1 | 1181.0 | 2.9 | 8384 |
|  |  | Learned-1L (pretrained) | 94475 | 38241 | 45689.3 ± 1765.8 | 12585.3 ± 593.8 | 32.9 ± 1.6 | 20033.7 ± 1177.8 | 35.6 ± 2.1 | – |
|  |  | Learned-2L (pretrained) | 94475 | 38241 | 40023.3 ± 760.7 | 13141.0 ± 1274.4 | 34.4 ± 3.3 | 14923.3 ± 694.5 | 26.5 ± 1.2 | – |
|  |  | Learned-1L (supervised-only) | 94475 | 38241 | 43683.3 ± 979.8 | 14198.0 ± 392.5 | 37.1 ± 1.0 | 19640.3 ± 595.3 | 34.9 ± 1.1 | – |
|  |  | Learned-2L (supervised-only) | 94475 | 38241 | 34462.7 ± 3570.8 | 19654.3 ± 2384.4 | 51.4 ± 6.2 | 15876.0 ± 1236.6 | 28.2 ± 2.2 | – |
| V2 | ≥ +0.2 mV | Fiducial | 70883 | 2317 | 19.0 | 2311.0 | 99.7 | 13.0 | 0.0 | 265 |
|  |  | Learned-1L (pretrained) | 94475 | 2582 | 1093.0 ± 168.3 | 2575.3 ± 2.5 | 99.7 ± 0.1 | 1086.3 ± 166.5 | 1.2 ± 0.2 | – |
|  |  | Learned-2L (pretrained) | 94475 | 2582 | 5.0 ± 3.6 | 2581.7 ± 0.6 | 100.0 ± 0.0 | 4.7 ± 3.8 | 0.0 ± 0.0 | – |
|  |  | Learned-1L (supervised-only) | 94475 | 2582 | 655.0 ± 485.9 | 2580.0 ± 1.0 | 99.9 ± 0.0 | 653.0 ± 484.9 | 0.7 ± 0.5 | – |
|  |  | Learned-2L (supervised-only) | 94475 | 2582 | 397.3 ± 519.1 | 2581.0 | 100.0 | 396.3 ± 519.1 | 0.4 ± 0.6 | – |

### T11a (gated). Window-level crossings, all windows

Window set: gated: artifact estimates (NSTDB em, noise seed 42) against the baseline labels, on the set A windows the 6 dB rodrigues2021 gate keeps (at the learned grid anchor, the same windows for every pipeline, as T4/T7); excluded record–lead pairs not scored; 15 records. L = label meets the condition, E = estimate meets it (instantaneous comparison, no duration). Counts on windows with a value. Missed rate = missed / n with L; false rate = false / n without L. Fiducial: labelled windows with L but no Fiducial value (the FSM skips them) are counted separately, not as missed. Learned: mean ± SD over S1–S3 (n and n with L are the same for every seed).

| lead | threshold | pipeline | n with value | n with L | n with E | missed | missed rate % | false | false rate % | L, no value |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| II | ≤ −0.1 mV | Fiducial | 69532 | 15879 | 21368.0 | 279.0 | 1.8 | 5768.0 | 10.8 | 3912 |
|  |  | Learned-1L (pretrained) | 86707 | 19791 | 19124.0 ± 673.9 | 4045.3 ± 977.5 | 20.4 ± 4.9 | 3378.3 ± 405.7 | 5.0 ± 0.6 | – |
|  |  | Learned-2L (pretrained) | 86707 | 19791 | 18615.7 ± 1004.6 | 4679.7 ± 175.9 | 23.6 ± 0.9 | 3504.3 ± 851.7 | 5.2 ± 1.3 | – |
|  |  | Learned-1L (supervised-only) | 86707 | 19791 | 19540.0 ± 1072.0 | 5181.7 ± 553.1 | 26.2 ± 2.8 | 4930.7 ± 573.9 | 7.4 ± 0.9 | – |
|  |  | Learned-2L (supervised-only) | 86707 | 19791 | 16701.0 ± 669.6 | 6862.0 ± 179.5 | 34.7 ± 0.9 | 3772.0 ± 496.0 | 5.6 ± 0.7 | – |
| II | ≥ +0.1 mV | Fiducial | 69532 | 1904 | 160.0 | 1832.0 | 96.2 | 88.0 | 0.1 | 254 |
|  |  | Learned-1L (pretrained) | 86707 | 2158 | 2147.7 ± 235.9 | 990.0 ± 29.1 | 45.9 ± 1.4 | 979.7 ± 263.8 | 1.2 ± 0.3 | – |
|  |  | Learned-2L (pretrained) | 86707 | 2158 | 1193.7 ± 23.9 | 987.7 ± 2.1 | 45.8 ± 0.1 | 23.3 ± 25.8 | 0.0 ± 0.0 | – |
|  |  | Learned-1L (supervised-only) | 86707 | 2158 | 1955.0 ± 709.0 | 2090.3 ± 3.2 | 96.9 ± 0.1 | 1887.3 ± 706.3 | 2.2 ± 0.8 | – |
|  |  | Learned-2L (supervised-only) | 86707 | 2158 | 384.3 ± 231.4 | 2143.0 ± 8.7 | 99.3 ± 0.4 | 369.3 ± 222.8 | 0.4 ± 0.3 | – |
| II | ≥ +0.2 mV | Fiducial | 69532 | 820 | 5.0 | 820.0 | 100.0 | 5.0 | 0.0 | 22 |
|  |  | Learned-1L (pretrained) | 86707 | 842 | 3.3 ± 2.5 | 842.0 | 100.0 | 3.3 ± 2.5 | 0.0 ± 0.0 | – |
|  |  | Learned-2L (pretrained) | 86707 | 842 | 0.0 | 842.0 | 100.0 | 0.0 | 0.0 | – |
|  |  | Learned-1L (supervised-only) | 86707 | 842 | 15.0 ± 26.0 | 842.0 | 100.0 | 15.0 ± 26.0 | 0.0 ± 0.0 | – |
|  |  | Learned-2L (supervised-only) | 86707 | 842 | 0.0 | 842.0 | 100.0 | 0.0 | 0.0 | – |
| V2 | ≤ −0.1 mV | Fiducial | 53999 | 0 | 206.0 | 0.0 | – | 206.0 | 0.4 | 0 |
|  |  | Learned-1L (pretrained) | 72704 | 0 | 1.7 ± 0.6 | 0.0 | – | 1.7 ± 0.6 | 0.0 ± 0.0 | – |
|  |  | Learned-2L (pretrained) | 72704 | 0 | 0.0 | 0.0 | – | 0.0 | 0.0 | – |
|  |  | Learned-1L (supervised-only) | 72704 | 0 | 0.0 | 0.0 | – | 0.0 | 0.0 | – |
|  |  | Learned-2L (supervised-only) | 72704 | 0 | 0.0 | 0.0 | – | 0.0 | 0.0 | – |
| V2 | ≥ +0.1 mV | Fiducial | 53999 | 24524 | 9573.0 | 15636.0 | 63.8 | 685.0 | 2.3 | 7164 |
|  |  | Learned-1L (pretrained) | 72704 | 31688 | 34730.7 ± 1287.3 | 10834.7 ± 471.9 | 34.2 ± 1.5 | 13877.3 ± 817.3 | 33.8 ± 2.0 | – |
|  |  | Learned-2L (pretrained) | 72704 | 31688 | 30506.3 ± 691.3 | 11670.7 ± 984.8 | 36.8 ± 3.1 | 10489.0 ± 443.7 | 25.6 ± 1.1 | – |
|  |  | Learned-1L (supervised-only) | 72704 | 31688 | 32979.3 ± 617.5 | 12207.3 ± 211.9 | 38.5 ± 0.7 | 13498.7 ± 405.9 | 32.9 ± 1.0 | – |
|  |  | Learned-2L (supervised-only) | 72704 | 31688 | 26347.7 ± 2896.6 | 16492.3 ± 1958.4 | 52.0 ± 6.2 | 11152.0 ± 964.5 | 27.2 ± 2.4 | – |
| V2 | ≥ +0.2 mV | Fiducial | 53999 | 1987 | 29.0 | 1974.0 | 99.3 | 16.0 | 0.0 | 203 |
|  |  | Learned-1L (pretrained) | 72704 | 2190 | 801.0 ± 126.2 | 2189.0 | 100.0 | 800.0 ± 126.2 | 1.1 ± 0.2 | – |
|  |  | Learned-2L (pretrained) | 72704 | 2190 | 1.0 ± 1.0 | 2189.7 ± 0.6 | 100.0 ± 0.0 | 0.7 ± 1.2 | 0.0 ± 0.0 | – |
|  |  | Learned-1L (supervised-only) | 72704 | 2190 | 482.3 ± 394.4 | 2189.0 ± 1.0 | 100.0 ± 0.0 | 481.3 ± 395.0 | 0.7 ± 0.6 | – |
|  |  | Learned-2L (supervised-only) | 72704 | 2190 | 322.7 ± 420.2 | 2190.0 | 100.0 | 322.7 ± 420.2 | 0.5 ± 0.6 | – |

### T11b (baseline). Inside vs outside gold-standard episodes

As T11a (baseline: clean estimates and clean labels, all labelled set A windows). Inside = window centre within a gold-standard episode of the same lead, from its first breach to its end ([onset_breach_s, end_actual_s]); outside = all other windows. Rates in %. Learned: mean ± SD over S1–S3.

| lead | threshold | pipeline | n inside | n with L inside | missed rate inside | false rate inside | n outside | n with L outside | missed rate outside | false rate outside |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| II | ≤ −0.1 mV | Fiducial | 27020 | 19940 | 1.6 | 36.0 | 62352 | 1161 | 18.9 | 8.5 |
|  |  | Learned-1L (pretrained) | 33382 | 24684 | 20.4 ± 4.7 | 12.4 ± 3.9 | 77401 | 1257 | 38.0 ± 2.4 | 4.6 ± 0.3 |
|  |  | Learned-2L (pretrained) | 33382 | 24684 | 23.4 ± 0.8 | 11.5 ± 1.4 | 77401 | 1257 | 30.5 ± 7.6 | 5.5 ± 1.6 |
| II | ≥ +0.1 mV | Fiducial | 27020 | 1477 | 98.2 | 0.0 | 62352 | 845 | 92.8 | 0.2 |
|  |  | Learned-1L (pretrained) | 33382 | 1608 | 15.4 ± 2.0 | 0.0 ± 0.0 | 77401 | 1031 | 93.3 ± 0.8 | 1.5 ± 0.4 |
|  |  | Learned-2L (pretrained) | 33382 | 1608 | 13.8 ± 0.1 | 0.0 | 77401 | 1031 | 96.0 ± 0.1 | 0.0 ± 0.0 |
| II | ≥ +0.2 mV | Fiducial | 27020 | 975 | 100.0 | 0.0 | 62352 | 0 | – | 0.0 |
|  |  | Learned-1L (pretrained) | 33382 | 1005 | 100.0 | 0.0 | 77401 | 0 | – | 0.0 ± 0.0 |
|  |  | Learned-2L (pretrained) | 33382 | 1005 | 100.0 | 0.0 | 77401 | 0 | – | 0.0 |
| V2 | ≤ −0.1 mV | Fiducial | 29286 | 1 | 0.0 | 0.2 | 41597 | 2 | 50.0 | 0.8 |
|  |  | Learned-1L (pretrained) | 39132 | 1 | 100.0 | 0.0 | 55343 | 2 | 100.0 | 0.0 ± 0.0 |
|  |  | Learned-2L (pretrained) | 39132 | 1 | 100.0 | 0.0 | 55343 | 2 | 100.0 | 0.0 |
| V2 | ≥ +0.1 mV | Fiducial | 29286 | 24910 | 60.2 | 10.9 | 41597 | 4947 | 83.5 | 1.9 |
|  |  | Learned-1L (pretrained) | 39132 | 32918 | 33.3 ± 1.7 | 56.9 ± 1.2 | 55343 | 5323 | 30.6 ± 0.9 | 33.0 ± 2.3 |
|  |  | Learned-2L (pretrained) | 39132 | 32918 | 34.9 ± 3.7 | 41.9 ± 2.1 | 55343 | 5323 | 30.9 ± 1.4 | 24.6 ± 1.3 |
| V2 | ≥ +0.2 mV | Fiducial | 29286 | 2297 | 99.7 | 0.0 | 41597 | 20 | 100.0 | 0.0 |
|  |  | Learned-1L (pretrained) | 39132 | 2562 | 99.8 ± 0.1 | 2.5 ± 0.4 | 55343 | 20 | 95.0 | 0.3 ± 0.1 |
|  |  | Learned-2L (pretrained) | 39132 | 2562 | 100.0 | 0.0 | 55343 | 20 | 98.3 ± 2.9 | 0.0 ± 0.0 |

### T11b (gated). Inside vs outside gold-standard episodes

As T11a (gated: artifact estimates (NSTDB em, noise seed 42) against the baseline labels, on the set A windows the 6 dB rodrigues2021 gate keeps (at the learned grid anchor, the same windows for every pipeline, as T4/T7)). Inside = window centre within a gold-standard episode of the same lead, from its first breach to its end ([onset_breach_s, end_actual_s]); outside = all other windows. Rates in %. Learned: mean ± SD over S1–S3.

| lead | threshold | pipeline | n inside | n with L inside | missed rate inside | false rate inside | n outside | n with L outside | missed rate outside | false rate outside |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| II | ≤ −0.1 mV | Fiducial | 20797 | 15204 | 1.3 | 36.0 | 48735 | 675 | 12.3 | 7.8 |
|  |  | Learned-1L (pretrained) | 26019 | 19055 | 19.9 ± 5.2 | 12.4 ± 4.0 | 60688 | 736 | 33.4 ± 2.0 | 4.2 ± 0.2 |
|  |  | Learned-2L (pretrained) | 26019 | 19055 | 23.3 ± 0.7 | 10.9 ± 1.2 | 60688 | 736 | 31.9 ± 5.6 | 4.6 ± 1.3 |
| II | ≥ +0.1 mV | Fiducial | 20797 | 1205 | 97.9 | 0.0 | 48735 | 699 | 93.3 | 0.2 |
|  |  | Learned-1L (pretrained) | 26019 | 1298 | 13.2 ± 2.0 | 0.0 | 60688 | 860 | 95.2 ± 0.4 | 1.6 ± 0.4 |
|  |  | Learned-2L (pretrained) | 26019 | 1298 | 11.6 ± 0.3 | 0.0 | 60688 | 860 | 97.4 ± 0.2 | 0.0 ± 0.0 |
| II | ≥ +0.2 mV | Fiducial | 20797 | 820 | 100.0 | 0.0 | 48735 | 0 | – | 0.0 |
|  |  | Learned-1L (pretrained) | 26019 | 842 | 100.0 | 0.0 | 60688 | 0 | – | 0.0 ± 0.0 |
|  |  | Learned-2L (pretrained) | 26019 | 842 | 100.0 | 0.0 | 60688 | 0 | – | 0.0 |
| V2 | ≤ −0.1 mV | Fiducial | 24291 | 0 | – | 0.1 | 29708 | 0 | – | 0.6 |
|  |  | Learned-1L (pretrained) | 32684 | 0 | – | 0.0 | 40020 | 0 | – | 0.0 ± 0.0 |
|  |  | Learned-2L (pretrained) | 32684 | 0 | – | 0.0 | 40020 | 0 | – | 0.0 |
| V2 | ≥ +0.1 mV | Fiducial | 24291 | 20944 | 60.4 | 12.2 | 29708 | 3580 | 83.3 | 1.1 |
|  |  | Learned-1L (pretrained) | 32684 | 27810 | 34.6 ± 1.6 | 59.5 ± 0.5 | 40020 | 3878 | 31.3 ± 0.8 | 30.4 ± 2.2 |
|  |  | Learned-2L (pretrained) | 32684 | 27810 | 37.5 ± 3.5 | 43.3 ± 1.4 | 40020 | 3878 | 32.2 ± 0.8 | 23.2 ± 1.1 |
| V2 | ≥ +0.2 mV | Fiducial | 24291 | 1968 | 99.3 | 0.1 | 29708 | 19 | 100.0 | 0.0 |
|  |  | Learned-1L (pretrained) | 32684 | 2171 | 100.0 | 2.4 ± 0.4 | 40020 | 19 | 94.7 | 0.1 ± 0.0 |
|  |  | Learned-2L (pretrained) | 32684 | 2171 | 100.0 | 0.0 ± 0.0 | 40020 | 19 | 98.2 ± 3.0 | 0.0 ± 0.0 |

### T11c (baseline). Near-threshold breakdown

As T11a (baseline: clean estimates and clean labels, all labelled set A windows). Windows binned by the label's distance from the threshold, on the side that meets the condition (L) and the side that does not (not L); lower bound inclusive. Wrong % = missed rate on the L side, false rate on the not-L side. Mean error = estimate − label (mV); for ≥ conditions a positive error moves the estimate up (toward meeting), for ≤ −0.1 a negative error moves it toward meeting. n = windows with a value (Fiducial: its own). Learned: mean ± SD over S1–S3.

| lead | threshold | side | label distance (mV) | n (learned) | n (Fiducial) | Fiducial: wrong % | Fiducial: mean error | Learned-1L (pretrained): wrong % | Learned-1L (pretrained): mean error | Learned-2L (pretrained): wrong % | Learned-2L (pretrained): mean error |
|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| II | ≤ −0.1 mV | L | 0.000–0.025 | 7790 | 6789 | 7.4 | -0.0416 | 43.2 ± 3.6 | 0.0054 ± 0.0008 | 51.0 ± 3.6 | 0.0087 ± 0.0022 |
|  |  | L | 0.025–0.050 | 5859 | 5366 | 0.4 | -0.0416 | 28.1 ± 14.4 | 0.0209 ± 0.0051 | 30.6 ± 1.4 | 0.0222 ± 0.0015 |
|  |  | L | ≥ 0.050 | 12292 | 8946 | 0.1 | -0.0264 | 4.2 ± 4.2 | 0.0780 ± 0.0055 | 3.2 ± 0.4 | 0.0873 ± 0.0020 |
|  |  | not L | 0.000–0.025 | 11411 | 9639 | 42.9 | -0.0326 | 29.8 ± 4.1 | -0.0023 ± 0.0021 | 34.0 ± 6.7 | -0.0019 ± 0.0034 |
|  |  | not L | 0.025–0.050 | 11212 | 9203 | 23.4 | -0.0325 | 9.4 ± 1.0 | -0.0070 ± 0.0011 | 10.5 ± 4.6 | -0.0092 ± 0.0044 |
|  |  | not L | ≥ 0.050 | 62219 | 49429 | 2.9 | -0.0284 | 0.2 ± 0.0 | -0.0104 ± 0.0005 | 0.2 ± 0.1 | -0.0149 ± 0.0030 |
| II | ≥ +0.1 mV | L | 0.000–0.025 | 1156 | 912 | 93.3 | -0.0458 | 96.9 ± 0.7 | -0.0619 ± 0.0005 | 99.7 ± 0.1 | -0.0621 ± 0.0049 |
|  |  | L | 0.025–0.050 | 39 | 33 | 90.9 | -0.1282 | 80.3 ± 3.9 | -0.0730 ± 0.0028 | 78.6 ± 3.9 | -0.0696 ± 0.0055 |
|  |  | L | ≥ 0.050 | 1444 | 1377 | 98.3 | -0.2372 | 4.0 ± 2.1 | -0.0907 ± 0.0083 | 1.9 ± 0.2 | -0.0641 ± 0.0023 |
|  |  | not L | 0.000–0.025 | 5384 | 4321 | 1.1 | -0.0351 | 10.4 ± 0.5 | -0.0370 ± 0.0005 | 0.5 ± 0.6 | -0.0441 ± 0.0033 |
|  |  | not L | 0.025–0.050 | 6524 | 4552 | 0.3 | -0.0227 | 4.7 ± 0.7 | -0.0228 ± 0.0008 | 0.0 ± 0.0 | -0.0291 ± 0.0024 |
|  |  | not L | ≥ 0.050 | 96236 | 78177 | 0.1 | -0.0273 | 0.3 ± 0.3 | 0.0096 ± 0.0011 | 0.0 | 0.0085 ± 0.0025 |
| II | ≥ +0.2 mV | L | 0.000–0.025 | 560 | 549 | 100.0 | -0.2349 | 100.0 | -0.0857 ± 0.0085 | 100.0 | -0.0571 ± 0.0023 |
|  |  | L | 0.025–0.050 | 293 | 282 | 100.0 | -0.2326 | 100.0 | -0.1127 ± 0.0086 | 100.0 | -0.0888 ± 0.0021 |
|  |  | L | ≥ 0.050 | 152 | 144 | 100.0 | -0.2402 | 100.0 | -0.1390 ± 0.0084 | 100.0 | -0.1164 ± 0.0036 |
|  |  | not L | 0.000–0.025 | 381 | 360 | 0.0 | -0.2427 | 0.0 | -0.0676 ± 0.0082 | 0.0 | -0.0376 ± 0.0042 |
|  |  | not L | 0.025–0.050 | 58 | 42 | 0.0 | -0.2421 | 0.0 | -0.0532 ± 0.0061 | 0.0 | -0.0433 ± 0.0018 |
|  |  | not L | ≥ 0.050 | 109339 | 87995 | 0.0 | -0.0277 | 0.0 ± 0.0 | 0.0046 ± 0.0010 | 0.0 | 0.0029 ± 0.0023 |
| V2 | ≤ −0.1 mV | L | 0.000–0.025 | 2 | 2 | 50.0 | 0.0197 | 100.0 | 0.1421 ± 0.0145 | 100.0 | 0.1807 ± 0.0108 |
|  |  | L | 0.025–0.050 | 0 | 0 | – | – | – | – | – | – |
|  |  | L | ≥ 0.050 | 1 | 1 | 0.0 | 0.0912 | 100.0 | 0.5106 ± 0.0344 | 100.0 | 0.4302 ± 0.0529 |
|  |  | not L | 0.000–0.025 | 6 | 6 | 83.3 | -0.0206 | 0.0 | 0.0702 ± 0.0055 | 0.0 | 0.0794 ± 0.0145 |
|  |  | not L | 0.025–0.050 | 71 | 71 | 64.8 | -0.0544 | 0.0 | 0.0453 ± 0.0025 | 0.0 | 0.0455 ± 0.0151 |
|  |  | not L | ≥ 0.050 | 94395 | 70803 | 0.5 | -0.0415 | 0.0 ± 0.0 | 0.0077 ± 0.0007 | 0.0 | 0.0019 ± 0.0007 |
| V2 | ≥ +0.1 mV | L | 0.000–0.025 | 17211 | 13568 | 87.2 | -0.0444 | 37.6 ± 2.9 | 0.0033 ± 0.0022 | 42.3 ± 4.1 | -0.0060 ± 0.0015 |
|  |  | L | 0.025–0.050 | 10637 | 8394 | 51.7 | -0.0483 | 37.9 ± 3.2 | -0.0183 ± 0.0017 | 39.8 ± 4.3 | -0.0272 ± 0.0020 |
|  |  | L | ≥ 0.050 | 10393 | 7895 | 37.6 | -0.0817 | 20.1 ± 4.0 | -0.0589 ± 0.0016 | 15.7 ± 2.8 | -0.0584 ± 0.0020 |
|  |  | not L | 0.000–0.025 | 21030 | 16227 | 5.6 | -0.0351 | 58.3 ± 2.7 | 0.0175 ± 0.0005 | 46.6 ± 2.5 | 0.0098 ± 0.0008 |
|  |  | not L | 0.025–0.050 | 16659 | 10908 | 2.4 | -0.0373 | 33.1 ± 3.6 | 0.0219 ± 0.0012 | 20.9 ± 1.0 | 0.0171 ± 0.0019 |
|  |  | not L | ≥ 0.050 | 18545 | 13891 | 0.1 | -0.0224 | 12.1 ± 0.3 | 0.0403 ± 0.0013 | 8.9 ± 1.9 | 0.0376 ± 0.0034 |
| V2 | ≥ +0.2 mV | L | 0.000–0.025 | 1864 | 1635 | 100.0 | -0.0971 | 99.8 ± 0.1 | -0.0969 ± 0.0036 | 100.0 | -0.0765 ± 0.0029 |
|  |  | L | 0.025–0.050 | 566 | 536 | 99.6 | -0.1078 | 99.8 ± 0.2 | -0.1194 ± 0.0049 | 99.9 ± 0.1 | -0.0958 ± 0.0030 |
|  |  | L | ≥ 0.050 | 152 | 146 | 97.3 | -0.1316 | 98.5 ± 0.4 | -0.1466 ± 0.0060 | 100.0 | -0.1200 ± 0.0041 |
|  |  | not L | 0.000–0.025 | 2432 | 1995 | 0.1 | -0.0890 | 7.4 ± 0.6 | -0.0595 ± 0.0021 | 0.0 | -0.0585 ± 0.0019 |
|  |  | not L | 0.025–0.050 | 5379 | 3583 | 0.1 | -0.0646 | 5.1 ± 0.9 | -0.0366 ± 0.0003 | 0.0 ± 0.0 | -0.0464 ± 0.0016 |
|  |  | not L | ≥ 0.050 | 84082 | 62988 | 0.0 | -0.0364 | 0.8 ± 0.1 | 0.0160 ± 0.0009 | 0.0 ± 0.0 | 0.0094 ± 0.0009 |

### T11c (gated). Near-threshold breakdown

As T11a (gated: artifact estimates (NSTDB em, noise seed 42) against the baseline labels, on the set A windows the 6 dB rodrigues2021 gate keeps (at the learned grid anchor, the same windows for every pipeline, as T4/T7)). Windows binned by the label's distance from the threshold, on the side that meets the condition (L) and the side that does not (not L); lower bound inclusive. Wrong % = missed rate on the L side, false rate on the not-L side. Mean error = estimate − label (mV); for ≥ conditions a positive error moves the estimate up (toward meeting), for ≤ −0.1 a negative error moves it toward meeting. n = windows with a value (Fiducial: its own). Learned: mean ± SD over S1–S3.

| lead | threshold | side | label distance (mV) | n (learned) | n (Fiducial) | Fiducial: wrong % | Fiducial: mean error | Learned-1L (pretrained): wrong % | Learned-1L (pretrained): mean error | Learned-2L (pretrained): wrong % | Learned-2L (pretrained): mean error |
|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| II | ≤ −0.1 mV | L | 0.000–0.025 | 5664 | 4877 | 5.2 | -0.0441 | 41.8 ± 2.8 | 0.0045 ± 0.0003 | 52.4 ± 3.6 | 0.0094 ± 0.0024 |
|  |  | L | 0.025–0.050 | 4461 | 4067 | 0.4 | -0.0439 | 28.5 ± 15.4 | 0.0206 ± 0.0055 | 31.0 ± 0.9 | 0.0219 ± 0.0017 |
|  |  | L | ≥ 0.050 | 9666 | 6935 | 0.1 | -0.0267 | 4.2 ± 4.4 | 0.0796 ± 0.0054 | 3.4 ± 0.5 | 0.0898 ± 0.0022 |
|  |  | not L | 0.000–0.025 | 8322 | 6862 | 45.6 | -0.0339 | 30.3 ± 4.2 | -0.0047 ± 0.0020 | 31.7 ± 5.5 | -0.0006 ± 0.0029 |
|  |  | not L | 0.025–0.050 | 8476 | 6907 | 22.8 | -0.0310 | 9.3 ± 0.8 | -0.0086 ± 0.0011 | 9.4 ± 4.2 | -0.0086 ± 0.0042 |
|  |  | not L | ≥ 0.050 | 50118 | 39884 | 2.7 | -0.0279 | 0.1 ± 0.0 | -0.0109 ± 0.0005 | 0.1 ± 0.1 | -0.0151 ± 0.0030 |
| II | ≥ +0.1 mV | L | 0.000–0.025 | 957 | 750 | 93.7 | -0.0463 | 97.5 ± 0.4 | -0.0626 ± 0.0005 | 99.8 ± 0.2 | -0.0627 ± 0.0050 |
|  |  | L | 0.025–0.050 | 28 | 24 | 87.5 | -0.1062 | 77.4 ± 4.1 | -0.0701 ± 0.0025 | 77.4 ± 2.1 | -0.0694 ± 0.0057 |
|  |  | L | ≥ 0.050 | 1173 | 1130 | 98.1 | -0.2362 | 3.0 ± 2.1 | -0.0904 ± 0.0084 | 1.0 ± 0.3 | -0.0638 ± 0.0023 |
|  |  | not L | 0.000–0.025 | 4395 | 3549 | 1.2 | -0.0353 | 10.5 ± 0.4 | -0.0378 ± 0.0005 | 0.5 ± 0.6 | -0.0448 ± 0.0035 |
|  |  | not L | 0.025–0.050 | 5351 | 3727 | 0.3 | -0.0223 | 5.2 ± 0.6 | -0.0227 ± 0.0009 | 0.0 ± 0.0 | -0.0291 ± 0.0024 |
|  |  | not L | ≥ 0.050 | 74803 | 60352 | 0.1 | -0.0269 | 0.3 ± 0.3 | 0.0091 ± 0.0010 | 0.0 | 0.0090 ± 0.0023 |
| II | ≥ +0.2 mV | L | 0.000–0.025 | 451 | 442 | 100.0 | -0.2338 | 100.0 | -0.0844 ± 0.0085 | 100.0 | -0.0555 ± 0.0022 |
|  |  | L | 0.025–0.050 | 259 | 248 | 100.0 | -0.2313 | 100.0 | -0.1110 ± 0.0086 | 100.0 | -0.0871 ± 0.0021 |
|  |  | L | ≥ 0.050 | 132 | 130 | 100.0 | -0.2393 | 100.0 | -0.1388 ± 0.0085 | 100.0 | -0.1167 ± 0.0037 |
|  |  | not L | 0.000–0.025 | 289 | 278 | 0.0 | -0.2424 | 0.0 | -0.0654 ± 0.0084 | 0.0 | -0.0352 ± 0.0043 |
|  |  | not L | 0.025–0.050 | 42 | 32 | 0.0 | -0.2407 | 0.0 | -0.0494 ± 0.0059 | 0.0 | -0.0406 ± 0.0012 |
|  |  | not L | ≥ 0.050 | 85534 | 68402 | 0.0 | -0.0273 | 0.0 ± 0.0 | 0.0039 ± 0.0009 | 0.0 | 0.0031 ± 0.0022 |
| V2 | ≤ −0.1 mV | L | 0.000–0.025 | 0 | 0 | – | – | – | – | – | – |
|  |  | L | 0.025–0.050 | 0 | 0 | – | – | – | – | – | – |
|  |  | L | ≥ 0.050 | 0 | 0 | – | – | – | – | – | – |
|  |  | not L | 0.000–0.025 | 5 | 5 | 100.0 | -0.0401 | 0.0 | 0.0577 ± 0.0034 | 0.0 | 0.0609 ± 0.0159 |
|  |  | not L | 0.025–0.050 | 46 | 46 | 78.3 | -0.0581 | 0.0 | 0.0476 ± 0.0031 | 0.0 | 0.0459 ± 0.0150 |
|  |  | not L | ≥ 0.050 | 72653 | 53948 | 0.3 | -0.0420 | 0.0 ± 0.0 | 0.0052 ± 0.0006 | 0.0 | -0.0004 ± 0.0006 |
| V2 | ≥ +0.1 mV | L | 0.000–0.025 | 13594 | 10580 | 87.7 | -0.0443 | 39.4 ± 2.9 | 0.0017 ± 0.0024 | 45.0 ± 4.0 | -0.0077 ± 0.0014 |
|  |  | L | 0.025–0.050 | 9077 | 7084 | 52.1 | -0.0490 | 39.0 ± 3.0 | -0.0195 ± 0.0016 | 42.3 ± 4.0 | -0.0293 ± 0.0019 |
|  |  | L | ≥ 0.050 | 9017 | 6860 | 38.9 | -0.0826 | 21.5 ± 4.1 | -0.0603 ± 0.0016 | 19.0 ± 2.8 | -0.0601 ± 0.0021 |
|  |  | not L | 0.000–0.025 | 15353 | 11579 | 5.1 | -0.0347 | 57.0 ± 2.8 | 0.0164 ± 0.0004 | 45.2 ± 2.7 | 0.0087 ± 0.0006 |
|  |  | not L | 0.025–0.050 | 11107 | 7017 | 1.3 | -0.0376 | 31.0 ± 3.6 | 0.0207 ± 0.0010 | 19.7 ± 2.3 | 0.0170 ± 0.0014 |
|  |  | not L | ≥ 0.050 | 14556 | 10879 | 0.1 | -0.0201 | 11.6 ± 0.4 | 0.0408 ± 0.0012 | 9.3 ± 1.9 | 0.0386 ± 0.0034 |
| V2 | ≥ +0.2 mV | L | 0.000–0.025 | 1572 | 1394 | 99.6 | -0.0968 | 100.0 ± 0.0 | -0.0973 ± 0.0036 | 100.0 | -0.0773 ± 0.0031 |
|  |  | L | 0.025–0.050 | 491 | 469 | 99.6 | -0.1040 | 99.9 ± 0.1 | -0.1193 ± 0.0048 | 99.9 ± 0.1 | -0.0959 ± 0.0032 |
|  |  | L | ≥ 0.050 | 127 | 124 | 95.2 | -0.1120 | 100.0 | -0.1430 ± 0.0059 | 100.0 | -0.1112 ± 0.0047 |
|  |  | not L | 0.000–0.025 | 2097 | 1734 | 0.2 | -0.0895 | 6.5 ± 0.6 | -0.0614 ± 0.0021 | 0.0 | -0.0603 ± 0.0020 |
|  |  | not L | 0.025–0.050 | 4730 | 3139 | 0.1 | -0.0681 | 4.7 ± 0.8 | -0.0391 ± 0.0003 | 0.0 | -0.0493 ± 0.0016 |
|  |  | not L | ≥ 0.050 | 63687 | 47139 | 0.0 | -0.0361 | 0.7 ± 0.1 | 0.0145 ± 0.0009 | 0.0 ± 0.0 | 0.0081 ± 0.0008 |

### T11d. Gold-standard episodes: estimate crossing and persistence, TP vs FN

Each of the 101 gold-standard episodes (II 69, V2 32) with its outcome from the stored tier-1 alarm file (scorer's matcher; equals T5c). Share = fraction of the episode's FSM windows (window centre in [first breach, end]; windows with a value, and in the gated condition windows the pipeline's own FSM gate keeps) whose estimate meets the episode's own criterion. Persistence = the longest FSM-style run inside the episode, 10 s × (consecutive meeting windows − 1), skipping windows without a value or rejected by the gate (they neither count nor reset). Reaches = persistence ≥ the criterion's duration (60 s or 600 s). Label reaches: the same run computed on the window labels (baseline, labelled windows). Median [IQR]; learned: per-seed median and quartiles, median as mean ± SD over S1–S3, quartiles averaged; counts mean ± SD.

| condition | lead | pipeline | TP | FN | share, TP | share, FN | persistence s, TP | persistence s, FN | FN not reaching | FN where label reaches |
|---|---|---|--:|--:|---|---|---|---|--:|--:|
| baseline | II | Fiducial | 64.0 | 5.0 | 0.86 [0.67, 0.99] | 0.01 [0.00, 0.29] | 330 [155, 1358] | 0 [0, 20] | 5.0 | 5.0 |
|  |  | Learned-1L (pretrained) | 54.0 ± 1.0 | 15.0 ± 1.0 | 0.60 ± 0.02 [0.42, 0.87] | 0.17 ± 0.08 [0.05, 0.38] | 303 ± 25 [128, 1348] | 22 ± 3 [4, 33] | 15.0 ± 1.0 | 13.0 ± 1.0 |
|  |  | Learned-2L (pretrained) | 56.0 ± 2.0 | 13.0 ± 2.0 | 0.67 ± 0.04 [0.45, 0.90] | 0.08 ± 0.04 [0.02, 0.16] | 330 ± 35 [150, 1262] | 10 ± 10 [0, 30] | 13.0 ± 2.0 | 12.0 ± 2.0 |
|  |  | Learned-1L (supervised-only) | 46.7 ± 3.8 | 22.3 ± 3.8 | 0.63 ± 0.04 [0.48, 0.90] | 0.05 ± 0.01 [0.01, 0.26] | 273 ± 47 [148, 1082] | 13 ± 6 [0, 30] | 22.3 ± 3.8 | 20.7 ± 4.2 |
|  |  | Learned-2L (supervised-only) | 49.7 ± 2.1 | 19.3 ± 2.1 | 0.61 ± 0.02 [0.40, 0.88] | 0.05 ± 0.02 [0.00, 0.28] | 297 ± 32 [137, 719] | 7 ± 12 [0, 27] | 19.3 ± 2.1 | 17.3 ± 2.1 |
|  | V2 | Fiducial | 8.0 | 24.0 | 0.70 [0.51, 0.81] | 0.07 [0.01, 0.23] | 1185 [875, 1580] | 20 [0, 60] | 24.0 | 24.0 |
|  |  | Learned-1L (pretrained) | 20.7 ± 1.2 | 11.3 ± 1.2 | 0.94 ± 0.00 [0.77, 0.98] | 0.07 ± 0.02 [0.04, 0.25] | 2083 ± 426 [1139, 3855] | 42 ± 25 [13, 105] | 11.3 ± 1.2 | 11.3 ± 1.2 |
|  |  | Learned-2L (pretrained) | 21.3 ± 0.6 | 10.7 ± 0.6 | 0.83 ± 0.02 [0.69, 0.95] | 0.17 ± 0.14 [0.11, 0.27] | 1800 ± 177 [895, 2778] | 107 ± 60 [45, 237] | 10.7 ± 0.6 | 10.7 ± 0.6 |
|  |  | Learned-1L (supervised-only) | 17.0 ± 1.0 | 15.0 ± 1.0 | 0.93 ± 0.04 [0.75, 0.96] | 0.11 ± 0.05 [0.04, 0.33] | 1517 ± 248 [972, 3118] | 33 ± 15 [7, 108] | 15.0 ± 1.0 | 15.0 ± 1.0 |
|  |  | Learned-2L (supervised-only) | 14.7 ± 1.5 | 17.3 ± 1.5 | 0.95 ± 0.00 [0.77, 0.97] | 0.08 ± 0.04 [0.03, 0.27] | 1595 ± 344 [1012, 3321] | 33 ± 21 [6, 135] | 17.3 ± 1.5 | 17.3 ± 1.5 |
| gated | II | Fiducial | 59.0 | 10.0 | 0.90 [0.72, 1.00] | 0.34 [0.01, 0.40] | 270 [160, 1095] | 20 [0, 40] | 10.0 | 9.0 |
|  |  | Learned-1L (pretrained) | 55.3 ± 2.3 | 13.7 ± 2.3 | 0.59 ± 0.04 [0.37, 0.90] | 0.15 ± 0.11 [0.05, 0.36] | 223 ± 30 [105, 1112] | 17 ± 6 [5, 32] | 13.7 ± 2.3 | 11.7 ± 2.3 |
|  |  | Learned-2L (pretrained) | 55.0 ± 1.0 | 14.0 ± 1.0 | 0.70 ± 0.04 [0.48, 0.92] | 0.06 ± 0.02 [0.02, 0.18] | 297 ± 62 [129, 1148] | 7 ± 6 [0, 28] | 14.0 ± 1.0 | 12.3 ± 0.6 |
|  |  | Learned-1L (supervised-only) | 47.3 ± 3.2 | 21.7 ± 3.2 | 0.66 ± 0.02 [0.47, 0.93] | 0.03 ± 0.00 [0.01, 0.17] | 237 ± 60 [124, 885] | 12 ± 3 [0, 30] | 21.7 ± 3.2 | 20.0 ± 2.6 |
|  |  | Learned-2L (supervised-only) | 49.3 ± 3.5 | 19.7 ± 3.5 | 0.60 ± 0.04 [0.42, 0.89] | 0.05 ± 0.01 [0.00, 0.34] | 228 ± 33 [108, 602] | 5 ± 5 [0, 29] | 19.7 ± 3.5 | 17.7 ± 3.5 |
|  | V2 | Fiducial | 7.0 | 25.0 | 0.82 [0.51, 0.86] | 0.10 [0.02, 0.30] | 1280 [870, 2015] | 20 [10, 60] | 25.0 | 25.0 |
|  |  | Learned-1L (pretrained) | 20.0 | 12.0 | 0.95 ± 0.01 [0.80, 1.00] | 0.08 ± 0.04 [0.04, 0.20] | 1602 ± 272 [863, 3487] | 37 ± 16 [12, 96] | 12.0 | 12.0 |
|  |  | Learned-2L (pretrained) | 20.7 ± 2.1 | 11.3 ± 2.1 | 0.87 ± 0.07 [0.61, 0.98] | 0.21 ± 0.12 [0.11, 0.40] | 1092 ± 185 [723, 2569] | 100 ± 36 [39, 322] | 11.3 ± 2.1 | 11.3 ± 2.1 |
|  |  | Learned-1L (supervised-only) | 16.7 ± 1.2 | 15.3 ± 1.2 | 0.96 ± 0.04 [0.78, 0.99] | 0.11 ± 0.06 [0.04, 0.26] | 1460 ± 30 [811, 2784] | 28 ± 18 [5, 83] | 15.3 ± 1.2 | 15.3 ± 1.2 |
|  |  | Learned-2L (supervised-only) | 14.0 ± 1.7 | 18.0 ± 1.7 | 0.97 ± 0.01 [0.78, 1.00] | 0.10 ± 0.03 [0.02, 0.28] | 1315 ± 88 [808, 3173] | 30 ± 10 [7, 113] | 18.0 ± 1.7 | 18.0 ± 1.7 |

### T11e. FN episodes by criterion

As T11d, main pipelines. FN count per criterion (mean ± SD over S1–S3 for learned) and, in brackets, how many of them the window labels reach (same run rule). Episodes per criterion: II ≤ −0.1 mV 65, ≥ +0.1 mV 3, ≥ +0.2 mV 1; V2 ≥ +0.1 mV 30, ≥ +0.2 mV 2 (counts from the gold standard).

| condition | lead | criterion | episodes | Fiducial | Learned-1L (pretrained) | Learned-2L (pretrained) |
|---|---|---|--:|---|---|---|
| baseline | II | ≤ −0.1 mV · 1 min | 65 | 2.0 (2.0) | 14.0 ± 1.0 (12.0 ± 1.0) | 12.0 ± 2.0 (11.0 ± 2.0) |
| baseline | II | ≥ +0.1 mV · 10 min | 3 | 2.0 (2.0) | 1.0 (1.0) | 1.0 (1.0) |
| baseline | II | ≥ +0.2 mV · 1 min | 1 | 1.0 (1.0) | 0.0 (0.0) | 0.0 (0.0) |
| baseline | V2 | ≥ +0.1 mV · 10 min | 30 | 23.0 (23.0) | 11.3 ± 1.2 (11.3 ± 1.2) | 10.7 ± 0.6 (10.7 ± 0.6) |
| baseline | V2 | ≥ +0.2 mV · 1 min | 2 | 1.0 (1.0) | 0.0 (0.0) | 0.0 (0.0) |
| gated | II | ≤ −0.1 mV · 1 min | 65 | 6.0 (5.0) | 12.7 ± 2.3 (10.7 ± 2.3) | 13.0 ± 1.0 (11.3 ± 0.6) |
| gated | II | ≥ +0.1 mV · 10 min | 3 | 3.0 (3.0) | 1.0 (1.0) | 1.0 (1.0) |
| gated | II | ≥ +0.2 mV · 1 min | 1 | 1.0 (1.0) | 0.0 (0.0) | 0.0 (0.0) |
| gated | V2 | ≥ +0.1 mV · 10 min | 30 | 24.0 (24.0) | 12.0 (12.0) | 11.3 ± 2.1 (11.3 ± 2.1) |
| gated | V2 | ≥ +0.2 mV · 1 min | 2 | 1.0 (1.0) | 0.0 (0.0) | 0.0 (0.0) |

### T11f. False-positive alarms

Every alarm of the stored tier-1 alarm files that overlaps no gold-standard episode of its lead (the scorer's FP; equals T5c). Duration = end − onset (s). Share = fraction of the alarm's labelled windows (centre in [onset, end]) whose baseline label meets the alarm's criterion (≤ −0.1 mV, or ≥ +0.1 mV for ≥ +0.1 mV · 10 min). Near 0: the alarm comes from estimates crossing where the label does not; high: the label was past the threshold but no gold-standard episode was formed. Median [IQR]; learned: as T11d.

| condition | lead | pipeline | FP | ≤ −0.1 mV · 1 min | ≥ +0.1 mV · 10 min | duration s | share label meets | share = 0 | share ≥ 0.5 |
|---|---|---|--:|--:|--:|---|---|--:|--:|
| baseline | II | Fiducial | 23.0 | 23.0 | 0.0 | 710 [480, 1515] | 0.033 [0.000, 0.121] | 7.0 | 0.0 |
|  |  | Learned-1L (pretrained) | 27.3 ± 4.0 | 25.0 ± 3.6 | 2.3 ± 0.6 | 467 ± 74 [255, 773] | 0.032 ± 0.029 [0.000, 0.227] | 11.0 ± 1.7 | 0.3 ± 0.6 |
|  |  | Learned-2L (pretrained) | 21.3 ± 1.5 | 21.3 ± 1.5 | 0.0 | 482 ± 120 [315, 999] | 0.042 ± 0.025 [0.000, 0.118] | 9.0 ± 1.0 | 0.0 |
|  | V2 | Fiducial | 3.0 | 3.0 | 0.0 | 820 [700, 895] | 0.000 [0.000, 0.000] | 3.0 | 0.0 |
|  |  | Learned-1L (pretrained) | 10.3 ± 1.2 | 0.0 | 10.3 ± 1.2 | 4837 ± 1340 [1928, 10718] | 0.001 ± 0.001 [0.000, 0.047] | 5.0 ± 1.0 | 0.0 |
|  |  | Learned-2L (pretrained) | 8.3 ± 1.5 | 0.0 | 8.3 ± 1.5 | 5092 ± 1085 [1815, 9006] | 0.016 ± 0.026 [0.002, 0.130] | 3.3 ± 2.1 | 0.7 ± 0.6 |
| gated | II | Fiducial | 18.0 | 18.0 | 0.0 | 705 [412, 1605] | 0.020 [0.000, 0.109] | 7.0 | 0.0 |
|  |  | Learned-1L (pretrained) | 19.0 ± 2.6 | 17.0 ± 2.6 | 2.0 | 753 ± 81 [372, 1376] | 0.026 ± 0.027 [0.000, 0.109] | 8.7 ± 1.2 | 0.7 ± 0.6 |
|  |  | Learned-2L (pretrained) | 16.7 ± 3.1 | 16.7 ± 3.1 | 0.0 | 537 ± 141 [320, 1251] | 0.036 ± 0.016 [0.000, 0.097] | 7.0 ± 1.7 | 0.0 |
|  | V2 | Fiducial | 3.0 | 3.0 | 0.0 | 760 [695, 865] | 0.000 [0.000, 0.000] | 3.0 | 0.0 |
|  |  | Learned-1L (pretrained) | 5.0 ± 2.0 | 0.0 | 5.0 ± 2.0 | 9623 ± 1747 [6783, 34172] | 0.039 ± 0.016 [0.019, 0.081] | 0.7 ± 0.6 | 0.3 ± 0.6 |
|  |  | Learned-2L (pretrained) | 3.3 ± 2.3 | 0.0 | 3.3 ± 2.3 | 31330 ± 16968 [18283, 44572] | 0.095 ± 0.071 [0.057, 0.149] | 0.3 ± 0.6 | 0.0 |

### T11g. True-positive alarms: onset and offset against the gold standard

The credited alarm of each detected episode (scorer's matcher: the first overlapping alarm by onset). Onset delay = alarm onset − episode onset; offset difference = alarm end − episode end (s; both after the FSM warm-up, as scored). Late onset = delay > 0; early offset = difference < 0. One alarm can cover several episodes, which gives large negative delays. Median [IQR]; learned: as T11d.

| condition | lead | pipeline | TP | onset delay s | late onset | offset difference s | early offset |
|---|---|---|--:|---|--:|---|--:|
| baseline | II | Fiducial | 64.0 | -394 [-8047, 4] | 18.0 | 177 [8, 8328] | 11.0 |
|  |  | Learned-1L (pretrained) | 54.0 ± 1.0 | 10 ± 5 [-168, 194] | 29.3 ± 0.6 | 8 ± 1 [-175, 66] | 21.3 ± 2.3 |
|  |  | Learned-2L (pretrained) | 56.0 ± 2.0 | -28 ± 27 [-598, 180] | 25.7 ± 2.3 | 16 ± 11 [-91, 297] | 19.0 ± 3.0 |
|  | V2 | Fiducial | 8.0 | 1120 [482, 3184] | 8.0 | -8473 [-25243, -1665] | 7.0 |
|  |  | Learned-1L (pretrained) | 20.7 ± 1.2 | -1747 ± 1041 [-14875, 889] | 7.7 ± 1.2 | 216 ± 191 [-3985, 10913] | 6.0 ± 1.0 |
|  |  | Learned-2L (pretrained) | 21.3 ± 0.6 | -168 ± 421 [-2832, 838] | 11.0 ± 2.6 | 14 ± 11 [-387, 788] | 7.0 ± 1.0 |
| gated | II | Fiducial | 59.0 | -1712 [-10731, 5] | 16.0 | 1389 [30, 16854] | 2.0 |
|  |  | Learned-1L (pretrained) | 55.3 ± 2.3 | 10 ± 10 [-901, 194] | 29.0 | 37 ± 21 [-52, 399] | 15.0 ± 1.7 |
|  |  | Learned-2L (pretrained) | 55.0 ± 1.0 | -32 ± 39 [-2070, 179] | 26.0 ± 2.0 | 66 ± 17 [-27, 1050] | 14.0 ± 1.0 |
|  | V2 | Fiducial | 7.0 | 608 [204, 4498] | 7.0 | -73 [-10495, 331] | 4.0 |
|  |  | Learned-1L (pretrained) | 20.0 | -11971 ± 1782 [-34055, 69] | 5.0 | 16053 ± 5712 [8, 48004] | 3.7 ± 0.6 |
|  |  | Learned-2L (pretrained) | 20.7 ± 2.1 | -3608 ± 3049 [-13182, 479] | 8.0 ± 2.6 | 1252 ± 1855 [-1419, 15199] | 5.7 ± 0.6 |

## Checks

`Tasks/final/runs/step7_t11/CHECKS.txt` (fin_step7_t11.py, run before any output is written):

```
PASS  Part 1 clean: labelled windows and windows with a value = T1 windows / with_value (26/26 pipeline-seed-lead rows)
PASS  Part 1 gated: windows the gate keeps and windows with a value = T4 gated n (14/14 rows)
PASS  Part 1 identities missed + both = n_L, false + neither = n_value - n_L, both + false = n_E (468/468 rows)
PASS  Part 1 inside + outside = all for n_windows, missed, false, n_L_no_value (every row)
PASS  Part 1 clean windows per |ST| band (windows, n with value) = T3 (56/56 rows)
PASS  Part 2 episode outcomes per lead and seed = T5c TP/FP/FN/redundant (28/28 rows; clean + gated x (Fiducial + 3 + 3) x 2 leads)
PASS  Part 2 union TP/FP/FN/redundant = T5 per seed, every pipeline incl. supervised-only (26/26 rows)
PASS  Part 2a: 101 episodes in every condition-pipeline-seed (26 sets)
PASS  Part 2c: one credited TP pair per TP episode (every set)
PASS  Part 2b: number of FP alarm rows = scorer FP (every set)
```

`Tasks/final/runs/step7_t11/INDEPENDENT_CHECKS.txt` (check_t11_independent.py: separate code, imports neither the tier-1 driver nor the scorer):

```
PASS  Part 1 headline counts (region all) recomputed: 156 rows x 7 columns, differences: 0 []
PASS  Part 1 missed rates identical
PASS  Part 2a TP/FN per episode (plain overlap test): 26 sets x 101 episodes, differences: 0
PASS  Part 2a estimate reaches the criterion's persistence (own run code): differences: 0
PASS  fault injection: one changed missed count is detected
PASS  fault injection: one flipped episode outcome (baseline Fiducial) is detected by the overlap comparison
ALL PASS
```
