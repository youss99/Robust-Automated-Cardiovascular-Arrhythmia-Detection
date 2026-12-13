#!/usr/bin/env python3
"""Tables of the T15 window-set analysis (fin_step7_t15.py outputs) -> docs/reports/2026-12-12_t15_window_sets.md (tables part).
Reads only Tasks/final/runs/step7_t15/*.csv, CHECKS.txt, INDEPENDENT_CHECKS.txt; the H.1 / H.2 previews read step7_t10/T10_A4b_sweep.csv, step7_t14/T14_fiducial_sweep.csv and step7_t11/part1_near_all.csv. Learned rows: per-seed statistic, then mean ± SD (ddof 1) over
S1–S3. The hand-written part above the marker <!-- tables --> is kept on rerun."""
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("/home/student/GIT/Tasks/final/runs/step7_t15")
MD = Path(__file__).resolve().parents[3] / "docs" / "reports" / "2026-12-12_t15_window_sets.md"
NAME = {"NK-PR": "Fiducial", "L1": "Learned-1L (pretrained)", "L2": "Learned-2L (pretrained)", "reference": "reference"}
PIPES = ["NK-PR", "L1", "L2"]
CN = {"clean": "baseline", "gated": "gated"}
TN = {"le-0.1": "≤ −0.1 mV", "ge0.1": "≥ +0.1 mV", "ge0.2": "≥ +0.2 mV"}
SN = {"II": {"all": "all", "past": "≤ −0.1 (past)", "not_past": "> −0.1 (not past)", "ge0.2": "≥ +0.2"},
      "V2": {"all": "all", "past": "≥ +0.1 (past)", "not_past": "< +0.1 (not past)", "ge0.2": "≥ +0.2"}}
CRN = {"≤ -0.1 mV · 1 min": "≤ −0.1 mV · 1 min", "≥ 0.1 mV · 10 min": "≥ +0.1 mV · 10 min", "≥ 0.2 mV · 1 min": "≥ +0.2 mV · 1 min"}
MAINC = {"II": "≤ -0.1 mV · 1 min", "V2": "≥ 0.1 mV · 10 min"}


def rd(name):
    return pd.read_csv(D / name, float_precision="round_trip").astype({"seed": str})


def pm(x, d=3):
    x = np.asarray(x, float)
    if len(x) == 0 or not np.isfinite(x).all():
        return "–" if len(x) == 0 or not np.isfinite(x).any() else pm(x[np.isfinite(x)], d) + f" ({int(np.isfinite(x).sum())} seeds)"
    if len(x) == 1 or np.all(x == x[0]):
        return f"{x[0]:,.{d}f}"
    return f"{x.mean():,.{d}f} ± {x.std(ddof=1):,.{d}f}"


def seeds(p):
    return ["S1", "S2", "S3"] if p in ("L1", "L2") else ["-"]


# ------------------------------------------------------------------ B
def t_ab(out):
    AB = rd("partAB_error_all.csv")
    out += ["### T15b. Error per window set (baseline)", "",
            "Set A windows with a value; sets by the reference value. own = each estimator on its own windows with a value (all/own = T1 = Table 5.3); "
            "common = the windows where Fiducial has a value (Fiducial: common = own, not repeated). Bias = mean of (estimate − reference). "
            "MAE, bias, RMSE in mV. Learned: mean ± SD over S1–S3 (n the same for every seed).", "",
            "| lead | set | estimator | basis | n | MAE | bias | RMSE |", "|---|---|---|---|--:|--:|--:|--:|"]
    for L in ("II", "V2"):
        for sn in ("all", "past", "not_past", "ge0.2"):
            first = True
            for basis in ("own", "common"):
                for p in PIPES:
                    if basis == "common" and p == "NK-PR":
                        continue
                    q = AB[(AB.lead == L) & (AB.set == sn) & (AB.basis == basis) & (AB.pipeline == p)]
                    out.append(f"| {L if first else ''} | {SN[L][sn] if first else ''} | {NAME[p]} | {basis} | {pm(q.n, 0)} | {pm(q.MAE, 4)} | {pm(q.bias, 4)} | {pm(q.RMSE, 4)} |")
                    first = False
    out.append("")


# ------------------------------------------------------------------ D
def d_summary(DD):
    rows = []
    for (cond, p, s, L, crit, oc), g in DD.groupby(["condition", "pipeline", "seed", "lead", "criterion", "outcome"]):
        nz = g[g.ref_time_past_s > 0]
        ratio = nz.est_time_past_s / nz.ref_time_past_s
        rows.append(dict(condition=cond, pipeline=p, seed=s, lead=L, criterion=crit, outcome=oc, episodes=len(g),
                         pooled=g.est_time_past_s.sum() / g.ref_time_past_s.sum() if g.ref_time_past_s.sum() > 0 else np.nan,
                         med=ratio.median() if len(nz) else np.nan, q1=ratio.quantile(0.25) if len(nz) else np.nan, q3=ratio.quantile(0.75) if len(nz) else np.nan,
                         ref_zero=int((g.ref_time_past_s == 0).sum()), est_time=g.est_time_past_s.sum(), ref_time=g.ref_time_past_s.sum(),
                         med_runs_est=g.est_runs.median(), med_runs_ref=g.ref_runs.median(), med_ar_est=g.est_alarm_runs.median(), med_ar_ref=g.ref_alarm_runs.median(),
                         share_ar=(g.est_alarm_runs >= 1).mean()))
    return pd.DataFrame(rows)


def t_d(out):
    DD = rd("partD_episodes_all.csv")
    S = d_summary(DD)
    S.to_csv(D / "partD_summary_per_seed.csv", index=False)
    out += ["### T15d. Inside gold-standard episodes: estimate vs reference time past", "",
            "Per episode, threshold = the episode's own criterion. Estimate: its FSM input windows with centre in [onset_breach_s, end_actual_s] "
            "(gated: its own FSM gate, as T11 part 2); reference: the labelled windows in the same span (always the baseline labels). Windows without a value "
            "(gated: or rejected by the gate) neither count nor end a run. Time past = 10 s × windows past. Alarm-capable run: ≥ 7 windows (≤ −0.1), ≥ 61 "
            "windows (≥ +0.1). Outcome (TP/FN) from the stored alarm files (= T5c). Pooled ratio = Σ estimate time past ÷ Σ reference time past; median ratio "
            "[IQR] over the episodes with reference time past > 0 (those with 0 counted in 'ref = 0'). Runs and alarm-capable runs: median over episodes, "
            "estimate / reference. Learned: each statistic per seed, then mean ± SD over S1–S3 (the episode split by outcome can differ by seed; "
            "IQR bounds are seed means).", ""]
    for L in ("II", "V2"):
        crit = MAINC[L]
        out += [f"**Lead {L}, {CRN[crit]}** ({int(((DD.condition == 'clean') & (DD.pipeline == 'NK-PR') & (DD.lead == L) & (DD.criterion == crit)).sum())} episodes)", "",
                "| condition | estimator | outcome | episodes | Σ est time past (s) | Σ ref time past (s) | pooled ratio | median ratio [IQR] | ref = 0 | median runs est / ref | median alarm-capable runs est / ref | share with ≥ 1 alarm-capable est run |",
                "|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
        for cond in ("clean", "gated"):
            for p in PIPES:
                for oc in ("TP", "FN"):
                    q = S[(S.condition == cond) & (S.pipeline == p) & (S.lead == L) & (S.criterion == crit) & (S.outcome == oc)]
                    q = q.set_index("seed").reindex(seeds(p))
                    q["episodes"] = q.episodes.fillna(0)
                    out.append(f"| {CN[cond]} | {NAME[p]} | {oc} | {pm(q.episodes, 1 if p != 'NK-PR' else 0)} | {pm(q.est_time, 0)} | {pm(q.ref_time, 0)} | {pm(q.pooled, 2)} | "
                               f"{pm(q.med, 2)} [{pm([q.q1.mean()], 2)}–{pm([q.q3.mean()], 2)}] | {pm(q.ref_zero, 1 if p != 'NK-PR' else 0)} | "
                               f"{pm(q.med_runs_est, 1)} / {pm(q.med_runs_ref, 1)} | {pm(q.med_ar_est, 1)} / {pm(q.med_ar_ref, 1)} | {pm(q.share_ar * 100, 0)} % |")
        out.append("")
    # text lines: the minor criteria, one line per episode
    for L, crit, label in (("II", "≥ 0.2 mV · 1 min", "≥ +0.2 mV · 1 min"), ("V2", "≥ 0.2 mV · 1 min", "≥ +0.2 mV · 1 min"), ("II", "≥ 0.1 mV · 10 min", "≥ +0.1 mV · 10 min")):
        e = DD[(DD.lead == L) & (DD.criterion == crit)]
        out.append(f"Text line, lead {L} {label} episodes ({e[(e.condition == 'clean') & (e.pipeline == 'NK-PR')].shape[0]}). Per episode: reference time past / longest run / alarm-capable runs; "
                   "then each estimator (baseline; gated in brackets) time past, longest run, alarm-capable runs, outcome (learned: mean ± SD; outcome TP in n of 3 seeds):")
        out.append("")
        for (rec, a0), g in e.groupby(["record", "onset_breach_s"]):
            r = g.iloc[0]
            parts = []
            for p in PIPES:
                txt = []
                for cond in ("clean", "gated"):
                    q = g[(g.pipeline == p) & (g.condition == cond)]
                    oc = q.outcome.iloc[0] if p == "NK-PR" else f"TP {int((q.outcome == 'TP').sum())}/3"
                    txt.append(f"{pm(q.est_time_past_s, 0)} s, {pm(q.est_longest_s, 0)} s, {pm(q.est_alarm_runs, 1 if p != 'NK-PR' else 0)}, {oc}")
                parts.append(f"{NAME[p]} {txt[0]} ({txt[1]})")
            out.append(f"- {rec} (onset {a0:.0f} s, {r.end_actual_s - a0:.0f} s to end): reference {r.ref_time_past_s:.0f} s / {r.ref_longest_s:.0f} s / {r.ref_alarm_runs}; " + "; ".join(parts) + ".")
        out.append("")


# ------------------------------------------------------------------ E
def t_e(out):
    ES = rd("partE_summary_all.csv")
    XT = rd("partE_fp_crosstab.csv")
    E = rd("partE_runs_all.csv")
    ER = rd("partE_runs_reference.csv")
    out += ["### T15e. Outside gold-standard episodes: runs past each threshold", "",
            "Runs over each record–lead's full series (estimate: its FSM input windows, gated with its own FSM gate; reference: the labelled windows), then "
            "classified by span: touching if [first window centre, last window centre] overlaps an episode of the same lead ([onset_breach_s, end_actual_s]), "
            "else outside. Columns describe the outside runs only; touching runs are counted in the last column (they belong to T15d). Run length = 10 s × "
            "(windows − 1); time past = 10 s × windows. Alarm-capable: ≥ 7 windows (≤ −0.1, ≥ +0.2), ≥ 61 (≥ +0.1). Ref share past = share of the run's "
            "labelled windows whose reference meets the threshold (median over the estimate's outside alarm-capable runs; as T11f). The reference rows use the "
            "baseline labels and are the same in both conditions. Learned: mean ± SD over S1–S3.", "",
            "| lead | threshold | condition | series | outside runs | outside alarm-capable runs | time past (s) | median run length (s) | max run length (s) | median ref share past in alarm-capable runs | touching runs |",
            "|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|"]
    # footnotes: FP alarms whose only alarm-capable run touches an episode (Youss 2026-12-12: span rule kept, footnote in this table)
    DE = rd("partD_episodes_all.csv")
    DE = DE[(DE.condition == "clean") & (DE.pipeline == "NK-PR")]
    ex = XT[~XT.has_outside_alarm_run & XT.has_touching_alarm_run]
    marks, notes = {}, []
    for i, x in enumerate(ex.itertuples(), 1):
        sup = "¹²³⁴⁵⁶⁷⁸⁹"[i - 1]
        marks[(x.condition, x.pipeline, x.lead, x.threshold)] = marks.get((x.condition, x.pipeline, x.lead, x.threshold), "") + sup
        r = E[(E.condition == x.condition) & (E.pipeline == x.pipeline) & (E.seed == x.seed) & (E.record == x.record) & (E.lead == x.lead) & (E.threshold == x.threshold)
              & (E.cls == "touching") & E.alarm_capable & (E.first_centre_s - 5 <= x.end_actual_s) & (E.last_centre_s + 5 >= x.onset_actual_s)].iloc[0]
        ep = DE[(DE.record == x.record) & (DE.lead == x.lead) & (DE.onset_breach_s <= r.last_centre_s) & (DE.end_actual_s >= r.first_centre_s)].iloc[0]
        notes.append(f"{sup} {CN[x.condition].capitalize()} {NAME[x.pipeline]}{'' if x.seed == '-' else ' ' + x.seed}, {x.record} {x.lead}: one false-positive alarm "
                     f"({CRN.get(x.criterion, x.criterion)}, {x.onset_actual_s:,.0f}–{x.end_actual_s:,.0f} s) comes from a run counted under touching runs, not outside. "
                     f"The {r.windows}-window run (window centres {r.first_centre_s:,.0f}–{r.last_centre_s:,.0f} s) touches the {CRN[ep.criterion]} episode that ends "
                     f"at {ep.end_actual_s:,.1f} s; the alarm starts after the episode end, once the warm-up completes, so the scorer counts it as a false positive. "
                     "The span rule is kept (Youss 2026-12-12).")
    for L in ("II", "V2"):
        for t in TN:
            first = True
            r = ES[(ES.pipeline == "reference") & (ES.lead == L) & (ES.threshold == t)]
            out.append(f"| {L} | {TN[t]} | both | reference | {pm(r.runs, 0)} | {pm(r.alarm_runs, 0)} | {pm(r.time_past_s, 0)} | {pm(r.median_length_s, 0)} | {pm(r.max_length_s, 0)} | – | {pm(r.touching_runs, 0)} |")
            for cond in ("clean", "gated"):
                for p in PIPES:
                    q = ES[(ES.condition == cond) & (ES.pipeline == p) & (ES.lead == L) & (ES.threshold == t)]
                    d = 0 if p == "NK-PR" else 1
                    out.append(f"| | | {CN[cond]} | {NAME[p]}{marks.get((cond, p, L, t), '')} | {pm(q.runs, d)} | {pm(q.alarm_runs, d)} | {pm(q.time_past_s, 0)} | {pm(q.median_length_s, 0)} | {pm(q.max_length_s, 0)} | "
                               f"{pm(q.median_ref_share_alarm_runs, 2)} | {pm(q.touching_runs, d)} |")
    out.append("")
    out += [n + "\n" for n in notes]
    nd, nde = int((E.cls != E.cls_window_rule).sum()), int((ER.cls != ER.cls_window_rule).sum())
    out += [f"Span rule vs window rule (touching if any counted window's centre is inside an episode): the two disagree on {nd} of {len(E):,} estimate runs "
            f"(all conditions, estimators and seeds) and {nde} of {len(ER):,} reference runs.", ""]
    ar = ES[(ES.condition == "clean") & (ES.pipeline == "L2") & (ES.lead == "II") & (ES.threshold == "le-0.1")].alarm_runs
    fpn = XT[(XT.condition == "clean") & (XT.pipeline == "L2") & (XT.lead == "II") & (XT.threshold == "le-0.1")].groupby("seed").size().reindex(["S1", "S2", "S3"], fill_value=0)
    out += [f"Alarm-capable run counts are not alarm counts: several runs can fall into one alarm (for example Learned-2L lead II ≤ −0.1 mV, baseline: "
            f"{pm(ar, 1)} outside alarm-capable runs against {pm(fpn, 1)} false-positive alarms per seed, T11 part 2b). The one-to-one result is only that "
            "every false-positive alarm contains such a run (T15e-x).", ""]
    out += ["### T15e-x. False-positive alarms against the outside alarm-capable runs of their criterion", "",
            "FP alarms: T11 part 2b (estimators) and the reference-window benchmark's alarms (`step7_extra/ceiling_alarms_baseline.csv`, FP by the scorer's "
            "matcher). An alarm contains a run when the run's window span ([first centre − 5 s, last centre + 5 s]) overlaps the alarm span "
            "[onset_actual_s, end_actual_s], boundaries included, in the same record, lead and criterion threshold (combined criteria: ≥ +0.1). Boundaries are "
            "included because the alarm onset is the anchor of the window that completes the warm-up, and Fiducial anchors lie on the window's end edge. "
            "Counts pooled over seeds.", "",
            "| condition | series | FP alarms | with an outside alarm-capable run | with only a touching alarm-capable run | with no alarm-capable run |",
            "|---|---|--:|--:|--:|--:|"]
    for (cond, p), g in XT.groupby(["condition", "pipeline"], sort=False):
        out.append(f"| {CN[cond]} | {NAME[p]}{' (3 seeds pooled)' if p in ('L1', 'L2') else ''} | {len(g)} | {int(g.has_outside_alarm_run.sum())} | "
                   f"{int((~g.has_outside_alarm_run & g.has_touching_alarm_run).sum())} | {int((~g.has_outside_alarm_run & ~g.has_touching_alarm_run).sum())} |")
    out.append("")
    ex = XT[~XT.has_outside_alarm_run]
    if len(ex):
        out += ["Exceptions (FP alarms without an outside alarm-capable run):", "",
                "| condition | series | seed | record | lead | criterion | alarm onset (s) | alarm end (s) | touching alarm-capable run | any overlapping run | longest overlapping run (windows) |",
                "|---|---|---|---|---|---|--:|--:|---|---|--:|"]
        for r in ex.itertuples():
            out.append(f"| {CN[r.condition]} | {NAME[r.pipeline]} | {r.seed} | {r.record} | {r.lead} | {CRN.get(r.criterion, r.criterion)} | {r.onset_actual_s:.1f} | {r.end_actual_s:.1f} | "
                       f"{'yes' if r.has_touching_alarm_run else 'no'} | {'yes' if r.has_any_run else 'no'} | {r.longest_overlapping_run_windows} |")
        out.append("")


# ------------------------------------------------------------------ F, G
def t_f(out):
    F = rd("partF_fit_all.csv")
    out += ["### T15f. Fits per window set (baseline, own windows)", "",
            "OLS of estimate on reference per set (np.polyfit, as T1). Fitted at t = slope × t + intercept, with t = the lead's main threshold (II −0.1, V2 +0.1) "
            "for all / past / not past and +0.2 mV for ≥ +0.2. A cut on the reference does not bias the slope but lowers r, so r is not comparable across sets. "
            "Learned: mean ± SD over S1–S3. Intercepts are in `partF_fit_all.csv`.", "",
            "| lead | set | estimator | n | slope | r | t (mV) | fitted at t (mV) |", "|---|---|---|--:|--:|--:|--:|--:|"]
    for L in ("II", "V2"):
        for sn in ("all", "past", "not_past", "ge0.2"):
            for j, p in enumerate(PIPES):
                q = F[(F.lead == L) & (F.set == sn) & (F.pipeline == p)]
                out.append(f"| {L if j == 0 else ''} | {SN[L][sn] if j == 0 else ''} | {NAME[p]} | {pm(q.n, 0)} | {pm(q.slope, 3)} | {pm(q.r, 3)} | {q.t.iloc[0]:+.2f} | {pm(q.fitted_at_t, 4)} |")
    out.append("")
    fl = F[(F.pipeline == "NK-PR") & (F.lead == "II")].set_index("set").slope
    out += [f"Fiducial lead II slopes to six decimals: all {fl['all']:.6f}, ≥ +0.2 {fl['ge0.2']:.6f}, past {fl['past']:.6f}, not past {fl['not_past']:.6f} "
            "(all and ≥ +0.2 agree to three decimals only).", ""]


def t_g(out):
    N = rd("partG_n_per_set.csv") if "seed" in pd.read_csv(D / "partG_n_per_set.csv", nrows=1) else pd.read_csv(D / "partG_n_per_set.csv")
    out += ["### T15g. Reference values inside vs outside episodes (baseline)", "",
            "All labelled set A windows (the reference does not depend on the estimator). Histogram (0.01 mV bins, left edge, −0.60 to +0.89 mV; values outside "
            "the range in the end bins): `docs/figdata/ref_hist_inside_outside.csv` (= `Tasks/final/runs/step7_t15/partG_ref_hist_inside_outside.csv`).", "",
            "| lead | set | n inside | n outside | n total | share inside (%) |", "|---|---|--:|--:|--:|--:|"]
    for L in ("II", "V2"):
        for sn in ("all", "past", "not_past", "ge0.2"):
            q = N[(N.lead == L) & (N.set == sn)].set_index("region").n
            out.append(f"| {L} | {SN[L][sn]} | {q.inside:,} | {q.outside:,} | {q.inside + q.outside:,} | {100 * q.inside / (q.inside + q.outside):.1f} |")
    out.append("")


RUNS = Path("/home/student/GIT/Tasks/final/runs")


def h_previews(out):
    """H.1 / H.2 previews (existing data, nothing computed): for Youss to approve before they become RESULTS_FINAL blocks."""
    A = pd.read_csv(RUNS / "step7_t10/T10_A4b_sweep.csv")
    Fd = pd.read_csv(RUNS / "step7_t14/T14_fiducial_sweep.csv")
    TH = [-20, -15, -10, -5, 0, 5, 6, 8, 9, 10, 15, 20, 25]
    exp = {6: (66, 21, 35, 0.702), 8: (71, 13, 30, 0.768), 10: (66, 5, 35, 0.767)}
    got = {t: tuple(Fd[Fd.threshold_db == t][["TP", "FP", "FN"]].iloc[0].astype(int)) + (round(float(Fd[Fd.threshold_db == t].F1.iloc[0]), 3),) for t in exp}
    assert got == exp, got
    out += ["## Previews of the bundled RESULTS_FINAL additions (H.1, H.2; existing data, nothing computed)", "",
            "### H.1. T10d with Fiducial added: SQI threshold sweep (rodrigues2021 gate)", "",
            "Every 5 dB from −20 to +25 plus 6 (main), 8 and 9 dB (the existing T10d shows −20 to +20 and 6 dB; +25, 8 and 9 dB are added here). Learned rows: `step7_t10/T10_A4b_sweep.csv` (S1, as T10d); Fiducial rows: "
            "`step7_t14/T14_fiducial_sweep.csv` (= the Fiducial rows of `docs/figdata/sqi_sweep.csv`). Kept %: share of the labelled windows the gate keeps; "
            "learned rows at the learned grid anchor (sqi_grid), Fiducial rows with its own gate at the NeuroKit anchor (sqi_nk), so the two kept % columns are not "
            "computed on the same anchors (the gate decisions differ on 7 of 238,490 NeuroKit windows, T15 CHECKS). Fiducial gated MAE was never computed: –. "
            f"Expected values confirmed (TP/FP/FN, F1): " + "; ".join(f"{t} dB {v[0]}/{v[1]}/{v[2]}, {v[3]:.3f}" for t, v in exp.items()) + ".", "",
            "| threshold (dB) | estimator | TP | FP | FN | F1 | II kept % | II MAE (mV) | V2 kept % | V2 MAE (mV) |", "|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for t in TH:
        lab = f"{t:+d}" + (" (main)" if t == 6 else "")
        for p in ("L1", "L2"):
            r = A[(A.threshold_db == t) & (A.pipeline == p)].iloc[0]
            f4 = lambda v: f"{v:.4f}" if np.isfinite(v) else "–"
            out.append(f"| {lab} | {NAME[p]}, S1 | {r.TP} | {r.FP} | {r.FN} | {r.F1:.3f} | {r.kept_pct_II:.1f} | {f4(r.MAE_gated_II)} | {r.kept_pct_V2:.1f} | {f4(r.MAE_gated_V2)} |")
        r = Fd[Fd.threshold_db == t].iloc[0]
        out.append(f"| {lab} | Fiducial | {r.TP} | {r.FP} | {r.FN} | {r.F1:.3f} | {r.kept_pct_II:.1f} | – | {r.kept_pct_V2:.1f} | – |")
    out.append("")
    N = pd.read_csv(RUNS / "step7_t11/part1_near_all.csv").astype({"seed": str})
    N = N[N.condition == "clean"]
    out += ["### H.2. T11c mean error by label distance (baseline), next to `t14_near_threshold` (a)", "",
            "New block (the t14 block stays unchanged). Source `step7_t11/part1_near_all.csv`, condition clean (= T11c baseline). Mean error = estimate − label (mV), "
            "on the windows of each bin with a value; n as in `t14_near_threshold` (a). As in T11c: for ≥ conditions a positive error moves the estimate toward "
            "meeting the threshold; for ≤ −0.1 a negative error does. Learned: mean ± SD over S1–S3.", "",
            "| criterion | side | label distance (mV) | n (learned) | n (Fiducial) | Learned-1L (pretrained): mean error | Learned-2L (pretrained): mean error | Fiducial: mean error |",
            "|---|---|---|--:|--:|--:|--:|--:|"]
    for L, t, cl in (("II", "le-0.1", "lead II, ≤ −0.1 mV"), ("V2", "ge0.1", "lead V2, ≥ +0.1 mV")):
        for side, sl in (("L", "past"), ("notL", "not past")):
            for lo, hi, bl in ((0.0, 0.025, "0–0.025"), (0.025, 0.05, "0.025–0.05"), (0.05, np.inf, "≥ 0.05")):
                q = N[(N.lead == L) & (N.threshold == t) & (N.side == side) & (N.bin_lo == lo)]
                g = {p: q[q.pipeline == p] for p in PIPES}
                out.append(f"| {cl} | {sl} | {bl} | {pm(g['L1'].n, 0)} | {pm(g['NK-PR'].n, 0)} | {pm(g['L1'].mean_err, 4)} | {pm(g['L2'].mean_err, 4)} | {pm(g['NK-PR'].mean_err, 4)} |")
    out.append("")


def main():
    out = ["<!-- tables -->", "", "## Tables", "",
           "Generated by `src/scripts/final/fin_step7_t15_report.py` from `Tasks/final/runs/step7_t15/`.", "",
           "### T15a/c. Window sets and window-level crossings", "",
           "The part-A sets and their n are in T15b (n columns) and T15g (inside vs outside). Part C (missed and false window-level crossings, instantaneous, no "
           "duration) is not recomputed: it is T11a (all windows) and T11b (inside vs outside), both conditions, in `docs/reports/2026-11-27_threshold_crossing.md`; "
           "for the two main pairs, baseline, also `t14_near_threshold` (b) in RESULTS_FINAL.md. ≥ +0.2 mV: T11a rows ≥ +0.2.", ""]
    t_ab(out)
    t_d(out)
    t_e(out)
    t_f(out)
    t_g(out)
    h_previews(out)
    out += ["## Checks", "", "`CHECKS.txt` (driver, written before the outputs):", "", "```", (D / "CHECKS.txt").read_text().rstrip(), "```", "",
            "`INDEPENDENT_CHECKS.txt` (`check_t15_independent.py`):", "", "```",
            (D / "INDEPENDENT_CHECKS.txt").read_text().rstrip() if (D / "INDEPENDENT_CHECKS.txt").exists() else "(not run)", "```", ""]
    head = MD.read_text().split("<!-- tables -->")[0] if MD.exists() else "# T15. Window sets (M4 analysis)\n\n(hand-written part to be added)\n\n"
    MD.write_text(head + "\n".join(out))
    print("wrote", MD)


if __name__ == "__main__":
    main()
