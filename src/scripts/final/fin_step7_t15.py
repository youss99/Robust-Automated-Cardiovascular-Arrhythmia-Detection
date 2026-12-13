#!/usr/bin/env python3
"""T15 window sets (M4 analysis; definitions docs/analysis_definitions_2026-12-12.md, confirmed by Youss 2026-12-12). Descriptive only.

No retraining, no inference, no FSM re-run. Inputs: stored step-6 predictions, step-5 NeuroKit values and gate table, the set A labels, the
gold-standard episodes and the tier-1 alarm files, read through fin_step7_tier1.py and fin_step7_t11.py (both imported, unchanged), so windows,
labels, anchors, gates, episode spans and the run rule are T11's.
Estimators: NK-PR (Fiducial), L1 / L2 (Learned-1L / -2L pretrained, S1-S3). Window centre = 10 k + 5 s. Thresholds inclusive (<= -0.10, >= 0.10,
>= 0.20; values >= 0.20 are also past 0.10). Inside an episode = centre in [onset_breach_s, end_actual_s] of an episode of the same lead.
Run rule (FSM): a run is a maximal sequence of past windows; a window with a value that is not past ends it; a window without a value (gated: or
rejected by the estimator's own FSM gate) neither counts nor ends it. Longest run = 10 s x (windows - 1); time past = 10 s x windows past;
alarm-capable = >= 1 + T_WU/10 windows (7 for <= -0.1 and >= 0.2, 61 for >= 0.1).
Part A+B (baseline) error per set (all; past / not past the lead's main threshold, II <= -0.1, V2 >= +0.1; >= +0.2) on two bases: own windows with a
        value, and common = the windows where Fiducial has a value.
Part D (baseline, gated) per gold-standard episode, threshold = its own criterion: estimate on its FSM input windows, reference on the labelled
        windows, both restricted to windows with centre in the episode (runs cut at its edges, as T11 part 2a).
Part E (baseline, gated) runs over each record-lead's full series for II and V2 x (<= -0.1, >= +0.1, >= +0.2); class by span (Youss 2026-12-12):
        touching if [first centre, last centre] overlaps an episode of the same lead, else outside. The window rule (touching if any window centre
        is inside) is kept in a column; disagreements are counted.
Part F (baseline) OLS of estimate on reference per set (own basis): slope, intercept, r, fitted estimate at the threshold.
Part G (baseline) histogram of reference values (0.01 mV bins, left edge, -0.60 to +0.89, end bins clamp), inside vs outside; n per set.
Checks first (CHECKS.txt), then outputs. Output: Tasks/final/runs/step7_t15/. Usage: <repo .venv>/bin/python -u -W ignore fin_step7_t15.py"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fin_step7_tier1 as T  # noqa: E402
import fin_step7_t11 as T11  # noqa: E402

K, G, P = T.K, T.G, T.P
RUNS = Path("/home/student/GIT/Tasks/final/runs")
OUT = RUNS / "step7_t15"
R11, R12, RT5C, REXTRA = RUNS / "step7_t11", RUNS / "step7_t12", RUNS / "step7_t5c", RUNS / "step7_extra"
FIGDATA = Path(__file__).resolve().parents[3] / "docs" / "figdata"
PIPES = ["NK-PR", "L1", "L2"]
CONDS = ("clean", "gated")
LEADS = T.LEADS
STEP = 10.0
THR = T11.THR                                  # le-0.1 / ge0.1 / ge0.2 -> (op, thr)
NEED = {"le-0.1": 1 + G.T_WU_NEG // 10, "ge0.1": 1 + G.T_WU_01 // 10, "ge0.2": 1 + G.T_WU_02 // 10}
MAIN = {"II": "le-0.1", "V2": "ge0.1"}
FIT_T = {"all": None, "past": None, "not_past": None, "ge0.2": 0.20}  # None = the lead's main threshold
CHK, OK = [], [True]


def check(ok, msg):
    OK[0] &= bool(ok)
    CHK.append(("PASS  " if ok else "FAIL  ") + msg)
    print(CHK[-1], flush=True)


def note(msg):
    CHK.append("NOTE  " + msg)
    print(CHK[-1], flush=True)


def tag(pipe, s):
    return pipe if s == "-" else f"{pipe}_{s}"


def set_masks(L, y):
    op, t = THR[MAIN[L]]
    fin = np.isfinite(y)
    past = T11.meets(y, op, t)
    return {"all": fin, "past": past, "not_past": fin & ~past, "ge0.2": T11.meets(y, "ge", 0.20)}


def runs_of(past, valid):
    """index arrays of the maximal runs of past windows over the valid windows (invalid windows neither count nor end a run)."""
    idx = np.flatnonzero(valid)
    pv = np.asarray(past, bool)[idx].astype(int)
    d = np.diff(np.r_[0, pv, 0])
    return [idx[a:b] for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def run_stats(past, valid, need):
    r = runs_of(past, valid)
    n = [len(x) for x in r]
    return dict(past=int(sum(n)), runs=len(r), time_past_s=STEP * sum(n), longest_s=T11.persist_s(max(n) if n else 0),
                alarm_runs=int(sum(x >= need for x in n)))


# ------------------------------------------------------------------ A + B, F
def part_abf(Fc):
    AB, FIT = [], []
    for L in LEADS:
        fid = Fc[("NK-PR", "-", L)]
        fid = fid[fid.y.notna()]
        common = fid.set_index(["record", "k"]).p.notna()
        for pipe in PIPES:
            for s in T11.seeds(pipe):
                f = Fc[(pipe, s, L)]
                f = f[f.y.notna()]  # = T1's q
                y, p = f.y.to_numpy(float), f.p.to_numpy(float)
                cm = common.reindex(pd.MultiIndex.from_frame(f[["record", "k"]])).to_numpy(bool)
                hv = np.isfinite(p)
                for sn, sm in set_masks(L, y).items():
                    for basis, bm in (("own", hv), ("common", hv & cm)):
                        m = sm & bm
                        r = P.reg(y[m], p[m])
                        e = p[m] - y[m]
                        AB.append(dict(pipeline=pipe, seed=s, lead=L, set=sn, basis=basis, n=r["n"], MAE=r.get("MAE", np.nan), bias=r.get("bias", np.nan),
                                       RMSE=r.get("RMSE", np.nan), sum_abs=float(np.abs(e).sum()), sum_err=float(e.sum())))
                        if basis == "own":
                            t = FIT_T[sn] if FIT_T[sn] is not None else THR[MAIN[L]][1]
                            b1, b0 = np.polyfit(y[m], p[m], 1)
                            FIT.append(dict(pipeline=pipe, seed=s, lead=L, set=sn, n=r["n"], slope=r["slope"], intercept=float(b0), r=r["r"],
                                            slope_polyfit=float(b1), t=t, fitted_at_t=float(b1 * t + b0)))
    return pd.DataFrame(AB), pd.DataFrame(FIT)


def check_abf(AB, FIT):
    t1 = pd.read_csv(T.OUT / "T1_regression_per_seed.csv", float_precision="round_trip").astype({"seed": str})
    p1 = pd.read_csv(R11 / "part1_crossing_all.csv").astype({"seed": str})
    t12 = pd.read_csv(R12 / "partA_fit_all.csv", float_precision="round_trip").astype({"seed": str})
    a = AB[(AB.set == "all") & (AB.basis == "own")]
    bad = 0
    for r in a.itertuples():
        q = t1[(t1.pipeline == r.pipeline) & (t1.seed == r.seed) & (t1.lead == r.lead)].iloc[0]
        bad += not (r.n == q.n and r.MAE == q.MAE and r.bias == q.bias and r.RMSE == q.RMSE)
    check(bad == 0 and len(a) == 14, f"B all/own n, MAE, bias, RMSE = T1 exactly ({len(a) - bad}/{len(a)} estimator-seed-lead rows)")
    pv = AB.pivot_table(index=["pipeline", "seed", "lead", "basis"], columns="set", values=["n", "sum_abs", "sum_err"], aggfunc="sum")
    okn = (pv[("n", "past")] + pv[("n", "not_past")] == pv[("n", "all")]).all()
    oks = all(np.allclose(pv[(c, "past")] + pv[(c, "not_past")], pv[(c, "all")], rtol=0, atol=1e-8) for c in ("sum_abs", "sum_err"))
    check(okn and oks, f"B past + not past = all in n (exact) and in the sums of absolute and signed error (|diff| <= 1e-8 mV), every estimator-seed-lead-basis ({len(pv)} rows)")
    exp = {("II", "past"): (25941, 21101), ("V2", "past"): (38241, 29857), ("II", "ge0.2"): (1005, 975), ("V2", "ge0.2"): (2582, 2317)}
    bad = n = 0
    for (L, sn), (nl, nf) in exp.items():
        tn = MAIN[L] if sn == "past" else "ge0.2"
        for r in AB[(AB.lead == L) & (AB.set == sn) & (AB.basis == "own")].itertuples():
            q = p1[(p1.condition == "clean") & (p1.pipeline == r.pipeline) & (p1.seed == r.seed) & (p1.lead == L) & (p1.threshold == tn) & (p1.region == "all")].iloc[0]
            n += 1
            bad += not (r.n == q.n_L == (nf if r.pipeline == "NK-PR" else nl))
    check(bad == 0, f"B past and >= +0.2 n (own) = T11a n with L and = plan (II 25,941 / Fiducial 21,101; V2 38,241 / 29,857; >= +0.2: II 1,005 / 975, V2 2,582 / 2,317) ({n - bad}/{n})")
    c = AB[(AB.set == "all") & (AB.basis == "common")]
    want = {"II": 89372, "V2": 70883}
    check(all(r.n == want[r.lead] for r in c.itertuples()), "B common n = Fiducial n for every estimator (II 89,372; V2 70,883)")
    fc = AB[AB.pipeline == "NK-PR"].pivot_table(index=["lead", "set"], columns="basis", values=["n", "MAE", "bias", "RMSE"])
    check(all((fc[(v, "own")] == fc[(v, "common")]).all() for v in ("n", "MAE", "bias", "RMSE")), "B Fiducial common = own (every set)")
    fa = FIT[FIT.set == "all"]
    bad = 0
    for r in fa.itertuples():
        q = t1[(t1.pipeline == r.pipeline) & (t1.seed == r.seed) & (t1.lead == r.lead)].iloc[0]
        w = t12[(t12.pipeline == r.pipeline) & (t12.seed == r.seed) & (t12.lead == r.lead)].iloc[0]
        bad += not (r.slope == q.slope and r.r == q.r and r.intercept == w.intercept and r.slope_polyfit == r.slope)
    check(bad == 0, f"F all/own slope and r = T1, intercept = T12a (the source of t14_accuracy), exactly ({len(fa) - bad}/{len(fa)})")


# ------------------------------------------------------------------ G
def part_g(Lb, S):
    H, N = [], []
    edges = np.round(np.arange(-0.60, 0.90, 0.01), 2)
    for L in LEADS:
        lab = Lb[Lb.record.isin(T.RECS) & ~Lb.record.map(lambda r: (r, L) in T.MASK)]
        y = lab[f"oracle_{L}_mV"].to_numpy(float)
        ok = np.isfinite(y)
        lab, y = lab[ok], y[ok]
        ins = np.zeros(len(lab), bool)
        kk = lab.k.to_numpy()
        for rec, idx in lab.groupby("record").indices.items():
            ins[idx] = T11.inside(rec, L, T11.centre(kk[idx]), S)
        b = np.clip(np.floor(np.round(y * 100, 6)).astype(int) + 60, 0, len(edges) - 1)
        for reg, m in (("inside", ins), ("outside", ~ins)):
            cnt = np.bincount(b[m], minlength=len(edges))
            H += [dict(lead=L, region=reg, bin_left_mV=e, n=int(c)) for e, c in zip(edges, cnt)]
            for sn, sm in set_masks(L, y).items():
                N.append(dict(lead=L, set=sn, region=reg, n=int((sm & m).sum())))
    H, N = pd.DataFrame(H), pd.DataFrame(N)
    tot = H.groupby("lead").n.sum()
    check(tot["II"] == 110783 and tot["V2"] == 94475, f"G totals = T1 n (II {tot['II']:,}; V2 {tot['V2']:,})")
    ins = H[H.region == "inside"].groupby("lead").n.sum()
    check(ins["II"] == 33382 and ins["V2"] == 39132, f"G inside n = t14_inside_outside (II {ins['II']:,}; V2 {ins['V2']:,})")
    nn = N.pivot_table(index=["lead", "set"], columns="region", values="n", aggfunc="sum")
    check(bool(((nn.inside + nn.outside).xs("all", level="set") == tot).all()), "G n per set: all = histogram total, per lead")
    return H, N


# ------------------------------------------------------------------ D + E
def ref_series(Lb):
    """{(rec, L): frame k, y, valid} over the labelled-grid rows (valid = finite label), masked pairs out."""
    out = {}
    for L in LEADS:
        for rec, g in Lb[Lb.record.isin(T.RECS)].groupby("record"):
            if (rec, L) in T.MASK:
                continue
            g = g.sort_values("k")
            y = g[f"oracle_{L}_mV"].to_numpy(float)
            out[(rec, L)] = pd.DataFrame(dict(k=g.k.to_numpy(int), est=y, valid=np.isfinite(y)))
    return out


def outcomes(pipe, s, cond):
    al = K.load_alarms(str(T.OUT / "alarms" / (f"{pipe}_{s}_{cond}.csv" if s != "-" else f"{pipe}_{cond}.csv")))
    al = al[al.record.isin(T.RECS)]
    res = {}
    for rec in T.RECS:
        g = T.GS[T.GS.record == rec].reset_index(drop=True)
        pr = K.match_episodes(g, al[al.record == rec].reset_index(drop=True)).pairs
        hit = set(pr.gs_idx) if len(pr) else set()
        for gi, e in g.iterrows():
            res[(rec, e.lead, float(e.onset_breach_s))] = "TP" if gi in hit else "FN"
    return res


def part_d(X, R, oc, meta):
    rows = []
    for rec in T.RECS:
        for _, e in T.GS[T.GS.record == rec].iterrows():
            L, tn = e.lead, T11.THR_OF[e.criterion]
            op, thr = THR[tn]
            a0, a1 = float(e.onset_breach_s), float(e.end_actual_s)
            row = dict(**meta, record=rec, lead=L, criterion=e.criterion, threshold=tn, onset_breach_s=a0, end_actual_s=a1,
                       outcome=oc[(rec, L, a0)])
            for ser, D in (("est", X), ("ref", R)):
                x = D.get((rec, L))
                if x is None:
                    st = dict(past=0, runs=0, time_past_s=0.0, longest_s=0.0, alarm_runs=0)
                    nw = nv = 0
                else:
                    c = T11.centre(x.k)
                    sel = x[(c >= a0) & (c <= a1)]
                    nw, nv = len(sel), int(sel.valid.sum())
                    st = run_stats(T11.meets(sel.est, op, thr), sel.valid.to_numpy(bool), NEED[tn])
                row.update({f"{ser}_n_windows": nw, f"{ser}_n_valid": nv, **{f"{ser}_{k}": v for k, v in st.items()}})
            rows.append(row)
    return rows


def part_e(D, Sp, Lab, meta, series):
    """one row per run over the full series of every (rec, L) in D, per threshold."""
    rows = []
    for (rec, L), x in D.items():
        iv = Sp.get((rec, L), np.zeros((0, 2)))
        k = x.k.to_numpy(int)
        c = T11.centre(k)
        valid = x.valid.to_numpy(bool)
        inside = T11.inside(rec, L, c, Sp)
        lab = Lab.get((rec, L))
        labelled = np.isin(k, lab.k.to_numpy(int)[lab.valid.to_numpy(bool)]) if lab is not None else np.zeros(len(k), bool)
        if series == "est":
            lc = T11.centre(lab.k.to_numpy(int))[lab.valid.to_numpy(bool)]
            ly = lab.est.to_numpy(float)[lab.valid.to_numpy(bool)]
        for tn, (op, thr) in THR.items():
            past = T11.meets(x.est, op, thr)
            for r in runs_of(past, valid):
                c0, c1 = c[r[0]], c[r[-1]]
                span_touch = bool(((iv[:, 0] <= c1) & (iv[:, 1] >= c0)).any()) if len(iv) else False
                win_touch = bool(inside[r].any())
                d = dict(**meta, record=rec, lead=L, threshold=tn, series=series, cls="touching" if span_touch else "outside",
                         cls_window_rule="touching" if win_touch else "outside", start_s=c0 - 5.0, first_centre_s=c0, last_centre_s=c1,
                         windows=len(r), length_s=STEP * (len(r) - 1), alarm_capable=len(r) >= NEED[tn], n_inside=int(inside[r].sum()),
                         n_labelled_outside=int((labelled[r] & ~inside[r]).sum()), n_labelled_inside=int((labelled[r] & inside[r]).sum()))
                if series == "est":
                    w = (lc >= c0) & (lc <= c1)
                    d["n_ref_windows"] = int(w.sum())
                    d["ref_share_past"] = float(T11.meets(ly[w], op, thr).mean()) if w.any() else np.nan
                rows.append(d)
    return rows


def e_summary(E, sets):
    """sets: (condition, pipeline, seed) triples; every lead x threshold gets a row, also when it has no run."""
    keys = ["condition", "pipeline", "seed", "lead", "threshold"]
    rows = []
    for kv in [(c, p, s, L, tn) for c, p, s in sets for L in LEADS for tn in THR]:
        g = E[(E.condition == kv[0]) & (E.pipeline == kv[1]) & (E.seed == kv[2]) & (E.lead == kv[3]) & (E.threshold == kv[4])]
        o = g[g.cls == "outside"]
        oa = o[o.alarm_capable]
        rows.append(dict(zip(keys, kv), runs=len(o), alarm_runs=len(oa), time_past_s=STEP * o.windows.sum(),
                         median_length_s=float(o.length_s.median()) if len(o) else np.nan, max_length_s=float(o.length_s.max()) if len(o) else np.nan,
                         median_ref_share_alarm_runs=float(oa.ref_share_past.median()) if len(oa) and "ref_share_past" in oa else np.nan,
                         touching_runs=int((g.cls == "touching").sum()), touching_alarm_runs=int(((g.cls == "touching") & g.alarm_capable).sum()),
                         rule_disagree=int((g.cls != g.cls_window_rule).sum()), past_windows_outside=int(g.n_labelled_outside.sum()),
                         past_windows_outside_all=int((g.windows - g.n_inside).sum())))
    return pd.DataFrame(rows)


def overlaps(a0, a1, runs):
    """inclusive: the alarm onset is the anchor of the window that completes the warm-up, which for Fiducial (anchor 2500k + 2500) is the
    window's end edge, 10 (k + 1) s."""
    return ((runs.first_centre_s - 5.0) <= a1) & ((runs.last_centre_s + 5.0) >= a0)


def fp_crosstab(E, ER):
    fp = pd.read_csv(R11 / "part2b_fp_alarms_all.csv").astype({"seed": str})
    fp = fp[fp.pipeline.isin(PIPES)]
    rows = []
    for q in fp.itertuples():
        e = E[(E.condition == q.condition) & (E.pipeline == q.pipeline) & (E.seed == q.seed) & (E.record == q.record) & (E.lead == q.lead) & (E.threshold == q.window_condition)]
        ov = e[overlaps(q.onset_actual_s, q.end_actual_s, e)]
        rows.append(dict(condition=q.condition, pipeline=q.pipeline, seed=q.seed, record=q.record, lead=q.lead, criterion=q.criterion, threshold=q.window_condition,
                         onset_actual_s=q.onset_actual_s, end_actual_s=q.end_actual_s, has_outside_alarm_run=bool(((ov.cls == "outside") & ov.alarm_capable).any()),
                         has_touching_alarm_run=bool(((ov.cls == "touching") & ov.alarm_capable).any()), has_any_run=len(ov) > 0,
                         longest_overlapping_run_windows=int(ov.windows.max()) if len(ov) else 0))
    # the reference-window benchmark: its FP alarms against the reference's own runs
    al = K.load_alarms(str(REXTRA / "ceiling_alarms_baseline.csv"))
    al = al[al.record.isin(T.RECS)]
    for rec in T.RECS:
        g = T.GS[T.GS.record == rec].reset_index(drop=True)
        a = al[al.record == rec].reset_index(drop=True)
        pr = K.match_episodes(g, a).pairs
        hit = set(pr.pred_idx) if len(pr) else set()
        for pi, q in a.iterrows():
            if pi in hit:
                continue
            tn = T11.alarm_crit_thr(q.criterion)
            e = ER[(ER.record == rec) & (ER.lead == q.lead) & (ER.threshold == tn)]
            ov = e[overlaps(q.onset_actual_s, q.end_actual_s, e)]
            rows.append(dict(condition="clean", pipeline="reference", seed="-", record=rec, lead=q.lead, criterion=q.criterion, threshold=tn,
                             onset_actual_s=q.onset_actual_s, end_actual_s=q.end_actual_s, has_outside_alarm_run=bool(((ov.cls == "outside") & ov.alarm_capable).any()),
                             has_touching_alarm_run=bool(((ov.cls == "touching") & ov.alarm_capable).any()), has_any_run=len(ov) > 0,
                             longest_overlapping_run_windows=int(ov.windows.max()) if len(ov) else 0))
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    for m in ("DONE_t15", "FAILED_t15"):
        (OUT / m).unlink(missing_ok=True)
    V = {c: pd.read_csv(T.S5 / f"nk_values_{c}.csv.gz") for c in ("clean", "noisy42")}
    Lb = T.labels()
    Sp = T11.spans(T.GS, "onset_breach_s")
    Fc = T.reg_frames(V, Lb, "clean")
    print("frames", round(time.time() - t0), "s", flush=True)

    AB, FIT = part_abf(Fc)
    check_abf(AB, FIT)
    H, NG = part_g(Lb, Sp)

    R = ref_series(Lb)
    ER = pd.DataFrame(part_e(R, Sp, R, dict(condition="clean", pipeline="reference", seed="-"), "ref"))
    DD, EE = [], []
    for cond in CONDS:
        for pipe in PIPES:
            for s in T11.seeds(pipe):
                meta = dict(condition=cond, pipeline=pipe, seed=s)
                X = T11.fsm_inputs(V, pipe, s, cond)
                DD += part_d(X, R, outcomes(pipe, s, cond), meta)
                EE += part_e(X, Sp, R, meta, "est")
                print("D/E", cond, pipe, s, round(time.time() - t0), "s", flush=True)
    D, E = pd.DataFrame(DD), pd.DataFrame(EE)
    ES = pd.concat([e_summary(E, [(c, p, s) for c in CONDS for p in PIPES for s in T11.seeds(p)]), e_summary(ER, [("clean", "reference", "-")])], ignore_index=True)

    # D checks
    ep = pd.read_csv(R11 / "part2a_episodes_all.csv").astype({"seed": str})
    ep = ep[ep.pipeline.isin(PIPES)]
    J = D.merge(ep, on=["condition", "pipeline", "seed", "record", "lead", "onset_breach_s"], how="outer", validate="1:1", suffixes=("", "_t11"), indicator=True)
    check((J._merge == "both").all() and len(J) == 14 * 101, f"D 101 episodes in every condition-estimator-seed set, keys = T11 part 2a ({len(J)} rows = 14 x 101)")
    check((J.est_longest_s == J.est_persist_s).all(), f"D estimate longest run = T11 est_persist_s, every episode ({int((J.est_longest_s == J.est_persist_s).sum())}/{len(J)})")
    check((J.ref_longest_s == J.label_persist_s).all() and ((J.ref_longest_s >= J.required_s) == J.label_reaches).all(),
          f"D reference longest run = T11 label_persist_s, and gives T11d label reaches ({int((J.ref_longest_s == J.label_persist_s).sum())}/{len(J)})")
    check((J.outcome == J.outcome_t11).all() and (J.est_n_windows == J.n_windows).all() and (J.est_n_valid == J.n_valid).all() and (J.ref_n_valid == J.n_label).all(),
          "D outcome, FSM windows, valid windows and labelled windows per episode = T11 part 2a")
    t5c = pd.read_csv(RT5C / "T5c_alarms_per_lead_per_seed.csv").astype({"seed": str})
    bad = n = 0
    for (cond, pipe, s, L), g in D.groupby(["condition", "pipeline", "seed", "lead"]):
        w = t5c[(t5c.condition == cond) & (t5c.pipeline == pipe) & (t5c.seed == s) & (t5c.lead == L)].iloc[0]
        n += 1
        bad += ((g.outcome == "TP").sum(), (g.outcome == "FN").sum()) != (w.TP, w.FN)
    check(bad == 0 and n == 28, f"D TP / FN per lead = T5c ({n - bad}/{n} condition-estimator-seed-lead rows)")
    check(((D.est_past <= D.est_n_valid) & (D.ref_past <= D.ref_n_valid) & (D.est_time_past_s == STEP * D.est_past)).all(), "D identities: past <= valid windows; time past = 10 s x past")

    # E checks
    p1 = pd.read_csv(R11 / "part1_crossing_all.csv").astype({"seed": str})
    po = p1[p1.region == "outside"]
    J = ES[ES.pipeline.isin(PIPES)].merge(po[["condition", "pipeline", "seed", "lead", "threshold", "n_E"]], on=["condition", "pipeline", "seed", "lead", "threshold"], validate="1:1")
    must = J[~((J.condition == "gated") & (J.pipeline == "NK-PR"))]
    check(len(must) == 7 * 2 * 2 * 3 - 6 and (must.past_windows_outside == must.n_E).all(),
          f"E estimate past windows outside episodes, labelled windows only (outside runs + outside windows of touching runs) = T11 part1 n_E outside: "
          f"baseline every estimator, gated learned ({int((must.past_windows_outside == must.n_E).sum())}/{len(must)} rows)")
    gf = J[(J.condition == "gated") & (J.pipeline == "NK-PR")]
    w = V["noisy42"][V["noisy42"].nk_window]
    note(f"gate decisions at the NeuroKit anchor (sqi_nk) vs the learned grid anchor (sqi_grid, one sample earlier) differ on "
         f"{int(((w.sqi_nk >= T.THR) != (w.sqi_grid >= T.THR)).sum())} of {len(w):,} NeuroKit windows (both leads, masked pairs included)")
    note("E gated Fiducial (own gate at the NeuroKit anchor) vs T11 part1 n_E outside (gate at the learned grid anchor), report only: "
         + "; ".join(f"{r.lead} {r.threshold}: {r.past_windows_outside} vs {r.n_E} (diff {r.past_windows_outside - r.n_E:+d})" for r in gf.itertuples()))
    rr = ES[ES.pipeline == "reference"].merge(po[(po.condition == "clean") & (po.pipeline == "L1") & (po.seed == "S1")][["lead", "threshold", "n_L"]], on=["lead", "threshold"])
    check(len(rr) == 6 and (rr.past_windows_outside == rr.n_L).all(), "E reference past windows outside episodes = T11 part1 n_L outside (baseline, learned row: every labelled window has a value), 6 pairs")
    check((E.windows >= 1).all() and (E.n_labelled_outside + E.n_labelled_inside <= E.windows).all() and (E.n_labelled_inside <= E.n_inside).all()
          and (ER.n_labelled_outside + ER.n_inside == ER.windows).all() and ((E.cls_window_rule == "touching") <= (E.cls == "touching")).all()
          and ((ER.cls_window_rule == "touching") <= (ER.cls == "touching")).all(),
          "E identities: every run >= 1 window; labelled outside + labelled inside <= windows (estimate), = windows (reference); "
          "a run touching by the window rule also touches by the span rule")
    note(f"E runs where the span rule and the window rule disagree: estimate {int((E.cls != E.cls_window_rule).sum())} of {len(E)} runs "
         f"(alarm-capable: {int(((E.cls != E.cls_window_rule) & E.alarm_capable).sum())}); reference {int((ER.cls != ER.cls_window_rule).sum())} of {len(ER)}")
    XT = fp_crosstab(E, ER)
    for (cond, pipe), g in XT.groupby(["condition", "pipeline"]):
        note(f"E FP alarms ({cond}, {pipe}, all seeds pooled) containing an outside alarm-capable run of their criterion: {int(g.has_outside_alarm_run.sum())} of {len(g)}"
             f" (exceptions with a touching alarm-capable run: {int((~g.has_outside_alarm_run & g.has_touching_alarm_run).sum())}; with no alarm-capable run: "
             f"{int((~g.has_outside_alarm_run & ~g.has_touching_alarm_run).sum())})")
    check(int((XT.pipeline == "reference").sum()) == 9, f"E reference-window benchmark FP alarms re-matched with the scorer's matcher = 9 ({int((XT.pipeline == 'reference').sum())})")

    (OUT / "CHECKS.txt").write_text("\n".join(CHK) + f"\n{'ALL PASS' if OK[0] else 'FAILED'}\n")
    # outputs
    for pipe in PIPES:
        for s in T11.seeds(pipe):
            t = tag(pipe, s)
            AB[(AB.pipeline == pipe) & (AB.seed == s)].to_csv(OUT / f"partAB_error_{t}.csv", index=False)
            FIT[(FIT.pipeline == pipe) & (FIT.seed == s)].to_csv(OUT / f"partF_fit_{t}.csv", index=False)
            for cond in CONDS:
                D[(D.pipeline == pipe) & (D.seed == s) & (D.condition == cond)].to_csv(OUT / f"partD_episodes_{t}_{cond}.csv", index=False)
                E[(E.pipeline == pipe) & (E.seed == s) & (E.condition == cond)].to_csv(OUT / f"partE_runs_{t}_{cond}.csv", index=False)
    AB.to_csv(OUT / "partAB_error_all.csv", index=False)
    FIT.to_csv(OUT / "partF_fit_all.csv", index=False)
    D.to_csv(OUT / "partD_episodes_all.csv", index=False)
    E.to_csv(OUT / "partE_runs_all.csv", index=False)
    ER.to_csv(OUT / "partE_runs_reference.csv", index=False)
    ES.to_csv(OUT / "partE_summary_all.csv", index=False)
    XT.to_csv(OUT / "partE_fp_crosstab.csv", index=False)
    NG.to_csv(OUT / "partG_n_per_set.csv", index=False)
    H.to_csv(OUT / "partG_ref_hist_inside_outside.csv", index=False)
    FIGDATA.mkdir(parents=True, exist_ok=True)
    H.to_csv(FIGDATA / "ref_hist_inside_outside.csv", index=False)
    (OUT / ("DONE_t15" if OK[0] else "FAILED_t15")).write_text(time.strftime("%F %T") + f"  {round(time.time() - t0)} s\n")
    return OK[0]


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
