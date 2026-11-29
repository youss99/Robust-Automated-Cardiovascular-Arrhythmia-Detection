#!/usr/bin/env python3
"""T11 threshold-crossing analysis (user, 2026-11-27; thesis RQ3: does ST-estimation error change alarm decisions?). Descriptive only.

No retraining, no inference, no re-run of the FSM: stored step-6 predictions, step-5 NeuroKit values and gate table, the oracle labels and the
tier-1 alarm files (Tasks/final/runs/step7/alarms), read through fin_step7_tier1.py (imported, unchanged) so windows, labels, anchors and the gate
are identical to T1/T3/T4/T5/T5c.

Thresholds: the PROSE criteria as coded in ltst_pipeline/old_fsm_gs.run_fsm_on_record (same for both leads):
  st <= -0.10 for 60 s (T_WU_NEG), st >= 0.10 for 600 s (T_WU_01; values >= 0.20 keep this warm-up running), st >= 0.20 for 60 s (T_WU_02).
  Window-level conditions below use the instantaneous comparisons only (no duration).
Pipelines: NK-PR (Fiducial), L1 (Learned-1L pretrained), L2 (Learned-2L pretrained); extra rows L1supE2E, L2supE2E (supervised-only).
Conditions: clean (baseline) and gated (noisy seed-42 estimates vs clean labels).
Part 1  set A windows (labelled, masked pairs out), per lead x pipeline x seed x threshold; clean: all labelled windows; gated: the windows the
        6 dB rodrigues2021 gate keeps at the learned grid anchor (T4/T7). L = label meets, E = estimate meets. Regions: all / inside / outside GS
        episodes of the same lead (window centre in [onset_breach_s, end_actual_s]). Near-threshold bins of the label margin.
Part 2a per GS episode: outcome from the stored alarm file through nk_core.match_episodes (the scorer's matcher; no re-scoring of anything else),
        share of the episode's FSM windows whose estimate meets the episode's criterion and the longest FSM-style run (persistence in s =
        10 x (n consecutive meeting windows - 1); windows with no value, and in the gated condition windows the pipeline's own FSM gate rejects,
        are skipped: they neither count nor reset). Episode windows: FSM input windows with centre in [onset_breach_s, end_actual_s].
Part 2b per FP alarm: duration, criterion, share of its labelled windows (centre in [onset_actual_s, end_actual_s]) whose label meets the criterion.
Part 2c per credited TP pair: onset delay (alarm onset_actual - GS onset_actual) and offset difference (alarm end - GS end), s.
Checks first (CHECKS.txt; FAILED_t11 and stop on any failure): T1 n, T3 bands, T4 gated n, T5c TP/FP/FN/Ignored per lead and seed, identities.
Output: Tasks/final/runs/step7_t11/. Usage: <repo .venv>/bin/python -u -W ignore fin_step7_t11.py"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fin_step7_tier1 as T  # noqa: E402

K, G = T.K, T.G
OUT = Path("/home/student/GIT/Tasks/final/runs/step7_t11")
R7, RREST, RT5C = T.OUT, Path("/home/student/GIT/Tasks/final/runs/step7_rest"), Path("/home/student/GIT/Tasks/final/runs/step7_t5c")
PIPES = ["NK-PR", "L1", "L2", "L1supE2E", "L2supE2E"]
CONDS = ("clean", "gated")
LEADS, MASK, WIN, FS = T.LEADS, T.MASK, T.WIN, T.FS
STEP = WIN / FS  # 10 s
CRIT = {"≤ -0.1 mV · 1 min": ("le", -0.10, G.T_WU_NEG), "≥ 0.1 mV · 10 min": ("ge", 0.10, G.T_WU_01), "≥ 0.2 mV · 1 min": ("ge", 0.20, G.T_WU_02)}
THR = {"le-0.1": ("le", -0.10), "ge0.1": ("ge", 0.10), "ge0.2": ("ge", 0.20)}
THR_OF = {"≤ -0.1 mV · 1 min": "le-0.1", "≥ 0.1 mV · 10 min": "ge0.1", "≥ 0.2 mV · 1 min": "ge0.2"}
BINS = [(0.0, 0.025), (0.025, 0.05), (0.05, np.inf)]


def seeds(p):
    return T.SEEDS if p in T.LEARNED else ("-",)


def meets(x, op, thr):
    x = np.asarray(x, float)
    with np.errstate(invalid="ignore"):
        return (x <= thr) if op == "le" else (x >= thr)


def alarm_crit_thr(c):
    """An alarm's criterion -> window condition. Combined '... & ...' (both warm-ups done at once): >= 0.1 (either is met)."""
    if "&" in c:
        return "ge0.1"
    return THR_OF[c]


def spans(gs, col0):
    return {k: g[[col0, "end_actual_s"]].to_numpy(float) for k, g in gs.groupby(["record", "lead"])}


def inside(rec, L, tc, S):
    iv = S.get((rec, L))
    m = np.zeros(len(tc), bool)
    if iv is None:
        return m
    for a, b in iv:
        m |= (tc >= a) & (tc <= b)
    return m


def centre(k):
    return (np.asarray(k, float) * WIN + WIN / 2) / FS


# ------------------------------------------------------------------ Part 1
def part1(F, cond, S):
    rows, near = [], []
    for (pipe, s, L), f in F.items():
        if pipe not in PIPES:
            continue
        f = f[f.y.notna()]
        ins = np.zeros(len(f), bool)
        for rec, idx in f.groupby("record").groups.items():
            ii = f.index.get_indexer(idx)
            ins[ii] = inside(rec, L, centre(f.k.to_numpy()[ii]), S)
        y, p = f.y.to_numpy(float), f.p.to_numpy(float)
        hv = np.isfinite(p)
        for tn, (op, thr) in THR.items():
            Ly, Ep = meets(y, op, thr), meets(p, op, thr)
            for reg, rm in (("all", np.ones(len(f), bool)), ("inside", ins), ("outside", ~ins)):
                v = rm & hv
                nL, nE = int((Ly & v).sum()), int((Ep & v).sum())
                both, missed = int((Ly & Ep & v).sum()), int((Ly & ~Ep & v).sum())
                false, neither = int((~Ly & Ep & v).sum()), int((~Ly & ~Ep & v).sum())
                rows.append(dict(condition=cond, pipeline=pipe, seed=s, lead=L, threshold=tn, region=reg, n_windows=int(rm.sum()), n_value=int(v.sum()),
                                 n_L=nL, n_E=nE, both=both, missed=missed, false=false, neither=neither, n_L_no_value=int((Ly & rm & ~hv).sum()),
                                 missed_rate=missed / nL if nL else np.nan, false_rate=false / (int(v.sum()) - nL) if int(v.sum()) - nL else np.nan))
            m = (y - thr) if op == "ge" else (thr - y)  # label margin, >= 0 <=> L
            e = p - y
            for side, sm in (("L", Ly), ("notL", ~Ly)):
                for lo, hi in BINS:
                    d = np.abs(m)
                    b = sm & (d >= lo) & (d < hi) & hv
                    nb = int(b.sum())
                    wrong = int((b & (Ep != Ly)).sum())
                    near.append(dict(condition=cond, pipeline=pipe, seed=s, lead=L, threshold=tn, side=side, bin_lo=lo, bin_hi=hi, n=nb,
                                     n_no_value=int((sm & (d >= lo) & (d < hi) & ~hv).sum()), wrong=wrong, rate=wrong / nb if nb else np.nan,
                                     mean_err=float(e[b].mean()) if nb else np.nan,
                                     mean_err_toward=float((e[b] if op == "ge" else -e[b]).mean()) if nb else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(near)


# ------------------------------------------------------------------ Part 2 inputs: the FSM input sequence per (record, lead)
def fsm_inputs(V, pipe, s, cond):
    """{(rec, L): frame k, est, valid} exactly as fed to the FSM (tier-1 alarms_all), masked pairs out."""
    out = {}
    vn = V["noisy42"]
    if pipe in T.LEARNED:
        fr = T.learned_frames(pipe, s, T.COND[cond])
        for L, d in fr.items():
            gg = vn[vn.lead == L][["record", "anchor_grid", "sqi_grid"]]
            d = d.merge(gg, left_on=["record", "anchor_samp"], right_on=["record", "anchor_grid"], how="left", validate="1:1") if cond == "gated" else d
            for rec, g in d.groupby("record"):
                if (rec, L) in MASK:
                    continue
                g = g.sort_values("anchor_samp")
                est = g.pred.to_numpy(float)
                valid = np.isfinite(est)
                if cond == "gated":
                    q = g.sqi_grid.to_numpy(float)
                    valid &= np.isfinite(q) & (q >= T.THR)
                out[(rec, L)] = pd.DataFrame(dict(k=((g.anchor_samp - (WIN - 1)) // WIN).to_numpy(int), est=est, valid=valid))
    else:
        d = V[T.COND[cond]]
        d = d[d.nk_window]
        for (rec, L), g in d.groupby(["record", "lead"]):
            if (rec, L) in MASK:
                continue
            g = g.sort_values("k")
            est = g[T.NK[pipe]].to_numpy(float)
            valid = np.isfinite(est)
            if cond == "gated":
                q = vn[(vn.record == rec) & (vn.lead == L)].set_index("anchor_nk").sqi_nk.reindex(g.anchor_nk).to_numpy(float)
                valid &= np.isfinite(q) & (q >= T.THR)
            out[(rec, L)] = pd.DataFrame(dict(k=g.k.to_numpy(int), est=est, valid=valid))
    return out


def longest_run(ok, valid):
    best = cur = 0
    for o, v in zip(ok, valid):
        if not v:
            continue
        cur = cur + 1 if o else 0
        best = max(best, cur)
    return best


def persist_s(n):
    return STEP * (n - 1) if n > 0 else 0.0


def part2(V, Lab, pipe, s, cond):
    al = K.load_alarms(str(R7 / "alarms" / (f"{pipe}_{s}_{cond}.csv" if s != "-" else f"{pipe}_{cond}.csv")))
    al = al[al.record.isin(T.RECS)]
    X = fsm_inputs(V, pipe, s, cond)
    ep, fp, tp, tot = [], [], [], []
    for rec in T.RECS:
        g = T.GS[T.GS.record == rec].reset_index(drop=True)
        a = al[al.record == rec].reset_index(drop=True)
        r = K.match_episodes(g, a)
        pr = r.pairs
        hit_gs = set(pr.gs_idx) if len(pr) else set()
        hit_pred = set(pr.pred_idx) if len(pr) else set()
        for L in LEADS:
            gl, alL = g[g.lead == L], a[a.lead == L]
            tot.append(dict(record=rec, lead=L, TP=sum(i in hit_gs for i in gl.index), FN=sum(i not in hit_gs for i in gl.index),
                            FP=sum(i not in hit_pred for i in alL.index),
                            Ignored=int(((pr.match_type == "ignored") & (pr.lead == L)).sum()) if len(pr) else 0))
        lab = Lab[Lab.record == rec]
        for gi, e in g.iterrows():
            L, crit = e.lead, e.criterion
            op, thr, need = CRIT[crit]
            x = X.get((rec, L))
            a0, a1 = float(e.onset_breach_s), float(e.end_actual_s)
            if x is None:
                share = np.nan; nwin = nval = 0; run = 0
            else:
                sel = x[(centre(x.k) >= a0) & (centre(x.k) <= a1)]
                okk = meets(sel.est, op, thr)
                nwin, nval = len(sel), int(sel.valid.sum())
                share = float(okk[sel.valid.to_numpy()].mean()) if nval else np.nan
                run = longest_run(okk, sel.valid.to_numpy())
            ly = lab[(centre(lab.k) >= a0) & (centre(lab.k) <= a1)][f"oracle_{L}_mV"].to_numpy(float)
            lv = np.isfinite(ly)
            lok = meets(ly, op, thr)
            lrun = longest_run(lok, lv)
            ep.append(dict(condition=cond, pipeline=pipe, seed=s, record=rec, lead=L, criterion=crit, onset_breach_s=a0, onset_actual_s=float(e.onset_actual_s),
                           end_actual_s=a1, gs_duration_s=a1 - float(e.onset_actual_s), outcome="TP" if gi in hit_gs else "FN",
                           n_windows=nwin, n_valid=nval, share_est_meets=share, est_run_windows=run, est_persist_s=persist_s(run), required_s=float(need),
                           est_reaches=persist_s(run) >= need, n_label=int(lv.sum()), share_label_meets=float(lok[lv].mean()) if lv.any() else np.nan,
                           label_persist_s=persist_s(lrun), label_reaches=persist_s(lrun) >= need))
        for pi, q in a.iterrows():
            if pi in hit_pred:
                continue
            L = q.lead
            tn = alarm_crit_thr(q.criterion)
            op, thr = THR[tn]
            t0, t1 = float(q.onset_actual_s), float(q.end_actual_s)
            w = lab[(centre(lab.k) >= t0) & (centre(lab.k) <= t1)][f"oracle_{L}_mV"].to_numpy(float)
            wv = np.isfinite(w)
            fp.append(dict(condition=cond, pipeline=pipe, seed=s, record=rec, lead=L, criterion=q.criterion, window_condition=tn, onset_actual_s=t0, end_actual_s=t1,
                           duration_s=t1 - t0, n_labelled_windows=int(wv.sum()), share_label_meets=float(meets(w[wv], op, thr).mean()) if wv.any() else np.nan))
        if len(pr):
            for z in pr[pr.match_type == "TP"].itertuples():
                tp.append(dict(condition=cond, pipeline=pipe, seed=s, record=rec, lead=z.lead, gs_criterion=g.loc[z.gs_idx, "criterion"],
                               alarm_criterion=a.loc[z.pred_idx, "criterion"], gs_onset_s=z.gs_onset_s, alarm_onset_s=z.pred_onset_s, onset_delay_s=z.onset_error_s,
                               gs_end_s=z.gs_end_s, alarm_end_s=z.pred_end_s, offset_diff_s=z.end_error_s, jaccard=z.jaccard))
    return pd.DataFrame(ep), pd.DataFrame(fp), pd.DataFrame(tp), pd.DataFrame(tot)


# ------------------------------------------------------------------ checks
def checks(P1, TOT):
    lines, ok = [], True

    def chk(cond_, msg):
        nonlocal ok
        ok &= bool(cond_)
        lines.append(("PASS  " if cond_ else "FAIL  ") + msg)

    t1 = pd.read_csv(R7 / "T1_regression_per_seed.csv")
    t3 = pd.read_csv(RREST / "T3_bands_per_seed.csv")
    t4 = pd.read_csv(RREST / "T4_noise_per_seed.csv")
    a = P1[(P1.condition == "clean") & (P1.threshold == "ge0.1") & (P1.region == "all")]
    bad = 0
    for r in a.itertuples():
        q = t1[(t1.pipeline == r.pipeline) & (t1.seed.astype(str) == r.seed) & (t1.lead == r.lead)].iloc[0]
        bad += not (r.n_windows == q.windows and r.n_value == q.with_value)
    chk(bad == 0, f"Part 1 clean: labelled windows and windows with a value = T1 windows / with_value ({len(a) - bad}/{len(a)} pipeline-seed-lead rows)")
    g = P1[(P1.condition == "gated") & (P1.threshold == "ge0.1") & (P1.region == "all") & P1.pipeline.isin(["NK-PR", "L1", "L2"])]
    bad = 0
    for r in g.itertuples():
        q = t4[(t4.pipeline == r.pipeline) & (t4.seed.astype(str) == r.seed) & (t4.lead == r.lead) & (t4.gate == "gated") & (t4.scope == "all")].iloc[0]
        bad += not (r.n_windows == q.windows and r.n_value == q.n)
    chk(bad == 0, f"Part 1 gated: windows the gate keeps and windows with a value = T4 gated n ({len(g) - bad}/{len(g)} rows)")
    # identities
    idn = ((P1.missed + P1.both) == P1.n_L) & ((P1.false + P1.neither) == (P1.n_value - P1.n_L)) & ((P1.both + P1.false) == P1.n_E)
    chk(bool(idn.all()), f"Part 1 identities missed + both = n_L, false + neither = n_value - n_L, both + false = n_E ({int(idn.sum())}/{len(P1)} rows)")
    ir = P1.pivot_table(index=["condition", "pipeline", "seed", "lead", "threshold"], columns="region", values=["n_windows", "missed", "false", "n_L_no_value"], aggfunc="sum")
    sp = all((ir[(c, "inside")] + ir[(c, "outside")] == ir[(c, "all")]).all() for c in ("n_windows", "missed", "false", "n_L_no_value"))
    chk(sp, "Part 1 inside + outside = all for n_windows, missed, false, n_L_no_value (every row)")
    return ok, lines, t3


def check_bands(F, t3):
    rows, bad = 0, 0
    for (pipe, s, L), f in F.items():
        if pipe not in ("NK-PR", "L1", "L2"):
            continue
        f = f[f.y.notna()]
        ay = f.y.abs()
        for name, lo, hi in [("< 0.05", 0.0, 0.05), ("0.05–0.10", 0.05, 0.10), ("0.10–0.20", 0.10, 0.20), ("≥ 0.20", 0.20, np.inf)]:
            b = f[(ay >= lo) & (ay < hi)]
            q = t3[(t3.pipeline == pipe) & (t3.seed.astype(str) == s) & (t3.lead == L) & (t3.band == name)].iloc[0]
            rows += 1
            bad += not (len(b) == q.windows and int(b.p.notna().sum()) == q.n)
    return bad == 0, f"Part 1 clean windows per |ST| band (windows, n with value) = T3 ({rows - bad}/{rows} rows)"


def check_t5(TOTS):
    lines, ok = [], True
    t5c = pd.read_csv(RT5C / "T5c_alarms_per_lead_per_seed.csv")
    t5 = pd.read_csv(R7 / "T5_alarms_per_seed.csv")
    bad = n = 0
    for (cond, pipe, s, L), q in TOTS.groupby(["condition", "pipeline", "seed", "lead"]):
        w = t5c[(t5c.pipeline == pipe) & (t5c.seed.astype(str) == s) & (t5c.condition == cond) & (t5c.lead == L)]
        if not len(w):
            continue
        n += 1
        w = w.iloc[0]
        got = (int(q.TP.sum()), int(q.FP.sum()), int(q.FN.sum()), int(q.Ignored.sum()))
        bad += got != (int(w.TP), int(w.FP), int(w.FN), int(w.Ignored))
    ok &= bad == 0 and n == 2 * 2 * 7
    lines.append(("PASS  " if bad == 0 and n == 28 else "FAIL  ") + f"Part 2 episode outcomes per lead and seed = T5c TP/FP/FN/redundant ({n - bad}/{n} rows; clean + gated x (Fiducial + 3 + 3) x 2 leads)")
    bad = n = 0
    for (cond, pipe, s), q in TOTS.groupby(["condition", "pipeline", "seed"]):
        w = t5[(t5.pipeline == pipe) & (t5.seed.astype(str) == s) & (t5.condition == cond)].iloc[0]
        n += 1
        bad += (int(q.TP.sum()), int(q.FP.sum()), int(q.FN.sum()), int(q.Ignored.sum())) != (int(w.TP), int(w.FP), int(w.FN), int(w.Ignored))
    ok &= bad == 0
    lines.append(("PASS  " if bad == 0 else "FAIL  ") + f"Part 2 union TP/FP/FN/redundant = T5 per seed, every pipeline incl. supervised-only ({n - bad}/{n} rows)")
    return ok, lines


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for m in ("DONE_t11", "FAILED_t11"):
        (OUT / m).unlink(missing_ok=True)
    V = {c: pd.read_csv(T.S5 / f"nk_values_{c}.csv.gz") for c in ("clean", "noisy42")}
    Lb = T.labels()
    S = spans(T.GS, "onset_breach_s")
    Fc = T.reg_frames(V, Lb, "clean")
    Fg = T.reg_frames(V, Lb, "gated", gated=True)
    P1c, N1c = part1(Fc, "clean", S)
    P1g, N1g = part1(Fg, "gated", S)
    P1, N1 = pd.concat([P1c, P1g], ignore_index=True), pd.concat([N1c, N1g], ignore_index=True)
    ok, lines, t3 = checks(P1, None)
    okb, lb = check_bands(Fc, t3)
    ok &= okb
    lines.append(("PASS  " if okb else "FAIL  ") + lb)
    EP, FP, TP, TOT = [], [], [], []
    for cond in CONDS:
        for pipe in PIPES:
            for s in seeds(pipe):
                e, f, t, tt = part2(V, Lb, pipe, s, cond)
                EP.append(e); FP.append(f); TP.append(t); TOT.append(tt.assign(condition=cond, pipeline=pipe, seed=s))
                print("part2", cond, pipe, s, int(tt.TP.sum()), int(tt.FP.sum()), int(tt.FN.sum()), flush=True)
    EP, FP, TP, TOT = (pd.concat(x, ignore_index=True) for x in (EP, FP, TP, TOT))
    ok2, l2 = check_t5(TOT)
    ok &= ok2
    lines += l2
    # Part 2 internal: every episode once per pipeline-seed-condition; TP alarms <-> TP episodes
    n_ep = EP.groupby(["condition", "pipeline", "seed"]).size()
    c3 = bool((n_ep == 101).all())
    ok &= c3
    lines.append(("PASS  " if c3 else "FAIL  ") + f"Part 2a: 101 episodes in every condition-pipeline-seed ({len(n_ep)} sets)")
    ntp = EP[EP.outcome == "TP"].groupby(["condition", "pipeline", "seed"]).size()
    npair = TP.groupby(["condition", "pipeline", "seed"]).gs_onset_s.size()
    c4 = bool((ntp == npair.reindex(ntp.index)).all())
    ok &= c4
    lines.append(("PASS  " if c4 else "FAIL  ") + "Part 2c: one credited TP pair per TP episode (every set)")
    nfp = FP.groupby(["condition", "pipeline", "seed"]).size()
    tfp = TOT.groupby(["condition", "pipeline", "seed"]).FP.sum()
    c5 = bool((nfp.reindex(tfp.index, fill_value=0) == tfp).all())
    ok &= c5
    lines.append(("PASS  " if c5 else "FAIL  ") + "Part 2b: number of FP alarm rows = scorer FP (every set)")
    (OUT / "CHECKS.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    # outputs per pipeline-seed (both conditions in each file) + combined
    for pipe in PIPES:
        for s in seeds(pipe):
            tag = f"{pipe}_{s}" if s != "-" else pipe
            for name, D in (("part1_crossing", P1), ("part1_near", N1), ("part2a_episodes", EP), ("part2b_fp_alarms", FP), ("part2c_tp_alarms", TP)):
                D[(D.pipeline == pipe) & (D.seed == s)].to_csv(OUT / f"{name}_{tag}.csv", index=False)
    P1.to_csv(OUT / "part1_crossing_all.csv", index=False)
    N1.to_csv(OUT / "part1_near_all.csv", index=False)
    EP.to_csv(OUT / "part2a_episodes_all.csv", index=False)
    FP.to_csv(OUT / "part2b_fp_alarms_all.csv", index=False)
    TP.to_csv(OUT / "part2c_tp_alarms_all.csv", index=False)
    TOT.to_csv(OUT / "part2_outcomes_per_record_lead.csv", index=False)
    (OUT / ("DONE_t11" if ok else "FAILED_t11")).write_text(time.strftime("%F %T") + "\n")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
