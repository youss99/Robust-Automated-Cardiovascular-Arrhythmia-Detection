#!/usr/bin/env python3
"""T12 regression depth (user, 2026-11-29). Descriptive only. No retraining, no inference, no FSM re-run.

Inputs and loaders: fin_step7_t11.py and, through it, fin_step7_tier1.py (imported, unchanged): reg_frames (set A windows, labels, estimates and
the T4/T7 gate), labels, the GS, the stored tier-1 alarm files and their per-episode outcomes (t11.part2: nk_core.match_episodes on the stored
alarms), episode spans and window centres (t11). Metrics through p1_eval.reg (the T1 function). Pipelines NK-PR (Fiducial), L1, L2.
Part A  2D histogram (0.01 mV bins on [-0.6, 0.6] mV, both axes; non-empty bins written), OLS of estimate on reference (np.polyfit, as T1), r, n;
        quick-look PNG. Fiducial, Learned-1L S1, Learned-2L S1 (fits for S2, S3 too).
Part B  per evaluated record-lead pair (26), baseline: n, coverage, MAE, bias, RMSE, slope, r (undefined when the reference or the estimate has no
        spread or n < 3), reference |ST| median / p95 / max, n |ref| >= 0.10 / >= 0.20, GS episodes, TP / FN / FP (stored alarms).
        Per lead: share of the |ref| >= 0.20 mV windows per record.
Part C  inside vs outside GS episodes (window centre in [onset_breach_s, end_actual_s] of the same lead, as T11): n, MAE, bias, shrinkage, RMSE;
        baseline and gated.
Part D  D1 per episode: label depth (median ref, extreme ref, median signed distance past the threshold, share of labelled windows within
        0.025 mV of the threshold) + outcome per pipeline/seed; D2 FN per pair; D3 FP per pair (count, total duration), FP alarms > 3,600 s with mean
        label and mean estimate (the FSM's valid windows) over the alarm.
Checks first (CHECKS.txt; FAILED_t12 and no tables on failure). Output: Tasks/final/runs/step7_t12/.
Usage: <repo .venv>/bin/python -u -W ignore fin_step7_t12.py"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fin_step7_t11 as X  # noqa: E402

T, K = X.T, X.K
P = T.P
OUT = Path("/home/student/GIT/Tasks/final/runs/step7_t12")
PIPES = ["NK-PR", "L1", "L2"]
LEADS, MASK = T.LEADS, T.MASK
EDGES = np.round(np.arange(-0.6, 0.6 + 1e-9, 0.01), 2)
THRV = {"≤ -0.1 mV · 1 min": ("le", -0.10), "≥ 0.1 mV · 10 min": ("ge", 0.10), "≥ 0.2 mV · 1 min": ("ge", 0.20)}
PAIRS = [(r, L) for L in LEADS for r in T.RECS if (r, L) not in MASK]


def seeds(p):
    return T.SEEDS if p in T.LEARNED else ("-",)


def fit(y, p):
    """T1's reg + intercept; slope / r 'undefined' (NaN + flag) when there is no spread or n < 3."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    r = P.reg(y, p)
    flag = ""
    if len(y) < 3:
        flag = "n < 3"
    elif np.ptp(y) == 0:
        flag = "no spread in reference"
    elif np.ptp(p) == 0:
        flag = "no spread in estimate"
    out = dict(n=len(y), MAE=r.get("MAE", np.nan), bias=r.get("bias", np.nan), RMSE=r.get("RMSE", np.nan),
               slope=np.nan if flag else r["slope"], intercept=np.nan if flag else float(np.polyfit(y, p, 1)[1]), r=np.nan if flag else r["r"],
               ref_sd=float(y.std(ddof=1)) if len(y) > 1 else np.nan, undefined=flag)
    return out


def with_inside(f, L, S):
    f = f[f.y.notna()].copy()
    ins = np.zeros(len(f), bool)
    for rec, idx in f.groupby("record").groups.items():
        ii = f.index.get_indexer(idx)
        ins[ii] = X.inside(rec, L, X.centre(f.k.to_numpy()[ii]), S)
    f["inside"] = ins
    return f


# ------------------------------------------------------------------ A
def part_a(Fc):
    H, R = [], []
    for (pipe, s, L), f in Fc.items():
        if pipe not in PIPES:
            continue
        g = f[f.y.notna() & f.p.notna()]
        R.append(dict(lead=L, pipeline=pipe, seed=s, **{k: v for k, v in fit(g.y, g.p).items() if k in ("n", "slope", "intercept", "r", "MAE", "bias")},
                      outside_range=int(((g.y.abs() > 0.6) | (g.p.abs() > 0.6)).sum())))
        if s in ("-", "S1"):
            h, _, _ = np.histogram2d(g.y, g.p, bins=[EDGES, EDGES])
            ix, iy = np.nonzero(h)
            H.append(pd.DataFrame(dict(lead=L, pipeline=pipe, seed=s, x_bin_left=EDGES[ix], y_bin_left=EDGES[iy], count=h[ix, iy].astype(int))))
    return pd.concat(H, ignore_index=True), pd.DataFrame(R)


def png(Fc, A_fit, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    fig, ax = plt.subplots(2, 3, figsize=(15, 9.5), constrained_layout=True)
    for i, L in enumerate(LEADS):
        for j, (pipe, s) in enumerate((("NK-PR", "-"), ("L1", "S1"), ("L2", "S1"))):
            g = Fc[(pipe, s, L)]
            g = g[g.y.notna() & g.p.notna()]
            a = ax[i, j]
            h = a.hist2d(g.y, g.p, bins=[EDGES, EDGES], norm=LogNorm(), cmap="viridis")
            fig.colorbar(h[3], ax=a, label="windows")
            a.plot([-0.6, 0.6], [-0.6, 0.6], "k-", lw=0.8, label="identity")
            q = A_fit[(A_fit.lead == L) & (A_fit.pipeline == pipe) & (A_fit.seed == s)].iloc[0]
            a.plot([-0.6, 0.6], [q.intercept - 0.6 * q.slope, q.intercept + 0.6 * q.slope], "r-", lw=1, label=f"OLS slope {q.slope:.3f}")
            for t in (-0.1, 0.1, 0.2):
                a.axvline(t, ls="--", c="grey", lw=0.7)
                a.axhline(t, ls="--", c="grey", lw=0.7)
            a.set(xlim=(-0.6, 0.6), ylim=(-0.6, 0.6), xlabel="reference ST (mV)", ylabel="estimate ST (mV)",
                  title=f"{L}, {X.__dict__.get('NAME', {}).get(pipe, {'NK-PR': 'Fiducial', 'L1': 'Learned-1L (pretrained) S1', 'L2': 'Learned-2L (pretrained) S1'}[pipe])}, n={q.n:,}, r={q.r:.3f}")
            a.legend(loc="upper left", fontsize=8)
    fig.savefig(path, dpi=110)


# ------------------------------------------------------------------ B
def part_b(Fc, Lb, TOT):
    rows, share = [], []
    gsn = T.GS.groupby(["record", "lead"]).size()
    for (pipe, s, L), f in Fc.items():
        if pipe not in PIPES:
            continue
        f = f[f.y.notna()]
        for rec in [r for (r, l) in PAIRS if l == L]:
            g = f[f.record == rec]
            ay = g.y.abs()
            t = TOT[(TOT.pipeline == pipe) & (TOT.seed == s) & (TOT.condition == "clean") & (TOT.record == rec) & (TOT.lead == L)].iloc[0]
            m = fit(g.y, g.p)
            rows.append(dict(record=rec, lead=L, pipeline=pipe, seed=s, n_labelled=len(g), n_value=m["n"], coverage_pct=100 * m["n"] / len(g),
                             MAE=m["MAE"], bias=m["bias"], RMSE=m["RMSE"], slope=m["slope"], r=m["r"], ref_sd=m["ref_sd"], undefined=m["undefined"],
                             ref_abs_median=float(ay.median()), ref_abs_p95=float(ay.quantile(0.95)), ref_abs_max=float(ay.max()),
                             n_ref_ge010=int((ay >= 0.10).sum()), n_ref_ge020=int((ay >= 0.20).sum()), gs_episodes=int(gsn.get((rec, L), 0)),
                             TP=int(t.TP), FN=int(t.FN), FP=int(t.FP)))
    B = pd.DataFrame(rows)
    for L in LEADS:
        q = B[(B.pipeline == "L1") & (B.seed == "S1") & (B.lead == L)]
        tot = q.n_ref_ge020.sum()
        for r in q.itertuples():
            share.append(dict(lead=L, record=r.record, n_ref_ge020=r.n_ref_ge020, share_pct=100 * r.n_ref_ge020 / tot if tot else np.nan, lead_total=tot))
    return B, pd.DataFrame(share)


# ------------------------------------------------------------------ C
def part_c(Fc, Fg, S):
    rows = []
    for cond, F in (("clean", Fc), ("gated", Fg)):
        for (pipe, s, L), f in F.items():
            if pipe not in PIPES:
                continue
            f = with_inside(f, L, S)
            for reg, m in (("inside", f.inside), ("outside", ~f.inside)):
                g = f[m & f.p.notna()]
                e = g.p - g.y
                rows.append(dict(condition=cond, pipeline=pipe, seed=s, lead=L, region=reg, n_labelled=int(m.sum()), n=len(g), MAE=float(e.abs().mean()),
                                 bias=float(e.mean()), shrink=float((-np.sign(g.y) * e).mean()), RMSE=float(np.sqrt((e ** 2).mean()))))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ D
def depth(Lb):
    rows = []
    for i, e in T.GS.iterrows():
        L = e.lead
        op, thr = THRV[e.criterion]
        lab = Lb[Lb.record == e.record]
        c = X.centre(lab.k)
        y = lab[(c >= e.onset_breach_s) & (c <= e.end_actual_s)][f"oracle_{L}_mV"].to_numpy(float)
        y = y[np.isfinite(y)]
        d = (y - thr) if op == "ge" else (thr - y)
        rows.append(dict(record=e.record, lead=L, criterion=e.criterion, onset_breach_s=float(e.onset_breach_s), onset_actual_s=float(e.onset_actual_s),
                         end_actual_s=float(e.end_actual_s), duration_s=float(e.end_actual_s - e.onset_actual_s), n_labelled=len(y),
                         median_ref=float(np.median(y)) if len(y) else np.nan, extreme_ref=(float(y.min()) if op == "le" else float(y.max())) if len(y) else np.nan,
                         median_past=float(np.median(d)) if len(y) else np.nan, near_share=float((np.abs(y - thr) < 0.025).mean()) if len(y) else np.nan))
    return pd.DataFrame(rows)


def fp_details(V, FP):
    """FP alarms > 3,600 s: mean label (labelled windows) and mean estimate (the FSM's valid windows) over the alarm."""
    Lb = T.labels()
    out = []
    cache = {}
    for z in FP[FP.duration_s > 3600].itertuples():
        key = (z.pipeline, z.seed, z.condition)
        if key not in cache:
            cache[key] = X.fsm_inputs(V, z.pipeline, z.seed, z.condition)
        x = cache[key][(z.record, z.lead)]
        c = X.centre(x.k)
        sel = x[(c >= z.onset_actual_s) & (c <= z.end_actual_s) & x.valid]
        lab = Lb[Lb.record == z.record]
        cl = X.centre(lab.k)
        ly = lab[(cl >= z.onset_actual_s) & (cl <= z.end_actual_s)][f"oracle_{z.lead}_mV"]
        out.append(dict(record=z.record, lead=z.lead, pipeline=z.pipeline, seed=z.seed, condition=z.condition, criterion=z.criterion, onset_s=z.onset_actual_s,
                        duration_s=z.duration_s, n_label=int(ly.notna().sum()), mean_label=float(ly.mean()), n_est=len(sel), mean_est=float(sel.est.mean())))
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for m in ("DONE_t12", "FAILED_t12"):
        (OUT / m).unlink(missing_ok=True)
    V = {c: pd.read_csv(T.S5 / f"nk_values_{c}.csv.gz") for c in ("clean", "noisy42")}
    Lb = T.labels()
    S = X.spans(T.GS, "onset_breach_s")
    Fc = T.reg_frames(V, Lb, "clean")
    Fg = T.reg_frames(V, Lb, "gated", gated=True)
    EP, FP, TOT = [], [], []
    for cond in ("clean", "gated"):
        for pipe in PIPES:
            for s in seeds(pipe):
                e, f, _, tt = X.part2(V, Lb, pipe, s, cond)
                EP.append(e); FP.append(f); TOT.append(tt.assign(condition=cond, pipeline=pipe, seed=s))
    EP, FP, TOT = (pd.concat(x, ignore_index=True) for x in (EP, FP, TOT))
    H, A = part_a(Fc)
    B, SH = part_b(Fc, Lb, TOT)
    C = part_c(Fc, Fg, S)
    D1d = depth(Lb)
    D1 = EP[["condition", "pipeline", "seed", "record", "lead", "criterion", "onset_breach_s", "outcome"]].merge(
        D1d, on=["record", "lead", "criterion", "onset_breach_s"], how="left", validate="m:1")
    D2 = TOT.groupby(["condition", "pipeline", "seed", "record", "lead"])[["FN"]].sum().reset_index()
    D3 = FP.groupby(["condition", "pipeline", "seed", "record", "lead"]).agg(FP=("duration_s", "size"), FP_total_s=("duration_s", "sum")).reset_index()
    D3L = fp_details(V, FP)

    # ---------------------------------------------------------------- checks
    lines, ok = [], True

    def chk(c, msg):
        nonlocal ok
        ok &= bool(c)
        lines.append(("PASS  " if c else "FAIL  ") + msg)

    t1 = pd.read_csv(T.OUT / "T1_regression_per_seed.csv").astype({"seed": str})
    t4 = pd.read_csv(X.RREST / "T4_noise_per_seed.csv").astype({"seed": str})
    t5c = pd.read_csv(X.RT5C / "T5c_alarms_per_lead_per_seed.csv").astype({"seed": str})
    t11 = pd.read_csv(X.OUT / "part2a_episodes_all.csv").astype({"seed": str})
    j = A.merge(t1, on=["pipeline", "seed", "lead"], suffixes=("", "_t1"))
    chk(len(j) == 14 and (j.n == j.n_t1).all() and (j.n == j.with_value).all(), f"Part A: n per lead, pipeline and seed = T1 n ({int((j.n == j.n_t1).sum())}/{len(j)})")
    d = np.maximum(np.abs(j.slope - j.slope_t1), np.abs(j.r - j.r_t1))
    chk((d <= 1e-6).all(), f"Part A: slope and r = per-seed T1 values, every seed (max |difference| {d.max():.2e}, tolerance 1e-6)")
    chk(int(H.groupby(["lead", "pipeline"])["count"].sum().sum() + A[A.seed.isin(["-", "S1"])].outside_range.sum()) == int(A[A.seed.isin(["-", "S1"])].n.sum()),
        "Part A: histogram counts + windows outside [-0.6, 0.6] = n (Fiducial, S1)")
    g = B.groupby(["pipeline", "seed", "lead"]).agg(n_value=("n_value", "sum"), n_labelled=("n_labelled", "sum"), pairs=("record", "size")).reset_index().merge(t1, on=["pipeline", "seed", "lead"])
    chk(len(g) == 14 and (g.n_value == g.with_value).all() and (g.n_labelled == g.windows).all() and set(g.pairs) == {14, 12},
        f"Part B: per-pair n summed = T1 n and windows; 14 II + 12 V2 pairs ({len(g)} pipeline-seed-lead rows)")
    tb = B.groupby(["pipeline", "seed", "lead"])[["TP", "FN", "FP"]].sum().reset_index().merge(t5c[t5c.condition == "clean"], on=["pipeline", "seed", "lead"], suffixes=("", "_c"))
    chk(len(tb) == 14 and ((tb.TP == tb.TP_c) & (tb.FN == tb.FN_c) & (tb.FP == tb.FP_c)).all(), f"Part B: TP/FN/FP summed per lead = T5c baseline, every seed ({len(tb)} rows)")
    tg = TOT.groupby(["condition", "pipeline", "seed", "lead"])[["TP", "FN", "FP"]].sum().reset_index().merge(t5c, on=["condition", "pipeline", "seed", "lead"], suffixes=("", "_c"))
    chk(len(tg) == 28 and ((tg.TP == tg.TP_c) & (tg.FN == tg.FN_c) & (tg.FP == tg.FP_c)).all(), f"Part D: outcomes per lead = T5c, baseline and gated, every seed ({len(tg)} rows)")
    cc = C.groupby(["condition", "pipeline", "seed", "lead"]).agg(n=("n", "sum"), nl=("n_labelled", "sum")).reset_index()
    c1 = cc[cc.condition == "clean"].merge(t1, on=["pipeline", "seed", "lead"], suffixes=("", "_t1"))
    c2 = cc[cc.condition == "gated"].merge(t4[(t4.gate == "gated") & (t4.scope == "all")], on=["pipeline", "seed", "lead"], suffixes=("", "_t4"))
    chk(len(c1) == 14 and (c1.n == c1.with_value).all() and (c1.nl == c1.windows).all(), "Part C: inside + outside = T1 n (baseline), 14/14")
    chk(len(c2) == 14 and (c2.n == c2.n_t4).all() and (c2.nl == c2.windows).all(), "Part C: inside + outside = T4 gated n (gated), 14/14")
    ne = EP.groupby(["condition", "pipeline", "seed"]).size()
    chk(len(ne) == 14 and (ne == 101).all(), "Part D: 101 episodes per pipeline-seed-condition (14 sets)")
    jj = EP.merge(t11, on=["condition", "pipeline", "seed", "record", "lead", "onset_breach_s"], suffixes=("", "_t11"))
    chk(len(jj) == len(EP) and (jj.outcome == jj.outcome_t11).all(), f"Part D: episode outcomes = T11d per episode ({int((jj.outcome == jj.outcome_t11).sum())}/{len(EP)})")
    nf = FP.groupby(["condition", "pipeline", "seed"]).size()
    tf = TOT.groupby(["condition", "pipeline", "seed"]).FP.sum()
    chk((nf.reindex(tf.index, fill_value=0) == tf).all() and int(D3.FP.sum()) == int(tf.sum()), "Part D: FP alarm rows = scorer FP (every set); D3 counts sum to it")
    chk(D1d.n_labelled.gt(0).all(), f"Part D: every episode has labelled windows (min {D1d.n_labelled.min()})")
    (OUT / "CHECKS.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    if not ok:
        (OUT / "FAILED_t12").write_text(time.strftime("%F %T") + "\n")
        return False

    # ---------------------------------------------------------------- outputs
    def tag(p, s):
        return p if s == "-" else f"{p}_{s}"
    parts = {"partA_hist2d": H, "partA_fit": A, "partB_per_pair": B, "partC_inside_outside": C, "partD1_episodes": D1, "partD2_fn_per_pair": D2,
             "partD3_fp_per_pair": D3, "partD3_fp_alarms": FP}
    for name, Dd in parts.items():
        Dd.to_csv(OUT / f"{name}_all.csv", index=False)
        for p in PIPES:
            for s in seeds(p):
                q = Dd[(Dd.pipeline == p) & (Dd.seed == s)]
                if len(q):
                    q.to_csv(OUT / f"{name}_{tag(p, s)}.csv", index=False)
    SH.to_csv(OUT / "partB_ge020_share_by_record.csv", index=False)
    D1d.to_csv(OUT / "partD1_episode_depth.csv", index=False)
    D3L.to_csv(OUT / "partD3_fp_longer_3600s.csv", index=False)
    png(Fc, A, OUT / "partA_scatter_quicklook.png")
    (OUT / "DONE_t12").write_text(time.strftime("%F %T") + "\n")
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
