#!/usr/bin/env python3
"""Independent check of T12 (fin_step7_t12.py). Separate code: imports none of fin_step7_t12 / t11 / tier1, nk_core or score_alarms.
From the raw stored files it recomputes: (1) Part B MAE and OLS slope for 3 record-lead pairs (every pipeline and seed); (2) Part C MAE inside and
outside gold-standard episodes for both leads (every pipeline, seed, baseline and gated); (3) the D1 depth summary (per-seed medians of depth and
near-threshold share, TP vs FN, per lead and criterion) for Learned-1L (pretrained), baseline, with its own episode outcomes (plain overlap test);
(4) fault injection on (1) and (3).
Usage: <repo .venv>/bin/python check_t12_independent.py -> prints and writes Tasks/final/runs/step7_t12/INDEPENDENT_CHECKS.txt"""
import numpy as np
import pandas as pd

RUNS = "/home/student/GIT/Tasks/final/runs"
OUT = f"{RUNS}/step7_t12"
RECS = ['s20011', 's20051', 's20061', 's20071', 's20081', 's20091', 's20101', 's20111', 's20131', 's20141', 's20201', 's20211', 's20221', 's20231', 's20241']
MASK = {("s20091", "II"), ("s20121", "II"), ("s20081", "V2"), ("s20121", "V2"), ("s20221", "V2"), ("s20241", "V2")}
MODES = {"L1": {"II": "lead_II", "V2": "lead_V2"}, "L2": {"II": "two_lead", "V2": "two_lead"}}
PIPES = ["NK-PR", "L1", "L2"]
THR = {"≤ -0.1 mV · 1 min": (-0.1, -1), "≥ 0.1 mV · 10 min": (0.1, 1), "≥ 0.2 mV · 1 min": (0.2, 1)}

orc = pd.read_csv("/home/student/GIT/Tasks/phase1/runs/_scores/oracle/oracle_grid.csv.gz")
orc = orc[orc.condition == "clean"].copy()
orc["k"] = orc.window_start_samp // 2500
V = {c: pd.read_csv(f"{RUNS}/step5/nk_values_{c}.csv.gz") for c in ("clean", "noisy42")}
gs = pd.read_csv("/home/student/GIT/transfer_bundle/gs_per_beat.csv")
gs = gs[gs.record.isin(RECS)].reset_index(drop=True)


def seeds(p):
    return ["S1", "S2", "S3"] if p != "NK-PR" else ["-"]


def windows(pipe, s, L, cond):
    lab = orc[orc.record.isin(RECS)][["record", "k", f"oracle_{L}_mV"]].rename(columns={f"oracle_{L}_mV": "y"})
    lab = lab[[(r, L) not in MASK for r in lab.record] & lab.y.notna()]
    pc = "clean" if cond == "clean" else "noisy42"
    if pipe == "NK-PR":
        v = V[pc]
        v = v[(v.lead == L) & v.nk_window][["record", "k", "NKPR"]].rename(columns={"NKPR": "p"})
    else:
        v = pd.read_csv(f"{RUNS}/step6/predictions_{pc}/FIN_{pipe}_{MODES[pipe][L]}_{s}__grid.csv.gz")
        v = pd.DataFrame(dict(record=v.record, k=(v.anchor_samp - 2499) // 2500, p=v[f"pred_{L}_mV"]))
    w = lab.merge(v, on=["record", "k"], how="left")
    if cond == "gated":
        g = V["noisy42"][V["noisy42"].lead == L][["record", "k", "sqi_grid"]]
        w = w.merge(g, on=["record", "k"], how="left")
        w = w[w.sqi_grid >= 6.0]
    return w


def ols_slope(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(((y - y.mean()) * (p - p.mean())).sum() / ((y - y.mean()) ** 2).sum())


lines, fails = [], 0


def rep(ok, msg):
    global fails
    fails += not ok
    lines.append(("PASS  " if ok else "FAIL  ") + msg)


# (1) Part B
B = pd.read_csv(f"{OUT}/partB_per_pair_all.csv").astype({"seed": str})
PAIRS = [("s20221", "II"), ("s20141", "V2"), ("s20111", "V2")]
mine = []
W = {}
for p in PIPES:
    for s in seeds(p):
        for L in ("II", "V2"):
            for cond in ("clean", "gated"):
                W[(p, s, L, cond)] = windows(p, s, L, cond)
for rec, L in PAIRS:
    for p in PIPES:
        for s in seeds(p):
            w = W[(p, s, L, "clean")]
            w = w[(w.record == rec) & w.p.notna()]
            mine.append(dict(record=rec, lead=L, pipeline=p, seed=s, MAE=float((w.p - w.y).abs().mean()), slope=ols_slope(w.y, w.p)))
M = pd.DataFrame(mine).merge(B, on=["record", "lead", "pipeline", "seed"], suffixes=("_ind", "_t12"))
d = np.maximum((M.MAE_ind - M.MAE_t12).abs(), (M.slope_ind - M.slope_t12).abs())
rep(len(M) == 21 and (d < 1e-9).all(), f"Part B MAE and slope for 3 pairs x every pipeline/seed ({len(M)} rows): max |difference| {d.max():.1e}")
M2 = M.copy()
M2.loc[M2.index[0], "MAE_t12"] += 1e-4
rep(((M2.MAE_ind - M2.MAE_t12).abs() > 1e-9).sum() == 1, "fault injection: a 1e-4 mV change in one Part B MAE is detected")

# (2) Part C
C = pd.read_csv(f"{OUT}/partC_inside_outside_all.csv").astype({"seed": str})
rows = []
for (p, s, L, cond), w in W.items():
    w = w[w.p.notna()]
    c = (w.k.to_numpy() * 2500 + 1250) / 250
    ins = np.zeros(len(w), bool)
    for e in gs[gs.lead_paper == L].itertuples():
        ins |= (w.record.to_numpy() == e.record) & (c >= e.onset_breach_s) & (c <= e.end_actual_s)
    for reg, m in (("inside", ins), ("outside", ~ins)):
        rows.append(dict(condition=cond, pipeline=p, seed=s, lead=L, region=reg, n=int(m.sum()), MAE=float((w.p[m] - w.y[m]).abs().mean())))
J = pd.DataFrame(rows).merge(C, on=["condition", "pipeline", "seed", "lead", "region"], suffixes=("_ind", "_t12"))
dd = (J.MAE_ind - J.MAE_t12).abs()
rep(len(J) == 56 and (J.n_ind == J.n_t12).all() and (dd < 1e-12).all(), f"Part C n and MAE inside/outside, both leads, every pipeline/seed, baseline + gated ({len(J)} rows): max |MAE difference| {dd.max():.1e}")

# (3) D1 summary, Learned-1L baseline
lab_all = orc[orc.record.isin(RECS)]
ep = []
for i, e in gs.iterrows():
    L = e.lead_paper
    thr, sgn = THR[e.criterion]
    l = lab_all[lab_all.record == e.record]
    c = (l.k.to_numpy() * 2500 + 1250) / 250
    y = l[f"oracle_{L}_mV"].to_numpy(float)[(c >= e.onset_breach_s) & (c <= e.end_actual_s)]
    y = y[np.isfinite(y)]
    ep.append(dict(i=i, lead=L, criterion=e.criterion, depth=float(np.median(sgn * (y - thr))), near=float((np.abs(y - thr) < 0.025).mean())))
EPI = pd.DataFrame(ep)
res = []
for s in ("S1", "S2", "S3"):
    al = pd.read_csv(f"{RUNS}/step7/alarms/L1_{s}_clean.csv")
    out = []
    for i, e in gs.iterrows():
        a = al[(al.record == e.record) & (al.lead_paper == e.lead_paper)]
        out.append(bool(((np.minimum(a.end_actual_s, e.end_actual_s) - np.maximum(a.onset_actual_s, e.onset_actual_s)) > 0).any()))
    E = EPI.assign(outcome=np.where(out, "TP", "FN"))
    for (L, cr, o), g in E.groupby(["lead", "criterion", "outcome"]):
        res.append(dict(lead=L, criterion=cr, outcome=o, seed=s, n=len(g), depth_median=g.depth.median(), near_median=g.near.median()))
R = pd.DataFrame(res)
S = pd.read_csv(f"{OUT}/partD1_summary.csv").astype({"seed": str})
S = S[(S.condition == "clean") & (S.pipeline == "L1") & (S.n > 0)]
J3 = R.merge(S, on=["lead", "criterion", "outcome", "seed"], suffixes=("_ind", "_t12"), how="outer", indicator=True)
d3 = np.maximum((J3.depth_median_ind - J3.depth_median_t12).abs(), (J3.near_median_ind - J3.near_median_t12).abs())
rep((J3._merge == "both").all() and (J3.n_ind == J3.n_t12).all() and (d3 < 1e-12).all(),
    f"D1 summary, Learned-1L (pretrained), baseline: n, median depth and median near share per lead x criterion x outcome x seed ({len(J3)} cells): max |difference| {d3.max():.1e}")
S2 = S.copy()
S2.loc[S2.index[0], "depth_median"] += 0.001
J4 = R.merge(S2, on=["lead", "criterion", "outcome", "seed"], suffixes=("_ind", "_t12"))
rep(((J4.depth_median_ind - J4.depth_median_t12).abs() > 1e-12).sum() == 1, "fault injection: a 0.001 mV change in one D1 summary cell is detected")

txt = "\n".join(lines) + f"\n{'ALL PASS' if fails == 0 else f'{fails} FAILED'}\n"
open(f"{OUT}/INDEPENDENT_CHECKS.txt", "w").write(txt)
print(txt)
