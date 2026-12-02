#!/usr/bin/env python3
"""Independent check of T13 (fin_step7_t13.py). Separate code: imports none of the drivers (t13, t11, tier1, step 5), nk_core, score_alarms or
old_fsm_gs. Own SQI (from its definition), own PROSE FSM, own episode matching.
(1) Baseline SQI: own SQI on the baseline signal (own 0.67 Hz Butterworth order-3 filtfilt, cached rodrigues2021 baseline peaks) at every learned-grid
    anchor of 3 record-lead pairs = the driver's sqi_grid_base (same NaN pattern, <= 1e-9 dB, same 6 dB decisions); then Part B baseline-gated MAE
    on those pairs for every pipeline and seed, own gate vs the driver's per-window gate flags (partA_windows).
(2) Own FSM: self-test first, it must reproduce the stored tier-1 gated alarm files (Fiducial, Learned-2L S1) alarm for alarm; then baseline-gated
    alarms (Fiducial, Learned-2L S1; gate = the driver's baseline SQI, verified in (1) on 3 pairs) and own TP/FP/FN per lead = partC.
(3) Fault injection on (1) and (2).
Usage: <repo .venv>/bin/python check_t13_independent.py -> Tasks/final/runs/step7_t13/INDEPENDENT_CHECKS.txt"""
import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, filtfilt

RUNS = "/home/student/GIT/Tasks/final/runs"
OUT = f"{RUNS}/step7_t13"
CACHE = "/home/student/Desktop/Research Data/DATASET NK/final/rpeaks_rodrigues2021"
RECS = ['s20011', 's20051', 's20061', 's20071', 's20081', 's20091', 's20101', 's20111', 's20131', 's20141', 's20201', 's20211', 's20221', 's20231', 's20241']
MASK = {("s20091", "II"), ("s20121", "II"), ("s20081", "V2"), ("s20121", "V2"), ("s20221", "V2"), ("s20241", "V2")}
MODES = {"L1": {"II": "lead_II", "V2": "lead_V2"}, "L2": {"II": "two_lead", "V2": "two_lead"}}
PIPES = ["NK-PR", "L1", "L2"]
LIDX = {"II": 0, "V2": 1}
FS = 250

lines, fails = [], 0


def rep(ok, msg):
    global fails
    fails += not ok
    lines.append(("PASS  " if ok else "FAIL  ") + msg)
    print(lines[-1], flush=True)


def seeds(p):
    return ["S1", "S2", "S3"] if p != "NK-PR" else ["-"]


def sqi_own(hp, r, a):
    half, wl = 88, 7500
    end = a + half + 1
    st = end - wl
    if st < 0 or end > len(hp):
        return np.nan
    c = r[(r <= a) & (r - half >= st) & (r + half + 1 <= end) & (r - half >= 0)]
    if len(c) < 3:
        return np.nan
    B = np.stack([hp[i - half:i + half + 1] for i in c])
    t = B.mean(0)
    snr = 10 * np.log10(max(np.mean(t ** 2), 1e-12) / np.maximum(np.mean((B - t) ** 2, 1), 1e-12))
    return float(np.percentile(snr, 25))


def kept(q):
    q = np.asarray(q, float)
    return np.nan_to_num(q, nan=-np.inf) >= 6.0


# ---------------------------------------------------------------- (1) baseline SQI and baseline-gated MAE on 3 pairs
Q = pd.read_csv(f"{OUT}/sqi_baseline.csv.gz")
W = pd.read_csv(f"{OUT}/partA_windows.csv.gz")
orc = pd.read_csv("/home/student/GIT/Tasks/phase1/runs/_scores/oracle/oracle_grid.csv.gz")
orc = orc[orc.condition == "clean"].copy()
orc["k"] = orc.window_start_samp // 2500
Vc = pd.read_csv(f"{RUNS}/step5/nk_values_clean.csv.gz", usecols=["record", "lead", "k", "anchor_nk", "nk_window", "NKPR"])
RECORDS = "/home/student/Desktop/Research Data/DATASET NK/ltst_records"  # the LTST records (p1_eval T1.RECORDS_DIR)
b_, a_ = butter(3, 0.67 / (0.5 * FS), btype="highpass")
PAIRS = [("s20201", "II"), ("s20111", "V2"), ("s20061", "II")]
own_gate = {}
for rec, L in PAIRS:
    x = wfdb.rdrecord(f"{RECORDS}/{rec}/{rec}").p_signal[:, LIDX[L]]
    hp = filtfilt(b_, a_, x)
    r = np.load(f"{CACHE}/clean/{rec}_lead{LIDX[L]}.npy").astype(np.int64)
    q = Q[(Q.record == rec) & (Q.lead == L)].sort_values("k")
    mine = np.array([sqi_own(hp, r, int(a)) for a in q.anchor_grid])
    st = q.sqi_grid_base.to_numpy(float)
    ok = np.array_equal(np.isnan(mine), np.isnan(st)) and np.allclose(mine[~np.isnan(mine)], st[~np.isnan(st)], rtol=0, atol=1e-9) and np.array_equal(kept(mine), kept(st))
    rep(ok, f"(1) {rec} {L}: own baseline SQI = driver's sqi_grid_base at all {len(q):,} learned-grid anchors ({int(np.isfinite(st).sum()):,} finite; kept {int(kept(st).sum()):,})")
    own_gate[(rec, L)] = dict(zip(q.k, kept(mine)))

rows = []
for rec, L in PAIRS:
    lab = orc[orc.record == rec][["k", f"oracle_{L}_mV"]].rename(columns={f"oracle_{L}_mV": "y"}).dropna()
    for p in PIPES:
        for s in seeds(p):
            if p == "NK-PR":
                v = Vc[(Vc.record == rec) & (Vc.lead == L) & Vc.nk_window][["k", "NKPR"]].rename(columns={"NKPR": "p"})
            else:
                f = pd.read_csv(f"{RUNS}/step6/predictions_clean/FIN_{p}_{MODES[p][L]}_{s}__grid.csv.gz")
                f = f[f.record == rec]
                v = pd.DataFrame(dict(k=(f.anchor_samp - 2499) // 2500, p=f[f"pred_{L}_mV"]))
            w = lab.merge(v, on="k", how="left")
            g_own = w[w.k.map(own_gate[(rec, L)]).fillna(False).astype(bool) & w.p.notna()]
            wd = W[(W.record == rec) & (W.lead == L)][["k", "base_kept"]]
            g_drv = w.merge(wd, on="k")
            g_drv = g_drv[g_drv.base_kept & g_drv.p.notna()]
            rows.append(dict(record=rec, lead=L, pipeline=p, seed=s, n_own=len(g_own), n_drv=len(g_drv),
                             mae_own=float((g_own.p - g_own.y).abs().mean()), mae_drv=float((g_drv.p - g_drv.y).abs().mean())))
R1 = pd.DataFrame(rows)
d1 = (R1.mae_own - R1.mae_drv).abs()
rep(len(R1) == 21 and (R1.n_own == R1.n_drv).all() and (d1 < 1e-12).all(),
    f"(1) baseline-gated MAE, 3 pairs x every pipeline/seed ({len(R1)} rows): own gate and own MAE = the driver's gate flags; max |difference| {d1.max():.1e}")
R1f = R1.copy()
R1f.loc[R1f.index[0], "mae_drv"] += 1e-4
rep(((R1f.mae_own - R1f.mae_drv).abs() > 1e-12).sum() == 1, "(3) fault injection: a 1e-4 mV change in one baseline-gated MAE is detected")


# ---------------------------------------------------------------- (2) own FSM
def fsm_own(samp, st, good):
    """PROSE FSM: REST / WU01 (>= 0.1 mV, 600 s) / WU02 (>= 0.2 mV, 60 s) / WUNEG (<= -0.1 mV, 60 s) / ALARM / COOLDOWN (|st| <= 0.05, 30 s)."""
    out, state, prev = [], "REST", None
    t01 = t02 = tn = d01 = d02 = dn = None
    on_act = on_exp = cd = cdc = None
    for x, v, ok in zip(samp, st, good):
        x = int(x)
        if not np.isfinite(v):
            prev = x
            continue
        dt = None if prev is None else (x - prev) / FS
        if state == "REST":
            if ok:
                if v >= 0.20:
                    t01 = t02 = x; d01 = d02 = 0; state = "WU02"
                elif v >= 0.10:
                    t01 = x; d01 = 0; state = "WU01"
                elif v <= -0.10:
                    tn = x; dn = 0; state = "WUNEG"
        elif state == "WU01":
            if ok and prev is not None:
                if v >= 0.20:
                    d01 += dt
                    if d01 >= 600:
                        state, on_exp, on_act = "ALARM", t01 + 600 * FS, x
                    else:
                        t02 = x; d02 = 0; state = "WU02"
                elif v <= -0.10:
                    tn = x; dn = 0; t01 = d01 = None; state = "WUNEG"
                elif -0.10 < v < 0.10:
                    state = "REST"; t01 = d01 = None
                else:
                    d01 += dt
                    if d01 >= 600:
                        state, on_exp, on_act = "ALARM", t01 + 600 * FS, x
        elif state == "WU02":
            if ok and prev is not None:
                if v <= -0.10:
                    tn = x; dn = 0; t01 = t02 = d01 = d02 = None; state = "WUNEG"
                elif -0.10 < v < 0.10:
                    state = "REST"; t01 = t02 = d01 = d02 = None
                elif v < 0.20:
                    d01 += dt
                    if d01 >= 600:
                        state, on_exp, on_act = "ALARM", t01 + 600 * FS, x
                    else:
                        state = "WU01"
                    t02 = d02 = None
                else:
                    d02 += dt; d01 += dt
                    if d01 >= 600 or d02 >= 60:
                        state, on_act = "ALARM", x
        elif state == "WUNEG":
            if ok and prev is not None:
                if v >= 0.20:
                    t01 = t02 = x; d01 = d02 = 0; tn = dn = None; state = "WU02"
                elif v >= 0.10:
                    t01 = x; d01 = 0; tn = dn = None; state = "WU01"
                elif v > -0.10:
                    state = "REST"; tn = dn = None
                else:
                    dn += dt
                    if dn >= 60:
                        state, on_act = "ALARM", x
        elif state == "ALARM":
            if ok and abs(v) <= 0.05:
                state, cd, cdc = "COOLDOWN", x, 0
        elif state == "COOLDOWN":
            if ok and prev is not None:
                if abs(v) >= 0.10:
                    state, cd, cdc = "ALARM", x, 0
                else:
                    cdc += dt
                    if cdc >= 30:
                        out.append((on_act / FS, x / FS))
                        state = "REST"
                        t01 = t02 = tn = d01 = d02 = dn = on_act = on_exp = cd = cdc = None
        prev = x
    if len(samp) and state in ("ALARM", "COOLDOWN") and on_act is not None:
        out.append((on_act / FS, prev / FS))
    return out


Vn = pd.read_csv(f"{RUNS}/step5/nk_values_noisy42.csv.gz", usecols=["record", "lead", "k", "anchor_grid", "anchor_nk", "nk_window", "NKPR", "sqi_grid", "sqi_nk"])


def alarms_own(pipe, s, cond):
    """cond 'gated': artifact estimates + stored artifact SQI; 'basegated': baseline estimates + the driver's baseline SQI. Masked pairs skipped."""
    rows = []
    for L in ("II", "V2"):
        if pipe == "NK-PR":
            d = (Vn if cond == "gated" else Vc.merge(Q[["record", "lead", "k", "sqi_nk_base"]], on=["record", "lead", "k"], how="left"))
            d = d[(d.lead == L) & d.nk_window]
            for rec, g in d.groupby("record"):
                if (rec, L) in MASK or rec not in RECS:
                    continue
                g = g.sort_values("k")
                if not np.isfinite(g.NKPR.to_numpy(float)).any():
                    continue
                q = g.sqi_nk if cond == "gated" else g.sqi_nk_base
                rows += [(rec, L, a, b) for a, b in fsm_own(g.anchor_nk.to_numpy(), g.NKPR.to_numpy(float), kept(q))]
        else:
            pc = "noisy42" if cond == "gated" else "clean"
            f = pd.read_csv(f"{RUNS}/step6/predictions_{pc}/FIN_{pipe}_{MODES[pipe][L]}_{s}__grid.csv.gz", usecols=["record", "anchor_samp", f"pred_{L}_mV"])
            sq = (Vn[Vn.lead == L][["record", "anchor_grid", "sqi_grid"]].rename(columns={"sqi_grid": "q"}) if cond == "gated"
                  else Q[Q.lead == L][["record", "anchor_grid", "sqi_grid_base"]].rename(columns={"sqi_grid_base": "q"}))
            f = f.merge(sq, left_on=["record", "anchor_samp"], right_on=["record", "anchor_grid"], how="left")
            for rec, g in f.groupby("record"):
                if (rec, L) in MASK or rec not in RECS:
                    continue
                g = g.sort_values("anchor_samp")
                if not np.isfinite(g[f"pred_{L}_mV"].to_numpy(float)).any():
                    continue
                rows += [(rec, L, a, b) for a, b in fsm_own(g.anchor_samp.to_numpy(), g[f"pred_{L}_mV"].to_numpy(float), kept(g.q))]
    return pd.DataFrame(rows, columns=["record", "lead", "on", "end"])


gs = pd.read_csv("/home/student/GIT/transfer_bundle/gs_per_beat.csv")
gs = gs[gs.record.isin(RECS)].reset_index(drop=True)


def score_own(al):
    res = {}
    for L in ("II", "V2"):
        g = gs[gs.lead_paper == L]
        a = al[al.lead == L].reset_index(drop=True)
        tp = fn = 0
        hit = np.zeros(len(a), bool)
        for e in g.itertuples():
            ov = ((a.record == e.record) & ((np.minimum(a.end, e.end_actual_s) - np.maximum(a.on, e.onset_actual_s)) > 0)).to_numpy()
            hit |= ov
            tp += bool(ov.any())
            fn += not ov.any()
        res[L] = (tp, int((~hit).sum()), fn)
    return res


for pipe, s in (("NK-PR", "-"), ("L2", "S1")):
    st = pd.read_csv(f"{RUNS}/step7/alarms/" + ("NK-PR_gated.csv" if s == "-" else f"{pipe}_{s}_gated.csv"))
    mine = alarms_own(pipe, s, "gated")
    a = np.round(st[["onset_actual_s", "end_actual_s"]].sort_values(["onset_actual_s"]).to_numpy(float), 6)
    b = np.round(mine.sort_values(["on"])[["on", "end"]].to_numpy(float), 6)
    same = len(st) == len(mine) and set(zip(st.record, st.lead_paper, np.round(st.onset_actual_s, 6), np.round(st.end_actual_s, 6))) == set(zip(mine.record, mine.lead, np.round(mine.on, 6), np.round(mine.end, 6)))
    rep(same, f"(2) self-test: own FSM reproduces the stored tier-1 gated alarms, {pipe} {s}: {len(mine)} vs {len(st)} alarms, identical onsets and ends")
t5c = pd.read_csv(f"{RUNS}/step7_t5c/T5c_alarms_per_lead_per_seed.csv").astype({"seed": str})
for pipe, s in (("NK-PR", "-"), ("L2", "S1")):
    st = pd.read_csv(f"{RUNS}/step7/alarms/" + ("NK-PR_gated.csv" if s == "-" else f"{pipe}_{s}_gated.csv"))
    mine = score_own(pd.DataFrame(dict(record=st.record, lead=st.lead_paper, on=st.onset_actual_s, end=st.end_actual_s)))
    ref = {L: tuple(int(v) for v in t5c[(t5c.pipeline == pipe) & (t5c.seed == s) & (t5c.condition == "gated") & (t5c.lead == L)][["TP", "FP", "FN"]].iloc[0]) for L in ("II", "V2")}
    rep(mine == ref, f"(2) self-test: own matching on the stored gated alarms = T5c, {pipe} {s}: {mine}")
C = pd.read_csv(f"{OUT}/partC_alarms_all.csv").astype({"seed": str})
for pipe, s in (("NK-PR", "-"), ("L2", "S1")):
    mine = score_own(alarms_own(pipe, s, "basegated"))
    drv = {L: tuple(int(v) for v in C[(C.condition == "basegated") & (C.pipeline == pipe) & (C.seed == s) & (C.scope == L)][["TP", "FP", "FN"]].iloc[0]) for L in ("II", "V2")}
    rep(mine == drv, f"(2) baseline gated, {pipe} {s}: own FSM + own matching TP/FP/FN per lead {mine} = driver {drv}")
    if pipe == "NK-PR":
        bad = dict(drv)
        bad["II"] = (drv["II"][0], drv["II"][1] + 1, drv["II"][2])
        rep(mine != bad, "(3) fault injection: one extra FP in the driver's baseline-gated lead II row is detected")

txt = "\n".join(lines) + f"\n{'ALL PASS' if fails == 0 else f'{fails} FAILED'}\n"
open(f"{OUT}/INDEPENDENT_CHECKS.txt", "w").write(txt)
print(txt)
