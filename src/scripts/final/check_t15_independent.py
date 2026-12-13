#!/usr/bin/env python3
"""Independent check of T15 (fin_step7_t15.py). Separate code: imports no driver (fin_step7_t15 / _t11 / _tier1), no scorer (score_alarms,
nk_core) and no FSM module; only numpy and pandas on the raw stored files (oracle grid labels, step-6 predictions, step-5 NeuroKit values and
gate table, the gold-standard episode file). Own run code (a plain loop, not the driver's vectorised one); gates read by (record, k) for the
learned estimators and from the noisy row's own sqi_nk for Fiducial (the driver reads them by anchor).
Recomputes: (1) A/B n and MAE per lead x set x basis x estimator x seed (baseline); (2) D per episode: estimate and reference windows past, runs,
time past, longest run, alarm-capable runs (baseline and gated); (3) E outside runs and outside alarm-capable runs per lead x threshold, span rule,
for every estimator-seed-condition and the reference; (4) F per set: slope, intercept, r, fitted value at t (closed-form OLS, not np.polyfit;
|diff| <= 1e-9; added 2026-12-12 after the writing chat's check). Differences must be 0 (MAE: |diff| <= 1e-12 mV).
Fault injections: one changed label must change a part-B and a part-F value; one flipped past window must change a run count.
Usage: <repo .venv>/bin/python check_t15_independent.py -> prints and writes Tasks/final/runs/step7_t15/INDEPENDENT_CHECKS.txt"""
import numpy as np
import pandas as pd

RUNS = "/home/student/GIT/Tasks/final/runs"
OUT = f"{RUNS}/step7_t15"
RECS = ['s20011', 's20051', 's20061', 's20071', 's20081', 's20091', 's20101', 's20111', 's20131', 's20141', 's20201', 's20211', 's20221', 's20231', 's20241']
MASK = {("s20091", "II"), ("s20121", "II"), ("s20081", "V2"), ("s20121", "V2"), ("s20221", "V2"), ("s20241", "V2")}
MODES = {"L1": {"II": "lead_II", "V2": "lead_V2"}, "L2": {"II": "two_lead", "V2": "two_lead"}}
PIPES = ["NK-PR", "L1", "L2"]
TH = {"le-0.1": (-0.1, -1), "ge0.1": (0.1, 1), "ge0.2": (0.2, 1)}
NEEDW = {"le-0.1": 7, "ge0.1": 61, "ge0.2": 7}
CRIT = {"≤ -0.1 mV · 1 min": "le-0.1", "≥ 0.1 mV · 10 min": "ge0.1", "≥ 0.2 mV · 1 min": "ge0.2"}
MAINT = {"II": "le-0.1", "V2": "ge0.1"}
lines, fails = [], 0


def rep(ok, msg):
    global fails
    fails += not ok
    lines.append(("PASS  " if ok else "FAIL  ") + msg)
    print(lines[-1], flush=True)


def meet(x, tn):
    t, d = TH[tn]
    x = np.asarray(x, float)
    with np.errstate(invalid="ignore"):
        return x >= t if d > 0 else x <= t


def seeds(p):
    return ["S1", "S2", "S3"] if p != "NK-PR" else ["-"]


orc = pd.read_csv("/home/student/GIT/Tasks/phase1/runs/_scores/oracle/oracle_grid.csv.gz")
orc = orc[(orc.condition == "clean") & orc.record.isin(RECS)].copy()
orc["k"] = orc.window_start_samp // 2500
V = {c: pd.read_csv(f"{RUNS}/step5/nk_values_{c}.csv.gz") for c in ("clean", "noisy42")}
gs = pd.read_csv("/home/student/GIT/transfer_bundle/gs_per_beat.csv")
gs = gs[gs.record.isin(RECS)].reset_index(drop=True)
_pred = {}


def pred(pipe, s, L, pc):
    key = (pipe, s, L, pc)
    if key not in _pred:
        v = pd.read_csv(f"{RUNS}/step6/predictions_{pc}/FIN_{pipe}_{MODES[pipe][L]}_{s}__grid.csv.gz")
        _pred[key] = pd.DataFrame(dict(record=v.record, k=(v.anchor_samp - 2499) // 2500, p=v[f"pred_{L}_mV"].astype(float)))
    return _pred[key]


def labelled(L):
    lab = orc[["record", "k", f"oracle_{L}_mV"]].rename(columns={f"oracle_{L}_mV": "y"})
    return lab[[(r, L) not in MASK for r in lab.record] & lab.y.notna()].reset_index(drop=True)


# (1) A/B ---------------------------------------------------------------------------------------------------------
def ab_rows(lab_override=None):
    out = []
    for L in ("II", "V2"):
        lab = labelled(L) if lab_override is None else lab_override[L]
        nk = V["clean"][(V["clean"].lead == L) & V["clean"].nk_window][["record", "k", "NKPR"]]
        base = lab.merge(nk, on=["record", "k"], how="left")
        com = base.NKPR.notna().to_numpy()
        y = base.y.to_numpy(float)
        sets = {"all": np.ones(len(y), bool), "past": meet(y, MAINT[L]), "not_past": ~meet(y, MAINT[L]), "ge0.2": y >= 0.2}
        for pipe in PIPES:
            for s in seeds(pipe):
                p = base.NKPR.to_numpy(float) if pipe == "NK-PR" else base[["record", "k"]].merge(pred(pipe, s, L, "clean"), on=["record", "k"], how="left").p.to_numpy(float)
                hv = ~np.isnan(p)
                for sn, sm in sets.items():
                    for basis, bm in (("own", hv), ("common", hv & com)):
                        m = sm & bm
                        out.append(dict(pipeline=pipe, seed=s, lead=L, set=sn, basis=basis, n=int(m.sum()), MAE=float(np.mean(np.abs(p[m] - y[m])))))
    return pd.DataFrame(out)


def f_rows(lab_override=None):
    """part F, own basis: closed-form OLS of estimate on reference per set (not np.polyfit), r, fitted value at t."""
    out = []
    for L in ("II", "V2"):
        lab = labelled(L) if lab_override is None else lab_override[L]
        nk = V["clean"][(V["clean"].lead == L) & V["clean"].nk_window][["record", "k", "NKPR"]]
        base = lab.merge(nk, on=["record", "k"], how="left")
        y = base.y.to_numpy(float)
        sets = {"all": np.ones(len(y), bool), "past": meet(y, MAINT[L]), "not_past": ~meet(y, MAINT[L]), "ge0.2": y >= 0.2}
        tmain = TH[MAINT[L]][0]
        for pipe in PIPES:
            for s in seeds(pipe):
                p = base.NKPR.to_numpy(float) if pipe == "NK-PR" else base[["record", "k"]].merge(pred(pipe, s, L, "clean"), on=["record", "k"], how="left").p.to_numpy(float)
                for sn, sm in sets.items():
                    m = sm & ~np.isnan(p)
                    yy, pp = y[m], p[m]
                    dy, dp = yy - yy.mean(), pp - pp.mean()
                    b1 = (dy * dp).sum() / (dy * dy).sum()
                    b0 = pp.mean() - b1 * yy.mean()
                    t = 0.2 if sn == "ge0.2" else tmain
                    out.append(dict(pipeline=pipe, seed=s, lead=L, set=sn, n=int(m.sum()), slope=b1, intercept=b0,
                                    r=(dy * dp).sum() / np.sqrt((dy * dy).sum() * (dp * dp).sum()), fitted_at_t=b1 * t + b0))
    return pd.DataFrame(out)


FD = pd.read_csv(f"{OUT}/partF_fit_all.csv").astype({"seed": str})
MF = f_rows()
JF = MF.merge(FD, on=["pipeline", "seed", "lead", "set"], suffixes=("_ind", "_drv"), validate="1:1")
fcols = ["slope", "intercept", "r", "fitted_at_t"]
fmax = {c: float((JF[c + "_ind"] - JF[c + "_drv"]).abs().max()) for c in fcols}
rep(len(JF) == len(MF) == len(FD) == 7 * 2 * 4 and (JF.n_ind == JF.n_drv).all() and max(fmax.values()) <= 1e-9,
    f"F per set (slope, intercept, r, fitted at t) recomputed with closed-form OLS: {len(JF)} rows; n identical; max |diff| "
    + ", ".join(f"{c} {v:.1e}" for c, v in fmax.items()) + " (tolerance 1e-9)")

AB = pd.read_csv(f"{OUT}/partAB_error_all.csv").astype({"seed": str})
M = ab_rows()
J = M.merge(AB, on=["pipeline", "seed", "lead", "set", "basis"], suffixes=("_ind", "_drv"), validate="1:1")
dn = int((J.n_ind != J.n_drv).sum())
dm = float((J.MAE_ind - J.MAE_drv).abs().max())
rep(len(J) == len(M) == len(AB) == 7 * 2 * 4 * 2 and dn == 0 and dm <= 1e-12, f"A/B n and MAE recomputed: {len(J)} rows; n differences {dn}; max |MAE diff| {dm:.1e} mV")


# (2) D, (3) E -------------------------------------------------------------------------------------------------
def series(pipe, s, L, rec, cond):
    """k, value, usable (has a value and, gated, the estimator's own gate keeps it), sorted by k."""
    if pipe == "ref":
        lab = orc[orc.record == rec].sort_values("k")
        y = lab[f"oracle_{L}_mV"].to_numpy(float)
        return lab.k.to_numpy(), y, ~np.isnan(y)
    if pipe == "NK-PR":
        v = V["clean" if cond == "clean" else "noisy42"]
        v = v[(v.record == rec) & (v.lead == L) & v.nk_window].sort_values("k")
        e = v.NKPR.to_numpy(float)
        ok = ~np.isnan(e)
        if cond == "gated":
            ok &= v.sqi_nk.fillna(-np.inf).to_numpy(float) >= 6.0
        return v.k.to_numpy(), e, ok
    v = pred(pipe, s, L, "clean" if cond == "clean" else "noisy42")
    v = v[v.record == rec].sort_values("k")
    e = v.p.to_numpy(float)
    ok = ~np.isnan(e)
    if cond == "gated":
        g = V["noisy42"][(V["noisy42"].record == rec) & (V["noisy42"].lead == L)][["k", "sqi_grid"]]
        q = v[["k"]].merge(g, on="k", how="left").sqi_grid.fillna(-np.inf).to_numpy(float)
        ok &= q >= 6.0
    return v.k.to_numpy(), e, ok


def runs_loop(k, past, ok):
    """list of (first k, last k, n windows): a usable non-past window closes a run; unusable windows are skipped."""
    out, cur = [], None
    for kk, pp, oo in zip(k, past, ok):
        if not oo:
            continue
        if pp:
            cur = [kk, kk, 1] if cur is None else [cur[0], kk, cur[2] + 1]
        elif cur is not None:
            out.append(tuple(cur))
            cur = None
    if cur is not None:
        out.append(tuple(cur))
    return out


def ctr(k):
    return np.asarray(k, float) * 10.0 + 5.0


def ep_stats(k, e, ok, a0, a1, tn):
    c = ctr(k)
    sel = (c >= a0) & (c <= a1)
    r = runs_loop(k[sel], meet(e[sel], tn), ok[sel])
    ns = [x[2] for x in r]
    return dict(past=sum(ns), runs=len(r), time_past_s=10.0 * sum(ns), longest_s=10.0 * (max(ns) - 1) if ns else 0.0, alarm_runs=sum(n >= NEEDW[tn] for n in ns))


def outside_counts(k, e, ok, rec, L):
    eps = gs[(gs.record == rec) & (gs.lead_paper == L)][["onset_breach_s", "end_actual_s"]].to_numpy(float)
    res = {}
    for tn in TH:
        o = oa = 0
        for k0, k1, n in runs_loop(k, meet(e, tn), ok):
            c0, c1 = k0 * 10.0 + 5.0, k1 * 10.0 + 5.0
            if not any(a <= c1 and b >= c0 for a, b in eps):
                o += 1
                oa += n >= NEEDW[tn]
        res[tn] = (o, oa)
    return res


D = pd.read_csv(f"{OUT}/partD_episodes_all.csv").astype({"seed": str})
ES = pd.read_csv(f"{OUT}/partE_summary_all.csv").astype({"seed": str})
cols = ["past", "runs", "time_past_s", "longest_s", "alarm_runs"]
dd = nd = 0
eo = []
ref_cache = {}
for cond in ("clean", "gated"):
    for pipe in PIPES:
        for s in seeds(pipe):
            acc = {}
            for rec in RECS:
                for L in ("II", "V2"):
                    if (rec, L) in MASK:
                        continue
                    k, e, ok = series(pipe, s, L, rec, cond)
                    for tn, v in outside_counts(k, e, ok, rec, L).items():
                        a = acc.setdefault((L, tn), [0, 0])
                        a[0] += v[0]
                        a[1] += v[1]
                    if (rec, L) not in ref_cache:
                        ref_cache[(rec, L)] = series("ref", None, L, rec, cond)
            eo += [dict(condition=cond, pipeline=pipe, seed=s, lead=L, threshold=tn, runs=v[0], alarm_runs=v[1]) for (L, tn), v in acc.items()]
            for _, g in gs.iterrows():
                L, tn = g.lead_paper, CRIT[g.criterion]
                row = D[(D.condition == cond) & (D.pipeline == pipe) & (D.seed == s) & (D.record == g.record) & (D.lead == L) & (D.onset_breach_s == g.onset_breach_s)]
                assert len(row) == 1
                row = row.iloc[0]
                if (g.record, L) in MASK:
                    mine = {f"{x}_{c}": 0 for x in ("est", "ref") for c in cols}
                else:
                    k, e, ok = series(pipe, s, L, g.record, cond)
                    mine = {f"est_{c}": v for c, v in ep_stats(k, e, ok, g.onset_breach_s, g.end_actual_s, tn).items()}
                    mine.update({f"ref_{c}": v for c, v in ep_stats(*ref_cache[(g.record, L)], g.onset_breach_s, g.end_actual_s, tn).items()})
                nd += 1
                dd += any(row[c] != v for c, v in mine.items())
            print("done", cond, pipe, s, flush=True)
rep(nd == 14 * 101 and dd == 0, f"D per episode, estimate and reference: windows past, runs, time past, longest run, alarm-capable runs recomputed: {nd} episode rows, rows with a difference: {dd}")
acc = {}
for (rec, L), (k, e, ok) in ref_cache.items():
    for tn, v in outside_counts(k, e, ok, rec, L).items():
        a = acc.setdefault((L, tn), [0, 0])
        a[0] += v[0]
        a[1] += v[1]
eo += [dict(condition="clean", pipeline="reference", seed="-", lead=L, threshold=tn, runs=v[0], alarm_runs=v[1]) for (L, tn), v in acc.items()]
EO = pd.DataFrame(eo)
J = EO.merge(ES, on=["condition", "pipeline", "seed", "lead", "threshold"], suffixes=("_ind", "_drv"), validate="1:1")
de = int(((J.runs_ind != J.runs_drv) | (J.alarm_runs_ind != J.alarm_runs_drv)).sum())
rep(len(J) == len(EO) == len(ES) == (14 + 1) * 6 and de == 0, f"E outside runs and outside alarm-capable runs (span rule) recomputed: {len(J)} rows, differences: {de}")

# fault injections --------------------------------------------------------------------------------------------
labs = {L: labelled(L) for L in ("II", "V2")}
i = labs["II"].index[(labs["II"].y <= -0.1)][0]
labs["II"].loc[i, "y"] = 0.5  # one label moved from past to the >= +0.2 set
Mf = ab_rows(labs).merge(AB, on=["pipeline", "seed", "lead", "set", "basis"], suffixes=("_ind", "_drv"))
caught = int(((Mf.n_ind != Mf.n_drv) | ((Mf.MAE_ind - Mf.MAE_drv).abs() > 1e-12)).sum())
rep(caught > 0, f"fault injection: one changed lead II label changes part-B values ({caught} rows differ)")
Ff = f_rows(labs).merge(FD, on=["pipeline", "seed", "lead", "set"], suffixes=("_ind", "_drv"))
caughtf = int(((Ff.n_ind != Ff.n_drv) | ((Ff.slope_ind - Ff.slope_drv).abs() > 1e-9)).sum())
rep(caughtf > 0, f"fault injection: the same changed label changes part-F values ({caughtf} rows differ)")
# one reference window outside every episode, not past <= -0.1 but between two past windows, flipped to past: two outside runs merge into one,
# so the recomputed reference outside run count must now differ from the driver's partE_summary_all row
found = None
for (rec, L), (k, e, ok) in ref_cache.items():
    eps = gs[(gs.record == rec) & (gs.lead_paper == L)][["onset_breach_s", "end_actual_s"]].to_numpy(float)
    past = meet(e, "le-0.1")
    for x in range(1, len(e) - 1):
        c = ctr([k[x - 1], k[x + 1]])
        if ok[x] and not past[x] and past[x - 1] and past[x + 1] and ok[x - 1] and ok[x + 1] and not any(a <= c[1] and b >= c[0] for a, b in eps):
            found = (rec, L, x)
            break
    if found:
        break
rec, L, x = found
k, e, ok = ref_cache[(rec, L)]
e2 = e.copy()
e2[x] = -0.2
inj = sum(outside_counts(*(ref_cache[(r, LL)] if (r, LL) != (rec, L) else (k, e2, ok)), r, LL)["le-0.1"][0] for (r, LL) in ref_cache if LL == L)
drv = int(ES[(ES.pipeline == "reference") & (ES.lead == L) & (ES.threshold == "le-0.1")].runs.iloc[0])
rep(inj != drv, f"fault injection: one flipped reference window ({rec} {L}, k {k[x]}) changes the outside run count against the driver ({drv} -> {inj})")

txt = "\n".join(lines) + f"\n{'ALL PASS' if fails == 0 else f'{fails} FAILED'}\n"
open(f"{OUT}/INDEPENDENT_CHECKS.txt", "w").write(txt)
print(txt)
