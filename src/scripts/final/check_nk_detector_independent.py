#!/usr/bin/env python3
"""Independent check of the NeuroKit-detector analysis (fin_nk_detector.py), in the style of steps 5-7: separate code written after the run, sharing
no function with the driver, fin_step5_nk or the step-7 scripts. It reads raw inputs and the run's output files and recomputes a sample of cells.
Only the noise generator (ltst_pipeline.noise, with c6_noisy_fold's local NSTDB copy) is shared: it creates the input signal, it is not under test.

  A  SQI (paper definition, own code: 0.67 Hz order-3 Butterworth filtfilt high-pass; 30 s ending at anchor + 88 samples; beats r <= anchor fully
     inside; >= 3 beats; template = mean beat (+-88 samples); SNR per beat = 10 log10(mean(template^2) / mean((beat - template)^2)); 25th percentile)
     from the NeuroKit R-peaks of the delineation file, at sampled learned-grid anchors, seeds 42 and 44 (if present) -> nk_values sqi_grid.
  B  Fiducial per window (own code: 5-sample median at J+60 minus the P-offset..R-onset median; >= 5 usable beats per 10 s window by J+60) on sampled
     record-leads per condition -> nk_values NKPR.
  C  T5: every per-seed row (pipeline x seed x condition) from alarm_components_per_record.csv -> T5_alarms_per_seed.csv; the mean +- SD strings of
     the NK T5 rows found in RESULTS_NK.md.
  D  T1: sampled rows from the oracle grid, step-6 predictions and nk_values (own merge on the window start sample).
  E  T7: own record bootstrap (other RNG seed) for every alarm row: same point estimate, CI ends within Monte-Carlo noise, same verdict; the gated
     MAE A / B values recomputed with the NeuroKit gate.
  F  T6: per noise seed from the stored per-seed component files -> T6_alarms_per_noise_seed.csv.
Output: Tasks/final/runs/nk_detector/INDEPENDENT_CHECKS.txt.
Usage: <repo .venv>/bin/python -u -W ignore check_nk_detector_independent.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

sys.path.insert(0, str(Path(__file__).resolve().parent / "phase1_lib"))
import c6_noisy_fold  # noqa: E402,F401  (local NSTDB em only)
import wfdb  # noqa: E402
from ltst_pipeline.noise import contaminate_ecg_with_motion_artifact  # noqa: E402

ROOT = Path("/home/student/GIT/Tasks/final/runs/nk_detector")
V5, S7 = ROOT / "step5", ROOT / "step7"
DS = Path("/home/student/Desktop/Research Data/DATASET NK")
DEL = DS / "Delineation Data"
RECDIR = DS / "ltst_records"
S6 = Path("/home/student/GIT/Tasks/final/runs/step6")
ORACLE = Path("/home/student/GIT/Tasks/phase1/runs/_scores/oracle/oracle_grid.csv.gz")
MDNK = Path(__file__).resolve().parents[3] / "docs" / "RESULTS_NK.md"
EXCL = {("s20081", "V2"), ("s20091", "II"), ("s20121", "II"), ("s20121", "V2"), ("s20221", "V2"), ("s20241", "V2")}
RECS = "s20011 s20051 s20061 s20071 s20081 s20091 s20101 s20111 s20131 s20141 s20201 s20211 s20221 s20231 s20241".split()
TAGS = {"clean": "raw", "noisy42": "noise", "noisy43": "noise43", "noisy44": "noise44"}
NS = {"clean": None, "noisy42": 42, "noisy43": 43, "noisy44": 44}
LN = {0: "II", 1: "V2"}
out, fails = [], 0


def say(ok, msg):
    global fails
    fails += 0 if ok else 1
    out.append(f"{'PASS' if ok else 'FAIL'}  {msg}")
    print(out[-1], flush=True)


def signal(rec, cond):
    x = wfdb.rdrecord(str(RECDIR / rec / rec)).p_signal
    return x if NS[cond] is None else contaminate_ecg_with_motion_artifact(x, seed=NS[cond], fs=250)[0]


def peaks(rec, cond, lead):
    return np.unique(pd.read_csv(DEL / f"delin_{TAGS[cond]}_nofilter_neurokit" / f"lead_{lead}" / f"waves_{rec}_lead{lead}.csv", usecols=["r_peak"]).r_peak.to_numpy().astype(int))


# ---------------------------------------------------------------- A: SQI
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


rng = np.random.default_rng(7)
for cond in ("noisy42", "noisy44"):
    f = V5 / f"nk_values_{cond}.csv.gz"
    if not f.exists():
        out.append(f"SKIP  A {cond}: not computed yet")
        continue
    V = pd.read_csv(f, usecols=["record", "lead", "k", "anchor_grid", "sqi_grid"])
    b, a_ = butter(3, 0.67 / 125, btype="highpass")
    for rec, lead in (("s20051", 0), ("s20201", 1), ("s20131", 0)):
        x = signal(rec, cond)
        hp = filtfilt(b, a_, x[:, lead])
        r = peaks(rec, cond, lead)
        g = V[(V.record == rec) & (V.lead == LN[lead])]
        g = g.iloc[rng.choice(len(g), 60, replace=False)]
        mine = np.array([sqi_own(hp, r, int(a)) for a in g.anchor_grid])
        st = g.sqi_grid.to_numpy(float)
        ok = np.array_equal(np.isnan(mine), np.isnan(st)) and np.allclose(mine[~np.isnan(mine)], st[~np.isnan(st)], rtol=0, atol=1e-9)
        say(ok, f"A {cond} {rec} {LN[lead]}: own SQI = stored NK-gate SQI on 60 random learned-grid anchors ({int(np.isfinite(st).sum())} finite)")


# ---------------------------------------------------------------- B: Fiducial per window
def fid_own(x, d, nwin):
    rp, po, ro, j = (d[c].to_numpy(float) for c in ["r_peak", "ECG_P_Offsets", "ECG_R_Onsets", "J_plus_60ms"])
    val = np.full(len(d), np.nan)
    for i in range(len(d)):
        if not (np.isfinite(j[i]) and rp[i] < j[i] and 2 <= j[i] <= len(x) - 3):
            continue
        if not (np.isfinite(po[i]) and np.isfinite(ro[i]) and 0 <= po[i] < ro[i] < rp[i] and ro[i] < len(x)):
            continue
        ji = int(j[i])
        val[i] = round(float(np.median(x[ji - 2:ji + 3]) - np.median(x[int(po[i]):int(ro[i])])), 6)
    w = np.full(nwin, np.nan)
    ok = np.isfinite(val)
    k = (j[ok] // 2500).astype(int)
    for kk in range(nwin):
        v = val[ok][k == kk]
        if len(v) >= 5:
            w[kk] = np.median(v)
    return w


for cond, rec, lead in (("clean", "s20011", 0), ("clean", "s20051", 1), ("noisy42", "s20201", 1), ("noisy44", "s20131", 0)):
    f = V5 / f"nk_values_{cond}.csv.gz"
    if not f.exists():
        out.append(f"SKIP  B {cond}: not computed yet")
        continue
    V = pd.read_csv(f, usecols=["record", "lead", "k", "nk_window", "NKPR"])
    g = V[(V.record == rec) & (V.lead == LN[lead]) & V.nk_window].sort_values("k")
    d = pd.read_csv(DEL / f"delin_{TAGS[cond]}_nofilter_neurokit" / f"lead_{lead}" / f"waves_{rec}_lead{lead}.csv")
    mine = fid_own(signal(rec, cond)[:, lead], d, len(g))
    st = g.NKPR.to_numpy(float)
    ok = np.array_equal(np.isnan(mine), np.isnan(st)) and np.allclose(mine[~np.isnan(mine)], st[~np.isnan(st)], rtol=0, atol=1e-9)
    say(ok, f"B {cond} {rec} {LN[lead]}: own Fiducial windows = stored NKPR ({len(g)} windows, {int(np.isfinite(st).sum())} with a value)")


# ---------------------------------------------------------------- C: T5
def mets(c):
    TP, FP, FN = c.TP.sum(), c.FP.sum(), c.FN.sum()
    p, r = TP / (TP + FP), TP / (TP + FN)
    return dict(TP=TP, FP=FP, FN=FN, Ignored=c.Ignored.sum(), precision=p, recall=r, F1=2 * TP / (2 * TP + FP + FN),
                sensitivity=c.tTP.sum() / (c.tTP.sum() + c.tFN.sum()), PPV_time=c.tTP.sum() / (c.tTP.sum() + c.tFP.sum()),
                IoU_whole_record=c.tTP.sum() / (c.tTP.sum() + c.tFP.sum() + c.tFN.sum()))


if (S7 / "T5_alarms_per_seed.csv").exists():
    C = pd.read_csv(S7 / "alarm_components_per_record.csv")
    R = pd.read_csv(S7 / "T5_alarms_per_seed.csv")
    bad = 0
    for (pipe, seed, cond), c in C.groupby(["pipeline", "seed", "condition"]):
        m = mets(c)
        r = R[(R.pipeline == pipe) & (R.seed == seed) & (R.condition == cond)].iloc[0]
        bad += sum(not np.isclose(m[k], r[k], rtol=0, atol=1e-12) for k in m)
    say(bad == 0, f"C T5: every per-seed row ({R.groupby(['pipeline', 'seed', 'condition']).ngroups} rows x 10 metrics) recomputed from the per-record components ({bad} differ)")
    md = MDNK.read_text()
    nm = {"NK-PR": "Fiducial (NeuroKit peaks)", "L1": "Learned-1L (pretrained)", "L2": "Learned-2L (pretrained)"}
    cn = {"clean": "baseline", "noisy": "artifact", "gated": "gated"}
    miss = []
    for pipe in nm:
        for cond in cn:
            q = R[(R.pipeline == pipe) & (R.condition == cond)]

            def s(v, d):
                v = np.asarray(v, float)
                return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else f"{v[0]:.{d}f}"
            row = f"| {cn[cond]} | {nm[pipe]} | {s(q.TP, 1)} | {s(q.FP, 1)} | {s(q.FN, 1)} | {s(q.precision, 3)} | {s(q.recall, 3)} | {s(q.F1, 3)} | {s(q.IoU_whole_record, 3)} | {s(q.sensitivity, 3)} | {s(q.PPV_time, 3)} | {s(q.Ignored, 1)} |"
            if row not in md:
                miss.append(row)
    say(not miss, f"C RESULTS_NK.md T5: all 9 system-condition rows equal the recomputed strings ({len(miss)} missing: {miss[:2]})")

# ---------------------------------------------------------------- D: T1
if (S7 / "T1_regression_per_seed.csv").exists():
    O = pd.read_csv(ORACLE).query("condition == 'clean'")
    T1 = pd.read_csv(S7 / "T1_regression_per_seed.csv")
    Vc = pd.read_csv(V5 / "nk_values_clean.csv.gz", usecols=["record", "lead", "k", "nk_window", "NKPR"])
    for pipe, seed, mode, L in (("L1", "S1", "lead_II", "II"), ("L2", "S2", "two_lead", "V2"), ("L1supE2E", "S3", "lead_V2", "V2"), ("NK-PR", "-", None, "II"), ("NK-PR", "-", None, "V2")):
        y = O[O.record.isin(RECS) & ~O.record.map(lambda r: (r, L) in EXCL)][["record", "window_start_samp", f"oracle_{L}_mV"]].rename(columns={f"oracle_{L}_mV": "y"}).dropna()
        if mode:
            p = pd.read_csv(S6 / "predictions_clean" / f"FIN_{pipe}_{mode}_{seed}__grid.csv.gz", usecols=["record", "window_start_samp", f"pred_{L}_mV"]).rename(columns={f"pred_{L}_mV": "p"})
        else:
            p = Vc[(Vc.lead == L) & Vc.nk_window].assign(window_start_samp=lambda d: d.k * 2500)[["record", "window_start_samp", "NKPR"]].rename(columns={"NKPR": "p"})
        m = y.merge(p, on=["record", "window_start_samp"], how="left")
        q = m.dropna()
        e = q.p - q.y
        mine = dict(n=len(q), MAE=e.abs().mean(), bias=e.mean(), RMSE=np.sqrt((e ** 2).mean()), p100_pct=100 * (e.abs() > 0.1).mean(),
                    R2=1 - (e ** 2).sum() / ((q.y - q.y.mean()) ** 2).sum(), r=np.corrcoef(q.y, q.p)[0, 1], coverage_pct=100 * m.p.notna().mean())
        r = T1[(T1.pipeline == pipe) & (T1.seed == seed) & (T1.lead == L)].iloc[0]
        ok = all(abs(mine[k] - r[k]) < 2e-5 for k in mine)
        say(ok, f"D T1 {pipe} {seed} {L}: n {mine['n']}, MAE {mine['MAE']:.4f}, R2 {mine['R2']:.3f}, p100 {mine['p100_pct']:.1f}, coverage {mine['coverage_pct']:.1f} equal")

# ---------------------------------------------------------------- E: T7
if (S7 / "T7_paired_bootstrap.csv").exists():
    T7 = pd.read_csv(S7 / "T7_paired_bootstrap.csv")
    C = pd.read_csv(S7 / "alarm_components_per_record.csv").query("condition == 'gated'")
    rng = np.random.default_rng(99)
    idx = rng.integers(0, 15, size=(5000, 15))

    def arr(pipe):
        g = C[C.pipeline == pipe]
        return [g[g.seed == s].set_index("record").loc[RECS][["TP", "FP", "FN"]].to_numpy(float) for s in sorted(g.seed.unique())]

    def f1(s):
        return 2 * s[..., 0] / (2 * s[..., 0] + s[..., 1] + s[..., 2])
    for r in T7[~T7.metric.str.startswith("dMAE")].itertuples():
        a, b = r.comparison.split(" - ")
        A, B = arr(a), arr(b)
        if "F1" in r.metric:
            pa, pb = np.mean([f1(x.sum(0)) for x in A]), np.mean([f1(x.sum(0)) for x in B])
            d = np.mean([f1(x[idx].sum(1)) for x in A], 0) - np.mean([f1(x[idx].sum(1)) for x in B], 0)
            tol = 0.012
        else:
            pa, pb = np.mean([x.sum(0)[1] for x in A]), np.mean([x.sum(0)[1] for x in B])
            d = np.mean([x[idx].sum(1)[:, 1] for x in A], 0) - np.mean([x[idx].sum(1)[:, 1] for x in B], 0)
            tol = 1.5
        lo, hi = np.percentile(d, [2.5, 97.5])
        same_pt = np.isclose(pa, r.value_a) and np.isclose(pb, r.value_b)
        verdict = (lo > 0 or hi < 0) == bool(r.excludes_zero)
        say(same_pt and abs(lo - r.ci_lo) <= tol and abs(hi - r.ci_hi) <= tol and verdict,
            f"E T7 {r.comparison} {r.metric}: point {pa - pb:+.3f} (stored {r.delta:+.3f}); own CI [{lo:+.3f}, {hi:+.3f}] vs [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]; verdict {'same' if verdict else 'DIFFERENT'}")
    O = pd.read_csv(ORACLE).query("condition == 'clean'")
    Vn = pd.read_csv(V5 / "nk_values_noisy42.csv.gz", usecols=["record", "lead", "k", "nk_window", "NKPR", "sqi_grid"])
    for r in T7[T7.metric.str.startswith("dMAE")].itertuples():
        L = r.metric.split()[1]
        y = O[O.record.isin(RECS) & ~O.record.map(lambda q: (q, L) in EXCL)][["record", "window_start_samp", f"oracle_{L}_mV"]].rename(columns={f"oracle_{L}_mV": "y"}).dropna()
        g = Vn[Vn.lead == L].assign(window_start_samp=lambda d: d.k * 2500)
        y = y.merge(g[["record", "window_start_samp", "sqi_grid"]], on=["record", "window_start_samp"], how="left")
        y = y[np.isfinite(y.sqi_grid) & (y.sqi_grid >= 6.0)]
        vals = []
        for pipe in r.comparison.split(" - "):
            if pipe == "NK-PR":
                p = g[g.nk_window][["record", "window_start_samp", "NKPR"]].rename(columns={"NKPR": "p"})
                vals.append((y.merge(p, on=["record", "window_start_samp"]).dropna().eval("abs(p - y)")).mean())
            else:
                mode = {"L1": {"II": "lead_II", "V2": "lead_V2"}, "L1supE2E": {"II": "lead_II", "V2": "lead_V2"}}.get(pipe, {"II": "two_lead", "V2": "two_lead"})[L]
                m = []
                for s in ("S1", "S2", "S3"):
                    p = pd.read_csv(S6 / "predictions_noisy42" / f"FIN_{pipe}_{mode}_{s}__grid.csv.gz", usecols=["record", "window_start_samp", f"pred_{L}_mV"]).rename(columns={f"pred_{L}_mV": "p"})
                    m.append(y.merge(p, on=["record", "window_start_samp"]).dropna().eval("abs(p - y)").mean())
                vals.append(np.mean(m))
        say(abs(vals[0] - r.value_a) < 1e-9 and abs(vals[1] - r.value_b) < 1e-9, f"E T7 {r.comparison} {r.metric}: gated MAE A {vals[0]:.4f} / B {vals[1]:.4f} equal (NeuroKit gate, own merge)")

# ---------------------------------------------------------------- F: T6
f6 = ROOT / "step7_rest" / "T6_alarms_per_noise_seed.csv"
if f6.exists():
    R6 = pd.read_csv(f6)
    bad = 0
    for r in R6.itertuples():
        c = pd.read_csv(ROOT / "step7_rest" / "alarms" / f"components_{r.pipeline}_{r.seed}_gated_noise{r.noise_seed}.csv")
        m = mets(c)
        bad += sum(not np.isclose(m[k], getattr(r, k), rtol=0, atol=1e-12) for k in ("TP", "FP", "FN", "F1"))
    say(bad == 0, f"F T6: {len(R6)} rows (TP, FP, FN, F1) recomputed from the stored per-seed components ({bad} differ)")

(ROOT / "INDEPENDENT_CHECKS.txt").write_text("\n".join(out) + f"\n{'ALL PASSED' if not fails else f'{fails} FAILED'}\n")
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
