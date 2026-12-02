#!/usr/bin/env python3
"""T13 gating 2x2 (user, 2026-12-02; DECISIONS.md 2026-12-02 "baseline gated"). Scoring only: no retraining, no model inference.

New: the thesis SQI gate on the BASELINE (original) signal. Same function and arguments as step 5's artifact gate (fin_step5_nk.job, imported, unchanged
helpers): old_fsm_gs.compute_sqi_last30s on highpass_filter(signal) (0.67 Hz), cached rodrigues2021 R-peaks of that signal (step-4 cache, condition
'clean'), 30 s look-back, 0.35 s / 0.35 s, min 3 beats, at the stored anchors (learned grid 2500k + 2499 and Fiducial 2500k + 2500). Control: the same
code path on the artifact signal (seed 42, its cached peaks) reproduces the stored step-5 sqi_grid and sqi_nk exactly, every record and lead.
Everything else through fin_step7_tier1.py / fin_step7_t11.py (imported, unchanged): labels, set A windows, estimates, the artifact gate, the FSM call
(tier1.fsm with a precomputed SQI memo, exactly as the gated alarms), the scorer.
Part A  window accounting (labelled set A windows, masked pairs out): burst overlap (seed-42 log; full = burst_frac 1, partial, none), artifact gate,
        baseline gate, cross-tabs, per pair, inside GS episodes (window centre in [onset_breach_s, end_actual_s], as T11).
Part B  MAE / bias / RMSE / n: baseline ungated (= T1), baseline gated (new), artifact ungated and gated (= T4), artifact ungated by burst overlap
        (full = T4 burst column); supplementary: baseline estimates on the windows the artifact gate keeps.
Part C  alarms: new condition baseline gated (FSM on baseline estimates, each pipeline's own gate on the baseline signal); the three existing
        conditions from the stored tier-1 alarm files; T5 (union) and T5c (per lead) metrics.
Stages: sqi <workers> [records] | dryrun <record> | main.   Output: Tasks/final/runs/step7_t13/.
Usage: <repo .venv>/bin/python -u -W ignore fin_step7_t13.py <stage> ..."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "phase1_lib"))
import ltst_pipeline.old_fsm_gs as G0  # noqa: E402
SQI_FN = G0.compute_sqi_last30s  # the real SQI function, kept before fin_step7_tier1 replaces it by its precomputed-gate lookup (used by the FSM only)
import fin_step7_t11 as X  # noqa: E402
import fin_step5_nk as S5  # noqa: E402  (signal, peaks and SQI helpers of step 5; nothing is run at import)

T, K, G = X.T, X.K, X.G
OUT = Path("/home/student/GIT/Tasks/final/runs/step7_t13")
PARTS = OUT / "sqi_parts"
FS, WIN, THR = T.FS, T.WIN, T.THR
LEADS, MASK, RECS = T.LEADS, T.MASK, T.RECS
MAIN = ["NK-PR", "L1", "L2"]
ALL = MAIN + ["L1supE2E", "L2supE2E"]
LN = {0: "II", 1: "V2"}


def seeds(p):
    return T.SEEDS if p in T.LEARNED else ("-",)


def log(*a):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "STATUS.tsv", "a") as f:
        f.write("\t".join(str(x) for x in (time.strftime("%F_%T"),) + a) + "\n")
    print(*a, flush=True)


# ------------------------------------------------------------------ stage sqi
def sqi_job(task):
    key, rec = task
    out = PARTS / f"{rec}.csv.gz"
    if out.exists():
        return key
    import wfdb
    t0 = time.time()
    raw = wfdb.rdrecord(str(S5.T1.RECORDS_DIR / rec / rec)).p_signal
    hp_b = S5.highpass_filter(raw, fs=FS)
    xa, _ = S5.contaminate_ecg_with_motion_artifact(raw, seed=42, fs=FS)
    hp_a = S5.highpass_filter(xa, fs=FS)
    Vn = pd.read_csv(S5.PARTS / f"{rec}_noisy42.csv.gz", usecols=["record", "lead", "k", "anchor_grid", "anchor_nk", "sqi_grid", "sqi_nk"])
    parts = []
    for lead in (0, 1):
        g = Vn[Vn.lead == LN[lead]].sort_values("k")
        rb = S5.peaks("rodrigues2021", "clean", rec, lead)
        ra = S5.peaks("rodrigues2021", "noisy42", rec, lead)

        def sqi(sig, pk, a):
            return SQI_FN(r_peaks=pk, sig_filt=sig, current_r_peak=int(a), pre_sec=0.35, post_sec=0.35, window_sec=30.0, fs=float(FS), min_beats=3)
        eb, ea = np.ascontiguousarray(hp_b[:, lead]), np.ascontiguousarray(hp_a[:, lead])
        parts.append(pd.DataFrame(dict(record=rec, lead=LN[lead], k=g.k.to_numpy(), anchor_grid=g.anchor_grid.to_numpy(), anchor_nk=g.anchor_nk.to_numpy(),
                                       sqi_grid_base=[sqi(eb, rb, a) for a in g.anchor_grid], sqi_nk_base=[sqi(eb, rb, a) for a in g.anchor_nk],
                                       ctl_sqi_grid=[sqi(ea, ra, a) for a in g.anchor_grid], ctl_sqi_nk=[sqi(ea, ra, a) for a in g.anchor_nk],
                                       stored_sqi_grid=g.sqi_grid.to_numpy(), stored_sqi_nk=g.sqi_nk.to_numpy())))
    tmp = PARTS / f".{rec}.tmp.csv.gz"
    pd.concat(parts, ignore_index=True).to_csv(tmp, index=False)
    tmp.replace(out)
    log("sqi", rec, f"{time.time() - t0:.0f}s")
    return key


def stage_sqi(workers, recs):
    PARTS.mkdir(parents=True, exist_ok=True)
    failed = S5.run_records(sqi_job, [(r, r) for r in recs], workers, need_gb=4.0)
    if failed:
        sys.exit(f"failed: {failed}")


def eq_nan(a, b, tol=1e-12):
    """same NaN pattern, |difference| <= tol dB, and the same keep / reject decision at the 6 dB threshold for every window."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.array_equal(np.isnan(a), np.isnan(b)) and np.all(np.abs(a[~np.isnan(a)] - b[~np.isnan(b)]) <= tol) and np.array_equal(keep(a), keep(b)))


def sqi_diff_text(Q):
    d = np.abs(np.r_[Q.ctl_sqi_grid - Q.stored_sqi_grid, Q.ctl_sqi_nk - Q.stored_sqi_nk])
    near = int(np.sum(np.abs(np.r_[Q.sqi_grid_base, Q.sqi_nk_base, Q.stored_sqi_grid, Q.stored_sqi_nk] - THR) <= 1e-9))
    return (f"max |difference| {np.nanmax(d):.1e} dB, {int(np.sum(d > 0))} of {int(np.isfinite(d).sum())} finite values differ in the last digits; "
            f"SQI values within 1e-9 dB of 6 dB (baseline or artifact): {near}")


def load_sqi(recs=RECS):
    Q = pd.concat([pd.read_csv(PARTS / f"{r}.csv.gz") for r in recs], ignore_index=True)
    return Q


def keep(q):
    q = np.asarray(q, float)
    return np.isfinite(q) & (q >= THR)


# ------------------------------------------------------------------ window table (Part A base)
def window_table(V, Lb, Q, S, recs=RECS):
    """labelled set A windows per lead with artifact gate, baseline gate, burst overlap, inside-GS flag (L1 S1 frame = the T1 window set)."""
    F = T.reg_frames(V, Lb, "clean")
    bf = V["noisy42"][["record", "lead", "k", "burst_frac"]]
    out = []
    for L in LEADS:
        f = F[("L1", "S1", L)]
        f = f[f.y.notna() & f.record.isin(recs)][["record", "k", "y", "sqi_grid", "gate"]].rename(columns={"gate": "art_kept"})
        f = f.merge(Q[Q.lead == L][["record", "k", "sqi_grid_base"]], on=["record", "k"], how="left", validate="1:1")
        f = f.merge(bf[bf.lead == L].drop(columns="lead"), on=["record", "k"], how="left", validate="1:1")
        f["base_kept"] = keep(f.sqi_grid_base)
        b = f.burst_frac.fillna(0).to_numpy()
        f["burst"] = np.where(b >= 1.0, "full", np.where(b > 0, "partial", "none"))
        ins = np.zeros(len(f), bool)
        for rec, idx in f.groupby("record").groups.items():
            ii = f.index.get_indexer(idx)
            ins[ii] = X.inside(rec, L, X.centre(f.k.to_numpy()[ii]), S)
        f["inside_gs"] = ins
        out.append(f.assign(lead=L))
    return pd.concat(out, ignore_index=True)


def part_a(W):
    A1 = W.groupby(["lead", "burst"]).size().unstack(fill_value=0).reset_index()
    A2 = W.groupby(["lead", "burst", "art_kept"]).size().unstack(fill_value=0).reset_index().rename(columns={False: "art_rejected", True: "art_kept"})
    W = W.assign(cell=pd.Series(np.where(W.base_kept, "base kept", "base rejected"), index=W.index) + " / " + pd.Series(np.where(W.art_kept, "art kept", "art rejected"), index=W.index))
    A3 = W.groupby(["lead", "cell"]).size().unstack(fill_value=0).reset_index()
    A3b = W.groupby(["lead", "burst", "cell"]).size().unstack(fill_value=0).reset_index()
    A4 = W.groupby(["lead", "record"]).agg(windows=("y", "size"), base_rejected=("base_kept", lambda x: int((~x).sum())), art_rejected=("art_kept", lambda x: int((~x).sum())),
                                           base_no_sqi=("sqi_grid_base", lambda x: int(x.isna().sum()))).reset_index()
    A4["base_rejected_pct"] = 100 * A4.base_rejected / A4.windows
    A5 = W.groupby(["lead", "inside_gs"]).agg(windows=("y", "size"), base_rejected=("base_kept", lambda x: int((~x).sum())), art_rejected=("art_kept", lambda x: int((~x).sum()))).reset_index()
    return A1, A2, A3, A3b, A4, A5


# ------------------------------------------------------------------ Part B
def mets(g):
    g = g[g.p.notna()]
    e = g.p - g.y
    return dict(n=len(g), MAE=float(e.abs().mean()) if len(g) else np.nan, bias=float(e.mean()) if len(g) else np.nan, RMSE=float(np.sqrt((e ** 2).mean())) if len(g) else np.nan)


def part_b(V, Lb, W, pipes=MAIN, recs=RECS):
    Fc = T.reg_frames(V, Lb, "clean")
    Fn = T.reg_frames(V, Lb, "noisy")
    key = W[["record", "lead", "k", "base_kept", "art_kept", "burst"]]
    rows = []
    for (pipe, s, L), fc in Fc.items():
        if pipe not in pipes:
            continue
        fc = fc[fc.y.notna() & fc.record.isin(recs)].merge(key[key.lead == L].drop(columns="lead"), on=["record", "k"], validate="1:1")
        fn = Fn[(pipe, s, L)]
        fn = fn[fn.y.notna() & fn.record.isin(recs)].merge(key[key.lead == L].drop(columns="lead"), on=["record", "k"], validate="1:1")
        sets = [("baseline", "ungated", fc), ("baseline", "gated (baseline gate)", fc[fc.base_kept]), ("artifact", "ungated", fn), ("artifact", "gated", fn[fn.art_kept]),
                ("artifact", "ungated, burst full", fn[fn.burst == "full"]), ("artifact", "ungated, burst partial", fn[fn.burst == "partial"]),
                ("artifact", "ungated, burst none", fn[fn.burst == "none"]), ("baseline", "on artifact-gate-kept windows (supplementary)", fc[fc.art_kept])]
        for sig, cond, g in sets:
            rows.append(dict(pipeline=pipe, seed=s, lead=L, signal=sig, condition=cond, windows=len(g), **mets(g)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Part C
def basegated_alarms(V, Q):
    Mg = T.memos(Q, "anchor_grid", "sqi_grid_base")
    Mn = T.memos(Q, "anchor_nk", "sqi_nk_base")
    res = {}
    for pipe in ALL:
        for s in seeds(pipe):
            if pipe in T.LEARNED:
                rows = T.learned_rows(T.learned_frames(pipe, s, "clean"), "gated", Mg)
            else:
                d = V["clean"]
                rows = []
                for (rec, L), g in d[d.nk_window].groupby(["record", "lead"]):
                    if (rec, L) in MASK:
                        continue  # as tier 1: masked pairs produce no scored alarm (T.score masks them too)
                    g = g.sort_values("k")
                    rows += T.fsm(rec, L, g.anchor_nk, g[T.NK[pipe]], Mn[(rec, L)])
            al, _, _ = T.score(rows)
            al.to_csv(OUT / "alarms" / f"{pipe}_{s}_basegated.csv" if s != "-" else OUT / "alarms" / f"{pipe}_basegated.csv", index=False)
            res[(pipe, s)] = al
            log("basegated", pipe, s, len(al))
    return res


def score_scopes(al):
    out = {}
    for scope, name in (("FULL", "union"), ("own_II", "II"), ("own_V2", "V2")):
        c = T.per_record_components(T.gs_scope(T.GS, scope), K.scope_filter(al, scope), T.DUR, scope, MASK, RECS)
        out[name] = T.metrics_from_components(c)
    return out


def part_c(V, Q):
    BG = basegated_alarms(V, Q)
    rows = []
    for cond in ("clean", "noisy", "gated", "basegated"):
        for pipe in ALL:
            for s in seeds(pipe):
                if cond == "basegated":
                    al = BG[(pipe, s)]
                else:
                    al = K.load_alarms(str(T.OUT / "alarms" / (f"{pipe}_{s}_{cond}.csv" if s != "-" else f"{pipe}_{cond}.csv")))
                for scope, m in score_scopes(al).items():
                    rows.append(dict(condition=cond, pipeline=pipe, seed=s, scope=scope, TP=m["TP"], FP=m["FP"], FN=m["FN"], Ignored=m["Ignored"], precision=m["precision"],
                                     recall=m["recall"], F1=m["F1"], IoU=m["IoU_whole_record"], dur_Se=m["sensitivity"], dur_PP=m["PPV_time"]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ checks
def checks(Q, W, A, B, C):
    lines, ok = [], True

    def chk(c, msg):
        nonlocal ok
        ok &= bool(c)
        lines.append(("PASS  " if c else "FAIL  ") + msg)

    chk(eq_nan(Q.ctl_sqi_grid, Q.stored_sqi_grid) and eq_nan(Q.ctl_sqi_nk, Q.stored_sqi_nk),
        f"SQI code path: the artifact SQI recomputed here = stored step-5 sqi_grid and sqi_nk: same NaN pattern, |difference| <= 1e-12 dB, identical 6 dB decisions ({len(Q):,} windows x 2 anchors, every record and lead; {sqi_diff_text(Q)})")
    t1 = pd.read_csv(T.OUT / "T1_regression_per_seed.csv").astype({"seed": str})
    t4 = pd.read_csv(X.RREST / "T4_noise_per_seed.csv").astype({"seed": str})
    t5 = pd.read_csv(T.OUT / "T5_alarms_per_seed.csv").astype({"seed": str})
    t5c = pd.read_csv(X.RT5C / "T5c_alarms_per_lead_per_seed.csv").astype({"seed": str})
    A1, A2, A3, A3b, A4, A5 = A
    lw = W.groupby("lead").size()
    chk(all(int(A1[A1.lead == L][["full", "partial", "none"]].sum(axis=1).iloc[0]) == lw[L] == int(t1[(t1.pipeline == "L1") & (t1.seed == "S1") & (t1.lead == L)].windows.iloc[0]) for L in LEADS),
        "A1: full + partial + none = labelled windows = T1 windows, both leads")
    chk(all(int(A2[A2.lead == L][["art_kept", "art_rejected"]].to_numpy().sum()) == lw[L] for L in LEADS) and
        all(int(A2[A2.lead == L].art_kept.sum()) == int(t4[(t4.pipeline == "L1") & (t4.seed == "S1") & (t4.lead == L) & (t4.gate == "gated") & (t4.scope == "all")].windows.iloc[0]) for L in LEADS),
        "A2: cross-tab sums to labelled windows; artifact-gate kept = T4 gated windows")
    chk(all(int(A2[(A2.lead == L) & (A2.burst == "full")][["art_kept", "art_rejected"]].to_numpy().sum()) == int(t4[(t4.pipeline == "L1") & (t4.seed == "S1") & (t4.lead == L) & (t4.gate == "ungated") & (t4.scope == "burst")].windows.iloc[0]) for L in LEADS) and
        all(int(A2[(A2.lead == L) & (A2.burst == "full")].art_kept.iloc[0]) == int(t4[(t4.pipeline == "L1") & (t4.seed == "S1") & (t4.lead == L) & (t4.gate == "gated") & (t4.scope == "burst")].windows.iloc[0]) for L in LEADS),
        "A2: burst-full windows and burst-full kept = T4 burst columns")
    cells = ["base kept / art kept", "base kept / art rejected", "base rejected / art kept", "base rejected / art rejected"]
    m3 = all(int(A3[A3.lead == L][cells].sum(axis=1).iloc[0]) == lw[L] for L in LEADS)
    m3 &= all(int(A3[A3.lead == L][["base kept / art kept", "base rejected / art kept"]].sum(axis=1).iloc[0]) == int(A2[A2.lead == L].art_kept.sum()) for L in LEADS)
    m3 &= all(int(A3[A3.lead == L][["base kept / art kept", "base kept / art rejected"]].sum(axis=1).iloc[0]) == int(W[W.lead == L].base_kept.sum()) for L in LEADS)
    m3 &= A3b.groupby("lead")[cells].sum().reset_index().set_index("lead").equals(A3.set_index("lead")[cells])
    chk(m3, "A3: baseline x artifact cross-tab sums to its margins (artifact-kept, baseline-kept, total); split by burst sums back to it")
    chk(all(int(A4[A4.lead == L].windows.sum()) == lw[L] and int(A4[A4.lead == L].base_rejected.sum()) == int((~W[W.lead == L].base_kept).sum()) for L in LEADS) and len(A4) == 26,
        "A4: 26 pairs; per-pair windows and baseline rejections sum to the lead totals")
    chk(all(int(A5[A5.lead == L].windows.sum()) == lw[L] for L in LEADS), "A5: inside + outside = labelled windows")
    # B
    bad = n = 0
    for r in B[(B.signal == "baseline") & (B.condition == "ungated")].itertuples():
        q = t1[(t1.pipeline == r.pipeline) & (t1.seed == r.seed) & (t1.lead == r.lead)].iloc[0]
        n += 1
        bad += not (r.n == q.n and abs(r.MAE - q.MAE) < 1e-12)
    chk(bad == 0 and n == 14, f"B: baseline ungated n and MAE = T1, every seed ({n - bad}/{n})")
    bad = n = 0
    for cond, gate, scope in (("ungated", "ungated", "all"), ("gated", "gated", "all"), ("ungated, burst full", "ungated", "burst")):
        for r in B[(B.signal == "artifact") & (B.condition == cond)].itertuples():
            q = t4[(t4.pipeline == r.pipeline) & (t4.seed == r.seed) & (t4.lead == r.lead) & (t4.gate == gate) & (t4.scope == scope)].iloc[0]
            n += 1
            bad += not (r.n == q.n and abs(r.MAE - q.MAE) < 1e-12 and r.windows == q.windows)
    chk(bad == 0 and n == 42, f"B: artifact ungated, gated and burst-full n, windows and MAE = T4, every seed ({n - bad}/{n})")
    sp = B[B.condition.str.startswith("ungated, burst")].groupby(["pipeline", "seed", "lead"]).agg(n=("n", "sum"), w=("windows", "sum")).reset_index().merge(
        B[(B.signal == "artifact") & (B.condition == "ungated")], on=["pipeline", "seed", "lead"], suffixes=("", "_all"))
    chk((sp.n == sp.n_all).all() and (sp.w == sp.windows).all(), "B: burst full + partial + none = artifact ungated (n and windows)")
    # C
    bad = n = 0
    for r in C[(C.condition != "basegated") & (C.scope == "union")].itertuples():
        q = t5[(t5.pipeline == r.pipeline) & (t5.seed == r.seed) & (t5.condition == r.condition)].iloc[0]
        n += 1
        bad += not ((r.TP, r.FP, r.FN, r.Ignored) == (q.TP, q.FP, q.FN, q.Ignored) and abs(r.F1 - q.F1) < 1e-12 and abs(r.IoU - q.IoU_whole_record) < 1e-12
                    and abs(r.dur_Se - q.sensitivity) < 1e-12 and abs(r.dur_PP - q.PPV_time) < 1e-12)
    chk(bad == 0 and n == 39, f"C: existing conditions (union) reproduce T5 per seed: TP/FP/FN/redundant, F1, IoU, duration Se/+P ({n - bad}/{n})")
    bad = n = 0
    for r in C[(C.condition != "basegated") & (C.scope != "union") & C.pipeline.isin(MAIN)].itertuples():
        q = t5c[(t5c.pipeline == r.pipeline) & (t5c.seed == r.seed) & (t5c.condition == r.condition) & (t5c.lead == r.scope)].iloc[0]
        n += 1
        bad += not ((r.TP, r.FP, r.FN, r.Ignored) == (q.TP, q.FP, q.FN, q.Ignored) and abs(r.F1 - q.F1) < 1e-12)
    chk(bad == 0 and n == 42, f"C: existing conditions per lead reproduce T5c per seed ({n - bad}/{n})")
    u = C.pivot_table(index=["condition", "pipeline", "seed"], columns="scope", values=["TP", "FP", "FN", "Ignored"])
    chk(all((u[(m, "II")] + u[(m, "V2")] == u[(m, "union")]).all() for m in ("TP", "FP", "FN", "Ignored")), "C: II + V2 = union for TP/FP/FN/redundant (every condition incl. baseline gated)")
    chk(bool(((C.TP + C.FN)[C.scope == "union"] == 101).all() and ((C.TP + C.FN)[C.scope == "II"] == 69).all() and ((C.TP + C.FN)[C.scope == "V2"] == 32).all()),
        "C: TP + FN = 101 / 69 / 32 episodes in every row")
    return ok, lines


# ------------------------------------------------------------------ stages
def stage_dryrun(rec):
    stage_sqi(1, [rec])
    V = {c: pd.read_csv(T.S5 / f"nk_values_{c}.csv.gz") for c in ("clean", "noisy42")}
    Q = load_sqi([rec])
    S = X.spans(T.GS, "onset_breach_s")
    W = window_table(V, T.labels(), Q, S, recs=[rec])
    A1, A2, A3, A3b, A4, A5 = part_a(W)
    B = part_b(V, T.labels(), W, pipes=["L1"], recs=[rec])
    txt = [f"DRY RUN {rec} ({time.strftime('%F %T')})",
           f"SQI control (artifact SQI recomputed = stored; NaN pattern, <= 1e-12 dB, same 6 dB decisions): grid {eq_nan(Q.ctl_sqi_grid, Q.stored_sqi_grid)}, nk {eq_nan(Q.ctl_sqi_nk, Q.stored_sqi_nk)}; {sqi_diff_text(Q)}",
           "A1 burst overlap:", A1.to_string(index=False), "A2 burst x artifact gate:", A2.to_string(index=False), "A3 baseline gate x artifact gate:", A3.to_string(index=False),
           "B Learned-1L S1 rows:", B[B.seed == "S1"][["lead", "signal", "condition", "windows", "n", "MAE", "bias", "RMSE"]].to_string(index=False)]
    (OUT / f"DRYRUN_{rec}.txt").write_text("\n".join(txt) + "\n")
    print("\n".join(txt))


def stage_main():
    for m in ("DONE_t13", "FAILED_t13"):
        (OUT / m).unlink(missing_ok=True)
    (OUT / "alarms").mkdir(parents=True, exist_ok=True)
    V = {c: pd.read_csv(T.S5 / f"nk_values_{c}.csv.gz") for c in ("clean", "noisy42")}
    Lb = T.labels()
    Q = load_sqi()
    S = X.spans(T.GS, "onset_breach_s")
    W = window_table(V, Lb, Q, S)
    A = part_a(W)
    B = part_b(V, Lb, W)
    C = part_c(V, Q)
    ok, lines = checks(Q, W, A, B, C)
    (OUT / "CHECKS.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    if not ok:
        (OUT / "FAILED_t13").write_text(time.strftime("%F %T") + "\n")
        return False
    for name, d in zip(("A1_burst_overlap", "A2_burst_x_artgate", "A3_basegate_x_artgate", "A3_by_burst", "A4_per_pair", "A5_inside_gs"), A):
        d.to_csv(OUT / f"part{name}.csv", index=False)
    W.to_csv(OUT / "partA_windows.csv.gz", index=False)
    B.to_csv(OUT / "partB_error_2x2_all.csv", index=False)
    C.to_csv(OUT / "partC_alarms_all.csv", index=False)
    for p in ALL:
        for s in seeds(p):
            tag = p if s == "-" else f"{p}_{s}"
            if p in MAIN:
                B[(B.pipeline == p) & (B.seed == s)].to_csv(OUT / f"partB_error_2x2_{tag}.csv", index=False)
            C[(C.pipeline == p) & (C.seed == s)].to_csv(OUT / f"partC_alarms_{tag}.csv", index=False)
    Q.to_csv(OUT / "sqi_baseline.csv.gz", index=False)
    (OUT / "DONE_t13").write_text(time.strftime("%F %T") + "\n")
    return True


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "sqi":
        stage_sqi(int(sys.argv[2]), sys.argv[3].split(",") if len(sys.argv) > 3 else RECS)
    elif st == "dryrun":
        stage_dryrun(sys.argv[2])
    elif st == "main":
        sys.exit(0 if stage_main() else 1)
