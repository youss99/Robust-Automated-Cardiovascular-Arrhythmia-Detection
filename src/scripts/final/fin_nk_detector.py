#!/usr/bin/env python3
"""Sensitivity analysis (user, 2026-11-24): NeuroKit2's default R-peak detector ("neurokit", NeuroKit2 0.2.12) in place of rodrigues2021 at BOTH stages,
(1) the Fiducial delineation (R-peaks passed to the dwt delineation) and (2) the SQI gate (R-peaks for the per-beat SNR), for every gated system.
The detector is the only change from the final pipeline: same unfiltered 250 Hz signal per condition, same delineation settings (dwt, 20/20/3 s),
same 10 s grid and anchors, FSM, scorer, excluded pairs, labels and 6 dB threshold. Fiducial uses 5 samples (+-8 ms) at J+60 in every condition.
Learned predictions are the step-6 outputs, unchanged; learned rows change only through the gate. Only the post-cleanup systems are scored:
Fiducial (NeuroKit peaks), Learned-1L/2L (pretrained), Learned-1L/2L (supervised-only = end-to-end runs). No Fiducial-FP, no A3.

Stages (one per call; outputs only under Tasks/final/runs/nk_detector/, docs/RESULTS_NK.md, docs/reports/2026-11-24_nk_detector.md,
docs/thesis_tables_nk/; a guard hashes docs/RESULTS_FINAL.md, docs/thesis_tables/, docs/thesis_figures/ and the existing run folders before and
after each stage and fails the stage if anything changed):
  values <workers> <conds>  step 5's values code (fin_step5_nk.job) with the detector set to neurokit: NK delineation (Delineation Data/
                            delin_<cond>_nofilter_neurokit), Fiducial = c20b_paper_rule.paper_beats(x, d, 2) -> c13 segments (np.round 6), the paper's SQI
                            (old_fsm_gs.compute_sqi_last30s on the 0.67 Hz high-passed noisy signal, 30 s, 0.35/0.35 s, min 3 beats) from the NK
                            R-peaks at the learned grid anchor 2500k + 2499 and the NeuroKit anchor 2500k + 2500, burst fraction.
                            Extra column NKPRpub3 (control C1 only): the published rule's sample counts (3 baseline, 5 artifact).
  summarise <conds>         combine; cross-checks (seed 42 SQI = phase 1's NK gate table; per-window Fiducial = phase 1's stored published values
                            (3-sample baseline, 5-sample artifact) and = c5's stored 5-sample baseline per-beat set; burst fraction = step 5's);
                            the .atr SQI columns copied from step 5 (detector-independent; control C1 and the step-7 R1 control read them).
  phaseA                    seed 42, baseline / artifact / gated: Fiducial (NeuroKit peaks) and Learned-1L (pretrained) S1-S3 through
                            fin_step7_tier1's alarm path (T.fsm, T.score, T.learned_rows, T.memos; unchanged). Controls C1, C2 (stop on failure).
  phaseB                    the post-cleanup step-7 code paths (fin_step7_tier1, _rest, _t10_fig1, _appendix, _data_reference relabel) with their input
                            and output folders redirected (see phaseB()).
Usage: <repo .venv>/bin/python -u -W ignore fin_nk_detector.py <stage> [...]"""
import contextlib
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "phase1_lib"))
sys.path.insert(0, str(HERE))
import fin_step5_nk as S5  # noqa: E402  (delin, peaks, grid, paper_beats, contamination, SQI: all unchanged)

P, K, T1c = S5.P, S5.K, S5.T1
FS, WIN, THR = 250, 2500, 6.0
RUNS = Path("/home/student/GIT/Tasks/final/runs")
ROOT = RUNS / "nk_detector"
V5 = ROOT / "step5"
PARTS = V5 / "parts"
DOCS = HERE.parents[2] / "docs"
REPORT = DOCS / "reports" / "2026-11-24_nk_detector.md"
MDNK = DOCS / "RESULTS_NK.md"
TEXNK = DOCS / "thesis_tables_nk"
DET = "neurokit"
SEED = S5.SEED
RECS = S5.RECS
LEADS = S5.LEADS
PH1 = Path("/home/student/GIT/Tasks/phase1/runs/_scores/main_noisy/per_record")
C5_ST5 = S5.CN / "c5_iso/st_beats/st5med_prmed/{rec}/lead_{lead}"


def log(*a):
    ROOT.mkdir(parents=True, exist_ok=True)
    with open(ROOT / "STATUS.tsv", "a") as f:
        f.write("\t".join(str(x) for x in (time.strftime("%F_%T"),) + a) + "\n")
    print(*a, flush=True)


# ------------------------------------------------------------------ guard: nothing outside nk_detector / the NK docs may change
def snapshot():
    h = {}
    for f in [DOCS / "RESULTS_FINAL.md", *sorted((DOCS / "thesis_tables").glob("*")), *sorted((DOCS / "thesis_figures").glob("*"))]:
        h[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
    for d in sorted(RUNS.iterdir()):
        if d.name == "nk_detector" or not d.is_dir():
            continue
        for f in d.rglob("*"):
            if f.is_file():
                st = f.stat()
                h[str(f)] = f"{st.st_size}:{st.st_mtime_ns}"
    return h


def guarded(fn, *a):
    before = snapshot()
    ok = fn(*a)
    after = snapshot()
    changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    (ROOT / "GUARD.txt").open("a").write(f"{time.strftime('%F %T')} {fn.__name__}: {len(before)} files checked, changed {len(changed)} {changed[:10]}\n")
    if changed:
        (ROOT / f"FAILED_{fn.__name__}").write_text(f"guard: protected files changed: {changed[:50]}\n")
        sys.exit(f"GUARD FAILED: {changed[:10]}")
    return ok


# ------------------------------------------------------------------ values (fin_step5_nk.job with the detector set to neurokit)
def job(task):
    key, rec, conds, n_grid = task
    todo = [c for c in conds if not (PARTS / f"{rec}_{c}.csv.gz").exists()]
    if not todo:
        return key
    import wfdb
    t0 = time.time()
    raw = wfdb.rdrecord(str(T1c.RECORDS_DIR / rec / rec)).p_signal
    for cond in todo:
        seed = SEED[cond]
        x, logb = (raw, []) if seed is None else S5.contaminate_ecg_with_motion_artifact(raw, seed=seed, fs=FS)
        hp = None if seed is None else S5.highpass_filter(x, fs=FS)
        parts = []
        for lead in (0, 1):
            start, end = S5.C13.grid(rec, lead)
            n = max(int(n_grid), len(start))
            k = np.arange(n)

            def pad(v):
                return np.concatenate([np.asarray(v, float), np.full(n - len(v), np.nan)])
            xs = x[:, lead]
            col = {}
            d = S5.delin(DET, cond, rec, lead)
            st, iso = S5.PR.paper_beats(xs, d, 2)  # 5 samples in every condition, as fin_step5_nk
            col["NKPR"] = pad(S5.C13.segments(d.J_plus_60ms.to_numpy(float), np.round(st - iso, 6), start))
            if seed is None:  # control C1 only: the published rule's 3 samples on the baseline signal
                st1, iso1 = S5.PR.paper_beats(xs, d, 1)
                col["NKPRpub3"] = pad(S5.C13.segments(d.J_plus_60ms.to_numpy(float), np.round(st1 - iso1, 6), start))
            else:
                col["NKPRpub3"] = col["NKPR"]
            rp = S5.peaks(DET, cond, rec, lead)
            if not np.array_equal(np.unique(rp), np.unique(d.r_peak.to_numpy().astype(np.int64))):
                raise RuntimeError(f"{rec} {lead} {cond}: peaks differ from the delineation's")
            ag, an = k * WIN + WIN - 1, k * WIN + WIN
            if seed is not None:
                ecg = np.ascontiguousarray(hp[:, lead])

                def sqi(a, pk):
                    return S5.G.compute_sqi_last30s(r_peaks=pk, sig_filt=ecg, current_r_peak=int(a), pre_sec=0.35, post_sec=0.35, window_sec=30.0, fs=float(FS), min_beats=3)
                col["sqi_grid"] = [sqi(a, rp) for a in ag]
                col["sqi_nk"] = [sqi(a, rp) for a in an]
                ov = np.zeros(n)
                for b in logb:
                    s, e = int(b["start_sample"]), int(b["end_sample"])
                    ov += np.clip(np.minimum(k * WIN + WIN, e) - np.maximum(k * WIN, s), 0, None)
                col["burst_frac"] = ov / WIN
            parts.append(pd.DataFrame(dict(record=rec, lead=LEADS[lead], k=k, anchor_grid=ag, anchor_nk=an, nk_window=k < len(start), **col)))
        tmp = PARTS / f".{rec}_{cond}.tmp.csv.gz"
        pd.concat(parts, ignore_index=True).to_csv(tmp, index=False)
        os.replace(tmp, PARTS / f"{rec}_{cond}.csv.gz")
        log("values", rec, cond, f"{time.time() - t0:.0f}s")
    return key


def values(workers, conds):
    PARTS.mkdir(parents=True, exist_ok=True)
    for c in conds:
        if SEED[c] is not None and SEED[c] != 42:
            tag = S5.TAG[c]
            dd = S5.DEL / f"delin_{tag}_nofilter_{DET}"
            n = sum(1 for _ in dd.glob("lead_*/waves_*.csv")) if dd.exists() else 0
            if n < 32:
                sys.exit(f"{dd}: {n} of 32 delineation files")
    n_grid = pd.read_csv(P.grid_file("R1_published", "pretrained", "two_lead", "clean"), usecols=["record"]).record.value_counts()
    t0 = time.time()
    failed = S5.run_records(job, [(f"{r}:{','.join(conds)}", r, conds, int(n_grid[r])) for r in RECS], workers, need_gb=3.0)
    log("values stage", ",".join(conds), f"{time.time() - t0:.0f}s wall", f"failed {failed}")
    if failed:
        (V5 / f"FAILED_values_{'_'.join(conds)}").write_text(f"{failed}\n")
        sys.exit(f"failed: {failed}")
    (V5 / f"DONE_values_{'_'.join(conds)}").write_text(f"{time.strftime('%F %T')} {time.time() - t0:.0f}s wall\n")
    return True


# ------------------------------------------------------------------ summarise: combine + cross-checks
def summarise(conds):
    lines, ok = [], True

    def out(name, good, detail=""):
        nonlocal ok
        ok &= bool(good)
        lines.append(f"{'PASS' if good else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))

    def same(a, b, atol):
        a, b = np.asarray(a, float), np.asarray(b, float)
        return len(a) == len(b) and np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[~np.isnan(a)], b[~np.isnan(b)], rtol=0, atol=atol)

    for c in conds:
        V = pd.concat([pd.read_csv(PARTS / f"{r}_{c}.csv.gz") for r in RECS], ignore_index=True)
        ref5 = pd.read_csv(S5.OUT / f"nk_values_{c}.csv.gz")
        m = V[["record", "lead", "k", "anchor_grid", "anchor_nk", "nk_window"]].merge(ref5[["record", "lead", "k", "anchor_grid", "anchor_nk", "nk_window"]], on=["record", "lead", "k"], how="outer", indicator=True, suffixes=("", "_r"))
        out(f"{c}: same windows, anchors and NeuroKit-grid flags as step 5 (rodrigues2021)", (m._merge == "both").all() and (m.anchor_grid == m.anchor_grid_r).all() and (m.anchor_nk == m.anchor_nk_r).all() and (m.nk_window == m.nk_window_r).all(), f"{len(V)} rows")
        if SEED[c] is not None:
            mm = V[["record", "lead", "k", "burst_frac"]].merge(ref5[["record", "lead", "k", "burst_frac"]], on=["record", "lead", "k"], suffixes=("", "_r"))
            out(f"{c}: burst fraction equals step 5's", same(mm.burst_frac, mm.burst_frac_r, 0), f"{len(mm)} windows")
        if c == "noisy42":
            for col in ("sqi_grid_atr", "sqi_nk_atr"):
                V = V.merge(ref5[["record", "lead", "k", col]], on=["record", "lead", "k"], how="left", validate="1:1")
            ph = pd.concat([pd.read_csv(PH1 / f"values_{r}.csv.gz") for r in RECS], ignore_index=True)
            ph["lead"] = ph.lead.map(LEADS)
            mm = V.merge(ph, on=["record", "lead", "k"], suffixes=("", "_p1"))
            out("noisy42: NK-peak SQI at the learned anchor equals phase 1's NK gate table (main_noisy, same function)", same(mm.sqi_grid, mm.sqi_grid_p1, 0), f"{len(mm)} windows of {len(ph)} stored")
            out("noisy42: NK-peak SQI at the NeuroKit anchor equals phase 1's", same(mm.sqi_nk, mm.sqi_nk_p1, 0))
            out("noisy42: Fiducial (5 samples) equals phase 1's stored published values M1_noisy (c6 noisy_st5med_prmed), to 1e-6 mV", same(mm.NKPR, mm.M1_noisy, 1.5e-6))
        if c == "clean":
            ph = pd.concat([pd.read_csv(PH1 / f"values_{r}.csv.gz", usecols=["record", "lead", "k", "M1_clean"]) for r in RECS], ignore_index=True)
            ph["lead"] = ph.lead.map(LEADS)
            mm = V.merge(ph, on=["record", "lead", "k"])
            out("clean: Fiducial with the published 3 samples equals phase 1's stored published values M1_clean, to 1e-6 mV", same(mm.NKPRpub3, mm.M1_clean, 1.5e-6), f"{len(mm)} windows")
            seg = []
            for r in RECS:
                for lead in (0, 1):
                    start, _ = S5.C13.grid(r, lead)
                    w = pd.read_csv(next(Path(str(C5_ST5).format(rec=r, lead=lead)).glob("*.csv")), usecols=["J_plus_60ms", "st_deviation_mV"])
                    v = S5.C13.segments(w.J_plus_60ms.to_numpy(float), w.st_deviation_mV.to_numpy(float), start)
                    seg.append(pd.DataFrame(dict(record=r, lead=LEADS[lead], k=np.arange(len(v)), c5=v)))
            mm = V.merge(pd.concat(seg), on=["record", "lead", "k"])
            out("clean: Fiducial (5 samples) equals c5's stored 5-sample per-beat set (st5med_prmed) through the same segments, to 1e-6 mV", same(mm.NKPR, mm.c5, 1.5e-6), f"{len(mm)} windows")
        V.to_csv(V5 / f"nk_values_{c}.csv.gz", index=False)
    cov = []  # coverage.csv in step 5's format (NKPR only), over every condition written so far; appendix pr_loss reads it
    for c in SEED:
        f = V5 / f"nk_values_{c}.csv.gz"
        if f.exists():
            df = pd.read_csv(f, usecols=["record", "lead", "nk_window", "NKPR"])
            q = df[df.nk_window & ~np.array([(r, l) in S5.MASKED for r, l in zip(df.record, df.lead)], bool)]
            for L, g in q.groupby("lead"):
                cov.append(dict(condition=c, pipeline="NKPR", lead=L, windows=len(g), with_value=int(g.NKPR.notna().sum()), coverage_pct=100 * g.NKPR.notna().mean()))
    pd.DataFrame(cov).to_csv(V5 / "coverage.csv", index=False)
    (V5 / f"CONTROLS_{'_'.join(conds)}.txt").write_text("\n".join(lines) + ("\nALL PASSED\n" if ok else "\nFAILED\n"))
    log("summarise", *lines)
    if ok and all((V5 / f"nk_values_{c}.csv.gz").exists() for c in SEED):
        (V5 / "DONE_step5").write_text(time.strftime("%F %T") + "\n")
    return ok


# ------------------------------------------------------------------ Phase A
def tier1():
    import fin_step7_tier1 as T
    return T


def alarms(T, V, pipes, conds=("clean", "noisy", "gated"), nkcol="NKPR", atr=False, tag=""):
    """fin_step7_tier1.alarms_all's loop for the listed pipelines (learned: S1-S3; 'NK-PR': the Fiducial column nkcol), unchanged code calls."""
    gcol = ("sqi_grid_atr", "sqi_nk_atr") if atr else ("sqi_grid", "sqi_nk")
    Mg = T.memos(V["noisy42"], "anchor_grid", gcol[0])
    Mn = T.memos(V["noisy42"], "anchor_nk", gcol[1])
    res, comps = [], []
    for cond in conds:
        for pipe in pipes:
            if pipe in T.LEARNED:
                for s in T.SEEDS:
                    al, c, met = T.score(T.learned_rows(T.learned_frames(pipe, s, T.COND[cond]), cond, Mg if cond == "gated" else None))
                    res.append(dict(pipeline=pipe, seed=s, condition=cond, **met))
                    comps.append(c.assign(pipeline=pipe, seed=s, condition=cond))
            else:
                d = V[T.COND[cond]]
                rows = []
                for (rec, L), g in d[d.nk_window].groupby(["record", "lead"]):
                    g = g.sort_values("k")
                    rows += T.fsm(rec, L, g.anchor_nk, g[nkcol], Mn[(rec, L)] if cond == "gated" else None)
                al, c, met = T.score(rows)
                res.append(dict(pipeline=pipe, seed="-", condition=cond, **met))
                comps.append(c.assign(pipeline=pipe, seed="-", condition=cond))
            log("alarms", tag, pipe, cond)
    return pd.DataFrame(res), pd.concat(comps, ignore_index=True)


METRICS = ["TP", "FP", "FN", "Ignored", "precision", "recall", "F1", "IoU_whole_record", "sensitivity", "PPV_time"]
CONDN = {"clean": "baseline", "noisy": "artifact", "gated": "gated"}


def pm(x, d=3):
    x = np.asarray(x, float)
    return f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}" if len(x) > 1 else f"{x[0]:.{d}f}"


def gate_shares(Vnk, Vrod):
    """Share of scored windows (15 records, excluded pairs out, learned grid, anchor 2500k + 2499) the 6 dB gate keeps, per lead."""
    rows = []
    for name, V in (("NeuroKit", Vnk), ("rodrigues2021", Vrod)):
        q = V[~np.array([(r, l) in K.MANUAL_OMIT for r, l in zip(V.record, V.lead)], bool)]
        for L, g in q.groupby("lead"):
            keep = np.isfinite(g.sqi_grid) & (g.sqi_grid >= THR)
            rows.append(dict(gate=name, lead=L, windows=len(g), kept=int(keep.sum()), kept_pct=100 * keep.mean(), nan_sqi=int(g.sqi_grid.isna().sum())))
    return pd.DataFrame(rows)


def coverage(Vd, col):
    rows = []
    for c, V in Vd.items():
        q = V[V.nk_window & ~np.array([(r, l) in K.MANUAL_OMIT for r, l in zip(V.record, V.lead)], bool)]
        for L, g in q.groupby("lead"):
            rows.append(dict(condition=c, lead=L, windows=len(g), with_value=int(g[col].notna().sum()), pct=100 * g[col].notna().mean()))
    return pd.DataFrame(rows)


def phaseA():
    out = ROOT / "phaseA"
    out.mkdir(parents=True, exist_ok=True)
    T = tier1()
    Vnk = {c: pd.read_csv(V5 / f"nk_values_{c}.csv.gz") for c in ("clean", "noisy42")}
    Vrod = {c: pd.read_csv(S5.OUT / f"nk_values_{c}.csv.gz") for c in ("clean", "noisy42")}
    lines, ok = [], True
    # C1: NK delineation, the published rule's sample counts, the .atr gate -> the published Fiducial alarms (A3 'NK-PR-pub', phase 1 M1)
    R1, _ = alarms(T, Vnk, ["NK-PR"], nkcol="NKPRpub3", atr=True, tag="C1")
    want = {"clean": (67, 32, 34, 13), "noisy": (67, 43, 34, 15), "gated": (64, 27, 37, 7)}
    for cond, w in want.items():
        r = R1[R1.condition == cond].iloc[0]
        got = (int(r.TP), int(r.FP), int(r.FN), int(r.Ignored))
        ok &= got == w
        lines.append(f"{'PASS' if got == w else 'FAIL'}  C1 Fiducial on NeuroKit peaks, published sample counts (3 baseline / 5 artifact), .atr gate, {CONDN[cond]}: TP/FP/FN/redundant {got} vs published {w}")
    # C2: the rodrigues2021 path through this driver -> the current T5 per-seed rows (post 2026-11-24 reruns), every metric
    R2, _ = alarms(T, Vrod, ["NK-PR", "L1"], tag="C2")
    cur = pd.read_csv(T.OUT / "T5_alarms_per_seed.csv")
    for cond in ("clean", "noisy", "gated"):
        for pipe in ("NK-PR", "L1"):
            a = R2[(R2.pipeline == pipe) & (R2.condition == cond)].sort_values("seed")
            b = cur[(cur.pipeline == pipe) & (cur.condition == cond)].sort_values("seed")
            good = len(a) == len(b) and all(np.allclose(a[m].to_numpy(float), b[m].to_numpy(float), rtol=0, atol=1e-12) for m in METRICS)
            ok &= good
            lines.append(f"{'PASS' if good else 'FAIL'}  C2 rodrigues2021 path through this driver equals the current T5 rows, {pipe} {CONDN[cond]} ({len(a)} rows, {len(METRICS)} metrics)")
    base_f1 = float(cur[(cur.pipeline == "NK-PR") & (cur.condition == "clean")].F1.iloc[0])
    lines.append(f"{'PASS' if round(base_f1, 3) == 0.724 else 'FAIL'}  reference = current outputs: Fiducial baseline F1 {base_f1:.3f} (expected 0.724, 5 samples)")
    ok &= round(base_f1, 3) == 0.724
    (out / "CONTROLS.txt").write_text("\n".join(lines) + ("\nALL PASSED\n" if ok else "\nFAILED: stop\n"))
    log("phaseA controls", *lines)
    if not ok:
        (ROOT / "FAILED_phaseA").write_text("control failed; see phaseA/CONTROLS.txt\n")
        (ROOT / "STOP").write_text("phase A control failed\n")
        return False
    # NK results
    R, C = alarms(T, Vnk, ["NK-PR", "L1"], tag="NK")
    R.to_csv(out / "alarms_per_seed_nk.csv", index=False)
    C.to_csv(out / "alarm_components_per_record_nk.csv", index=False)
    ref = cur[cur.pipeline.isin(["NK-PR", "L1"])]
    cov = coverage({"clean": Vnk["clean"], "noisy42": Vnk["noisy42"]}, "NKPR").assign(detector="NeuroKit")
    covr = coverage({"clean": Vrod["clean"], "noisy42": Vrod["noisy42"]}, "NKPR").assign(detector="rodrigues2021")
    cov = pd.concat([cov, covr])
    cov.to_csv(out / "fiducial_windows_with_value.csv", index=False)
    gs = gate_shares(Vnk["noisy42"], Vrod["noisy42"])
    gs.to_csv(out / "gate_keep_share.csv", index=False)
    md = phaseA_md(R, ref, cov, gs, lines)
    (out / "PHASE_A.md").write_text(md)
    write_block(MDNK, "phaseA", md, head=MD_HEAD)
    write_block(REPORT, "phaseA", "## Phase A (seed 42; early report)\n\n" + md.split("\n", 2)[2], head=REPORT_HEAD)
    (ROOT / "DONE_phaseA").write_text(time.strftime("%F %T") + "\n")
    return True


NAMES = {"NK-PR": "Fiducial (NeuroKit peaks)", "L1": "Learned-1L (pretrained)"}
REFN = {"NK-PR": "Fiducial", "L1": "Learned-1L (pretrained)"}
MON = {"clean": (78, 66, 21), "noisy": (77, 171, 22), "gated": (76, 54, 23)}
MD_HEAD = ("# NeuroKit R-peaks at both stages: sensitivity analysis\n\n"
           "Sensitivity analysis to `RESULTS_FINAL.md` (user, 2026-11-24). NeuroKit2's default R-peak detector (`neurokit`, NeuroKit2 0.2.12) replaces "
           "rodrigues2021 at both stages: the Fiducial delineation and the SQI gate (every gated system, learned systems included). Everything else is the "
           "final pipeline. Run log: `docs/reports/2026-11-24_nk_detector.md`. Driver: `src/scripts/final/fin_nk_detector.py`.\n\n")
REPORT_HEAD = ("# NeuroKit R-peaks at both stages (sensitivity analysis), 2026-11-24\n\n"
               "Task (user, 2026-11-24): recompute the results with NeuroKit2's default R-peak detector in place of rodrigues2021 for the Fiducial "
               "delineation and for the SQI gate; the detector is the only change. Driver `src/scripts/final/fin_nk_detector.py`; seed-44 NeuroKit "
               "delineation `src/scripts/final/fin_nk_seed44.py`. Outputs: `Tasks/final/runs/nk_detector/` (VM), `docs/RESULTS_NK.md`, "
               "`docs/thesis_tables_nk/`. `RESULTS_FINAL.md`, `docs/thesis_tables/` and every existing run folder are untouched (guard: "
               "`nk_detector/GUARD.txt`).\n\n"
               "## Step 0: inventory\n\n"
               "Re-detection and re-delineation on one record-lead per condition (not used by earlier controls), compared with the stored files: "
               "baseline s20141 V2, seed 42 s20221 II, seed 43 s20101 V2: R-peaks and all 18 delineation columns identical "
               "(`DATASET NK/final/nk_seed44/control/inventory_checks.txt`). NeuroKit call: `nk.ecg_peaks(x, 250, method=\"neurokit\")` on the whole "
               "unfiltered lead; delineation `delineate_long_ecg_chunked`, dwt, 20/20/3 s, no filter; NeuroKit2 0.2.12. The published CMBEC "
               "delineation is this same call (reproduced bit-exactly 2026-11-02), so it is reused.\n\n"
               "| condition | NK R-peaks | NK delineation | NK-peak SQI | Fiducial values on NK peaks | used |\n|---|---|---|---|---|---|\n"
               "| baseline | delineation `r_peak` (16/16) | `delin_raw_nofilter_neurokit` (16/16, 2026-03-23) | n/a | c5 `st5med_prmed` (5 samples), published 3-sample set | delineation reused; values recomputed, stored sets as cross-checks |\n"
               "| seed 42 | delineation `r_peak` (16/16) | `delin_noise_nofilter_neurokit` (16/16, 2026-03-24) | phase 1 `main_noisy/per_record` (15/15) | c6 `noisy_st5med_prmed` | delineation reused; SQI and values recomputed, stored as cross-checks |\n"
               "| seed 43 | `c21_step4/peaks` (32) | `delin_noise43_nofilter_neurokit` (16/16, 2026-11-08/09) | none | none | delineation reused |\n"
               "| seed 44 | none | none | none | none | computed (`fin_nk_seed44.py`) |\n\n")


def write_block(path, tag, text, head=""):
    old = path.read_text() if path.exists() else head
    block = f"<!-- {tag} -->\n{text.rstrip()}\n<!-- /{tag} -->\n"
    if f"<!-- {tag} -->" in old:
        a, rest = old.split(f"<!-- {tag} -->", 1)
        old = a + block + rest.split(f"<!-- /{tag} -->", 1)[1].lstrip("\n")
    else:
        old = old.rstrip("\n") + "\n\n" + block
    path.write_text(old)


def phaseA_md(R, ref, cov, gs, ctl):
    o = ["## Phase A: seed 42, Fiducial (NeuroKit peaks) and Learned-1L (pretrained)", "",
         f"Generated {time.strftime('%F %T')} by `fin_nk_detector.py phaseA` (VM). Conditions: baseline, artifact (NSTDB `em`, seed 42), gated (seed 42, "
         "6 dB). NK rows: NeuroKit R-peaks for the Fiducial delineation and for the gate. Reference rows (\"rodrigues2021\"): the current "
         "`RESULTS_FINAL.md` T5 (5-sample Fiducial in every condition). Learned predictions are identical under both detectors, so their baseline and "
         "artifact rows cannot change; only the gated row moves. Union of II and V2, FULL scope, 101 episodes (Monitor: 99, copied from the paper). "
         "Learned-1L (pretrained): mean ± SD over S1–S3.", "",
         "Controls: " + ("all passed." if all(x.startswith("PASS") for x in ctl) else "FAILED.") + " " +
         "; ".join(x[6:] for x in ctl if x.startswith("PASS  C1")) + ". C2: the rodrigues2021 path through this driver reproduces the current T5 "
         "Fiducial and Learned-1L (pretrained) rows exactly (every metric, every seed, all three conditions).", "",
         "### (a) Alarms", "",
         "Precision (P) = TP/(TP+FP); recall (R) = TP/(TP+FN). Redundant = extra alarms inside an already-detected episode.", "",
         "| condition | system | R-peaks | TP | FP | FN | redundant | P | R | F1 |", "|---|---|---|--:|--:|--:|--:|--:|--:|--:|"]
    for cond in ("clean", "noisy", "gated"):
        tp, fp, fn = MON[cond]
        p_, r_ = tp / (tp + fp), tp / (tp + fn)
        o.append(f"| {CONDN[cond]} | Monitor | – | {tp} | {fp} | {fn} | n/a | {p_:.3f} | {r_:.3f} | {2 * p_ * r_ / (p_ + r_):.3f} |")
        for pipe in ("NK-PR", "L1"):
            for lab, D, nm in (("NeuroKit", R, NAMES[pipe]), ("rodrigues2021", ref, REFN[pipe])):
                q = D[(D.pipeline == pipe) & (D.condition == cond)]
                o.append(f"| {CONDN[cond]} | {nm} | {lab} | {pm(q.TP, 1)} | {pm(q.FP, 1)} | {pm(q.FN, 1)} | {pm(q.Ignored, 1)} | {pm(q.precision)} | {pm(q.recall)} | {pm(q.F1)} |")
    o += ["", "### (b) Temporal agreement", "", "IoU, duration Se (time sensitivity), duration +P (time positive predictivity).", "",
          "| condition | system | R-peaks | IoU | duration Se | duration +P |", "|---|---|---|--:|--:|--:|"]
    for cond in ("clean", "noisy", "gated"):
        for pipe in ("NK-PR", "L1"):
            for lab, D, nm in (("NeuroKit", R, NAMES[pipe]), ("rodrigues2021", ref, REFN[pipe])):
                q = D[(D.pipeline == pipe) & (D.condition == cond)]
                o.append(f"| {CONDN[cond]} | {nm} | {lab} | {pm(q.IoU_whole_record)} | {pm(q.sensitivity)} | {pm(q.PPV_time)} |")
    o += ["", "### Learned-1L (pretrained), per training seed (NeuroKit gate)", "",
          "| condition | seed | TP | FP | FN | redundant | P | R | F1 | IoU | duration Se | duration +P |", "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for cond in ("clean", "noisy", "gated"):
        for r in R[(R.pipeline == "L1") & (R.condition == cond)].sort_values("seed").itertuples():
            o.append(f"| {CONDN[cond]} | {r.seed} | {r.TP:.0f} | {r.FP:.0f} | {r.FN:.0f} | {r.Ignored:.0f} | {r.precision:.3f} | {r.recall:.3f} | {r.F1:.3f} | {r.IoU_whole_record:.3f} | {r.sensitivity:.3f} | {r.PPV_time:.3f} |")
    o += ["", "### Fiducial windows with a value", "", "10 s windows of the NeuroKit grid, 15 records, excluded pairs left out.", "",
          "| condition | lead | windows | NeuroKit peaks: with value (%) | rodrigues2021: with value (%) |", "|---|---|--:|--:|--:|"]
    for c in ("clean", "noisy42"):
        for L in ("II", "V2"):
            a = cov[(cov.detector == "NeuroKit") & (cov.condition == c) & (cov.lead == L)].iloc[0]
            b = cov[(cov.detector == "rodrigues2021") & (cov.condition == c) & (cov.lead == L)].iloc[0]
            o.append(f"| {CONDN['clean' if c == 'clean' else 'noisy']} | {L} | {a.windows:,} | {a.with_value:,} ({a.pct:.1f}) | {b.with_value:,} ({b.pct:.1f}) |")
    o += ["", "### Share of windows the gate keeps (seed 42)", "",
          "Learned grid windows (anchor 2500k + 2499), 15 records, excluded pairs left out; SQI ≥ 6 dB (a window with no SQI is not kept).", "",
          "| lead | windows | NeuroKit gate: kept (%) | rodrigues2021 gate: kept (%) |", "|---|--:|--:|--:|"]
    for L in ("II", "V2"):
        a = gs[(gs.gate == "NeuroKit") & (gs.lead == L)].iloc[0]
        b = gs[(gs.gate == "rodrigues2021") & (gs.lead == L)].iloc[0]
        o.append(f"| {L} | {a.windows:,} | {a.kept:,} ({a.kept_pct:.1f}) | {b.kept:,} ({b.kept_pct:.1f}) |")
    return "\n".join(o) + "\n"


# ------------------------------------------------------------------ Phase B
PAIRS = [("L2", "NK-PR"), ("L1", "NK-PR"), ("L2", "L1"), ("L1", "L1supE2E"), ("L2", "L2supE2E")]  # user, 2026-11-24
SYSB = ["NK-PR", "L1", "L2", "L1supE2E", "L2supE2E"]
NAMEB = {"NK-PR": "Fiducial (NeuroKit peaks)", "L1": "Learned-1L (pretrained)", "L2": "Learned-2L (pretrained)",
         "L1supE2E": "Learned-1L (supervised-only)", "L2supE2E": "Learned-2L (supervised-only)"}
REFB = dict(NAMEB, **{"NK-PR": "Fiducial"})


def redirect():
    """Point the post-cleanup step-7 modules at the NK inputs and outputs. Only module-level paths and the NK pipeline map change."""
    import fin_step7_tier1 as T
    import fin_step7_rest as Rr
    import fin_step7_t10_fig1 as X
    import fin_step7_appendix as Ap
    import fin_step7_data_reference as Dr
    T.S5, T.OUT, T.MD, T.TEX = V5, ROOT / "step7", MDNK, TEXNK
    T.NK = {"NK-PR": "NKPR"}  # Fiducial only (no Fiducial-FP, DECISIONS.md 2026-11-24)
    Rr.OUT, X.OUT, X.TIER1, X.FIG = ROOT / "step7_rest", ROOT / "step7_t10", T.OUT, ROOT / "step7_t10"
    Ap.OUT, Ap.PR_DET, Dr.OUT = ROOT / "step7_appendix", DET, ROOT / "step7_extra"
    # thesis names: the NK system is "Fiducial (NeuroKit peaks)" (user, 2026-11-24); these rules run before the standard map
    Dr.NAMES[:0] = [(r"NK-PR(?!-pub)", "Fiducial (NeuroKit peaks)"), (r"Fiducial-PR", "Fiducial (NeuroKit peaks)")]
    for d in (T.OUT / "alarms", Rr.OUT / "alarms", X.OUT / "alarms", Ap.OUT, Dr.OUT, TEXNK):
        d.mkdir(parents=True, exist_ok=True)
    return T, Rr, X, Ap, Dr


def b_tier1(T):
    """fin_step7_tier1.main with the NK inputs and the user's T7 comparisons (t7(pairs=PAIRS)); every call unchanged."""
    V = {c: pd.read_csv(T.S5 / f"nk_values_{c}.csv.gz") for c in ("clean", "noisy42")}
    ok, ctl = T.control(V["noisy42"])  # published R1 predictions, .atr gate (detector-independent): must reproduce the paper
    (T.OUT / "CONTROL.txt").write_text("\n".join(ctl) + "\n")
    log("B tier1 control", *ctl)
    if not ok:
        return False
    R, C = T.alarms_all(V)
    Lb = T.labels()
    F = T.reg_frames(V, Lb, "clean")
    T1t = T.t1(F)
    T1t.to_csv(T.OUT / "T1_regression_per_seed.csv", index=False)
    pd.concat([f.assign(pipeline=k[0], seed=k[1], lead=k[2]) for k, f in F.items()]).groupby(["pipeline", "seed", "lead", "record"]).apply(
        lambda q: pd.Series(dict(n=int((q.y.notna() & q.p.notna()).sum()), MAE=float((q.p - q.y).abs().mean())))).reset_index().to_csv(T.OUT / "T1_regression_per_record.csv", index=False)
    Fg = T.reg_frames(V, Lb, "gated", gated=True)
    T7t = T.t7(C, Fg, pairs=PAIRS)
    T.md_tier1(T1t, R, T7t, ctl)
    T.tex_tier1(T1t, R, T7t)
    (T.OUT / "DONE_tier1").write_text(time.strftime("%F %T") + "\n")
    return True


def b_t10(T, X):
    """fin_step7_t10_fig1.t10 on the NK tables (its 'rodrigues2021' gate label = the main gate, here NeuroKit); A1 and A4b reported (user)."""
    V = {c: pd.read_csv(T.S5 / f"nk_values_{c}.csv.gz") for c in ("clean", "noisy42")}
    M = {"grid_rod": T.memos(V["noisy42"], "anchor_grid", "sqi_grid"), "grid_atr": T.memos(V["noisy42"], "anchor_grid", "sqi_grid_atr"),
         "nk_rod": T.memos(V["noisy42"], "anchor_nk", "sqi_nk"), "nk_atr": T.memos(V["noisy42"], "anchor_nk", "sqi_nk_atr")}
    A, Rg, GM, S, chk = X.t10(V, T.labels(), M)
    (X.OUT / "CONTROL.txt").write_text("\n".join(chk) + "\n")
    log("B t10", *chk)
    pm_, tpm = T.pm, T.tpm
    neg = (lambda v, d: f"{v:+.{d}f}".replace("-", "$-$"))
    A1 = [p for a, p in X.ORDER if a == "A1"]
    o = ["## T10. Ablations A1 and A4b under the NeuroKit gate", "",
         f"Generated {time.strftime('%F %T')} by `fin_nk_detector.py phaseB` through `fin_step7_t10_fig1.t10` (VM). Noise seed 42. Gate: NeuroKit R-peaks, 6 dB. "
         "A1: pretrained vs supervised-only (end-to-end runs), S1–S3 mean ± SD (tier-1 rows). A4b: SQI threshold sweep, S1. "
         "Alarms of both leads, each scored against the gold-standard episodes of its own lead; counts pooled over the 26 evaluated record–lead pairs. Precision (P) = TP/(TP+FP); recall (R) = TP/(TP+FN).", "",
         "Check: " + ("the 6 dB point of the sweep equals the tier-1 gated rows (2 / 2)." if all(c.startswith("PASS") for c in chk) else "FAILED"), "",
         "### T10b. A1 alarms (T5 metrics, union, FULL)", "",
         "| ablation | condition | pipeline | seeds | gate | TP | FP | FN | precision | recall | F1 | IoU | redundant |", "|---|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|"]
    body = []
    for pipe in A1:
        for cond in ("clean", "noisy", "gated"):
            q = A[(A.ablation == "A1") & (A.pipeline == pipe) & (A.condition == cond)]
            o.append(f"| A1 | {cond} | {pipe} | {X.seeds_of(q)} | {'NeuroKit' if cond == 'gated' else '–'} | {pm_(q.TP, 1)} | {pm_(q.FP, 1)} | {pm_(q.FN, 1)} | {pm_(q.precision)} | {pm_(q.recall)} | {pm_(q.F1)} | {pm_(q.IoU_whole_record)} | {pm_(q.Ignored, 1)} |")
            body.append(f"A1 & {cond.capitalize()} & {pipe} & {X.seeds_of(q).replace('–', '--')} & {'NK' if cond == 'gated' else '--'} & {tpm(q.TP, 1)} & {tpm(q.FP, 1)} & {tpm(q.FN, 1)} & {tpm(q.precision)} & {tpm(q.recall)} & {tpm(q.F1)} & {tpm(q.Ignored, 1)}")
        if pipe != A1[-1]:
            body.append("MIDRULE")
    X.tex_write("T10_ablations_alarms", "Ablation A1: ST-deviation episode alarms (T10b).", "tab:t10_alarms",
                "lllllrrrrrrr", "Abl. & Condition & Pipeline & Seeds & Gate & TP & FP & FN & P & R & F1 & Redundant", body,
                "Alarms of both leads, each scored against the gold-standard episodes of its own lead; counts pooled over the 26 evaluated record--lead pairs. Precision (P) = TP/(TP+FP); recall (R) = TP/(TP+FN). 101 episodes, 15 records; noisy: NSTDB em, seed 42; gate 6\\,dB on NeuroKit R-peaks (NK). "
                "A1: supervised, no pre-trained backbone. S1--S3: mean $\\pm$ SD over training seeds.")
    o += ["", "### T10d. A4b: SQI threshold sweep (NeuroKit gate)", "",
          "Every 5 dB and the main threshold shown; all 46 thresholds (−20 to +25 dB, 1 dB steps) in `Tasks/final/runs/nk_detector/step7_t10/T10_A4b_sweep.csv`. "
          "Gated MAE: noisy predictions against the clean labels on the set A windows the gate keeps.", "",
          "| threshold (dB) | pipeline | TP | FP | FN | F1 | II kept % | II MAE (mV) | V2 kept % | V2 MAE (mV) |", "|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|"]
    body = []
    for thr in [t for t in X.SWEEP if t % 5 == 0 or t == 6]:
        for n, pipe in enumerate(X.FIGP):
            q = S[(S.threshold_db == thr) & (S.pipeline == pipe)].iloc[0]
            o.append(f"| {thr:+d}{' (main)' if thr == 6 else ''} | {pipe} (S1) | {int(q.TP)} | {int(q.FP)} | {int(q.FN)} | {q.F1:.3f} | {q.kept_pct_II:.1f} | {q.MAE_gated_II:.4f} | {q.kept_pct_V2:.1f} | {q.MAE_gated_V2:.4f} |")
            body.append(f"{neg(thr, 0) if n == 0 else ''} & {pipe} (S1) & {int(q.TP)} & {int(q.FP)} & {int(q.FN)} & {q.F1:.3f} & {q.kept_pct_II:.1f} & {q.MAE_gated_II:.4f} & {q.kept_pct_V2:.1f} & {q.MAE_gated_V2:.4f}")
        if thr != 25:
            body.append("MIDRULE")
    X.tex_write("T10_A4b_threshold_sweep", "Ablation A4b: SQI threshold sweep, NeuroKit gate (T10d).", "tab:t10_a4b",
                "rlrrrrrrrr", "Thr.\\ (dB) & Pipeline & TP & FP & FN & F1 & II kept (\\%) & II MAE (mV) & V2 kept (\\%) & V2 MAE (mV)", body,
                "Every 5\\,dB and the main threshold (6\\,dB); 1\\,dB steps from $-$20 to +25\\,dB in the run outputs. NSTDB em, seed 42; gate on NeuroKit R-peaks. Alarms of both leads, each scored against the gold-standard episodes of its own lead; counts pooled over the 26 evaluated record--lead pairs. Precision (P) = TP/(TP+FP); recall (R) = TP/(TP+FN).")
    X.upsert("t10", "\n".join(o))
    for f in (X.OUT / "T10_alarms.csv", X.OUT / "T10_regression.csv"):  # A2 / A4a rows are computed by t10() but not part of this analysis
        d = pd.read_csv(f)
        d[d.ablation.isin(["A1", "A4b"])].to_csv(f, index=False)
    return all(c.startswith("PASS") for c in chk)


GATE_TEXT = [  # NK outputs only: the generators describe the rodrigues2021 gate / delineation; here both use NeuroKit R-peaks
    ("SQI from rodrigues2021 R-peaks", "SQI from NeuroKit R-peaks"), ("the paper's SQI from rodrigues2021 peaks", "the paper's SQI from NeuroKit R-peaks"),
    ("(rodrigues2021 R-peaks, 6\\,dB)", "(NeuroKit R-peaks, 6\\,dB)"), ("(rodrigues2021 R-peaks)", "(NeuroKit R-peaks)"), ("(rodrigues2021 peaks, at the learned grid anchor)", "(NeuroKit R-peaks, at the learned grid anchor)"),
    ("(rodrigues2021 peaks, 6 dB)", "(NeuroKit R-peaks, 6 dB)"), ("SQI 6 dB from rodrigues2021 peaks", "SQI 6 dB from NeuroKit R-peaks"),
    ("neurokit R-peaks, NeuroKit DWT delineation", "NeuroKit R-peaks, NeuroKit DWT delineation"), ("rodrigues2021 gate", "NeuroKit gate"),
]


def postfix():
    """Gate / delineation wording, distinct LaTeX labels (tab:nk_...) and captions, then list every remaining 'rodrigues2021' for review."""
    hits, left = {}, []
    files = sorted(TEXNK.glob("*.tex")) + [MDNK]
    for f in files:
        s = f.read_text()
        for a, b in GATE_TEXT:
            hits[a] = hits.get(a, 0) + s.count(a)
            s = s.replace(a, b)
        if f.suffix == ".tex":
            s = s.replace("\\label{tab:", "\\label{tab:nk_").replace("\\label{tab:nk_nk_", "\\label{tab:nk_")
            if "\\caption{NeuroKit R-peaks." not in s:
                s = s.replace("\\caption{", "\\caption{NeuroKit R-peaks. ", 1)
        f.write_text(s)
        for i, ln in enumerate(s.split("\n"), 1):
            if "rodrigues2021" in ln:
                left.append(f"{f.name}:{i}: {ln.strip()[:200]}")
    return hits, left


def gated_mae_table(T, V):
    """Pooled gated MAE per pipeline, seed and lead (the T7 A / B definition): set A windows the gate keeps, noisy vs clean labels, own windows."""
    Fg = T.reg_frames(V, T.labels(), "gated", gated=True)
    rows = []
    for (pipe, s, L), f in Fg.items():
        q = f[f.y.notna() & f.p.notna()]
        rows.append(dict(pipeline=pipe, seed=s, lead=L, n=len(q), MAE=float((q.p - q.y).abs().mean())))
    return pd.DataFrame(rows)


def comparison(T):
    cur = pd.read_csv(RUNS / "step7" / "T5_alarms_per_seed.csv")
    nk = pd.read_csv(T.OUT / "T5_alarms_per_seed.csv")
    Vr = {c: pd.read_csv(S5.OUT / f"nk_values_{c}.csv.gz") for c in ("clean", "noisy42")}
    Vn = {c: pd.read_csv(V5 / f"nk_values_{c}.csv.gz") for c in ("clean", "noisy42")}
    Mr, Mn = gated_mae_table(T, Vr), gated_mae_table(T, Vn)
    Mr.to_csv(ROOT / "comparison_gated_mae_rodrigues2021.csv", index=False)
    Mn.to_csv(ROOT / "comparison_gated_mae_neurokit.csv", index=False)
    # check: the rodrigues2021 gated MAE here equals the current T7 A / B values
    t7 = pd.read_csv(RUNS / "step7" / "T7_paired_bootstrap.csv")
    chk = []
    for r in t7[t7.metric.str.startswith("dMAE")].itertuples():
        a, b = r.comparison.split(" - ")
        L = r.metric.split()[1]
        for pipe, v in ((a, r.value_a), (b, r.value_b)):
            got = Mr[(Mr.pipeline == pipe) & (Mr.lead == L)].MAE.mean()
            chk.append(np.isclose(got, v, rtol=0, atol=1e-12))
    rows = []
    for det, R, M in (("rodrigues2021", cur, Mr), ("NeuroKit", nk, Mn)):
        for pipe in SYSB:
            q = R[(R.pipeline == pipe) & (R.condition == "gated")]
            row = dict(detector=det, pipeline=pipe, F1=q.F1.mean(), F1_sd=q.F1.std(ddof=1) if len(q) > 1 else np.nan, FP=q.FP.mean(), FP_sd=q.FP.std(ddof=1) if len(q) > 1 else np.nan,
                       IoU=q.IoU_whole_record.mean(), IoU_sd=q.IoU_whole_record.std(ddof=1) if len(q) > 1 else np.nan, Se=q.sensitivity.mean(), Se_sd=q.sensitivity.std(ddof=1) if len(q) > 1 else np.nan,
                       PP=q.PPV_time.mean(), PP_sd=q.PPV_time.std(ddof=1) if len(q) > 1 else np.nan)
            for L in ("II", "V2"):
                m = M[(M.pipeline == pipe) & (M.lead == L)].MAE
                row[f"MAE_{L}"], row[f"MAE_{L}_sd"] = m.mean(), (m.std(ddof=1) if len(m) > 1 else np.nan)
            rows.append(row)
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "comparison_headline.csv", index=False)

    def f(r, k, d):
        return f"{r[k]:.{d}f}" + (f" ± {r[k + '_sd']:.{d}f}" if np.isfinite(r[k + "_sd"]) else "")
    o = ["## Comparison: rodrigues2021 vs NeuroKit R-peaks (gated, seed 42)", "",
         "rodrigues2021 = the final pipeline (`RESULTS_FINAL.md`, current outputs); NeuroKit = this analysis. Learned systems: same predictions, only the gate "
         "differs; Fiducial: delineation and gate both differ. Mean ± SD over S1–S3 for learned systems. Gated MAE (mV): set A windows the gate keeps, "
         "artifact predictions against baseline labels, excluded pairs left out, each system on its own windows (as T7). "
         f"Check: the rodrigues2021 gated MAE values here equal the current T7 A / B values ({sum(chk)} / {len(chk)}).", "",
         "| system | R-peaks | F1 | FP | IoU | duration Se | duration +P | MAE II | MAE V2 |", "|---|---|--:|--:|--:|--:|--:|--:|--:|"]
    for pipe in SYSB:
        for det in ("rodrigues2021", "NeuroKit"):
            r = D[(D.detector == det) & (D.pipeline == pipe)].iloc[0]
            nm = (REFB if det == "rodrigues2021" else NAMEB)[pipe]
            o.append(f"| {nm} | {det} | {f(r, 'F1', 3)} | {f(r, 'FP', 1)} | {f(r, 'IoU', 3)} | {f(r, 'Se', 3)} | {f(r, 'PP', 3)} | {f(r, 'MAE_II', 4)} | {f(r, 'MAE_V2', 4)} |")
    o += ["", "Ranking of systems (1 = best; F1, IoU, duration Se / +P: higher is better; FP, MAE: lower is better; ties share a rank on the shown precision):", "",
          "| metric | rodrigues2021 | NeuroKit |", "|---|---|---|"]
    for k, hi, d in (("F1", True, 3), ("FP", False, 1), ("IoU", True, 3), ("Se", True, 3), ("PP", True, 3), ("MAE_II", False, 4), ("MAE_V2", False, 4)):
        cells = []
        for det in ("rodrigues2021", "NeuroKit"):
            q = D[D.detector == det].assign(v=lambda x: x[k].round(d)).sort_values("v", ascending=not hi)
            nm = REFB if det == "rodrigues2021" else NAMEB
            cells.append(" > ".join(f"{nm[p]} ({v:.{d}f})" for p, v in zip(q.pipeline, q.v)))
        lab = {"Se": "duration Se", "PP": "duration +P", "MAE_II": "gated MAE II", "MAE_V2": "gated MAE V2"}.get(k, k)
        o.append(f"| {lab} | {cells[0]} | {cells[1]} |")
    return "\n".join(o) + "\n", all(chk)


def phaseB():
    for need in (V5 / "DONE_step5", ROOT / "DONE_phaseA"):
        if not need.exists():
            sys.exit(f"missing {need}")
    T, Rr, X, Ap, Dr = redirect()
    steps = []
    steps.append(("tier1 (T1, T5, T7)", b_tier1(T)))
    for t in ("T2", "T3", "T4", "T6"):
        steps.append((t, Rr.main(t)))
    steps.append(("T10 A1, A4b", b_t10(T, X)))
    steps.append(("appendix per_record", Ap.per_record()))
    steps.append(("appendix Fiducial loss", Ap.pr_loss()))
    for name, ok in steps:
        log("phaseB", name, "PASS" if ok else "FAIL")
    comp, comp_ok = comparison(T)
    X.upsert("comparison", comp)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rel_ok = Dr.relabel()
        Dr.relabel_md()
    rel = buf.getvalue()
    hits, left = postfix()
    (ROOT / "RELABEL_POSTFIX.txt").write_text(rel + "\n" + json.dumps(hits, indent=1) + "\n" + "\n".join(left) + "\n")
    steps += [("comparison check", comp_ok), ("relabel (tex)", rel_ok)]
    steps = [(n, bool(o)) for n, o in steps]  # numpy bools are not JSON-serialisable
    json.dump(dict(steps=steps, relabel=rel, gate_text=hits, rodrigues_left=left), open(ROOT / "PHASE_B.json", "w"), indent=1)
    ok = all(s[1] for s in steps)
    (ROOT / ("DONE_phaseB" if ok else "FAILED_phaseB")).write_text(time.strftime("%F %T") + "\n")
    return ok


if __name__ == "__main__":
    st = sys.argv[1]
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / "STOP").exists():
        sys.exit("STOP marker present (a control failed); remove it only after review")
    if st == "values":
        guarded(values, int(sys.argv[2]), sys.argv[3].split(","))
    elif st == "summarise":
        sys.exit(0 if guarded(summarise, sys.argv[2].split(",")) else 1)
    elif st == "phaseA":
        sys.exit(0 if guarded(phaseA) else 1)
    elif st == "phaseB":
        sys.exit(0 if guarded(phaseB) else 1)
    else:
        sys.exit(f"unknown stage {st}")
