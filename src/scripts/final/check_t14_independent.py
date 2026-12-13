#!/usr/bin/env python3
"""Independent check of T14 (fin_step7_t14.py, fin_step7_t14_sweep.py). Separate code: imports none of the final drivers, the scorer or the FSM module.

(1) Every number in every t14_* block of docs/RESULTS_FINAL.md: each Markdown table is parsed and every cell compared with a value recomputed here
    from the source CSVs. Where a second source exists the expectation is taken from it (cross-source): FP and FN counts from T5c, depth and near
    share from the per-episode T12 file instead of its summary, gate cross-tabs from the per-window T13 file, per-pair TP / FN / FP from the
    per-episode and per-alarm T11 files. Numbers: a printed value must equal the recomputed one within half a unit of its last printed digit;
    "a ± b" = mean ± SD (ddof 1) over the seeds; a single printed value for learned rows requires all seeds to agree.
(2) Every T14_*.tex table equals its Markdown table cell by cell (after undoing the LaTeX escapes); TeX files are ASCII; column counts match.
(3) Existing content unchanged: RESULTS_FINAL.md up to the first t14 block = HEAD; every tracked docs/thesis_tables/*.tex = HEAD; in the rebuilt
    all_thesis_tables.tex every old section is identical and the T14 tables come after them (paths given as arguments).
(4) Sweep: exported learned rows = T10_A4b_sweep.csv; 6 dB rows = gated T5 rows; Fiducial TP / FP / FN at all 46 thresholds re-scored with an own
    FSM and own episode matching (written for the T13 check, threshold made a parameter; self-test first: it reproduces the stored gated alarms);
    kept % recomputed from the T13 per-window file; figure-data copies byte-identical.
(5) Fault injection: each comparison above must fail on one corrupted value.
Usage: python check_t14_independent.py <old all_thesis_tables.tex> <rebuilt all_thesis_tables.tex>
T15 (2026-12-12): the t15_* blocks appended after the t14 blocks and the T15_*.tex tables are not T14 content and are ignored here (they are checked
by fin_step7_t15_promote.py); everything else is checked exactly as before."""
import hashlib
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = Path("/home/student/GIT/Tasks/final/runs")
OUT = RUNS / "step7_t14"
REPO = Path(__file__).resolve().parents[3]
MDF = REPO / "docs/RESULTS_FINAL.md"
TEXD = REPO / "docs/thesis_tables"
NM = {"NK-PR": "Fiducial", "L1": "Learned-1L (pretrained)", "L2": "Learned-2L (pretrained)", "L1supE2E": "Learned-1L (supervised-only)", "L2supE2E": "Learned-2L (supervised-only)"}
MAIN, REP = ["L1", "L2", "NK-PR"], ["NK-PR", "L1", "L2"]
LEADS = ["II", "V2"]
lines, fails = [], 0


def rep(ok, msg):
    global fails
    fails += not ok
    lines.append(("PASS  " if ok else "FAIL  ") + msg)
    print(lines[-1], flush=True)


def R(p):
    return pd.read_csv(RUNS / p, dtype={"seed": str})


def sd(p):
    return ["-"] if p == "NK-PR" else ["S1", "S2", "S3"]


def per_seed(df, p, col, **kw):
    q = df[df.pipeline == p]
    for k, v in kw.items():
        q = q[q[k] == v]
    q = q.set_index("seed")
    return np.array([q.loc[s, col] if s in q.index else np.nan for s in sd(p)], float)


# ---------------------------------------------------------------- cell comparison
NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def items(cell):
    t = list(NUM.finditer(cell))
    out, i = [], 0
    while i < len(t):
        v = float(t[i].group().replace(",", ""))
        dv = len(t[i].group().split(".")[1]) if "." in t[i].group() else 0
        if i + 1 < len(t) and "±" in cell[t[i].end():t[i + 1].start()]:
            s = float(t[i + 1].group().replace(",", ""))
            ds = len(t[i + 1].group().split(".")[1]) if "." in t[i + 1].group() else 0
            out.append((v, dv, s, ds))
            i += 2
        else:
            out.append((v, dv, None, None))
            i += 1
    return out


def tol(d):
    return 0.5 * 10 ** (-d) + 1e-9


def cell_ok(text, exp):
    if isinstance(exp, str):
        return text == exp
    got = items(text)
    if len(got) != len(exp):
        return False
    for (v, dv, s, ds), e in zip(got, exp):
        if isinstance(e, np.ndarray):
            if not np.isfinite(e).all():
                return False
            if s is None:
                if not (np.all(e == e[0]) and abs(v - e[0]) <= tol(dv)):
                    return False
            elif not (len(e) > 1 and abs(v - e.mean()) <= tol(dv) and abs(s - e.std(ddof=1)) <= tol(ds)):
                return False
        else:
            if s is not None or abs(v - float(e)) > tol(dv):
                return False
    return True


def A(x):
    return np.asarray(x, float)


def md_tables(block):
    tabs, cur = [], []
    for ln in block.split("\n"):
        if ln.startswith("|"):
            cur.append(ln)
        elif cur:
            tabs.append(cur)
            cur = []
    if cur:
        tabs.append(cur)
    parse = lambda ln: [c.strip().replace("\x00", "|") for c in ln.replace("\\|", "\x00").strip().strip("|").split("|")]
    return [(parse(t[0]), [parse(x) for x in t[2:]]) for t in tabs]


def cmp_table(tag, i, rows, exp, label):
    ok = len(rows) == len(exp)
    bad = []
    for k, (r, e) in enumerate(zip(rows, exp)):
        if len(r) != len(e):
            ok = False
            bad.append((k, "cell count"))
            continue
        for j, (c, x) in enumerate(zip(r, e)):
            if not cell_ok(c, x):
                ok = False
                bad.append((k, j, c))
    ncell = sum(len(e) for e in exp)
    nnum = sum(len(x) for e in exp for x in e if not isinstance(x, str))
    return ok, f"{tag} table {i} ({label}): {len(rows)} rows, {ncell} cells, {nnum} numbers vs recomputed{'' if ok else ' MISMATCH ' + str(bad[:3])}"


# ---------------------------------------------------------------- sources
T1, T5, T5c, T4 = R("step7/T1_regression_per_seed.csv"), R("step7/T5_alarms_per_seed.csv"), R("step7_t5c/T5c_alarms_per_lead_per_seed.csv"), R("step7_rest/T4_noise_per_seed.csv")
A4b = R("step7_t10/T10_A4b_sweep.csv")
Pc, Nr, Ep, Fp, Tp = (R(f"step7_t11/{f}.csv") for f in ("part1_crossing_all", "part1_near_all", "part2a_episodes_all", "part2b_fp_alarms_all", "part2c_tp_alarms_all"))
Af, Bp, Ci, D1e, D2, D3, D3L = (R(f"step7_t12/{f}.csv") for f in ("partA_fit_all", "partB_per_pair_all", "partC_inside_outside_all", "partD1_episodes_all",
                                                                  "partD2_fn_per_pair_all", "partD3_fp_per_pair_all", "partD3_fp_longer_3600s"))
W = pd.read_csv(RUNS / "step7_t13/partA_windows.csv.gz")
G4, GB, GC = R("step7_t13/partA4_per_pair.csv"), R("step7_t13/partB_error_2x2_all.csv"), R("step7_t13/partC_alarms_all.csv")
FS = R("step7_t14/T14_fiducial_sweep.csv")
Pc, Ep, Fp, Tp, Ci = Pc[Pc.condition == "clean"], Ep[Ep.condition == "clean"], Fp[Fp.condition == "clean"], Tp[Tp.condition == "clean"], Ci[Ci.condition == "clean"]
CR = {"≤ -0.1 mV · 1 min": "≤ −0.1 mV · 1 min", "≥ 0.1 mV · 10 min": "≥ +0.1 mV · 10 min", "≥ 0.2 mV · 1 min": "≥ +0.2 mV · 1 min"}


def fp_pair(p, s, rec, L):
    g = Fp[(Fp.pipeline == p) & (Fp.seed == s) & (Fp.record == rec) & (Fp.lead == L)]
    return len(g), g.duration_s.sum()


# ---------------------------------------------------------------- expectations, one function per block
def e_accuracy():
    ex = []
    for L in LEADS:
        for p in MAIN:
            f = lambda c: per_seed(T1, p, c, lead=L)
            ex.append([L, NM[p], f("coverage_pct"), f("n"), f("MAE"), f("RMSE"), f("bias"), f("slope"), per_seed(Af, p, "intercept", lead=L), f("r")])
    return [ex]


def e_artifact(t4=None):
    t4 = T4 if t4 is None else t4
    ex = []
    for L in LEADS:
        for p in MAIN:
            g = lambda gate, c: per_seed(t4, p, c, lead=L, gate=gate, scope="all")
            ex.append([L, NM[p], g("ungated", "MAE"), g("ungated", "n"), g("gated", "MAE"), g("gated", "n")])
    return [ex]


def e_inside():
    ex = []
    for L in LEADS:
        for p in MAIN:
            g = lambda reg, c: per_seed(Ci, p, c, lead=L, region=reg)
            ex.append([L, NM[p]] + [g(reg, c) for reg in ("inside", "outside") for c in ("n", "MAE", "bias", "shrink")])
    return [ex]


NT = [("II", "le-0.1", "lead II, ≤ −0.1 mV"), ("V2", "ge0.1", "lead V2, ≥ +0.1 mV")]


def e_near():
    a, b = [], []
    for L, th, lab in NT:
        for side, sn in (("L", "past"), ("notL", "not past")):
            for lo, bn in ((0.0, "0–0.025"), (0.025, "0.025–0.05"), (0.05, "≥ 0.05")):
                q = Nr[(Nr.condition == "clean") & (Nr.lead == L) & (Nr.threshold == th) & (Nr.side == side) & np.isclose(Nr.bin_lo, lo)]
                w = lambda p: A([100 * r.wrong / r.n for r in q[q.pipeline == p].sort_values("seed").itertuples()])
                a.append([lab, sn, bn, A(q[q.pipeline.isin(["L1", "L2"])].n), A(q[q.pipeline == "NK-PR"].n), w("L1"), w("L2"), w("NK-PR")])
        for p in MAIN:
            q = Pc[(Pc.lead == L) & (Pc.threshold == th) & (Pc.region == "all") & (Pc.pipeline == p)].sort_values("seed")
            b.append([lab, NM[p], A(q.n_value), A(q.n_L), A(100 * q.missed / q.n_L), A(100 * q.false / (q.n_value - q.n_L)),
                      [A(q.n_L_no_value)] if p == "NK-PR" else "–"])
    return [a, b]


DOM = {"II": "≤ -0.1 mV · 1 min", "V2": "≥ 0.1 mV · 10 min"}


def e_tpfn():
    ex = []
    for L in LEADS:
        for p in MAIN:
            tp = A([per_seed(T5c, p, "TP", lead=L, condition="clean")]).ravel()
            fn = A([per_seed(T5c, p, "FN", lead=L, condition="clean")]).ravel()
            lr, per, ctp, cfn, dtp, dfn, ntp, nfn = [], [], [], [], [], [], [], []
            for s in sd(p):
                e = Ep[(Ep.pipeline == p) & (Ep.seed == s) & (Ep.lead == L)]
                f = e[e.outcome == "FN"]
                lr.append(int(f.label_reaches.sum()))
                per.append(np.median(f.est_persist_s))
                d = D1e[(D1e.condition == "clean") & (D1e.pipeline == p) & (D1e.seed == s) & (D1e.lead == L) & (D1e.criterion == DOM[L])]
                ctp.append((d.outcome == "TP").sum()); cfn.append((d.outcome == "FN").sum())
                dtp.append(np.nanmedian(d[d.outcome == "TP"].median_past)); dfn.append(np.nanmedian(d[d.outcome == "FN"].median_past))
                ntp.append(np.nanmedian(d[d.outcome == "TP"].near_share)); nfn.append(np.nanmedian(d[d.outcome == "FN"].near_share))
            ex.append([L, NM[p], [tp], [fn], [A(lr)], [A(per)], [A(ctp), A(cfn)], [A(dtp)], [A(dfn)], [A(ntp)], [A(nfn)]])
    return [[[x if isinstance(x, (str, list)) else [x] for x in r] for r in ex], e_fn_persist()]


# Table 6 check (2026-12-03): estimate persistence in FN episodes, recomputed from the raw inputs (not from the T11 episode file):
# gold standard gs_per_beat.csv; outcome = own overlap test against the stored tier-1 baseline alarm files (as check_t13_independent.py);
# estimates = step-6 baseline predictions (learned) and step-5 baseline NKPR values (Fiducial); own run code.
CRIT_OWN = {"≤ -0.1 mV · 1 min": (lambda v: v <= -0.10, 60.0), "≥ 0.1 mV · 10 min": (lambda v: v >= 0.10, 600.0), "≥ 0.2 mV · 1 min": (lambda v: v >= 0.20, 60.0)}
MODE = {"L1": {"II": "lead_II", "V2": "lead_V2"}, "L2": {"II": "two_lead", "V2": "two_lead"}}
FN_OWN = []


def own_estimates(p, s, L):
    if p == "NK-PR":
        v = pd.read_csv(RUNS / "step5/nk_values_clean.csv.gz", usecols=["record", "lead", "k", "nk_window", "NKPR"])
        v = v[(v.lead == L) & v.nk_window]
        return {r: (g.k.to_numpy(int), g.NKPR.to_numpy(float)) for r, g in v.groupby("record")}
    f = pd.read_csv(RUNS / f"step6/predictions_clean/FIN_{p}_{MODE[p][L]}_{s}__grid.csv.gz", usecols=["record", "anchor_samp", f"pred_{L}_mV"])
    f["k"] = (f.anchor_samp - 2499) // 2500
    return {r: (g.k.to_numpy(int), g[f"pred_{L}_mV"].to_numpy(float)) for r, g in f.groupby("record")}


def own_run(ok, val):
    best = cur = 0
    for o, v in zip(ok, val):
        if v:
            cur = cur + 1 if o else 0
            best = max(best, cur)
    return 10.0 * (best - 1) if best else 0.0


def e_fn_persist():
    gsd = pd.read_csv("/home/student/GIT/transfer_bundle/gs_per_beat.csv")
    rows = []
    for L in LEADS:
        g = gsd[(gsd.lead_paper == L) & gsd.record.isin(set(Ep.record))]
        for p in ["NK-PR", "L1", "L2"]:
            for s in sd(p):
                al = pd.read_csv(RUNS / "step7/alarms" / ("NK-PR_clean.csv" if p == "NK-PR" else f"{p}_{s}_clean.csv"))
                al = al[al.lead_paper == L]
                est = own_estimates(p, s, L)
                runs, nfn = {c: [] for c in CRIT_OWN}, 0
                for e in g.itertuples():
                    a = al[al.record == e.record]
                    if ((np.minimum(a.end_actual_s, e.end_actual_s) - np.maximum(a.onset_actual_s, e.onset_actual_s)) > 0).any():
                        continue
                    nfn += 1
                    k, v = est.get(e.record, (np.array([], int), np.array([])))
                    c = 10.0 * k + 5.0
                    m = (c >= e.onset_breach_s) & (c <= e.end_actual_s)
                    vv = v[m]
                    fin = np.isfinite(vv)
                    with np.errstate(invalid="ignore"):
                        run = own_run(CRIT_OWN[e.criterion][0](vv), fin)
                    runs[e.criterion].append(run)
                    FN_OWN.append((L, p, s, e.record, e.criterion, e.onset_breach_s, run, CRIT_OWN[e.criterion][1]))
                allr = [x for c in runs for x in runs[c]]
                meet = sum(x >= CRIT_OWN[c][1] for c in runs for x in runs[c])
                rows.append([L, NM[p], "–" if s == "-" else s, [float(nfn)], [float(meet)], [max(allr)]] +
                            [[max(runs[c]), float(len(runs[c]))] if runs[c] else [0.0] for c in CRIT_OWN])
    return rows


def e_fp():
    t0, t1, t2, t3 = [], [], [], []
    for L in LEADS:
        for p in MAIN:
            med = A([np.median(Fp[(Fp.pipeline == p) & (Fp.seed == s) & (Fp.lead == L)].share_label_meets) for s in sd(p)])
            t0.append([L, NM[p], [per_seed(T5c, p, "FP", lead=L, condition="clean")], [med]])
    for p in MAIN:
        z = [fp_pair(p, s, "s20061", "V2") for s in sd(p)]
        t1.append([NM[p], [A([a for a, _ in z])], [A([b for _, b in z])]])
    for L in LEADS:
        for p in MAIN:
            q = Pc[(Pc.lead == L) & (Pc.threshold == "ge0.2") & (Pc.region == "all") & (Pc.pipeline == p)].sort_values("seed")
            t2.append([L, NM[p], [A(q.n_L)], [A(100 * q.missed / q.n_L)], [A(q.n_L_no_value)] if p == "NK-PR" else "–"])
    for L in LEADS:
        ne = len(Ep[(Ep.pipeline == "NK-PR") & (Ep.lead == L) & (Ep.criterion == "≥ 0.2 mV · 1 min")])
        for p in MAIN:
            z = Tp[(Tp.pipeline == p) & (Tp.lead == L) & (Tp.gs_criterion == "≥ 0.2 mV · 1 min")]
            det = [float(len(Ep[(Ep.pipeline == p) & (Ep.seed == s) & (Ep.lead == L) & (Ep.criterion == "≥ 0.2 mV · 1 min") & (Ep.outcome == "TP")])) for s in sd(p)]
            t3.append([L, [float(ne)], NM[p], det, ", ".join(CR[c] for c in sorted(z.alarm_criterion.unique())) if len(z) else "–",
                       [round(z.onset_delay_s.min()), round(z.onset_delay_s.max())] if len(z) else "–"])
    return [t0, t1, t2, t3]


def e_text():
    t0, t1, t2 = [], [], []
    for p in ["L1", "L1supE2E", "L2", "L2supE2E"]:
        q = Pc[(Pc.lead == "II") & (Pc.threshold == "le-0.1") & (Pc.region == "all") & (Pc.pipeline == p)].sort_values("seed")
        t0.append([NM[p], [A(100 * q.missed / q.n_L)], [per_seed(T5c, p, "FN", lead="II", condition="clean") if p in ("L1", "L2") else
                                                          A([(Ep[(Ep.pipeline == p) & (Ep.seed == s) & (Ep.lead == "II")].outcome == "FN").sum() for s in sd(p)])]])
    ref = Bp[(Bp.pipeline == "L1") & (Bp.seed == "S1")]
    for L in LEADS:
        r = ref[ref.lead == L].sort_values("n_ref_ge020", ascending=False)
        tot = r.n_ref_ge020.sum()
        for x in r.head(3).itertuples():
            t1.append([L, x.record, [float(x.n_ref_ge020)], [100 * x.n_ref_ge020 / tot]])
        h = r.head(3).n_ref_ge020.sum()
        t1.append([L, "top 3 together", [float(h), float(tot)], [100 * h / tot]])
    for rec, L in (("s20221", "II"), ("s20141", "V2")):
        for p in MAIN:
            e = Ep[(Ep.pipeline == p) & (Ep.record == rec) & (Ep.lead == L)]
            tp = [float((e[e.seed == s].outcome == "TP").sum()) for s in sd(p)]
            fn = [float((e[e.seed == s].outcome == "FN").sum()) for s in sd(p)]
            t2.append([f"{rec} {L}", [float(len(e[e.seed == sd(p)[0]]))], NM[p], tp, fn])
    return [t0, t1, t2]


def e_gating():
    t = []
    a = []
    for L in LEADS:
        w = W[W.lead == L]
        n = len(w)
        c = {b: (w.burst == b).sum() for b in ("full", "partial", "none")}
        a.append([L, [float(n)]] + [[float(c[b]), 100 * c[b] / n] for b in ("full", "partial", "none")])
    t.append(a)
    b = []
    for L in LEADS:
        w = W[W.lead == L]
        for bo in ("full", "partial", "none", "all"):
            q = w if bo == "all" else w[w.burst == bo]
            k = q.art_kept.sum()
            b.append([L, bo, [float(len(q))], [float(k)], [float(len(q) - k)], [100 * (len(q) - k) / len(q)]])
    t.append(b)
    c = []
    for L in LEADS:
        w = W[W.lead == L]
        for bo in ("all", "full", "partial", "none"):
            q = w if bo == "all" else w[w.burst == bo]
            bk, ak = q.base_kept.astype(bool), q.art_kept.astype(bool)
            cells = [float((bk & ak).sum()), float((bk & ~ak).sum()), float((~bk & ak).sum()), float((~bk & ~ak).sum())]
            c.append([L, bo, [float(len(q))]] + [[x] for x in cells] + [[float((~bk).sum()), 100 * (~bk).sum() / len(q)]])
    t.append(c)
    d = []
    for (L, rec), w in sorted(W.groupby(["lead", "record"])):
        g = G4[(G4.lead == L) & (G4.record == rec)].iloc[0]
        nb = (~w.base_kept.astype(bool)).sum()
        na = (~w.art_kept.astype(bool)).sum()
        d.append([L, rec, [float(len(w))], [float(nb)], [100 * nb / len(w)], [float(w.sqi_grid_base.isna().sum())], [float(na)], [100 * na / len(w)]])
        assert g.windows == len(w)
    t.append(d)
    order = [("baseline", "ungated"), ("baseline", "gated (baseline gate)"), ("artifact", "ungated"), ("artifact", "gated"),
             ("artifact", "ungated, burst full"), ("artifact", "ungated, burst partial"), ("artifact", "ungated, burst none"),
             ("baseline", "on artifact-gate-kept windows (supplementary)")]
    f = []
    for L in LEADS:
        for p in REP:
            for sig, cond in order:
                g = lambda c: per_seed(GB, p, c, lead=L, signal=sig, condition=cond)
                f.append([L, NM[p], sig, cond, [g("windows")], [g("n")], [g("MAE")], [g("bias")], [g("RMSE")]])
    t.append(f)
    CN = {"clean": "baseline", "noisy": "artifact", "gated": "gated", "basegated": "baseline gated (supplementary)"}
    mets = ["TP", "FP", "FN", "Ignored", "precision", "recall", "F1", "dur_Se", "dur_PP", "IoU"]
    g = []
    for p in ["NK-PR", "L1", "L2", "L1supE2E", "L2supE2E"]:
        for cnd in ("clean", "noisy", "gated", "basegated"):
            g.append([NM[p], CN[cnd]] + [[per_seed(GC, p, m, condition=cnd, scope="union")] for m in mets])
    t.append(g)
    h = []
    for L in LEADS:
        for p in REP:
            for cnd in ("clean", "noisy", "gated", "basegated"):
                h.append([L, NM[p], CN[cnd]] + [[per_seed(GC, p, m, condition=cnd, scope=L)] for m in mets])
    t.append(h)
    return t


def e_records():
    t = []
    ref = Bp[(Bp.pipeline == "L1") & (Bp.seed == "S1")].sort_values(["lead", "record"])
    tot = {L: ref[ref.lead == L].n_ref_ge020.sum() for L in LEADS}
    fid = Bp[Bp.pipeline == "NK-PR"].set_index(["record", "lead"])
    t.append([[r.lead, r.record, [float(r.n_labelled)], [r.ref_abs_median], [r.ref_abs_p95], [r.ref_abs_max], [float(r.n_ref_ge010)], [float(r.n_ref_ge020)],
               [100 * r.n_ref_ge020 / tot[r.lead]], [float(r.gs_episodes)], [fid.loc[(r.record, r.lead)].coverage_pct]] for r in ref.itertuples()])
    for cols in (("MAE", "bias"), ("slope", "r")):
        t.append([[r.lead, r.record, [r.ref_sd]] + [[per_seed(Bp, p, c, record=r.record, lead=r.lead)] for p in REP for c in cols] for r in ref.itertuples()])
    rows = []
    for r in ref.itertuples():
        cells = []
        for p in REP:
            e = Ep[(Ep.pipeline == p) & (Ep.record == r.record) & (Ep.lead == r.lead)]
            cells += [[A([(e[e.seed == s].outcome == o).sum() for s in sd(p)])] for o in ("TP", "FN")] + [[A([fp_pair(p, s, r.record, r.lead)[0] for s in sd(p)])]]
            cells = cells[:-3] + [cells[-3], cells[-2], cells[-1]]
        rows.append([r.lead, r.record, [float(len(Ep[(Ep.pipeline == "NK-PR") & (Ep.record == r.record) & (Ep.lead == r.lead)]))]] + cells)
    t.append(rows)
    rows = []
    for r in ref[ref.gs_episodes > 0].itertuples():
        cells = []
        for p in REP:
            fn = [float((Ep[(Ep.pipeline == p) & (Ep.seed == s) & (Ep.record == r.record) & (Ep.lead == r.lead)].outcome == "FN").sum()) for s in sd(p)]
            cells.append(fn if p == "NK-PR" else fn + [float(np.mean(fn))])
        rows.append([r.lead, r.record, [float(r.gs_episodes)]] + cells)
    t.append(rows)
    rows = []
    for r in ref.itertuples():
        z = {p: [fp_pair(p, s, r.record, r.lead) for s in sd(p)] for p in REP}
        if sum(a for p in REP for a, _ in z[p]):
            rows.append([r.lead, r.record] + [x for p in REP for x in ([A([a for a, _ in z[p]])], [A([b for _, b in z[p]])])])
    t.append(rows)
    L3 = Fp[(Fp.duration_s > 3600) & Fp.pipeline.isin(REP)].copy()  # main pipelines (T12 covers these three)
    k = D3L[D3L.condition == "clean"].set_index(["record", "lead", "pipeline", "seed", "onset_s"])
    rows = []
    for r in L3.sort_values(["lead", "record", "pipeline", "seed", "onset_actual_s"]).itertuples():
        m = k.loc[(r.record, r.lead, r.pipeline, r.seed, r.onset_actual_s)]
        rows.append([r.lead, r.record, NM[r.pipeline], "–" if r.seed == "-" else r.seed, CR[r.criterion], [round(r.onset_actual_s)], [round(r.duration_s)],
                     [m.mean_label], [m.mean_est]])
    rep(len(L3) == (D3L.condition == "clean").sum(), f"T12h long FP list: {len(L3)} clean FP alarms > 3,600 s in part2b = rows of partD3_fp_longer_3600s.csv")
    t.append(rows)
    return t


def norm_exp(t):
    """allow plain arrays / floats as a cell: wrap into the list-of-items form."""
    out = []
    for r in t:
        rr = []
        for x in r:
            if isinstance(x, str) or isinstance(x, list):
                rr.append(x)
            else:
                rr.append([x])
        out.append(rr)
    return out


# ---------------------------------------------------------------- (1) MD blocks
md = MDF.read_text().split("\n\n<!-- t15_", 1)[0].rstrip("\n") + "\n"  # T15 blocks (appended after the t14 blocks) ignored
blocks = dict(re.findall(r"<!-- (t14_\w+) -->\n(.*?)<!-- /\1 -->", md, flags=re.S))
rep(sorted(blocks) == sorted(["t14_accuracy", "t14_artifact_mae", "t14_inside_outside", "t14_near_threshold", "t14_tp_fn", "t14_fp", "t14_text",
                              "t14_appendix_gating", "t14_appendix_records"]), f"9 t14 blocks present: {sorted(blocks)}")
EXP = {"t14_accuracy": e_accuracy, "t14_artifact_mae": e_artifact, "t14_inside_outside": e_inside, "t14_near_threshold": e_near, "t14_tp_fn": e_tpfn,
       "t14_fp": e_fp, "t14_text": e_text, "t14_appendix_gating": e_gating, "t14_appendix_records": e_records}
MDT = {}
total_num = 0
for tag, fn in EXP.items():
    tabs = md_tables(blocks[tag])
    exps = [norm_exp(e) for e in fn()]
    rep(len(tabs) == len(exps), f"{tag}: {len(tabs)} Markdown tables, {len(exps)} expected")
    for i, ((hdr, rows), e) in enumerate(zip(tabs, exps)):
        ok, msg = cmp_table(tag, i, rows, e, hdr[2] if len(hdr) > 2 else hdr[0])
        total_num += sum(len(x) for r in e for x in r if not isinstance(x, str))
        rep(ok, msg)
        MDT[(tag, i)] = (hdr, rows)

# Table 6 check, per episode: own runs from the raw inputs = est_persist_s of the T11 episode file for every FN episode
o = pd.DataFrame(FN_OWN, columns=["lead", "pipeline", "seed", "record", "criterion", "onset_breach_s", "run_own", "need"])
q = Ep[(Ep.outcome == "FN") & Ep.pipeline.isin(["NK-PR", "L1", "L2"])].merge(o, on=["lead", "pipeline", "seed", "record", "criterion", "onset_breach_s"], how="outer", indicator=True)
rep((q._merge == "both").all() and np.allclose(q.run_own, q.est_persist_s, rtol=0, atol=1e-9) and not (o.run_own >= o.need).any(),
    f"Table 6 check: {len(o)} FN episode-runs (all groups) recomputed from step-6 / step-5 baseline values and own matching on the stored alarms "
    f"= the T11 episode file's FN set and est_persist_s, episode by episode; none reaches its duration (max run/required {(o.run_own / o.need).max():.3f})")

# text lines outside the tables
b = blocks["t14_artifact_mae"]
for L in LEADS:
    for p in MAIN:
        m = re.search(rf"{L} {re.escape(NM[p])} ([\d.]+)(?: ± ([\d.]+))? mV \(n ([\d,]+)\)", b)
        e = per_seed(T4, p, "MAE", lead=L, gate="ungated", scope="burst")
        n = per_seed(T4, p, "n", lead=L, gate="ungated", scope="burst")
        ok = m is not None and cell_ok(m.group(0).split(f"{NM[p]} ")[1].split(" mV")[0], [e]) and float(m.group(3).replace(",", "")) == n[0] and np.all(n == n[0])
        rep(ok, f"t14_artifact_mae text: burst-full MAE and n, {L} {NM[p]} = T4 (ungated, burst)")
for L in LEADS:
    w = W[W.lead == L]
    bk, ak = w.base_kept.astype(bool), w.art_kept.astype(bool)
    nb, na, both = (~bk).sum(), (~ak).sum(), (~bk & ~ak).sum()
    ok1 = f"lead {L} {nb:,} windows" in b
    m = re.search(rf"lead {L} ([\d,]+) of ([\d,]+) \(([\d.]+) %\)", b)
    ok2 = m is not None and int(m.group(1).replace(",", "")) == both and int(m.group(2).replace(",", "")) == na and abs(float(m.group(3)) - 100 * both / na) <= tol(1)
    rep(ok1 and ok2, f"t14_artifact_mae text: lead {L} baseline-gate rejections {nb:,}; artifact-gate rejections also baseline-rejected {both:,} of {na:,} "
                     f"({100 * both / na:.1f} %), from the per-window T13 file")
z = Tp[(Tp.pipeline == "NK-PR") & (Tp.lead == "V2")]
m = re.search(r"Detected V2 episodes: (\d+); median onset delay \(alarm onset − episode onset\) ([-+][\d,]+) s; median offset difference \(alarm end − episode end\) ([-+][\d,]+) s", blocks["t14_text"])
ok = m is not None and int(m.group(1)) == len(z) == T5c[(T5c.pipeline == "NK-PR") & (T5c.lead == "V2") & (T5c.condition == "clean")].TP.iloc[0] and \
    abs(float(m.group(2).replace(",", "")) - np.median(z.onset_delay_s)) <= 0.5 and abs(float(m.group(3).replace(",", "")) - np.median(z.offset_diff_s)) <= 0.5
rep(ok, "t14_text: Fiducial V2 detected episodes (= T5c TP), median onset delay and median offset difference")
rep(True, f"numbers compared in Markdown tables: {total_num}")

# explicit cross-checks asked for
ok = all(np.array_equal(per_seed(T1, p, c, lead=L), per_seed(Af, p, c, lead=L)) or np.allclose(per_seed(T1, p, c, lead=L), per_seed(Af, p, c, lead=L), rtol=0, atol=1e-12)
         for L in LEADS for p in MAIN for c in ("slope", "r", "n"))
rep(ok, "t14_accuracy: T12a slope, r and n = T1 for every pipeline, lead and seed (slope and r shown are T1's; intercept is T12a's)")
ok = all(np.array_equal(per_seed(Ci, p, "n", lead=L, region="inside") + per_seed(Ci, p, "n", lead=L, region="outside"), per_seed(T1, p, "n", lead=L)) for L in LEADS for p in MAIN)
rep(ok, "t14_inside_outside: inside n + outside n = T1 n, every pipeline, lead and seed")
ok = all(np.all(per_seed(T5c, p, "TP", lead=L, condition="clean") + per_seed(T5c, p, "FN", lead=L, condition="clean") == {"II": 69, "V2": 32}[L])
         and all(len(Ep[(Ep.pipeline == p) & (Ep.seed == s) & (Ep.lead == L)]) == {"II": 69, "V2": 32}[L] for s in sd(p)) for L in LEADS for p in MAIN)
rep(ok, "t14_tp_fn: TP + FN = 69 (II) / 32 (V2) in T5c and in the T11 episode file, every pipeline and seed")

# ---------------------------------------------------------------- (2) TeX = Markdown
TEXMAP = {"T14_1_accuracy_baseline": [("t14_accuracy", 0)], "T14_2_artifact_mae": [("t14_artifact_mae", 0)], "T14_3_inside_outside": [("t14_inside_outside", 0)],
          "T14_4_near_threshold": [("t14_near_threshold", 0), ("t14_near_threshold", 1)], "T14_5_tp_fn": [("t14_tp_fn", 0)]}
for i, n in enumerate(["8a_appx_gating_burst", "8b_appx_gating_burst_artgate", "8c_appx_gating_base_artgate", "8d_appx_gating_per_pair", "8f_appx_gating_mae",
                       "8g_appx_gating_alarms", "8h_appx_gating_alarms_per_lead"]):
    TEXMAP["T14_" + n] = [("t14_appendix_gating", i)]
for i, n in enumerate(["9b_appx_records_reference", "9c1_appx_records_error", "9c2_appx_records_fit", "9d_appx_records_alarms", "9g_appx_records_fn",
                       "9h1_appx_records_fp", "9h2_appx_records_fp_long"]):
    TEXMAP["T14_" + n] = [("t14_appendix_records", i)]
rep(sorted(p.stem for p in TEXD.glob("T14_*.tex")) == sorted(TEXMAP), f"{len(TEXMAP)} T14_*.tex files, no other")


def untex(c):
    for a, b2 in (("{,}", ","), ("$\\pm$", "±"), ("$\\leq$", "≤"), ("$\\geq$", "≥"), ("$-$", "-"), ("$\\cdot$", "·"), ("$\\times$", "×"), ("$|$", "|"),
                  ("\\%", "%"), ("\\_", "_"), ("--", "–")):
        c = c.replace(a, b2)
    return c.replace("$", "").strip()


def tex_tables(text):
    out = []
    for m in re.finditer(r"\\begin\{tabular\}\{(\w+)\}\n\\toprule\n(.*?)\n\\midrule\n(.*?)\n\\bottomrule", text, flags=re.S):
        rows = [r for r in m.group(3).split("\n") if r != "\\midrule"]
        out.append((m.group(1), [untex(c) for c in m.group(2).rstrip(" \\").split(" & ")], [[untex(c) for c in r[:-3].split(" & ")] for r in rows]))
    return out


def tex_vs_md(tt, hdr, rows):
    spec, th, tr = tt
    mdn = lambda c: c.replace("−", "-")
    ok = len(spec) == len(hdr) == len(th) and [h.lower() for h in th] == [mdn(h).lower() for h in hdr] and len(tr) == len(rows)
    for k, (a, b2) in enumerate(zip(tr, rows)):
        if len(a) != len(b2):
            return False
        for j, (x, y) in enumerate(zip(a, b2)):
            if x == "":
                if not (k > 0 and all(a[i] == "" for i in range(j)) and mdn(y) == mdn(rows[k - 1][j])):
                    return False
            elif x != mdn(y):
                return False
    return ok


for name, refs in TEXMAP.items():
    raw = (TEXD / f"{name}.tex").read_text()
    tts = tex_tables(raw)
    ok = len(tts) == len(refs) and all(tex_vs_md(tt, *MDT[r]) for tt, r in zip(tts, refs))
    ok &= raw.isascii() and raw.startswith(f"% {name}: generated ") and "\\label{tab:" in raw and "\\par\\smallskip\\footnotesize" in raw
    rep(ok, f"{name}.tex: {sum(len(t[2]) for t in tts)} rows, every cell = the Markdown table (blank = repeated group label); ASCII; booktabs + footnote format")

# ---------------------------------------------------------------- (3) existing content unchanged
BASE = "204270e"  # the last commit before T14 (T13)
gshow = lambda rev, f: subprocess.run(["git", "-C", str(REPO), "show", f"{rev}:{f}"], capture_output=True, check=True).stdout
head = gshow(BASE, "docs/RESULTS_FINAL.md").decode()
pre, post = md.split("<!-- t14_accuracy -->", 1)
rep(pre.rstrip("\n") == head.rstrip("\n"), f"RESULTS_FINAL.md: everything before the first t14 block is byte-identical to {BASE} (before T14; 12 existing blocks included)")
hb = dict(re.findall(r"<!-- (t14_\w+) -->\n(.*?)<!-- /\1 -->", gshow("HEAD", "docs/RESULTS_FINAL.md").decode(), flags=re.S))
ok = all(blocks[k] == v for k, v in hb.items() if k != "t14_tp_fn") and len(hb) == 9
ok &= blocks["t14_tp_fn"] == hb["t14_tp_fn"] or (blocks["t14_tp_fn"].startswith(hb["t14_tp_fn"].rstrip("\n")) and
                                                  blocks["t14_tp_fn"][len(hb["t14_tp_fn"].rstrip("\n")):].lstrip("\n").startswith("### Note: estimate persistence in missed episodes"))
rep(ok, "RESULTS_FINAL.md: the t14 blocks equal HEAD's, except that t14_tp_fn may only have the FN-persistence note appended")
rest = re.sub(r"<!-- (t14_\w+) -->\n.*?<!-- /\1 -->", "", "<!-- t14_accuracy -->" + post, flags=re.S)
rep(rest.strip() == "", "RESULTS_FINAL.md: after that only t14 blocks")
tracked = subprocess.run(["git", "-C", str(REPO), "ls-tree", "--name-only", BASE, "docs/thesis_tables/"], capture_output=True, text=True, check=True).stdout.split()
same = [gshow(BASE, f) == (REPO / f).read_bytes() for f in tracked]
rep(all(same) and len(tracked) == 19, f"docs/thesis_tables: all {len(tracked)} tables of {BASE} (before T14) byte-identical")
t14t = [f"docs/thesis_tables/{k}.tex" for k in TEXMAP]
hd = [f for f in subprocess.run(["git", "-C", str(REPO), "ls-tree", "--name-only", "HEAD", "docs/thesis_tables/"], capture_output=True, text=True, check=True).stdout.split()
      if not Path(f).name.startswith("T15_")]  # T15 tables ignored
rep(set(hd) == set(tracked) | set(t14t) and all(gshow("HEAD", f) == (REPO / f).read_bytes() for f in t14t), "docs/thesis_tables: the 19 T14 tables byte-identical to HEAD, no other table")
if len(sys.argv) == 3:
    sec = lambda t: dict(re.findall(r"^% ===== (\S+) =====\n(.*?)(?=^% ===== |\Z)", t, flags=re.S | re.M))
    old, new = Path(sys.argv[1]).read_text(), Path(sys.argv[2]).read_text()
    so, sn = sec(old), sec(new)
    order_new = re.findall(r"^% ===== (\S+) =====", new, flags=re.M)
    ok = all(sn.get(k) == v for k, v in so.items()) and order_new[:len(so)] == re.findall(r"^% ===== (\S+) =====", old, flags=re.M) and \
        order_new[len(so):len(so) + len(TEXMAP)] == sorted(f"{k}.tex" for k in TEXMAP) and all(x.startswith("T15_") for x in order_new[len(so) + len(TEXMAP):]) and all(sn[f"{k}.tex"] == (TEXD / f"{k}.tex").read_text() + "\n" for k in TEXMAP)
    rep(ok, f"all_thesis_tables.tex: the {len(so)} old sections byte-identical and in the old order; the {len(TEXMAP)} T14 tables appended after them, each = its file")
else:
    rep(False, "all_thesis_tables.tex: old / rebuilt paths not given")

# ---------------------------------------------------------------- (4) sweep and figure data
FIG = OUT / "figdata"
h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rep(h(FIG / "scatter_hist2d_baseline.csv") == h(RUNS / "step7_t12/partA_hist2d_all.csv") and h(FIG / "T10_A4b_sweep.csv") == h(RUNS / "step7_t10/T10_A4b_sweep.csv"),
    "figdata: scatter_hist2d_baseline.csv and T10_A4b_sweep.csv are byte copies of their sources")
SF = pd.read_csv(FIG / "scatter_fit_baseline.csv", dtype={"seed": str})
ok = True
for r in SF.itertuples():
    a = Af[(Af.lead == r.lead) & (Af.pipeline == r.pipeline)]
    a = a if r.seed == "mean" else a[a.seed == r.seed]
    ok &= abs(r.slope - a.slope.mean()) < 1e-12 and abs(r.intercept - a.intercept.mean()) < 1e-12 and abs(r.outside_pm06 - a.outside_range.mean()) < 1e-12
rep(ok and len(SF) == 2 * (1 + 4 + 4), f"figdata scatter_fit_baseline.csv: {len(SF)} rows (per seed + mean) = partA_fit_all.csv")
SW = pd.read_csv(FIG / "sqi_sweep.csv", dtype={"seed": str})
cols = ["TP", "FP", "FN", "F1", "kept_pct_II", "kept_pct_V2"]
ok = all(SW[SW.pipeline == p].set_index("threshold_db")[cols].equals(A4b[(A4b.pipeline == p) & (A4b.seed == "S1")].set_index("threshold_db")[cols]) for p in ("L1", "L2"))
rep(ok, "sweep: exported Learned-1L / Learned-2L (S1) rows = T10_A4b_sweep.csv, every column, 46 thresholds each")
ok = True
for p, s in (("L1", "S1"), ("L2", "S1"), ("NK-PR", "-")):
    a = SW[(SW.pipeline == p) & (SW.threshold_db == 6)].iloc[0]
    b2 = T5[(T5.pipeline == p) & (T5.seed == s) & (T5.condition == "gated")].iloc[0]
    c = T5[(T5.pipeline == p) & (T5.seed == s) & (T5.condition == "clean")].iloc[0]
    ok &= all(int(a[k]) == int(b2[k]) for k in ("TP", "FP", "FN")) and abs(a.F1 - b2.F1) < 1e-12 and (SW[SW.pipeline == p].baseline_FP == c.FP).all()
rep(ok, "sweep: 6 dB rows = gated T5 rows (Fiducial; Learned-1L and -2L S1); baseline_FP column = T5 baseline FP of the same run")

# own FSM (from check_t13_independent.py, threshold as a parameter)
FSR = 250


def fsm_own(samp, st, good):
    out, state, prev = [], "REST", None
    t01 = t02 = tn = d01 = d02 = dn = None
    on_act = cdc = None
    for x, v, ok_ in zip(samp, st, good):
        x = int(x)
        if not np.isfinite(v):
            prev = x
            continue
        dt = None if prev is None else (x - prev) / FSR
        if state == "REST":
            if ok_:
                if v >= 0.20:
                    t01 = t02 = x; d01 = d02 = 0; state = "WU02"
                elif v >= 0.10:
                    t01 = x; d01 = 0; state = "WU01"
                elif v <= -0.10:
                    tn = x; dn = 0; state = "WUNEG"
        elif state == "WU01":
            if ok_ and prev is not None:
                if v >= 0.20:
                    d01 += dt
                    if d01 >= 600:
                        state, on_act = "ALARM", x
                    else:
                        t02 = x; d02 = 0; state = "WU02"
                elif v <= -0.10:
                    tn = x; dn = 0; t01 = d01 = None; state = "WUNEG"
                elif -0.10 < v < 0.10:
                    state = "REST"; t01 = d01 = None
                else:
                    d01 += dt
                    if d01 >= 600:
                        state, on_act = "ALARM", x
        elif state == "WU02":
            if ok_ and prev is not None:
                if v <= -0.10:
                    tn = x; dn = 0; t01 = t02 = d01 = d02 = None; state = "WUNEG"
                elif -0.10 < v < 0.10:
                    state = "REST"; t01 = t02 = d01 = d02 = None
                elif v < 0.20:
                    d01 += dt
                    state = "ALARM" if d01 >= 600 else "WU01"
                    if state == "ALARM":
                        on_act = x
                    t02 = d02 = None
                else:
                    d02 += dt; d01 += dt
                    if d01 >= 600 or d02 >= 60:
                        state, on_act = "ALARM", x
        elif state == "WUNEG":
            if ok_ and prev is not None:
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
            if ok_ and abs(v) <= 0.05:
                state, cdc = "COOLDOWN", 0
        elif state == "COOLDOWN":
            if ok_ and prev is not None:
                if abs(v) >= 0.10:
                    state, cdc = "ALARM", 0
                else:
                    cdc += dt
                    if cdc >= 30:
                        out.append((on_act / FSR, x / FSR))
                        state = "REST"
                        t01 = t02 = tn = d01 = d02 = dn = on_act = cdc = None
        prev = x
    if len(samp) and state in ("ALARM", "COOLDOWN") and on_act is not None:
        out.append((on_act / FSR, prev / FSR))
    return out


RECS = ['s20011', 's20051', 's20061', 's20071', 's20081', 's20091', 's20101', 's20111', 's20131', 's20141', 's20201', 's20211', 's20221', 's20231', 's20241']
MASK = {("s20091", "II"), ("s20121", "II"), ("s20081", "V2"), ("s20121", "V2"), ("s20221", "V2"), ("s20241", "V2")}
Vn = pd.read_csv(RUNS / "step5/nk_values_noisy42.csv.gz", usecols=["record", "lead", "k", "anchor_nk", "nk_window", "NKPR", "sqi_nk"])
Vk = {}
for (rec, L), g in Vn[Vn.nk_window].groupby(["record", "lead"]):
    if rec in RECS and (rec, L) not in MASK:
        g = g.sort_values("k")
        if np.isfinite(g.NKPR.to_numpy(float)).any():
            Vk[(rec, L)] = (g.anchor_nk.to_numpy(), g.NKPR.to_numpy(float), np.nan_to_num(g.sqi_nk.to_numpy(float), nan=-np.inf))
gs = pd.read_csv("/home/student/GIT/transfer_bundle/gs_per_beat.csv")
gs = gs[gs.record.isin(RECS)].reset_index(drop=True)


def alarms_own(thr):
    rows = [(rec, L, a, b2) for (rec, L), (x, v, q) in Vk.items() for a, b2 in fsm_own(x, v, q >= thr)]
    return pd.DataFrame(rows, columns=["record", "lead", "on", "end"])


def score_own(al):
    tp = fp = fn = 0
    for L in LEADS:
        g = gs[gs.lead_paper == L]
        a = al[al.lead == L].reset_index(drop=True)
        hit = np.zeros(len(a), bool)
        for e in g.itertuples():
            ov = ((a.record == e.record) & ((np.minimum(a.end, e.end_actual_s) - np.maximum(a.on, e.onset_actual_s)) > 0)).to_numpy()
            hit |= ov
            tp += bool(ov.any())
            fn += not ov.any()
        fp += int((~hit).sum())
    return tp, fp, fn


st = pd.read_csv(RUNS / "step7/alarms/NK-PR_gated.csv")
mine = alarms_own(6.0)
same = len(st) == len(mine) and set(zip(st.record, st.lead_paper, np.round(st.onset_actual_s, 6), np.round(st.end_actual_s, 6))) == \
    set(zip(mine.record, mine.lead, np.round(mine.on, 6), np.round(mine.end, 6)))
rep(same, f"own FSM self-test: reproduces the stored tier-1 gated Fiducial alarms at 6 dB ({len(mine)} vs {len(st)}, identical onsets and ends)")
own = {t: score_own(alarms_own(float(t))) for t in range(-20, 26)}
fsw = SW[SW.pipeline == "NK-PR"].set_index("threshold_db")
diff = [t for t, v in own.items() if v != tuple(int(fsw.loc[t, k]) for k in ("TP", "FP", "FN"))]
rep(not diff and len(fsw) == 46, f"sweep: Fiducial TP / FP / FN re-scored with the own FSM and matching at all 46 thresholds = sqi_sweep.csv (differences at: {diff or 'none'})")
Wk = W.merge(Vn[["record", "lead", "k", "sqi_nk"]], on=["record", "lead", "k"], how="left", validate="1:1")
kd = []
for t in range(-20, 26):
    for L in LEADS:
        q = Wk[Wk.lead == L].sqi_nk.to_numpy(float)
        if abs(100 * np.mean(np.nan_to_num(q, nan=-np.inf) >= t) - fsw.loc[t, f"kept_pct_{L}"]) > 1e-9:
            kd.append((t, L))
rep(not kd, f"sweep: Fiducial kept % per lead recomputed from the T13 per-window file (labelled set A windows) at all 46 thresholds (differences: {kd or 'none'})")

# ---------------------------------------------------------------- (5) fault injection
hdr, rows = MDT[("t14_accuracy", 0)]
bad = [list(r) for r in rows]
bad[0][4] = bad[0][4].replace("0.0288", "0.0290")
rep(not cmp_table("x", 0, bad, norm_exp(e_accuracy()[0]), "")[0], "fault injection: one changed MAE in the Markdown accuracy table is detected")
T4b = T4.copy()
T4b.loc[(T4b.pipeline == "L1") & (T4b.seed == "S1") & (T4b.lead == "II") & (T4b.gate == "ungated") & (T4b.scope == "all"), "MAE"] += 1e-3
rep(not cmp_table("x", 0, MDT[("t14_artifact_mae", 0)][1], norm_exp(e_artifact(T4b)[0]), "")[0], "fault injection: a 1e-3 mV change in one T4 source MAE is detected")
hdr, rows = MDT[("t14_appendix_gating", 6)]
bad = [list(r) for r in rows]
assert bad[0][3] == "64.0", bad[0]  # lead II, Fiducial, baseline TP
bad[0][3] = "65.0"
rep(not cmp_table("x", 0, bad, norm_exp(e_gating()[6]), "")[0], "fault injection: one changed count in the appendix per-lead alarm table is detected")
tt = tex_tables((TEXD / "T14_5_tp_fn.tex").read_text())[0]
tt[2][0][2] = tt[2][0][2].replace("54.0", "55.0")
rep(not tex_vs_md(tt, *MDT[("t14_tp_fn", 0)]), "fault injection: one changed TeX cell is detected by the TeX = Markdown comparison")
hdr, rows = MDT[("t14_tp_fn", 1)]
bad = [list(r) for r in rows]
bad[0][4] = "1"  # II Fiducial: meeting 0 -> 1
rep(not cmp_table("x", 1, bad, norm_exp(e_tpfn()[1]), "")[0], "fault injection: one changed 'meeting' count in the FN-persistence note is detected")
t, k0 = 8, tuple(int(fsw.loc[8, k]) for k in ("TP", "FP", "FN"))
rep(own[t] != (k0[0], k0[1] + 1, k0[2]), "fault injection: one extra Fiducial FP at 8 dB would be detected by the sweep re-score")
rep(pre.rstrip("\n").replace("0.0288 ± 0.0003", "0.0289 ± 0.0003", 1) != head.rstrip("\n"), "fault injection: a changed number in an existing block breaks the comparison with " + BASE)

(OUT / "INDEPENDENT_CHECKS.txt").write_text("\n".join(lines) + "\n" + ("ALL PASS" if not fails else f"{fails} FAIL") + "\n")
print("ALL PASS" if not fails else f"{fails} FAIL")
sys.exit(1 if fails else 0)
