#!/usr/bin/env python3
"""T14: promote the chosen T11 / T12 / T13 results into RESULTS_FINAL.md, write the thesis tables, export figure data.

No new computation of results. Every number is read from the committed CSVs of T1 (step7), T4 (step7_rest), T5 (step7), T10 A4b (step7_t10),
T11 (step7_t11), T12 (step7_t12) and T13 (step7_t13), plus the Fiducial SQI sweep of fin_step7_t14_sweep.py (scoring only, item 11).
Learned = Learned-1L (pretrained) and Learned-2L (pretrained), mean ± SD (ddof 1) over S1–S3 unless stated; Fiducial one run.
Excluded record–lead pairs are not scored; 15 records (as every source).

Writes (nothing else is touched):
- docs/RESULTS_FINAL.md: new blocks <!-- t14_* --> ... <!-- /t14_* --> appended after the last existing block; existing text unchanged (checked).
- docs/thesis_tables/T14_*.tex: new tables (tier-1 tex format: booktabs, footnote line, generated-by comment).
- Tasks/final/runs/step7_t14/figdata/: figure data (items 10, 11).
- Tasks/final/runs/step7_t14/CHECKS.txt, DONE_t14.
Usage: <repo .venv>/bin/python -u -W ignore fin_step7_t14.py"""
import hashlib
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = Path("/home/student/GIT/Tasks/final/runs")
OUT = RUNS / "step7_t14"
FIG = OUT / "figdata"
REPO = Path(__file__).resolve().parents[3]
DOCS = REPO / "docs"
MD = DOCS / "RESULTS_FINAL.md"
TEX = DOCS / "thesis_tables"
SCRIPT = "src/scripts/final/fin_step7_t14.py"
STAMP = time.strftime("%F %T")

NAME = {"NK-PR": "Fiducial", "L1": "Learned-1L (pretrained)", "L2": "Learned-2L (pretrained)",
        "L1supE2E": "Learned-1L (supervised-only)", "L2supE2E": "Learned-2L (supervised-only)"}
MAIN = ["L1", "L2", "NK-PR"]          # main-text tables: T1 / T4 order
REP = ["NK-PR", "L1", "L2"]           # appendix tables: the T12 / T13 report order
ALL = REP + ["L1supE2E", "L2supE2E"]
LEADS = ("II", "V2")
EPIS = {"II": 69, "V2": 32}
CRN = {"≤ -0.1 mV · 1 min": "≤ −0.1 mV · 1 min", "≥ 0.1 mV · 10 min": "≥ +0.1 mV · 10 min", "≥ 0.2 mV · 1 min": "≥ +0.2 mV · 1 min"}
DOM = {"II": "≤ -0.1 mV · 1 min", "V2": "≥ 0.1 mV · 10 min"}  # dominant criterion per lead (65 of 69, 30 of 32 episodes)
CHK = []


def check(ok, text):
    CHK.append(f"{'PASS' if ok else 'FAIL'}  {text}")
    return ok


def rd(path):
    return pd.read_csv(path, dtype={"seed": str})


# ------------------------------------------------------------------ formatting (plain text; tex() converts)
def pm(x, d=3, scale=1.0):
    """Report convention: one number when the seeds agree (or one run), else mean ± SD (ddof 1)."""
    x = np.asarray(x, float) * scale
    if len(x) == 0 or not np.isfinite(x).any():
        return "–"
    if len(x) == 1 or np.all(x == x[0]):
        return f"{x[0]:.{d}f}"
    return f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}"


def pma(x, d=4, scale=1.0):
    """T1 / T4 convention: learned rows always mean ± SD, Fiducial one value."""
    x = np.asarray(x, float) * scale
    return f"{x[0]:.{d}f}" if len(x) == 1 else f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}"


def n_(x):
    return f"{int(round(float(x))):,}"


def same_int(x):
    x = np.asarray(x, float)
    assert np.all(x == x[0]), x
    return n_(x[0])


def seeds(p):
    return ["-"] if p == "NK-PR" else ["S1", "S2", "S3"]


def tex(s):
    s = str(s)
    s = s.replace("_", "\\_")
    s = re.sub(r"(?<=\d),(?=\d{3})", "{,}", s)
    s = re.sub(r"(?<![\w.])-(?=\d)", "$-$", s)
    for a, b in (("±", "$\\pm$"), ("≤", "$\\leq$"), ("≥", "$\\geq$"), ("−", "$-$"), ("×", "$\\times$"), ("·", "$\\cdot$"),
                 ("–", "--"), ("%", "\\%"), ("|", "$|$")):
        s = s.replace(a, b)
    return s


class Table:
    def __init__(self, name, label, caption, header, align, note_md, note_tex, group=1, size="\\small", theader=None):
        self.name, self.label, self.caption, self.header, self.align = name, label, caption, header, align
        self.theader = theader or [tex(h) for h in header]
        self.note_md, self.note_tex, self.group, self.size = note_md, note_tex, group, size
        self.rows = []

    def add(self, *cells):
        assert len(cells) == len(self.header), (self.name, cells)
        self.rows.append([str(c) for c in cells])

    def md(self, title):
        esc = lambda c: c.replace("|", "\\|")
        al = "|" + "|".join("---" if a == "l" else "--:" for a in self.align) + "|"
        out = [f"### {title}", "", self.note_md, "", "| " + " | ".join(esc(h) for h in self.header) + " |", al]
        out += ["| " + " | ".join(esc(c) for c in r) + " |" for r in self.rows]
        return out + [""]

    def tex_lines(self):
        body, prev = [], None
        for r in self.rows:
            key = r[:self.group]
            cells = list(r)
            if prev is not None and key[0] != prev[0]:
                body.append("\\midrule")
            if prev is not None:
                for i in range(self.group):
                    if r[:i + 1] == prev[:i + 1]:
                        cells[i] = ""
            prev = key
            body.append(" & ".join(tex(c) for c in cells) + " \\\\")
        return body

    def write_tex(self):
        lines = [f"% {self.name}: generated {STAMP} by {SCRIPT} (VM). Needs \\usepackage{{booktabs}}.",
                 "\\begin{table}[htbp]", "\\centering", self.size, f"\\caption{{{self.caption}}}", f"\\label{{{self.label}}}",
                 f"\\begin{{tabular}}{{{''.join(self.align)}}}", "\\toprule", " & ".join(self.theader) + " \\\\", "\\midrule"]
        lines += self.tex_lines()
        lines += ["\\bottomrule", "\\end{tabular}", "", f"\\par\\smallskip\\footnotesize {self.note_tex}", "\\end{table}", ""]
        (TEX / f"{self.name}.tex").write_text("\n".join(lines))


def write_panels(name, label, caption, panels, note_tex, size="\\small"):
    """One table environment with several tabulars (panels): [(panel title, Table), ...]."""
    lines = [f"% {name}: generated {STAMP} by {SCRIPT} (VM). Needs \\usepackage{{booktabs}}.",
             "\\begin{table}[htbp]", "\\centering", size, f"\\caption{{{caption}}}", f"\\label{{{label}}}"]
    for i, (title, t) in enumerate(panels):
        if i:
            lines += ["", "\\par\\medskip"]
        lines += [f"\\textit{{{title}}}\\par\\smallskip", f"\\begin{{tabular}}{{{''.join(t.align)}}}", "\\toprule",
                  " & ".join(t.theader) + " \\\\", "\\midrule"] + t.tex_lines() + ["\\bottomrule", "\\end{tabular}"]
    lines += ["", f"\\par\\smallskip\\footnotesize {note_tex}", "\\end{table}", ""]
    (TEX / f"{name}.tex").write_text("\n".join(lines))


GEN = f"Generated {STAMP} by `{SCRIPT}` (VM)"


# ------------------------------------------------------------------ inputs
def load():
    S = dict(
        T1=rd(RUNS / "step7/T1_regression_per_seed.csv"),
        T5=rd(RUNS / "step7/T5_alarms_per_seed.csv"),
        T4=rd(RUNS / "step7_rest/T4_noise_per_seed.csv"),
        A4b=rd(RUNS / "step7_t10/T10_A4b_sweep.csv"),
        P=rd(RUNS / "step7_t11/part1_crossing_all.csv"),
        N=rd(RUNS / "step7_t11/part1_near_all.csv"),
        E=rd(RUNS / "step7_t11/part2a_episodes_all.csv"),
        F=rd(RUNS / "step7_t11/part2b_fp_alarms_all.csv"),
        Tp=rd(RUNS / "step7_t11/part2c_tp_alarms_all.csv"),
        A=rd(RUNS / "step7_t12/partA_fit_all.csv"),
        B=rd(RUNS / "step7_t12/partB_per_pair_all.csv"),
        SH=rd(RUNS / "step7_t12/partB_ge020_share_by_record.csv"),
        C=rd(RUNS / "step7_t12/partC_inside_outside_all.csv"),
        D1S=rd(RUNS / "step7_t12/partD1_summary.csv"),
        D2=rd(RUNS / "step7_t12/partD2_fn_per_pair_all.csv"),
        D3=rd(RUNS / "step7_t12/partD3_fp_per_pair_all.csv"),
        D3L=rd(RUNS / "step7_t12/partD3_fp_longer_3600s.csv"),
        G1=rd(RUNS / "step7_t13/partA1_burst_overlap.csv"),
        G2=rd(RUNS / "step7_t13/partA2_burst_x_artgate.csv"),
        G3=rd(RUNS / "step7_t13/partA3_basegate_x_artgate.csv"),
        G3b=rd(RUNS / "step7_t13/partA3_by_burst.csv"),
        G4=rd(RUNS / "step7_t13/partA4_per_pair.csv"),
        GB=rd(RUNS / "step7_t13/partB_error_2x2_all.csv"),
        GC=rd(RUNS / "step7_t13/partC_alarms_all.csv"),
        FS=rd(OUT / "T14_fiducial_sweep.csv"),
    )
    return S


def sel(df, **kw):
    q = df
    for k, v in kw.items():
        q = q[q[k] == v]
    return q


def by_seed(df, p, col):
    q = df[df.pipeline == p].set_index("seed").reindex(seeds(p))
    return q[col].to_numpy(float)


# ------------------------------------------------------------------ 1. accuracy (Table 6.4)
def b_accuracy(S):
    T1, A = S["T1"], S["A"]
    t = Table("T14_1_accuracy_baseline", "tab:r-baseline-accuracy-fit",
              "ST-deviation estimation accuracy and fit, baseline condition.",
              ["Lead", "Pipeline", "Coverage (%)", "n", "MAE (mV)", "RMSE (mV)", "Bias (mV)", "Slope", "Intercept (mV)", "r"],
              list("llrrrrrrrr"),
              "Set A: the 10 s grid windows, label = median `.16a` `ee` of the window's beats; excluded pairs not scored; 15 records. Each pipeline on its own windows with a value "
              "(coverage = share of labelled windows with a value; n = windows with a value). Slope and intercept: OLS of estimate on label (slope and r = T1, intercept = T12a). "
              "Learned: mean ± SD over S1–S3.",
              "10\\,s grid windows, label = median expert ST deviation of the window's beats; excluded record--lead pairs not scored; 15 records. "
              "Each pipeline on its own windows with a value ($n$). Slope and intercept: OLS of estimate on label; $r$: Pearson. "
              "Learned-1L (pretrained), Learned-2L (pretrained): mean $\\pm$ SD over three training seeds.")
    t.theader[3], t.theader[9] = "$n$", "$r$"
    for L in LEADS:
        for p in MAIN:
            q = sel(T1, lead=L, pipeline=p).set_index("seed").reindex(seeds(p))
            a = sel(A, lead=L, pipeline=p).set_index("seed").reindex(seeds(p))
            check(np.array_equal(q.n.to_numpy(), a.n.to_numpy()) and np.allclose(q.slope, a.slope, rtol=0, atol=1e-12) and np.allclose(q.r, a.r, rtol=0, atol=1e-12),
                  f"t14_accuracy {L} {NAME[p]}: T12a n, slope, r = T1 per seed")
            t.add(L, NAME[p], pma(q.coverage_pct, 1), same_int(q.n), pma(q.MAE), pma(q.RMSE), pma(q.bias), pma(q.slope, 3), pma(a.intercept), pma(q.r, 3))
    t.write_tex()
    md = [f"## T14 Table 6.4. Accuracy and fit (baseline)", "", f"{GEN} from `step7/T1_regression_per_seed.csv` (coverage, n, MAE, RMSE, bias, slope, r) and "
          "`step7_t12/partA_fit_all.csv` (intercept). Thesis label `tab:r-baseline-accuracy-fit`.", ""]
    return md + t.md("Accuracy and fit, baseline")[2:]


# ------------------------------------------------------------------ 2. artifact MAE (Table 6.5)
def b_artifact(S):
    T4, G3 = S["T4"], S["G3"]
    t = Table("T14_2_artifact_mae", "tab:t4_noise_ug", "ST-deviation error in the artifact condition, ungated and gated.",
              ["Lead", "Pipeline", "Ungated MAE (mV)", "n", "Gated MAE (mV)", "n"], list("llrrrr"),
              "Artifact estimates (NSTDB `em`, seed 42) against the baseline labels, set A windows, excluded pairs not scored. Gated = windows the 6 dB SQI gate "
              "(rodrigues2021 R-peaks of the artifact signal, at the learned grid anchor) keeps, the same windows for every pipeline. n = windows with a value. "
              "Learned: mean ± SD over S1–S3 (n the same for every seed). = T4 columns 1 and 3.",
              "NSTDB em noise, seed 42; estimates in the artifact condition against baseline labels on 10\\,s windows; excluded pairs not scored. "
              "Gated: windows kept by the 6\\,dB SQI gate (rodrigues2021 R-peaks), the same windows for every pipeline. $n$: windows with a value. "
              "Learned-1L (pretrained), Learned-2L (pretrained): mean $\\pm$ SD over three training seeds.")
    burst = []
    for L in LEADS:
        for p in MAIN:
            u = sel(T4, lead=L, pipeline=p, gate="ungated", scope="all").set_index("seed").reindex(seeds(p))
            g = sel(T4, lead=L, pipeline=p, gate="gated", scope="all").set_index("seed").reindex(seeds(p))
            b = sel(T4, lead=L, pipeline=p, gate="ungated", scope="burst").set_index("seed").reindex(seeds(p))
            t.add(L, NAME[p], pma(u.MAE), same_int(u.n), pma(g.MAE), same_int(g.n))
            burst.append(f"{L} {NAME[p]} {pma(b.MAE)} mV (n {same_int(b.n)})")
    t.write_tex()
    line = []
    for L in LEADS:
        r = G3[G3.lead == L].iloc[0]
        base_rej = int(r["base rejected / art kept"] + r["base rejected / art rejected"])
        art_rej = int(r["base kept / art rejected"] + r["base rejected / art rejected"])
        both = int(r["base rejected / art rejected"])
        line.append((L, base_rej, art_rej, both, 100 * both / art_rej))
    md = [f"## T14 Table 6.5. Artifact condition: ungated vs gated MAE", "",
          f"{GEN} from `step7_rest/T4_noise_per_seed.csv` (table, burst line) and `step7_t13/partA3_basegate_x_artgate.csv` (gate line). Thesis label `tab:t4_noise_ug`.", ""]
    md += t.md("Ungated vs gated (artifact signal)")[2:]
    md += ["Text line (below the table):", "",
           "- Burst-full windows, ungated (windows entirely inside a noise burst; T4 column 2): " + "; ".join(burst) + ".",
           "- Baseline-gate rejections (the same SQI gate on the baseline signal with its own rodrigues2021 R-peaks; T13c): " +
           "; ".join(f"lead {L} {n_(b)} windows" for L, b, _, _, _ in line) + ".",
           "- Share of all artifact-gate rejections that the baseline gate also rejects (T13c): " +
           "; ".join(f"lead {L} {n_(both)} of {n_(a)} ({s:.1f} %)" for L, _, a, both, s in line) + ".", ""]
    return md


# ------------------------------------------------------------------ 3. inside / outside (§5.6 table 1)
def b_inside(S):
    C, T1 = S["C"], S["T1"]
    t = Table("T14_3_inside_outside", "tab:r-inside-outside", "Estimation error inside and outside gold-standard episodes, baseline condition.",
              ["Lead", "Pipeline", "n inside", "MAE inside (mV)", "Bias inside (mV)", "Shrinkage inside (mV)",
               "n outside", "MAE outside (mV)", "Bias outside (mV)", "Shrinkage outside (mV)"], list("llrrrrrrrr"),
              "Baseline, set A windows with a value (inside + outside = T1 n), excluded pairs not scored. Inside = window centre within a gold-standard episode of the same lead, "
              "[onset_breach_s, end_actual_s]. Bias = estimate − label; shrinkage = mean of −sign(label) × (estimate − label), positive when the estimate is closer to 0 than the label. "
              "Learned: mean ± SD over S1–S3. = T12e baseline rows.",
              "Baseline condition, 10\\,s grid windows with a value; excluded record--lead pairs not scored; 15 records. Inside: window centre within a gold-standard episode of the same lead "
              "(from its first breach to its end). Bias = estimate $-$ label; shrinkage = mean of $-$sign(label)\\,$\\times$\\,(estimate $-$ label), positive when the estimate is closer to 0 "
              "than the label. Learned-1L (pretrained), Learned-2L (pretrained): mean $\\pm$ SD over three training seeds.")
    for L in LEADS:
        for p in MAIN:
            i_ = sel(C, condition="clean", lead=L, pipeline=p, region="inside").set_index("seed").reindex(seeds(p))
            o_ = sel(C, condition="clean", lead=L, pipeline=p, region="outside").set_index("seed").reindex(seeds(p))
            t1 = sel(T1, lead=L, pipeline=p).set_index("seed").reindex(seeds(p))
            check(np.array_equal(i_.n.to_numpy() + o_.n.to_numpy(), t1.n.to_numpy()), f"t14_inside_outside {L} {NAME[p]}: inside + outside n = T1 n, every seed")
            t.add(L, NAME[p], same_int(i_.n), pma(i_.MAE), pma(i_.bias), pma(i_.shrink), same_int(o_.n), pma(o_.MAE), pma(o_.bias), pma(o_.shrink))
    t.write_tex()
    md = ["## T14 §5.6 table 1. Error inside vs outside gold-standard episodes (baseline)", "",
          f"{GEN} from `step7_t12/partC_inside_outside_all.csv` (condition clean). Thesis label `tab:r-inside-outside`.", ""]
    return md + t.md("Inside vs outside")[2:]


# ------------------------------------------------------------------ 4. near threshold (§5.6 table 2)
NT = [("II", "le-0.1", "lead II, ≤ −0.1 mV"), ("V2", "ge0.1", "lead V2, ≥ +0.1 mV")]
BINS = ((0.0, "0–0.025"), (0.025, "0.025–0.05"), (0.05, "≥ 0.05"))


def b_near(S):
    N, P = S["N"], S["P"]
    t = Table("T14_4_near_threshold", "tab:r-near-threshold", "", ["Criterion", "Side", "Label distance (mV)", "n (learned)", "n (Fiducial)"] +
              [f"{NAME[p]}: wrong (%)" for p in MAIN], list("lllrrrrr"), "", "", group=2)
    for L, th, lab in NT:
        for side, sname in (("L", "past"), ("notL", "not past")):
            for lo, bn in BINS:
                g = sel(N, condition="clean", lead=L, threshold=th, side=side, bin_lo=lo)
                nl = np.concatenate([by_seed(g, p, "n") for p in ("L1", "L2")])
                t.add(lab, sname, bn, same_int(nl), same_int(by_seed(g, "NK-PR", "n")), *[pm(by_seed(g, p, "rate"), 1, 100) for p in MAIN])
    r = Table("T14_4b_near_threshold_rates", "", "", ["Criterion", "Pipeline", "n", "n past", "Missed (%)", "False (%)", "Past, no value"],
              list("llrrrrr"), "", "", group=1)
    for L, th, lab in NT:
        for p in MAIN:
            g = sel(P, condition="clean", lead=L, threshold=th, region="all")
            r.add(lab, NAME[p], same_int(by_seed(g, p, "n_value")), same_int(by_seed(g, p, "n_L")), pm(by_seed(g, p, "missed_rate"), 1, 100),
                  pm(by_seed(g, p, "false_rate"), 1, 100), same_int(by_seed(g, p, "n_L_no_value")) if p == "NK-PR" else "–")
    note_tex = ("Baseline condition, 10\\,s grid windows; excluded record--lead pairs not scored; 15 records. Instantaneous comparison of each window's estimate and label with the "
                "threshold (no duration). Past: the label meets the criterion's threshold; wrong = the estimate does not (missed). Not past: the label does not; wrong = the estimate does "
                "(false). Label distance from the threshold, lower bound inclusive. $n$: windows with a value (Fiducial: its own). (b) all windows: missed = missed / past, false = false / "
                "not past; past, no value: labelled windows past the threshold without a Fiducial value (skipped by the FSM, not counted as missed). "
                "Learned-1L (pretrained), Learned-2L (pretrained): mean $\\pm$ SD over three training seeds.")
    write_panels("T14_4_near_threshold", "tab:r-near-threshold", "Threshold crossings near the alarm thresholds, baseline condition.",
                 [("(a) By label distance from the threshold", t), ("(b) All windows", r)], note_tex)
    md = ["## T14 §5.6 table 2. Near-threshold crossings (baseline)", "",
          f"{GEN} from `step7_t11/part1_near_all.csv` (a; = T11c baseline) and `step7_t11/part1_crossing_all.csv` (b; region all, = T11a baseline). Thesis label `tab:r-near-threshold`.", "",
          "Instantaneous comparison of each window's estimate and label with the threshold (no duration); set A windows, excluded pairs not scored. Past = the label meets the threshold; "
          "wrong = missed on the past side, false on the not-past side. Label distance from the threshold, lower bound inclusive. n = windows with a value (Fiducial: its own). "
          "Learned: mean ± SD over S1–S3.", ""]
    r.note_md = ("Missed = missed / n past; false = false / (n − n past). Past, no value: labelled windows past the threshold without a Fiducial value "
                 "(skipped by the FSM, not counted as missed).")
    md += ["### (a) By label distance from the threshold", ""] + t.md("")[4:] + r.md("(b) All windows: missed and false rates")
    return md


# ------------------------------------------------------------------ 5. TP / FN (§5.6 table 3)
def b_tpfn(S):
    E, D1S = S["E"], S["D1S"]
    t = Table("T14_5_tp_fn", "tab:r-tp-fn", "Detected (TP) and missed (FN) gold-standard episodes, baseline condition.",
              ["Lead", "Pipeline", "TP", "FN", "FN, label persists", "FN persistence (s)", "Criterion TP / FN", "Depth TP (mV)", "Depth FN (mV)",
               "Near share TP", "Near share FN"], list("llrrrrrrrrr"), "", "")
    for L in LEADS:
        for p in MAIN:
            cnt, per = [], []
            for s in seeds(p):
                g = sel(E, condition="clean", lead=L, pipeline=p, seed=s)
                fn = g[g.outcome == "FN"]
                cnt.append(((g.outcome == "TP").sum(), len(fn), fn.label_reaches.astype(bool).sum()))
                per.append(np.median(fn.est_persist_s) if len(fn) else np.nan)
                check(len(g) == EPIS[L] and cnt[-1][0] + cnt[-1][1] == EPIS[L], f"t14_tp_fn {L} {NAME[p]} {s}: TP + FN = {EPIS[L]} ({cnt[-1][0]} + {cnt[-1][1]})")
            cnt = np.array(cnt, float)
            z = sel(D1S, condition="clean", lead=L, criterion=DOM[L], pipeline=p)
            tp, fn = z[z.outcome == "TP"].set_index("seed").reindex(seeds(p)), z[z.outcome == "FN"].set_index("seed").reindex(seeds(p))
            t.add(L, NAME[p], pm(cnt[:, 0], 1), pm(cnt[:, 1], 1), pm(cnt[:, 2], 1), pm(per, 0), f"{pm(tp.n, 1)} / {pm(fn.n, 1)}",
                  pm(tp.depth_median), pm(fn.depth_median), pm(tp.near_median, 2), pm(fn.near_median, 2))
    t.note_md = ("Baseline. All 101 gold-standard episodes (II 69, V2 32), outcome from the stored tier-1 alarm files (= T5c). FN, label persists: FN episodes in which the window labels "
                 "stay past the episode's threshold for the criterion's duration (T11d \"FN where label reaches\"). FN persistence: median over FN episodes of the estimate's longest run past "
                 "the threshold inside the episode, 10 s × (consecutive windows − 1), windows without a value skipped. Right part: the dominant criterion only "
                 "(lead II ≤ −0.1 mV · 1 min, 65 episodes; lead V2 ≥ +0.1 mV · 10 min, 30 episodes): TP / FN count, median depth = median over episodes of the median signed label "
                 "distance past the threshold (positive = past), median near share = share of the episode's labelled windows within 0.025 mV of the threshold. Learned: per-seed value, "
                 "mean ± SD over S1–S3 (one number when the seeds agree).")
    t.note_tex = ("Baseline condition; 101 gold-standard episodes (lead II 69, lead V2 32); outcomes from the stored alarms (as Table~\\ref{tab:t5c_per_lead}). "
                  "FN, label persists: missed episodes in which the window labels stay past the episode's threshold for the criterion's duration. FN persistence: median over missed "
                  "episodes of the estimate's longest run past the threshold inside the episode (10\\,s steps). Criterion columns: the dominant criterion only (lead II $\\leq$ $-$0.1\\,mV for "
                  "1\\,min, 65 episodes; lead V2 $\\geq$ 0.1\\,mV for 10\\,min, 30 episodes); depth = median over episodes of the median signed label distance past the threshold "
                  "(positive = past); near share = median share of the episode's labelled windows within 0.025\\,mV of the threshold. Learned-1L (pretrained), Learned-2L (pretrained): "
                  "mean $\\pm$ SD over three training seeds (one value when the seeds agree).")
    t.write_tex()
    note = []
    if (OUT / "fn_persist_counts.csv").exists():  # Table 6 check (2026-12-03), fin_step7_t14_fn_persist.py: kept when this block is regenerated
        import fin_step7_t14_fn_persist as FNP
        note = FNP.note()
    md = ["## T14 §5.6 table 3. Detected vs missed episodes (baseline)", "",
          f"{GEN} from `step7_t11/part2a_episodes_all.csv` (TP, FN, label persists, persistence; = T11d) and `step7_t12/partD1_summary.csv` (criterion columns; = T12f). "
          "Thesis label `tab:r-tp-fn`.", ""]
    return md + t.md("TP vs FN")[2:] + note


# ------------------------------------------------------------------ 6. FP text numbers
def b_fp(S):
    F, D3, P, Tp, E = S["F"], S["D3"], S["P"], S["Tp"], S["E"]
    out = ["## T14 §5.6 text numbers: false positives and the ≥ +0.2 mV criterion (baseline)", "",
           f"{GEN}. Text numbers only (no thesis table). Learned: mean ± SD over S1–S3 (one number when the seeds agree).", "",
           "### FP alarms (T11f)", "", "Source: `step7_t11/part2b_fp_alarms_all.csv` (condition clean). Share = fraction of the alarm's labelled windows whose baseline label meets the "
           "alarm's criterion; per-seed median over the FP alarms.", "", "| lead | pipeline | FP | median share label meets |", "|---|---|--:|--:|"]
    for L in LEADS:
        for p in MAIN:
            c, m = [], []
            for s in seeds(p):
                g = sel(F, condition="clean", lead=L, pipeline=p, seed=s)
                c.append(len(g))
                m.append(np.median(g.share_label_meets) if len(g) else np.nan)
            out.append(f"| {L} | {NAME[p]} | {pm(c, 1)} | {pm(m, 3)} |")
    out += ["", "### s20061 lead V2 (no gold-standard episode; T12h)", "", "Source: `step7_t12/partD3_fp_per_pair_all.csv` (condition clean; a seed with no FP row counts as 0).", "",
            "| pipeline | FP | total FP duration (s) |", "|---|--:|--:|"]
    for p in MAIN:
        z = sel(D3, condition="clean", pipeline=p, record="s20061", lead="V2").set_index("seed").reindex(seeds(p)).fillna({"FP": 0, "FP_total_s": 0})
        out.append(f"| {NAME[p]} | {pm(z.FP, 1)} | {pm(z.FP_total_s, 0)} |")
    out += ["", "### The ≥ +0.2 mV · 1 min criterion (T11a; T11 part 2c)", "",
            "Crossing windows: source `step7_t11/part1_crossing_all.csv` (condition clean, region all, threshold ge0.2). Missed rate = windows with a value whose label is ≥ +0.2 mV "
            "and whose estimate is not, over windows with a value whose label is ≥ +0.2 mV.", "",
            "| lead | pipeline | windows with label ≥ +0.2 mV (with a value) | missed rate % | label ≥ +0.2 mV, no value |", "|---|---|--:|--:|--:|"]
    for L in LEADS:
        for p in MAIN:
            g = sel(P, condition="clean", lead=L, threshold="ge0.2", region="all")
            out.append(f"| {L} | {NAME[p]} | {same_int(by_seed(g, p, 'n_L'))} | {pm(by_seed(g, p, 'missed_rate'), 1, 100)} | "
                       f"{same_int(by_seed(g, p, 'n_L_no_value')) if p == 'NK-PR' else '–'} |")
    out += ["", "Episodes with the ≥ +0.2 mV · 1 min criterion and their credited alarm (source `step7_t11/part2c_tp_alarms_all.csv`, condition clean; episode counts from "
            "`part2a_episodes_all.csv`). Onset delay = alarm onset − episode onset (s), range over the credited alarms of all seeds.", "",
            "| lead | episodes | pipeline | detected (per seed) | criterion of the credited alarm | onset delay range (s) |", "|---|--:|---|---|---|---|"]
    for L in LEADS:
        ne = len(sel(E, condition="clean", lead=L, pipeline="NK-PR", criterion="≥ 0.2 mV · 1 min"))
        for p in MAIN:
            z = sel(Tp, condition="clean", lead=L, pipeline=p, gs_criterion="≥ 0.2 mV · 1 min")
            det = " / ".join(str(len(z[z.seed == s])) for s in seeds(p))
            crit = ", ".join(CRN[c] for c in sorted(z.alarm_criterion.unique())) if len(z) else "–"
            rng = f"{z.onset_delay_s.min():,.0f} to {z.onset_delay_s.max():,.0f}" if len(z) else "–"
            out.append(f"| {L} | {ne} | {NAME[p]} | {det} | {crit} | {rng} |")
    return out + [""]


# ------------------------------------------------------------------ 7. single numbers
def b_text(S):
    P, E, Tp, SH, B = S["P"], S["E"], S["Tp"], S["SH"], S["B"]
    out = ["## T14 single numbers quoted in the text (baseline)", "", f"{GEN}. Learned: mean ± SD over S1–S3 (one number when the seeds agree).", "",
           "### Pretrained vs supervised-only, lead II ≤ −0.1 mV (T11a, T11d)", "",
           "Sources: `step7_t11/part1_crossing_all.csv` (clean, region all, II, le-0.1; missed rate = missed / windows with label ≤ −0.1 mV) and "
           "`step7_t11/part2a_episodes_all.csv` (clean, lead II, all 69 episodes).", "",
           "| pipeline | missed rate % (≤ −0.1 mV windows) | lead II FN (of 69) |", "|---|--:|--:|"]
    for p in ["L1", "L1supE2E", "L2", "L2supE2E"]:
        g = sel(P, condition="clean", lead="II", threshold="le-0.1", region="all")
        fn = [(sel(E, condition="clean", lead="II", pipeline=p, seed=s).outcome == "FN").sum() for s in seeds(p)]
        out.append(f"| {NAME[p]} | {pm(by_seed(g, p, 'missed_rate'), 1, 100)} | {pm(fn, 1)} |")
    z = sel(Tp, condition="clean", lead="V2", pipeline="NK-PR")
    out += ["", "### Fiducial lead V2 timing (T11g)", "", "Source: `step7_t11/part2c_tp_alarms_all.csv` (clean, Fiducial, V2): the credited alarm of each detected episode.", "",
            f"- Detected V2 episodes: {len(z)}; median onset delay (alarm onset − episode onset) {np.median(z.onset_delay_s):+,.0f} s; "
            f"median offset difference (alarm end − episode end) {np.median(z.offset_diff_s):+,.0f} s.", "",
            "### Where the |ref| ≥ 0.20 mV windows are (T12b)", "", "Source: `step7_t12/partB_ge020_share_by_record.csv`. Top 3 records per lead.", "",
            "| lead | record | windows with \\|ref\\| ≥ 0.20 mV | share of the lead's % |", "|---|---|--:|--:|"]
    for L in LEADS:
        h = SH[SH.lead == L].sort_values("share_pct", ascending=False).head(3)
        for r in h.itertuples():
            out.append(f"| {L} | {r.record} | {n_(r.n_ref_ge020)} | {r.share_pct:.1f} |")
        out.append(f"| {L} | top 3 together | {n_(h.n_ref_ge020.sum())} of {n_(h.lead_total.iloc[0])} | {h.share_pct.sum():.1f} |")
    out += ["", "### Detection of the s20221 lead II and s20141 lead V2 episodes (T12d)", "", "Source: `step7_t12/partB_per_pair_all.csv` (baseline). TP / FN per seed.", "",
            "| pair | GS episodes | pipeline | TP (S1 / S2 / S3) | FN (S1 / S2 / S3) |", "|---|--:|---|---|---|"]
    for rec, L in (("s20221", "II"), ("s20141", "V2")):
        for p in MAIN:
            z = sel(B, record=rec, lead=L, pipeline=p).set_index("seed").reindex(seeds(p))
            out.append(f"| {rec} {L} | {same_int(z.gs_episodes)} | {NAME[p]} | {' / '.join(str(int(v)) for v in z.TP)} | {' / '.join(str(int(v)) for v in z.FN)} |")
    return out + [""]


# ------------------------------------------------------------------ 8. appendix: gating (T13)
def b_appx_gating(S):
    G1, G2, G3, G3b, G4, GB, GC = (S[k] for k in ("G1", "G2", "G3", "G3b", "G4", "GB", "GC"))
    lab_md = "Labelled set A windows, excluded record–lead pairs not scored, 15 records (II 14 pairs, V2 12). "
    lab_tex = "Labelled 10\\,s grid windows, excluded record--lead pairs not scored, 15 records (lead II 14 pairs, lead V2 12). "
    pct = lambda a, b: f"{100 * a / b:.1f}"
    md = ["## T14 Appendix: gating 2 × 2 (supplementary)", "",
          f"{GEN} from `Tasks/final/runs/step7_t13/` (T13). Supplementary analysis for the appendix only (DECISIONS.md 2026-12-02): the \"baseline gated\" condition "
          "appears in no main-text alarm table. Seed-42 contamination log; gates at the learned grid anchor in the window tables (one window set for every pipeline).", ""]
    tabs = []
    a = Table("T14_8a_appx_gating_burst", "tab:appx-gating-burst", "Burst overlap of each window (seed-42 contamination log).",
              ["Lead", "Windows", "Full", "Partial", "None"], list("lrrrr"),
              lab_md + "Full = the 10 s window lies entirely inside an added burst; partial = 0 < overlap < 10 s; none = no overlap. Source `partA1_burst_overlap.csv` (= T13a).",
              lab_tex + "Full: the window lies entirely inside an added noise burst; partial: 0 < overlap < 10\\,s; none: no overlap. NSTDB em, seed 42.", size="\\small")
    for r in G1.itertuples():
        tot = r.full + r.partial + r.none
        a.add(r.lead, n_(tot), f"{n_(r.full)} ({pct(r.full, tot)} %)", f"{n_(r.partial)} ({pct(r.partial, tot)} %)", f"{n_(r.none)} ({pct(r.none, tot)} %)")
    tabs.append(("T13a. Burst overlap", a))
    b = Table("T14_8b_appx_gating_burst_artgate", "tab:appx-gating-burst-artgate", "Burst overlap and the artifact-signal SQI gate.",
              ["Lead", "Burst overlap", "Windows", "Kept", "Rejected", "Rejected (%)"], list("llrrrr"),
              lab_md + "Artifact gate = the thesis gate (6 dB SQI from rodrigues2021 R-peaks of the artifact signal, learned grid anchor; no SQI = not kept). "
              "Source `partA2_burst_x_artgate.csv` (= T13b).",
              lab_tex + "Artifact gate: the thesis SQI gate (6\\,dB, rodrigues2021 R-peaks of the artifact signal; no SQI = not kept), as Table~\\ref{tab:t4_noise}.", size="\\small")
    for L in LEADS:
        for bo in ("full", "partial", "none"):
            r = G2[(G2.lead == L) & (G2.burst == bo)].iloc[0]
            w = r.art_kept + r.art_rejected
            b.add(L, bo, n_(w), n_(r.art_kept), n_(r.art_rejected), pct(r.art_rejected, w))
        s = G2[G2.lead == L]
        w = s.art_kept.sum() + s.art_rejected.sum()
        b.add(L, "all", n_(w), n_(s.art_kept.sum()), n_(s.art_rejected.sum()), pct(s.art_rejected.sum(), w))
    tabs.append(("T13b. Burst overlap × artifact gate", b))
    CELLS = ["base kept / art kept", "base kept / art rejected", "base rejected / art kept", "base rejected / art rejected"]
    c = Table("T14_8c_appx_gating_base_artgate", "tab:appx-gating-base-artgate", "SQI gate on the baseline signal vs SQI gate on the artifact signal.",
              ["Lead", "Burst overlap", "Windows", "Base kept, art kept", "Base kept, art rejected", "Base rejected, art kept", "Base rejected, art rejected",
               "Baseline gate rejects"], list("llrrrrrr"),
              lab_md + "Baseline gate = the same SQI and threshold on the baseline (original) signal with the rodrigues2021 R-peaks of the baseline signal, same anchor. "
              "Sources `partA3_basegate_x_artgate.csv` (all) and `partA3_by_burst.csv` (= T13c).",
              lab_tex + "Base: the SQI gate (6\\,dB) on the baseline (original) signal with its own rodrigues2021 R-peaks; art: the same gate on the artifact signal (NSTDB em, seed 42).",
              size="\\small")
    for L in LEADS:
        for bo in ("all", "full", "partial", "none"):
            r = G3[G3.lead == L].iloc[0] if bo == "all" else G3b[(G3b.lead == L) & (G3b.burst == bo)].iloc[0]
            w = int(sum(r[k] for k in CELLS))
            rej = int(r["base rejected / art kept"] + r["base rejected / art rejected"])
            c.add(L, bo, n_(w), *[n_(r[k]) for k in CELLS], f"{n_(rej)} ({pct(rej, w)} %)")
    tabs.append(("T13c. Baseline gate × artifact gate", c))
    d = Table("T14_8d_appx_gating_per_pair", "tab:appx-gating-per-pair", "Windows rejected by the baseline-signal and the artifact-signal SQI gate, per record--lead pair.",
              ["Lead", "Record", "Windows", "Baseline gate rejects", "%", "Of which no SQI", "Artifact gate rejects", "% "], list("llrrrrrr"),
              lab_md + "No SQI = the baseline SQI is undefined (fewer than 3 usable beats in the 30 s look-back, or the look-back starts before the record); those windows are rejected. "
              "Source `partA4_per_pair.csv` (= T13d).",
              lab_tex + "No SQI: the baseline SQI is undefined (fewer than 3 usable beats in the 30\\,s look-back, or the look-back starts before the record); such windows are rejected.",
              size="\\scriptsize")
    for r in G4.sort_values(["lead", "record"]).itertuples():
        d.add(r.lead, r.record, n_(r.windows), n_(r.base_rejected), f"{r.base_rejected_pct:.1f}", n_(r.base_no_sqi), n_(r.art_rejected), pct(r.art_rejected, r.windows))
    tabs.append(("T13d. Per record–lead pair", d))
    order = [("baseline", "ungated"), ("baseline", "gated (baseline gate)"), ("artifact", "ungated"), ("artifact", "gated"),
             ("artifact", "ungated, burst full"), ("artifact", "ungated, burst partial"), ("artifact", "ungated, burst none"),
             ("baseline", "on artifact-gate-kept windows (supplementary)")]
    f = Table("T14_8f_appx_gating_mae", "tab:appx-gating-mae", "Estimation error in the 2\\,$\\times$\\,2 of signal and gate, with the artifact condition split by burst overlap.",
              ["Lead", "Pipeline", "Signal", "Condition", "Windows", "n", "MAE (mV)", "Bias (mV)", "RMSE (mV)"], list("llllrrrrr"),
              lab_md + "Estimates against the baseline labels. Baseline ungated = T1; artifact ungated, gated and burst full = T4. Baseline gated: baseline estimates on the windows the "
              "baseline gate keeps. Supplementary last row: baseline estimates on the windows the artifact gate keeps. n = windows with a value (Fiducial: its own). "
              "Learned: mean ± SD over S1–S3 (one number when the seeds agree). Source `partB_error_2x2_all.csv` (= T13f).",
              lab_tex + "Estimates against the baseline labels. Baseline, ungated = Table~\\ref{tab:t1_regression}; artifact, ungated / gated / burst full = Table~\\ref{tab:t4_noise}. "
              "Baseline, gated: baseline estimates on the windows the SQI gate computed on the baseline signal keeps. Last row of each block (supplementary): baseline estimates on the "
              "windows the artifact-signal gate keeps. $n$: windows with a value. Learned-1L (pretrained), Learned-2L (pretrained): mean $\\pm$ SD over three training seeds.",
              group=2, size="\\scriptsize")
    for L in LEADS:
        for p in REP:
            for sig, cond in order:
                q = GB[(GB.lead == L) & (GB.pipeline == p) & (GB.signal == sig) & (GB.condition == cond)].set_index("seed").reindex(seeds(p))
                f.add(L, NAME[p], sig, cond, same_int(q.windows), same_int(q.n), pm(q.MAE, 4), pm(q.bias, 4), pm(q.RMSE, 4))
    tabs.append(("T13f. Estimation error, 2 × 2", f))
    COND = {"clean": "baseline", "basegated": "baseline gated (supplementary)", "noisy": "artifact", "gated": "gated"}
    g = Table("T14_8g_appx_gating_alarms", "tab:appx-gating-alarms", "Alarms in the three thesis conditions and the supplementary baseline-gated condition (both leads).",
              ["Pipeline", "Condition", "TP", "FP", "FN", "Redundant", "P", "R", "F1", "Dur. Se", "Dur. +P", "IoU"], list("llrrrrrrrrrr"),
              "PROSE FSM, alarms of both leads, each scored against the gold-standard episodes of its own lead; counts pooled over the 26 evaluated record–lead pairs; 101 episodes. "
              "Baseline, artifact and gated: the stored tier-1 alarm files (= T5). Baseline gated (supplementary): baseline estimates through the same FSM call with each pipeline's "
              "own gate computed on the baseline signal. Learned: mean ± SD over S1–S3 (one number when the seeds agree). Source `partC_alarms_all.csv` scope union (= T13g).",
              "Alarms of both leads, each scored against the gold-standard episodes of its own lead; counts pooled over the 26 evaluated record--lead pairs; 101 episodes. "
              "Baseline, artifact, gated: as Table~\\ref{tab:t5_alarms}. Baseline gated (supplementary): baseline estimates through the same FSM with each pipeline's own SQI gate "
              "computed on the baseline signal (6\\,dB, rodrigues2021 R-peaks). P = TP/(TP+FP); R = TP/(TP+FN). Dur.\\ Se / +P: duration sensitivity / positive predictivity. "
              "Redundant: extra alarms inside an already-detected episode. Learned rows: mean $\\pm$ SD over three training seeds.", size="\\scriptsize")
    for p in ALL:
        for cnd in ("clean", "noisy", "gated", "basegated"):
            q = GC[(GC.pipeline == p) & (GC.condition == cnd) & (GC.scope == "union")].set_index("seed").reindex(seeds(p))
            g.add(NAME[p], COND[cnd], pm(q.TP, 1), pm(q.FP, 1), pm(q.FN, 1), pm(q.Ignored, 1), pm(q.precision), pm(q.recall), pm(q.F1), pm(q.dur_Se), pm(q.dur_PP), pm(q.IoU))
    tabs.append(("T13g. Alarms, both leads", g))
    h = Table("T14_8h_appx_gating_alarms_per_lead", "tab:appx-gating-alarms-per-lead", "Alarms per lead in the three thesis conditions and the supplementary baseline-gated condition.",
              ["Lead", "Pipeline", "Condition", "TP", "FP", "FN", "Redundant", "P", "R", "F1", "Dur. Se", "Dur. +P", "IoU"], list("lllrrrrrrrrrr"),
              "As T13g, per lead: lead II 69 episodes (14 pairs), lead V2 32 episodes (12 pairs). Source `partC_alarms_all.csv` scope II / V2 (= T13h).",
              "As Table~\\ref{tab:appx-gating-alarms}, each lead scored against its own episodes: lead II 69 episodes in 14 record--lead pairs, lead V2 32 in 12 "
              "(as Table~\\ref{tab:t5c_per_lead}).", group=2, size="\\scriptsize")
    for L in LEADS:
        for p in REP:
            for cnd in ("clean", "noisy", "gated", "basegated"):
                q = GC[(GC.pipeline == p) & (GC.condition == cnd) & (GC.scope == L)].set_index("seed").reindex(seeds(p))
                h.add(L, NAME[p], COND[cnd], pm(q.TP, 1), pm(q.FP, 1), pm(q.FN, 1), pm(q.Ignored, 1), pm(q.precision), pm(q.recall), pm(q.F1), pm(q.dur_Se), pm(q.dur_PP), pm(q.IoU))
    tabs.append(("T13h. Alarms per lead", h))
    for title, t in tabs:
        t.write_tex()
        md += t.md(f"{title} (`{t.label}`)")
    return md


# ------------------------------------------------------------------ 9. appendix: per record (T12, baseline)
def b_appx_records(S):
    B, SH, D2, D3, D3L = S["B"], S["SH"], S["D2"], S["D3"], S["D3L"]
    ref = B[(B.pipeline == "L1") & (B.seed == "S1")].sort_values(["lead", "record"])
    share = {(r.lead, r.record): r.share_pct for r in SH.itertuples()}
    md = ["## T14 Appendix: per record–lead pair (baseline)", "",
          f"{GEN} from `Tasks/final/runs/step7_t12/` (T12, baseline rows only). The 26 evaluated record–lead pairs (II 14, V2 12); excluded pairs not scored. "
          "Learned: mean ± SD over S1–S3 (one number when the seeds agree).", ""]
    tabs = []
    a = Table("T14_9b_appx_records_reference", "tab:appx-records-reference", "Reference ST deviation and gold-standard episodes per record--lead pair.",
              ["Lead", "Record", "Labelled windows", "|ref| median (mV)", "|ref| p95 (mV)", "|ref| max (mV)", "n |ref| ≥ 0.10", "n |ref| ≥ 0.20",
               "Share of lead's |ref| ≥ 0.20 (%)", "GS episodes", "Fiducial coverage (%)"], list("llrrrrrrrrr"),
              "Reference = the window label (median expert ST of the window's beats); |ref| statistics over the labelled windows. Share = the pair's share of all the lead's "
              "|ref| ≥ 0.20 mV windows. Fiducial coverage = share of labelled windows with a Fiducial value (learned: 100 %). Sources `partB_per_pair_all.csv` and "
              "`partB_ge020_share_by_record.csv` (= T12b).",
              "Baseline condition; 10\\,s grid windows; excluded record--lead pairs not scored. Reference: the window label (median expert ST deviation of the window's beats). "
              "Share: the pair's share of all the lead's windows with $|$ref$|$ $\\geq$ 0.20\\,mV. Fiducial coverage: share of labelled windows with a Fiducial value "
              "(learned: 100\\,\\%).", size="\\scriptsize")
    fid = B[B.pipeline == "NK-PR"].set_index(["record", "lead"])
    for r in ref.itertuples():
        a.add(r.lead, r.record, n_(r.n_labelled), f"{r.ref_abs_median:.3f}", f"{r.ref_abs_p95:.3f}", f"{r.ref_abs_max:.3f}", n_(r.n_ref_ge010), n_(r.n_ref_ge020),
              f"{share[(r.lead, r.record)]:.1f}", str(int(r.gs_episodes)), f"{fid.loc[(r.record, r.lead)].coverage_pct:.1f}")
    tabs.append(("T12b. Reference and gold standard", a))
    for nm, lab, cols, title, cap in (("T14_9c1_appx_records_error", "tab:appx-records-error", (("MAE", 4), ("bias", 4)), "T12c (1). Error: MAE and bias",
                                       "Estimation error per record--lead pair, baseline condition: MAE and bias."),
                                      ("T14_9c2_appx_records_fit", "tab:appx-records-fit", (("slope", 3), ("r", 3)), "T12c (2). Fit: slope and r",
                                       "Estimation fit per record--lead pair, baseline condition: slope and $r$.")):
        hdr = ["Lead", "Record", "ref SD (mV)"] + [f"{NAME[p]}: {c}{' (mV)' if c in ('MAE', 'bias') else ''}" for p in REP for c, _ in cols]
        t = Table(nm, lab, cap, hdr, list("llr") + ["r"] * (len(hdr) - 3),
                  "Windows with a value. Slope = OLS of estimate on reference; r = Pearson. No pair has an undefined slope or r. Source `partB_per_pair_all.csv` (= T12c).",
                  "Baseline condition; 10\\,s grid windows with a value; excluded record--lead pairs not scored. Slope: OLS of estimate on reference; $r$: Pearson; ref SD: SD of the "
                  "reference over the pair's labelled windows. Learned-1L (pretrained), Learned-2L (pretrained): mean $\\pm$ SD over three training seeds.", size="\\scriptsize")
        for r in ref.itertuples():
            cells = []
            for p in REP:
                z = sel(B, record=r.record, lead=r.lead, pipeline=p).set_index("seed").reindex(seeds(p))
                cells += [pm(z[c], d) for c, d in cols]
            t.add(r.lead, r.record, f"{r.ref_sd:.3f}", *cells)
        tabs.append((title, t))
    d = Table("T14_9d_appx_records_alarms", "tab:appx-records-alarms", "Alarms per record--lead pair, baseline condition.",
              ["Lead", "Record", "GS episodes"] + [f"{NAME[p]}: {c}" for p in REP for c in ("TP", "FN", "FP")], list("llr") + ["r"] * 9,
              "From the stored tier-1 alarm files; TP / FN per gold-standard episode, FP = alarms on that pair overlapping no episode; summed per lead = T5c. "
              "Source `partB_per_pair_all.csv` (= T12d).",
              "Baseline condition; stored alarms (as Table~\\ref{tab:t5c_per_lead}); TP and FN per gold-standard episode of the pair; FP: alarms on the pair overlapping no episode. "
              "Summed per lead they give Table~\\ref{tab:t5c_per_lead}. Learned-1L (pretrained), Learned-2L (pretrained): mean $\\pm$ SD over three training seeds.", size="\\scriptsize")
    for r in ref.itertuples():
        cells = []
        for p in REP:
            z = sel(B, record=r.record, lead=r.lead, pipeline=p).set_index("seed").reindex(seeds(p))
            cells += [pm(z.TP, 1), pm(z.FN, 1), pm(z.FP, 1)]
        d.add(r.lead, r.record, str(int(r.gs_episodes)), *cells)
    tabs.append(("T12d. Alarms", d))
    g = Table("T14_9g_appx_records_fn", "tab:appx-records-fn", "Missed episodes (FN) per record--lead pair, baseline condition.",
              ["Lead", "Record", "GS episodes", "Fiducial", "Learned-1L (pretrained): S1 / S2 / S3 (mean)", "Learned-2L (pretrained): S1 / S2 / S3 (mean)"], list("llrrrr"),
              "Pairs with at least one gold-standard episode. Source `partD2_fn_per_pair_all.csv` (condition clean; = T12g baseline columns).",
              "Baseline condition; record--lead pairs with at least one gold-standard episode. Learned: FN per training seed and their mean.", size="\\scriptsize")
    for r in ref[ref.gs_episodes > 0].itertuples():
        cells = []
        for p in REP:
            z = sel(D2, condition="clean", pipeline=p, record=r.record, lead=r.lead).set_index("seed").reindex(seeds(p))
            cells.append(str(int(z.FN.iloc[0])) if p == "NK-PR" else " / ".join(str(int(v)) for v in z.FN) + f" ({z.FN.mean():.1f})")
        g.add(r.lead, r.record, str(int(r.gs_episodes)), *cells)
    tabs.append(("T12g. FN episodes", g))
    h = Table("T14_9h1_appx_records_fp", "tab:appx-records-fp", "False-positive alarms per record--lead pair, baseline condition.",
              ["Lead", "Record"] + [f"{NAME[p]}: {c}" for p in REP for c in ("FP", "total (s)")], list("ll") + ["r"] * 6,
              "Count and total duration (s) of FP alarms (stored tier-1 alarm files). Pairs with no FP in any pipeline omitted. A seed with no FP on a pair counts as 0. "
              "Source `partD3_fp_per_pair_all.csv` (condition clean; = T12h baseline rows).",
              "Baseline condition; count and total duration of false-positive alarms (stored alarms). Pairs without a false positive in any pipeline omitted. "
              "Learned-1L (pretrained), Learned-2L (pretrained): mean $\\pm$ SD over three training seeds (a seed without a false positive on the pair counts as 0).", size="\\scriptsize")
    for r in ref.itertuples():
        cells, anyfp = [], False
        for p in REP:
            z = sel(D3, condition="clean", pipeline=p, record=r.record, lead=r.lead).set_index("seed").reindex(seeds(p)).fillna({"FP": 0, "FP_total_s": 0})
            anyfp |= bool(z.FP.sum())
            cells += [pm(z.FP, 1), pm(z.FP_total_s, 0)]
        if anyfp:
            h.add(r.lead, r.record, *cells)
    tabs.append(("T12h (1). FP alarms", h))
    k = Table("T14_9h2_appx_records_fp_long", "tab:appx-records-fp-long", "False-positive alarms longer than 1\\,h, baseline condition.",
              ["Lead", "Record", "Pipeline", "Seed", "Criterion", "Onset (s)", "Duration (s)", "Mean label (mV)", "Mean estimate (mV)"], list("lllllrrrr"),
              "Every baseline FP alarm longer than 3,600 s. Mean label over the alarm's labelled windows; mean estimate over the windows the FSM used (with a value). "
              "Source `partD3_fp_longer_3600s.csv` (condition clean; = T12h baseline rows).",
              "Baseline condition; every false-positive alarm longer than 3{,}600\\,s, per training seed. Mean label: over the alarm's labelled windows; mean estimate: over the windows "
              "the FSM used.", group=2, size="\\scriptsize")
    for r in D3L[D3L.condition == "clean"].sort_values(["lead", "record", "pipeline", "seed", "onset_s"]).itertuples():
        k.add(r.lead, r.record, NAME[r.pipeline], r.seed if r.seed != "-" else "–", CRN.get(r.criterion, r.criterion), f"{r.onset_s:,.0f}", f"{r.duration_s:,.0f}",
              f"{r.mean_label:+.3f}", f"{r.mean_est:+.3f}")
    tabs.append(("T12h (2). FP alarms longer than 3,600 s", k))
    for title, t in tabs:
        t.write_tex()
        md += t.md(f"{title} (`{t.label}`)")
    return md


# ------------------------------------------------------------------ 10 / 11. figure data
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def figdata(S):
    FIG.mkdir(parents=True, exist_ok=True)
    src = RUNS / "step7_t12/partA_hist2d_all.csv"
    shutil.copyfile(src, FIG / "scatter_hist2d_baseline.csv")
    check(sha(src) == sha(FIG / "scatter_hist2d_baseline.csv"), "figdata: scatter_hist2d_baseline.csv is a byte copy of step7_t12/partA_hist2d_all.csv")
    A = S["A"]
    rows = []
    for L in LEADS:
        for p in REP:
            a = sel(A, lead=L, pipeline=p).set_index("seed").reindex(seeds(p))
            for s, r in a.iterrows():
                rows.append(dict(lead=L, pipeline=p, name=NAME[p], seed=s, n=int(r.n), slope=r.slope, intercept=r.intercept, r=r.r, outside_pm06=int(r.outside_range)))
            if p != "NK-PR":
                rows.append(dict(lead=L, pipeline=p, name=NAME[p], seed="mean", n=int(a.n.iloc[0]), slope=a.slope.mean(), intercept=a.intercept.mean(), r=a.r.mean(),
                                 outside_pm06=a.outside_range.mean()))
    pd.DataFrame(rows).to_csv(FIG / "scatter_fit_baseline.csv", index=False, lineterminator="\n")
    src = RUNS / "step7_t10/T10_A4b_sweep.csv"
    shutil.copyfile(src, FIG / "T10_A4b_sweep.csv")
    check(sha(src) == sha(FIG / "T10_A4b_sweep.csv"), "figdata: T10_A4b_sweep.csv is a byte copy of step7_t10/T10_A4b_sweep.csv")
    A4b, FS, T5 = S["A4b"], S["FS"], S["T5"]
    keep = ["threshold_db", "pipeline", "seed", "TP", "FP", "FN", "F1", "kept_pct_II", "kept_pct_V2"]
    out = []
    for p, s in (("L1", "S1"), ("L2", "S1"), ("NK-PR", "-")):
        q = (A4b[(A4b.pipeline == p) & (A4b.seed == s)] if p != "NK-PR" else FS)[keep].copy()
        q.insert(2, "name", NAME[p] + ("" if p == "NK-PR" else ", S1"))
        q["gate_anchor"] = "learned grid (sqi_grid)" if p != "NK-PR" else "own NeuroKit anchor (sqi_nk)"
        q["baseline_FP"] = int(sel(T5, pipeline=p, seed=s, condition="clean").FP.iloc[0])
        out.append(q)
    W = pd.concat(out, ignore_index=True).sort_values(["pipeline", "threshold_db"], kind="stable").reset_index(drop=True)
    W.to_csv(FIG / "sqi_sweep.csv", index=False, lineterminator="\n")
    for p, s in (("L1", "S1"), ("L2", "S1"), ("NK-PR", "-")):
        a = W[(W.pipeline == p) & (W.threshold_db == 6)].iloc[0]
        b = sel(T5, pipeline=p, seed=s, condition="gated").iloc[0]
        check(all(int(a[k]) == int(b[k]) for k in ("TP", "FP", "FN")) and abs(a.F1 - b.F1) < 1e-12,
              f"sweep: 6 dB row of {NAME[p]} ({s}) = gated T5 row: {(int(a.TP), int(a.FP), int(a.FN))} vs {(int(b.TP), int(b.FP), int(b.FN))}")
        check(len(W[W.pipeline == p]) == 46 and sorted(W[W.pipeline == p].threshold_db) == list(range(-20, 26)), f"sweep: {NAME[p]} has the 46 thresholds -20..+25 dB")
    for p in ("L1", "L2"):
        x = W[W.pipeline == p].set_index("threshold_db")[keep[3:]]
        y = A4b[(A4b.pipeline == p) & (A4b.seed == "S1")].set_index("threshold_db")[keep[3:]]
        check(x.equals(y.loc[x.index]), f"sweep: exported {NAME[p]} rows = T10_A4b_sweep.csv (TP, FP, FN, F1, kept % II / V2; 46 rows, exact)")
    return W


# ------------------------------------------------------------------ RESULTS_FINAL.md
def upsert(md_text, tag, lines):
    a, b = f"<!-- {tag} -->", f"<!-- /{tag} -->"
    block = a + "\n" + "\n".join(lines).rstrip("\n") + "\n" + b + "\n"
    if a in md_text:
        x, rest = md_text.split(a, 1)
        tail = rest.split(b, 1)[1].lstrip("\n")
        return x + block + ("\n" + tail if tail else "")
    return md_text.rstrip("\n") + "\n\n" + block


SOURCES = {
    "t14_accuracy": "step7/T1_regression_per_seed.csv (coverage, n, MAE, RMSE, bias, slope, r); step7_t12/partA_fit_all.csv (intercept)",
    "t14_artifact_mae": "step7_rest/T4_noise_per_seed.csv (table, burst-full line); step7_t13/partA3_basegate_x_artgate.csv (gate line)",
    "t14_inside_outside": "step7_t12/partC_inside_outside_all.csv (clean)",
    "t14_near_threshold": "step7_t11/part1_near_all.csv (clean; a); step7_t11/part1_crossing_all.csv (clean, region all; b)",
    "t14_tp_fn": "step7_t11/part2a_episodes_all.csv (clean); step7_t12/partD1_summary.csv (clean, dominant criterion)",
    "t14_fp": "step7_t11/part2b_fp_alarms_all.csv; step7_t12/partD3_fp_per_pair_all.csv; step7_t11/part1_crossing_all.csv; step7_t11/part2c_tp_alarms_all.csv; "
              "step7_t11/part2a_episodes_all.csv (all clean)",
    "t14_text": "step7_t11/part1_crossing_all.csv; step7_t11/part2a_episodes_all.csv; step7_t11/part2c_tp_alarms_all.csv; step7_t12/partB_ge020_share_by_record.csv; "
                "step7_t12/partB_per_pair_all.csv (all clean)",
    "t14_appendix_gating": "step7_t13/partA1_burst_overlap.csv, partA2_burst_x_artgate.csv, partA3_basegate_x_artgate.csv, partA3_by_burst.csv, partA4_per_pair.csv, "
                           "partB_error_2x2_all.csv, partC_alarms_all.csv",
    "t14_appendix_records": "step7_t12/partB_per_pair_all.csv, partB_ge020_share_by_record.csv, partD2_fn_per_pair_all.csv, partD3_fp_per_pair_all.csv, "
                            "partD3_fp_longer_3600s.csv (clean rows)",
    "figdata": "step7_t12/partA_hist2d_all.csv (copy), step7_t12/partA_fit_all.csv; step7_t10/T10_A4b_sweep.csv (copy + learned rows); "
               "step7_t14/T14_fiducial_sweep.csv (Fiducial rows); step7/T5_alarms_per_seed.csv (baseline_FP)",
}


def blocks_of(text):
    return dict(re.findall(r"<!-- (\w+) -->\n(.*?)<!-- /\1 -->", text, flags=re.S))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for m in ("DONE_t14", "FAILED_t14"):
        (OUT / m).unlink(missing_ok=True)
    if not (OUT / "DONE_sweep").exists():
        sys.exit("run fin_step7_t14_sweep.py first")
    S = load()
    head = subprocess.run(["git", "-C", str(REPO), "show", "HEAD:docs/RESULTS_FINAL.md"], capture_output=True, text=True, check=True).stdout
    old = MD.read_text()
    old_blocks = {k: v for k, v in blocks_of(head).items() if not k.startswith("t14_")}
    new = old
    for tag, fn in (("t14_accuracy", b_accuracy), ("t14_artifact_mae", b_artifact), ("t14_inside_outside", b_inside), ("t14_near_threshold", b_near),
                    ("t14_tp_fn", b_tpfn), ("t14_fp", b_fp), ("t14_text", b_text), ("t14_appendix_gating", b_appx_gating),
                    ("t14_appendix_records", b_appx_records)):
        new = upsert(new, tag, fn(S))
    W = figdata(S)
    nb = blocks_of(new)
    check(all(nb.get(k) == v for k, v in old_blocks.items()) and len(old_blocks) == 12,
          f"RESULTS_FINAL.md: the {len(old_blocks)} existing blocks are byte-identical to HEAD")
    pre = head.split("<!-- t14_accuracy -->")[0].rstrip("\n")
    check(new.startswith(pre) and new.split("<!-- t14_accuracy -->")[0].rstrip("\n") == pre,
          "RESULTS_FINAL.md: everything before the first t14 block is byte-identical to HEAD (new blocks only appended)")
    changed = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "docs/thesis_tables"], capture_output=True, text=True).stdout.split("\n")
    modified = [l for l in changed if l.strip() and not l.startswith("??")]
    untracked_non_t14 = [l for l in changed if l.startswith("??") and "T14_" not in l]
    check(not modified and not untracked_non_t14, f"docs/thesis_tables: no existing table modified (git status: {len(modified)} modified, only T14_*.tex new)")
    if all(c.startswith("PASS") for c in CHK):
        MD.write_text(new)
    src = ["", "Sources per block (Tasks/final/runs/):"] + [f"  {k}: {v}" for k, v in SOURCES.items()]
    (OUT / "CHECKS.txt").write_text(f"fin_step7_t14.py, {STAMP}\n" + "\n".join(CHK + src) + "\n")
    print("\n".join(CHK))
    ok = all(c.startswith("PASS") for c in CHK)
    (OUT / ("DONE_t14" if ok else "FAILED_t14")).write_text(STAMP + "\n")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
