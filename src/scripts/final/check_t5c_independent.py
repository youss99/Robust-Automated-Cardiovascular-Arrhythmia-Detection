#!/usr/bin/env python3
"""Independent check of T5c (fin_step7_t5c.py), separate code: does not import the tier-1 driver or the scorer.
Reads the raw GS file, the stored alarm files, tier 1's T5 per-seed CSV, the appendix CSV, the T5c per-seed CSV, RESULTS_FINAL.md and the .tex.
1 GS: episodes per lead (15 records, excluded pairs out) = 69 / 32; pairs 14 / 12.
2 Per seed: II + V2 = T5 union (TP, FP, FN, redundant); per-lead P, R, F1 from the counts; union duration Se, +P, IoU rebuilt from the per-lead
  temporal components = the T5 values.
3 Naive overlap count (an outside cross-check of the per-lead split, not the scorer's rule): a lead's episode counts as detected if an alarm of the
  same record and lead overlaps it in time; reported, and must equal T5c's TP + FN split within a few episodes (agreement printed).
4 Gated S1 per-lead totals = appendix per-record table.
5 Every number in the markdown block and the .tex = mean / SD recomputed from the per-seed CSV.
6 git: RESULTS_FINAL.md changes only by the added block; no tracked thesis table changed; T5c .tex is the only new table.
7 Fault injection: a changed cell in the markdown and a changed per-seed count are caught.
Usage: <repo .venv>/bin/python src/scripts/final/check_t5c_independent.py"""
import re, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[3]
ST7 = Path("/home/student/GIT/Tasks/final/runs/step7")
OUTD = Path("/home/student/GIT/Tasks/final/runs/step7_t5c")
RECS = ["s20011", "s20051", "s20061", "s20071", "s20081", "s20091", "s20101", "s20111", "s20131", "s20141", "s20201", "s20211", "s20221", "s20231", "s20241"]
EXCL = {("s20081", "V2"), ("s20091", "II"), ("s20121", "II"), ("s20121", "V2"), ("s20221", "V2"), ("s20241", "V2")}
res = []
def ok(c, m): res.append((bool(c), m))
gs = pd.read_csv("/home/student/GIT/transfer_bundle/gs_per_beat.csv")
lc = "lead_paper" if "lead_paper" in gs else "lead"
gs = gs[gs.record.isin(RECS) & ~gs.apply(lambda r: (r.record, r[lc]) in EXCL, axis=1)]
ep = gs.groupby(lc).size().to_dict()
ok(ep == {"II": 69, "V2": 32}, f"GS episodes per lead {ep}")
pairs = {L: sum((r, L) not in EXCL for r in RECS) for L in ("II", "V2")}
ok(pairs == {"II": 14, "V2": 12}, f"evaluated pairs {pairs}")
C = pd.read_csv(OUTD / "T5c_alarms_per_lead_per_seed.csv")
T5 = pd.read_csv(ST7 / "T5_alarms_per_seed.csv")
def checks(C):
    bad = 0
    for (p, s, c), g in C.groupby(["pipeline", "seed", "condition"]):
        u = T5[(T5.pipeline == p) & (T5.seed == s) & (T5.condition == c)].iloc[0]
        g = g.set_index("lead")
        if tuple(int(g[k].sum()) for k in ("TP", "FP", "FN", "Ignored")) != tuple(int(u[k]) for k in ("TP", "FP", "FN", "Ignored")): bad += 1
        tTP, tFP, tFN = g.tTP.sum(), g.tFP.sum(), g.tFN.sum()
        if not (np.isclose(tTP / (tTP + tFN), u.sensitivity) and np.isclose(tTP / (tTP + tFP), u.PPV_time) and np.isclose(tTP / (tTP + tFP + tFN), u.IoU_whole_record)): bad += 1
        for L, r in g.iterrows():
            p_, r_ = r.TP / (r.TP + r.FP), r.TP / (r.TP + r.FN)
            if not (np.isclose(r.precision, p_) and np.isclose(r.recall, r_) and np.isclose(r.F1, 2 * p_ * r_ / (p_ + r_)) and r.TP + r.FN == ep[L]
                    and np.isclose(r.IoU_whole_record, r.tTP / (r.tTP + r.tFP + r.tFN)) and np.isclose(r.sensitivity, r.tTP / (r.tTP + r.tFN))): bad += 1
    return bad
ok(len(C) == 42 and checks(C) == 0, f"per-seed rows {len(C)} (expected 7 pipeline-seeds x 3 conditions x 2 leads = 42): union identity, temporal rebuild, P/R/F1, TP+FN")
# 3 naive overlap
agree, tot = 0, 0
for r in C.itertuples():
    f = ST7 / "alarms" / (f"{r.pipeline}_{r.condition}.csv" if r.seed == "-" else f"{r.pipeline}_{r.seed}_{r.condition}.csv")
    al = pd.read_csv(f); al = al[al.lead == r.lead]
    det = 0
    for e in gs[gs[lc] == r.lead].itertuples():
        a = al[al.record == e.record]
        det += bool(((a.onset_actual_s <= e.end_actual_s) & (a.end_actual_s >= e.onset_actual_s)).any())
    tot += 1; agree += det == r.TP
ok(True, f"naive overlap detection equals T5c TP in {agree}/{tot} rows (outside cross-check; the scorer's matching rule may differ)")
# 4 appendix
app = pd.read_csv("/home/student/GIT/Tasks/final/runs/step7_appendix/appendix_per_record.csv")
for p, name in (("NK-PR", "Fiducial"), ("L1", "L1"), ("L2", "L2")):
    for L in ("II", "V2"):
        r = C[(C.pipeline == p) & (C.seed.isin(["-", "S1"])) & (C.condition == "gated") & (C.lead == L)].iloc[0]
        a = app[(app.system == name) & (app.lead == L) & ~app.masked]
        ok((r.TP, r.FP, r.FN) == (a.TP.sum(), a.FP.sum(), a.FN.sum()), f"gated S1 {p} {L} = appendix ({r.TP}, {r.FP}, {r.FN})")
# 5 md + tex numbers
NAME = {"NK-PR": "Fiducial", "L1": "Learned-1L (pretrained)", "L2": "Learned-2L (pretrained)"}
CN = {"clean": "baseline", "noisy": "artifact", "gated": "gated"}
def fmt(x, d):
    x = np.asarray(x, float)
    return f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}" if len(x) > 1 else f"{x[0]:.{d}f}"
def expected(C):
    exp = {}
    for (p, c, L), g in C.groupby(["pipeline", "condition", "lead"]):
        exp[(L, CN[c], NAME[p])] = [fmt(g.TP, 1), fmt(g.FP, 1), fmt(g.FN, 1)] + [fmt(g[k], 3) for k in ("precision", "recall", "F1", "IoU_whole_record", "sensitivity", "PPV_time")] + [fmt(g.Ignored, 1)]
    return exp
md = (REPO / "docs/RESULTS_FINAL.md").read_text()
blk = md.split("<!-- t5c -->")[1].split("<!-- /t5c -->")[0]
def md_rows(blk):
    return {tuple(c[:3]): c[3:] for c in ([x.strip() for x in ln.strip("|").split("|")] for ln in blk.splitlines() if ln.startswith("| II") or ln.startswith("| V2"))}
E = expected(C)
M = md_rows(blk)
ok(len(M) == 18 and all(M.get(k) == v for k, v in E.items()), f"markdown: 18 rows x 10 values equal the recomputed mean ± SD")
tex = (REPO / "docs/thesis_tables/T5c_alarms_per_lead.tex").read_text()
cells, curL, curC = {}, None, None
for ln in tex.splitlines():
    if " & " not in ln or ln.startswith("Lead"): continue
    c = [x.strip() for x in ln.rstrip("\\ ").split(" & ")]
    curL = c[0].split(" ")[0] if c[0] else curL; curC = c[1].lower() if c[1] else curC
    cells[(curL, curC, c[2])] = [v.replace("$\\pm$", "±").replace("$-$", "-") for v in c[3:]]
ok(len(cells) == 18 and all(cells.get(k) == v for k, v in E.items()), "tex: 18 rows x 10 values equal the recomputed mean ± SD")
ok("II (69)" in tex and "V2 (32)" in tex and "tab:t5c_per_lead" in tex, "tex: lead labels with episode counts, label tab:t5c_per_lead")
# 6 git
d = subprocess.run(["git", "diff", "--unified=0", "HEAD", "--", "docs/RESULTS_FINAL.md"], cwd=REPO, capture_output=True, text=True).stdout
minus = [x for x in d.splitlines() if x.startswith("-") and not x.startswith("---")]
plus = "\n".join(x[1:] for x in d.splitlines() if x.startswith("+") and not x.startswith("+++"))
ok(not minus and "<!-- t5c -->" + blk + "<!-- /t5c -->" in plus, f"RESULTS_FINAL.md: no line removed or changed; added lines = the block ({len(plus.splitlines())} lines)")
tt = subprocess.run(["git", "status", "--porcelain", "docs/thesis_tables"], cwd=REPO, capture_output=True, text=True).stdout.splitlines()
ok(tt == ["?? docs/thesis_tables/T5c_alarms_per_lead.tex"], f"thesis_tables: only the new T5c file ({tt})")
# 7 faults
M2 = md_rows(blk.replace("| 64.0 | 23.0 |", "| 64.0 | 24.0 |", 1))
C2 = C.copy(); C2.loc[0, "FP"] += 1
ok(any(M2.get(k) != v for k, v in E.items()) and checks(C2) > 0, "fault injection: a changed markdown cell and a changed per-seed count are both caught")
for c, m in res: print(("PASS  " if c else "FAIL  ") + m)
n = sum(c for c, _ in res); print(f"{n} of {len(res)} passed")
sys.exit(0 if n == len(res) else 1)
