#!/usr/bin/env python3
"""Final runs, step 7, T5c (user, 2026-11-25): T5 per lead. Lead II (69 ischemic episodes) and lead V2 (32) separately, baseline / artifact / gated,
noise seed 42; Fiducial, Learned-1L (pretrained), Learned-2L (pretrained); learned rows mean +- SD (ddof 1) over S1-S3. Monitor: not available per lead.

No reruns: tier 1's stored alarm files (Tasks/final/runs/step7/alarms/{NK-PR,L1,L2}_*_{clean,noisy,gated}.csv, masked pairs already removed) are
scored with tier 1's scorer in the own-lead scopes own_II / own_V2 (that lead's alarms against that lead's episodes, the scorer's lead-wise path;
the appendix per-record table uses the same call). Metrics as T5: TP, FP, FN, P, R, F1, IoU, duration Se, duration +P, redundant (Ignored).
Checks (stop on failure, nothing written to docs): each stored file scored in the FULL scope reproduces its T5 row (T5_alarms_per_seed.csv);
II + V2 = the T5 union TP / FP / FN / redundant in every seed row; TP + FN = the lead's episodes (69, 32) in every row; gated S1 per-lead totals
equal the appendix per-record table; temporal components (tTP, tFP, tFN) of II + V2 = FULL, so the union IoU / duration Se / +P follow from them.
Output: Tasks/final/runs/step7_t5c/ (per-seed CSV, CHECKS.txt, DONE); RESULTS_FINAL.md block <!-- t5c --> after the T5 note (no other byte of the
file changes: checked); docs/thesis_tables/T5c_alarms_per_lead.tex (new file; no other table touched).
Usage: <repo .venv>/bin/python -u -W ignore src/scripts/final/fin_step7_t5c.py"""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fin_step7_tier1 as T  # noqa: E402  (module level: constants, GS, scorer; main() not run)

K = T.K
OUT = Path("/home/student/GIT/Tasks/final/runs/step7_t5c")
SCRIPT = "src/scripts/final/fin_step7_t5c.py"
PIPES = [("NK-PR", "Fiducial", ("-",)), ("L1", "Learned-1L (pretrained)", T.SEEDS), ("L2", "Learned-2L (pretrained)", T.SEEDS)]
CONDS = [("clean", "baseline"), ("noisy", "artifact"), ("gated", "gated")]
EPIS = {"II": 69, "V2": 32}
KEYS = ["TP", "FP", "FN", "Ignored"]


def comps(al, scope):
    return T.per_record_components(T.gs_scope(T.GS, scope), K.scope_filter(al, scope), T.DUR, scope, T.MASK, T.RECS)


def main():
    t5 = pd.read_csv(T.OUT / "T5_alarms_per_seed.csv")
    app = pd.read_csv(Path("/home/student/GIT/Tasks/final/runs/step7_appendix/appendix_per_record.csv"))
    rows, lines, ok = [], [], True

    def check(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        lines.append(f"{'PASS' if cond else 'FAIL'}  {msg}")

    for pipe, _, seeds in PIPES:
        for s in seeds:
            for cond, _ in CONDS:
                f = T.OUT / "alarms" / (f"{pipe}_{cond}.csv" if s == "-" else f"{pipe}_{s}_{cond}.csv")
                al = pd.read_csv(f)
                ref = t5[(t5.pipeline == pipe) & (t5.seed == s) & (t5.condition == cond)].iloc[0]
                cf = comps(al, "FULL")
                mf = T.metrics_from_components(cf)
                check(all(mf[k] == int(ref[k]) for k in KEYS) and np.isclose(mf["IoU_whole_record"], ref.IoU_whole_record)
                      and np.isclose(mf["sensitivity"], ref.sensitivity) and np.isclose(mf["PPV_time"], ref.PPV_time),
                      f"{pipe} {s} {cond}: stored alarms, FULL scope, reproduce the T5 row ({mf['TP']}/{mf['FP']}/{mf['FN']}, redundant {mf['Ignored']})")
                per = {}
                for L in T.LEADS:
                    c = comps(al, f"own_{L}")
                    m = T.metrics_from_components(c)
                    per[L] = (c, m)
                    rows.append(dict(pipeline=pipe, seed=s, condition=cond, lead=L, pairs=len(K.universe_pairs(f"own_{L}", T.MASK, T.RECS)),
                                     episodes=int(m["TP"] + m["FN"]), **{k: m[k] for k in ("TP", "FP", "FN", "Ignored", "precision", "recall", "F1",
                                                                                         "IoU_whole_record", "sensitivity", "PPV_time")},
                                     tTP=c.tTP.sum(), tFP=c.tFP.sum(), tFN=c.tFN.sum()))
                    check(m["TP"] + m["FN"] == EPIS[L], f"{pipe} {s} {cond} {L}: TP + FN = {m['TP'] + m['FN']} = {EPIS[L]} episodes")
                add = {k: per["II"][1][k] + per["V2"][1][k] for k in KEYS}
                check(all(add[k] == int(ref[k]) for k in KEYS), f"{pipe} {s} {cond}: II + V2 = T5 union {tuple(add[k] for k in KEYS)} vs {tuple(int(ref[k]) for k in KEYS)}")
                tsum = [per["II"][0][k].sum() + per["V2"][0][k].sum() for k in ("tTP", "tFP", "tFN")]
                check(np.allclose(tsum, [cf[k].sum() for k in ("tTP", "tFP", "tFN")]), f"{pipe} {s} {cond}: temporal components II + V2 = FULL")
                if cond == "gated" and s in ("-", "S1"):
                    name = {"NK-PR": "Fiducial", "L1": "L1", "L2": "L2"}[pipe]
                    for L in T.LEADS:
                        g = app[(app.system == name) & (app.lead == L) & ~app.masked]
                        got, want = tuple(per[L][1][k] for k in ("TP", "FP", "FN")), (int(g.TP.sum()), int(g.FP.sum()), int(g.FN.sum()))
                        check(got == want, f"{pipe} {s} gated {L}: per-lead totals {got} equal the appendix per-record table {want}")
    R = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "CHECKS.txt").write_text("\n".join(lines) + "\n")
    n_fail = sum(not x.startswith("PASS") for x in lines)
    print(f"{len(lines)} checks, {n_fail} failed")
    if not ok:
        print("\n".join(x for x in lines if not x.startswith("PASS")))
        sys.exit(1)
    R.to_csv(OUT / "T5c_alarms_per_lead_per_seed.csv", index=False)

    pairs = {L: int(R[R.lead == L].pairs.iloc[0]) for L in T.LEADS}
    stamp = time.strftime("%F %T")
    # ---------------------------------------------------------------- markdown block
    md = ["<!-- t5c -->", "### T5c. Alarms per lead (lead II and lead V2 separately)", "",
          f"Generated {stamp} by `{SCRIPT}` (VM) from tier 1's stored alarm files (no reruns). Each lead's alarms scored against that lead's ischemic episodes "
          f"(own-lead scope): lead II {EPIS['II']} episodes in {pairs['II']} record–lead pairs, lead V2 {EPIS['V2']} episodes in {pairs['V2']} pairs (excluded pairs left out). "
          "Same scorer and metrics as T5; noise seed 42; gate as T5. Learned rows: mean ± SD (ddof 1) over S1–S3; per-seed values in "
          "`Tasks/final/runs/step7_t5c/`. Monitor: not available per lead. Check: II + V2 = the T5 union TP, FP, FN and redundant in every seed row "
          f"(`Tasks/final/runs/step7_t5c/CHECKS.txt`, {len(lines)} checks passed).", "",
          "| lead | condition | pipeline | TP | FP | FN | precision | recall | F1 | IoU | duration Se | duration +P | redundant |",
          "|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for L in T.LEADS:
        for cond, cname in CONDS:
            for pipe, pname, _ in PIPES:
                q = R[(R.pipeline == pipe) & (R.condition == cond) & (R.lead == L)]
                md.append(f"| {L} | {cname} | {pname} | {T.pm(q.TP, 1)} | {T.pm(q.FP, 1)} | {T.pm(q.FN, 1)} | {T.pm(q.precision)} | {T.pm(q.recall)} | "
                          f"{T.pm(q.F1)} | {T.pm(q.IoU_whole_record)} | {T.pm(q.sensitivity)} | {T.pm(q.PPV_time)} | {T.pm(q.Ignored, 1)} |")
    md.append("<!-- /t5c -->")
    block = "\n".join(md) + "\n"
    old = T.MD.read_text()
    if "<!-- t5c -->" in old:
        a, rest = old.split("<!-- t5c -->", 1)
        base = a + rest.split("<!-- /t5c -->\n", 1)[1].lstrip("\n")
    else:
        base = old
    anchor = "<!-- /t5_temporal -->\n"
    assert base.count(anchor) == 1
    i = base.index(anchor) + len(anchor)
    new = base[:i] + "\n" + block + base[i:]
    # nothing else in the file changes: removing the block gives the file without it back
    assert new.replace("\n" + block, "", 1) == base
    # ---------------------------------------------------------------- tex
    tex_dir = T.TEX
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tex_dir.glob("*.tex") if p.name != "T5c_alarms_per_lead.tex"}
    body = []
    for i, L in enumerate(T.LEADS):
        for j, (cond, cname) in enumerate(CONDS):
            if i or j:
                body.append("MIDRULE")
            for k, (pipe, pname, _) in enumerate(PIPES):
                q = R[(R.pipeline == pipe) & (R.condition == cond) & (R.lead == L)]
                lead_cell = (f"{L} ({EPIS[L]})" if j == 0 else "") if k == 0 else ""
                cond_cell = cname.capitalize() if k == 0 else ""
                body.append(f"{lead_cell} & {cond_cell} & {pname} & {T.tpm(q.TP, 1)} & {T.tpm(q.FP, 1)} & {T.tpm(q.FN, 1)} & {T.tpm(q.precision)} & {T.tpm(q.recall)} & "
                            f"{T.tpm(q.F1)} & {T.tpm(q.IoU_whole_record)} & {T.tpm(q.sensitivity)} & {T.tpm(q.PPV_time)} & {T.tpm(q.Ignored, 1)}")
    note = (f"Each lead's alarms scored against that lead's ischemic episodes: lead II {EPIS['II']} episodes in {pairs['II']} record--lead pairs, lead V2 {EPIS['V2']} episodes "
            f"in {pairs['V2']} pairs (excluded pairs left out). Same alarms, scorer and metrics as Table~\\ref{{tab:t5_alarms}}; lead II + lead V2 = its TP, FP, FN and "
            "redundant counts. Precision (P) = TP/(TP+FP); recall (R) = TP/(TP+FN). Artifact: NSTDB em, seed 42; gated: SQI from rodrigues2021 R-peaks, 6\\,dB. "
            "Dur.\\ Se / +P: duration sensitivity / positive predictivity. Redundant: extra alarms inside an already-detected episode. Monitor: not available per lead. "
            "Learned-1L (pretrained), Learned-2L (pretrained): mean $\\pm$ SD over three training seeds.")
    tex = [f"% T5c_alarms_per_lead: generated {stamp} by {SCRIPT} (VM). Needs \\usepackage{{booktabs}}.",
           "\\begin{table}[htbp]", "\\centering", "\\small", "\\caption{Ischemic episode alarms per lead: baseline, artifact and gated (T5c).}",
           "\\label{tab:t5c_per_lead}", "\\begin{tabular}{lllrrrrrrrrrr}", "\\toprule",
           "Lead (episodes) & Condition & Pipeline & TP & FP & FN & P & R & F1 & IoU & Dur.\\ Se & Dur.\\ +P & Redundant \\\\", "\\midrule"]
    tex += ["\\midrule" if b == "MIDRULE" else b + " \\\\" for b in body]
    tex += ["\\bottomrule", "\\end{tabular}", "", f"\\par\\smallskip\\footnotesize {note}", "\\end{table}", ""]
    (tex_dir / "T5c_alarms_per_lead.tex").write_text("\n".join(tex))
    T.MD.write_text(new)
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tex_dir.glob("*.tex") if p.name != "T5c_alarms_per_lead.tex"}
    assert before == after, "another thesis table changed"
    (OUT / "DONE").write_text(f"{stamp}\n")
    print(f"T5c written: RESULTS_FINAL.md block <!-- t5c -->, {tex_dir / 'T5c_alarms_per_lead.tex'}; per-seed CSV in {OUT}")


if __name__ == "__main__":
    main()
