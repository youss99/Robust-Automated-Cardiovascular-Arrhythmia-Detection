#!/usr/bin/env python3
"""T14 Table 6 check (2026-12-03): does the estimate stay past the threshold long enough in any missed (FN) gold-standard episode? Baseline.

Read only: Tasks/final/runs/step7_t11/part2a_episodes_all.csv (T11, commit bc607f8; condition clean). No model, prediction, FSM or alarm rerun.
Per FN episode (outcome from the stored tier-1 alarm files, scorer's matcher; = T5c / T11d): est_persist_s = the estimate's longest run past the
episode's own threshold inside the episode = 10 s x (consecutive windows meeting the criterion - 1), windows without a value skipped (neither count
nor reset); episode = window centre (k x 10 s + 5 s) in [onset_breach_s, end_actual_s]. Meets = est_persist_s >= required_s (60 s for the 1-min
criteria, 600 s for >= +0.1 mV for 10 min). All three criteria.
Checks: required_s matches the criterion; est_persist_s = 10 x (est_run_windows - 1); est_reaches = (est_persist_s >= required_s); FN per lead and
seed = T12g (step7_t12/partD2_fn_per_pair_all.csv summed over the pairs) and = T5c FN.
Output: Tasks/final/runs/step7_t14/fn_persist_counts.csv, fn_persist_exceptions.csv, FN_PERSIST_CHECKS.txt; the note at the end of the
t14_tp_fn block of docs/RESULTS_FINAL.md (note() is also called by fin_step7_t14.py, so a rerun of it keeps the note)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = Path("/home/student/GIT/Tasks/final/runs")
OUT = RUNS / "step7_t14"
MD = Path(__file__).resolve().parents[3] / "docs" / "RESULTS_FINAL.md"
NAME = {"NK-PR": "Fiducial", "L1": "Learned-1L (pretrained)", "L2": "Learned-2L (pretrained)"}
CRIT = {"≤ -0.1 mV · 1 min": 60.0, "≥ 0.1 mV · 10 min": 600.0, "≥ 0.2 mV · 1 min": 60.0}
CRN = {"≤ -0.1 mV · 1 min": "≤ −0.1 mV · 1 min", "≥ 0.1 mV · 10 min": "≥ +0.1 mV · 10 min", "≥ 0.2 mV · 1 min": "≥ +0.2 mV · 1 min"}
GROUPS = [(L, p, s) for L in ("II", "V2") for p, ss in (("NK-PR", ["-"]), ("L1", ["S1", "S2", "S3"]), ("L2", ["S1", "S2", "S3"])) for s in ss]
HEAD = "### Note: estimate persistence in missed episodes (Table 6 check, 2026-12-03)"


def compute():
    E = pd.read_csv(RUNS / "step7_t11/part2a_episodes_all.csv", dtype={"seed": str})
    E = E[E.condition == "clean"]
    D2 = pd.read_csv(RUNS / "step7_t12/partD2_fn_per_pair_all.csv", dtype={"seed": str})
    T5c = pd.read_csv(RUNS / "step7_t5c/T5c_alarms_per_lead_per_seed.csv", dtype={"seed": str})
    chk = [("required_s = 60 / 600 s by criterion, every episode row", bool((E.criterion.map(CRIT) == E.required_s).all())),
           ("est_persist_s = 10 s x (est_run_windows - 1) (0 when no window meets), every row",
            bool((np.where(E.est_run_windows > 0, 10.0 * (E.est_run_windows - 1), 0.0) == E.est_persist_s).all())),
           ("est_reaches = (est_persist_s >= required_s), every row", bool(((E.est_persist_s >= E.required_s) == E.est_reaches).all()))]
    rows, exc = [], []
    for L, p, s in GROUPS:
        g = E[(E.lead == L) & (E.pipeline == p) & (E.seed == s)]
        f = g[g.outcome == "FN"]
        meet = f[f.est_persist_s >= f.required_s]
        exc.append(meet)
        d2 = int(D2[(D2.condition == "clean") & (D2.lead == L) & (D2.pipeline == p) & (D2.seed == s)].FN.sum())
        t5 = int(T5c[(T5c.condition == "clean") & (T5c.lead == L) & (T5c.pipeline == p) & (T5c.seed == s)].FN.iloc[0])
        chk.append((f"{L} {NAME[p]} {s}: FN {len(f)} = T12g {d2} = T5c {t5}; {len(g)} episodes", len(f) == d2 == t5 and len(g) == {"II": 69, "V2": 32}[L]))
        r = dict(lead=L, pipeline=p, name=NAME[p], seed=s, FN=len(f), meeting=len(meet), max_run_s=f.est_persist_s.max())
        for c in CRIT:
            fc = f[f.criterion == c]
            r[f"FN {CRN[c]}"] = len(fc)
            r[f"max run {CRN[c]} (s)"] = fc.est_persist_s.max() if len(fc) else np.nan
        rows.append(r)
    X = pd.concat(exc)[["record", "lead", "pipeline", "seed", "criterion", "onset_breach_s", "onset_actual_s", "end_actual_s", "est_persist_s", "required_s", "outcome"]]
    return pd.DataFrame(rows), X, chk


def note(C=None, X=None):
    """Markdown lines of the note, from the saved counts (or the given frames)."""
    C = pd.read_csv(OUT / "fn_persist_counts.csv", dtype={"seed": str}) if C is None else C
    X = pd.read_csv(OUT / "fn_persist_exceptions.csv", dtype={"seed": str}) if X is None else X
    f0 = lambda v: "–" if pd.isna(v) else f"{v:,.0f}"
    out = [HEAD, "",
           "Definition (as T11d): for each missed (FN) gold-standard episode in the baseline condition, all three criteria, the estimate's longest run past the "
           "episode's own threshold inside the episode = 10 s × (consecutive windows whose estimate meets the criterion − 1); windows without a value are skipped "
           "(they neither count nor reset). Episode = FSM windows whose centre (k × 10 s + 5 s) lies in [`onset_breach_s`, `end_actual_s`] (first breach to the "
           "actual end of the gold-standard episode). Meets = longest run ≥ the criterion's required duration (60 s for ≤ −0.1 mV · 1 min and ≥ +0.2 mV · 1 min; "
           "600 s for ≥ +0.1 mV · 10 min). Outcome from the stored tier-1 alarm files (= T5c). "
           "Source: `step7_t11/part2a_episodes_all.csv` (`est_persist_s`, `required_s`; T11, commit bc607f8); script `src/scripts/final/fin_step7_t14_fn_persist.py`. "
           "FN counts = T12g and T5c in every row.", "",
           "| lead | pipeline | seed | FN | meeting | max longest run (s) | max run, ≤ −0.1 mV · 1 min (s) | max run, ≥ +0.1 mV · 10 min (s) | max run, ≥ +0.2 mV · 1 min (s) |",
           "|---|---|---|--:|--:|--:|--:|--:|--:|"]
    for r in C.itertuples(index=False):
        d = dict(zip(C.columns, r))
        out.append(f"| {d['lead']} | {d['name']} | {d['seed'] if d['seed'] != '-' else '–'} | {d['FN']} | {d['meeting']} | {f0(d['max_run_s'])} | "
                   + " | ".join(f"{f0(d[f'max run {CRN[c]} (s)'])} ({d[f'FN {CRN[c]}']})" for c in CRIT) + " |")
    out += ["", "Per-criterion columns: maximum longest run (FN episodes with that criterion in brackets). "
            + (f"Meeting = 0 in all {len(C)} groups: in no missed episode does the estimate stay past the threshold for the required duration."
               if len(X) == 0 else f"{len(X)} FN episodes meet the duration (listed in `Tasks/final/runs/step7_t14/fn_persist_exceptions.csv`)."), ""]
    return out


def insert(lines):
    md = MD.read_text()
    a, b = "<!-- t14_tp_fn -->", "<!-- /t14_tp_fn -->"
    pre, rest = md.split(a, 1)
    body, post = rest.split(b, 1)
    body = body.split(HEAD)[0].rstrip("\n") + "\n\n" + "\n".join(lines).rstrip("\n") + "\n"
    MD.write_text(pre + a + body + b + post)


def main():
    C, X, chk = compute()
    ok = all(v for _, v in chk)
    (OUT / "FN_PERSIST_CHECKS.txt").write_text("\n".join(f"{'PASS' if v else 'FAIL'}  {t}" for t, v in chk) + "\n")
    print((OUT / "FN_PERSIST_CHECKS.txt").read_text())
    if not ok:
        return False
    C.to_csv(OUT / "fn_persist_counts.csv", index=False, lineterminator="\n")
    X.to_csv(OUT / "fn_persist_exceptions.csv", index=False, lineterminator="\n")
    if sys.argv[1:] == ["insert"]:
        insert(note())
    print("\n".join(note()))
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
