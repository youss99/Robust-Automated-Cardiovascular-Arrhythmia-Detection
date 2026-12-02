#!/usr/bin/env python3
"""T14 item 11: Fiducial added to the A4b SQI-threshold sweep (scoring only).

The stored step-5 artifact-condition Fiducial values (nk_values_noisy42.csv.gz, column NKPR, seed 42) go through tier 1's FSM call with
Fiducial's own gate (SQI from rodrigues2021 artifact peaks at the NeuroKit anchor, column sqi_nk), exactly as tier 1's gated Fiducial row,
at the 46 thresholds of A4b (-20 to +25 dB, 1 dB steps). The threshold is set the way fin_step7_t10_fig1.py set it for the learned rows
(T.THR, read by T.fsm at call time). No new model, prediction or NeuroKit value.
Kept % per lead: share of the labelled set A windows (excluded pairs out, 15 records) whose Fiducial gate value (sqi_nk) is finite and
>= the threshold. (The learned rows' kept % in T10_A4b_sweep.csv uses sqi_grid at the learned anchor.)
Control (written before the sweep, stops the run): at 6 dB the result equals tier 1's stored gated Fiducial row (T5_alarms_per_seed.csv).
Output: Tasks/final/runs/step7_t14/T14_fiducial_sweep.csv, SWEEP_CHECKS.txt, DONE_sweep.
Usage: setsid nohup <repo .venv>/bin/python -u -W ignore fin_step7_t14_sweep.py > <out>/sweep.log 2>&1 < /dev/null &"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fin_step7_tier1 as T  # noqa: E402  (patches the SQI call exactly as tier 1 did)

OUT = Path("/home/student/GIT/Tasks/final/runs/step7_t14")
SWEEP = list(range(-20, 26))


def fiducial_rows(V, M):
    """Tier 1's gated Fiducial FSM call (alarms_all, NK branch), unchanged; the threshold is T.THR."""
    rows = []
    for (rec, L), g in V[V.nk_window].groupby(["record", "lead"]):
        g = g.sort_values("k")
        rows += T.fsm(rec, L, g.anchor_nk, g["NKPR"], M[(rec, L)])
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for m in ("DONE_sweep", "FAILED_sweep"):
        (OUT / m).unlink(missing_ok=True)
    V = pd.read_csv(T.S5 / "nk_values_noisy42.csv.gz")
    M = T.memos(V, "anchor_nk", "sqi_nk")
    Lb = T.labels()
    base = {}
    for L in T.LEADS:
        b = Lb[["record", "k", f"oracle_{L}_mV"]].rename(columns={f"oracle_{L}_mV": "y"})
        b = b[b.record.isin(T.RECS) & ~b.record.map(lambda r: (r, L) in T.MASK) & b.y.notna()]
        base[L] = b.merge(V[V.lead == L][["record", "k", "sqi_nk"]], on=["record", "k"], how="left", validate="1:1")
    R5 = pd.read_csv(T.OUT / "T5_alarms_per_seed.csv")
    want = R5[(R5.pipeline == "NK-PR") & (R5.condition == "gated")].iloc[0]
    chk = []
    rows = []
    for thr in [6] + [t for t in SWEEP if t != 6]:  # 6 dB first: the control
        T.THR = float(thr)
        _, _, met = T.score(fiducial_rows(V, M))
        rec = dict(threshold_db=thr, pipeline="NK-PR", seed="-", **met)
        for L in T.LEADS:
            s = base[L].sqi_nk.to_numpy(float)
            keep = np.isfinite(s) & (s >= T.THR)
            rec[f"kept_pct_{L}"] = 100 * keep.mean()
            rec[f"n_labelled_{L}"] = len(s)
        rows.append(rec)
        if thr == 6:
            got = tuple(int(met[k]) for k in ("TP", "FP", "FN", "Ignored"))
            exp = tuple(int(want[k]) for k in ("TP", "FP", "FN", "Ignored"))
            ok = got == exp and abs(met["F1"] - want["F1"]) < 1e-12
            chk.append(f"{'PASS' if ok else 'FAIL'}  control: Fiducial at 6 dB through the sweep path = tier-1 gated Fiducial (T5_alarms_per_seed.csv): {got} vs {exp}")
            (OUT / "SWEEP_CHECKS.txt").write_text("\n".join(chk) + "\n")
            if not ok:
                (OUT / "FAILED_sweep").write_text("control failed\n")
                return False
        print(time.strftime("%T"), "sweep", thr, met["TP"], met["FP"], met["FN"], flush=True)
    T.THR = 6.0
    S = pd.DataFrame(rows).sort_values("threshold_db").reset_index(drop=True)
    chk.append(f"{'PASS' if sorted(S.threshold_db) == SWEEP else 'FAIL'}  46 thresholds, -20 to +25 dB in 1 dB steps ({len(S)} rows)")
    S.to_csv(OUT / "T14_fiducial_sweep.csv", index=False, lineterminator="\n")
    (OUT / "SWEEP_CHECKS.txt").write_text("\n".join(chk) + "\n")
    if not all(c.startswith("PASS") for c in chk):
        (OUT / "FAILED_sweep").write_text("check failed\n")
        return False
    (OUT / "DONE_sweep").write_text(time.strftime("%F %T") + "\n")
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
