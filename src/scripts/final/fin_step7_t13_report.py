#!/usr/bin/env python3
"""Tables of T13 (fin_step7_t13.py outputs) -> docs/reports/2026-12-02_gating_2x2.md (tables part). Reads only Tasks/final/runs/step7_t13/*.
Learned: per-seed value, then mean ± SD (ddof 1) over S1–S3; one number when the seeds agree. The hand-written part above <!-- tables --> is kept."""
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("/home/student/GIT/Tasks/final/runs/step7_t13")
MD = Path(__file__).resolve().parents[3] / "docs" / "reports" / "2026-12-02_gating_2x2.md"
NAME = {"NK-PR": "Fiducial", "L1": "Learned-1L (pretrained)", "L2": "Learned-2L (pretrained)", "L1supE2E": "Learned-1L (supervised-only)", "L2supE2E": "Learned-2L (supervised-only)"}
MAIN = ["NK-PR", "L1", "L2"]
ALL = MAIN + ["L1supE2E", "L2supE2E"]
COND = {"clean": "baseline", "noisy": "artifact", "gated": "artifact gated", "basegated": "baseline gated (new)"}
CELLS = ["base kept / art kept", "base kept / art rejected", "base rejected / art kept", "base rejected / art rejected"]


def pm(x, d=3):
    x = np.asarray(x, float)
    if len(x) == 0 or not np.isfinite(x).any():
        return "–"
    if len(x) == 1 or np.all(x == x[0]):
        return f"{x[0]:.{d}f}"
    return f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}"


def n_(x):
    return f"{int(x):,}"


def pct(a, b):
    return f"{100 * a / b:.1f}" if b else "–"


def main():
    A1 = pd.read_csv(D / "partA1_burst_overlap.csv")
    A2 = pd.read_csv(D / "partA2_burst_x_artgate.csv")
    A3 = pd.read_csv(D / "partA3_basegate_x_artgate.csv")
    A3b = pd.read_csv(D / "partA3_by_burst.csv")
    A4 = pd.read_csv(D / "partA4_per_pair.csv")
    A5 = pd.read_csv(D / "partA5_inside_gs.csv")
    B = pd.read_csv(D / "partB_error_2x2_all.csv").astype({"seed": str})
    C = pd.read_csv(D / "partC_alarms_all.csv").astype({"seed": str})
    out = ["<!-- tables -->", "## Tables", ""]
    lab = "Labelled set A windows, excluded record–lead pairs not scored, 15 records (II 14 pairs, V2 12). "
    out += ["### T13a. Burst overlap of each window (seed-42 contamination log)", "",
            lab + "Full = the 10 s window lies entirely inside an added burst; partial = 0 < overlap < 10 s; none = no overlap.", "",
            "| lead | windows | full | partial | none |", "|---|--:|--:|--:|--:|"]
    for r in A1.itertuples():
        tot = r.full + r.partial + r.none
        out.append(f"| {r.lead} | {n_(tot)} | {n_(r.full)} ({pct(r.full, tot)} %) | {n_(r.partial)} ({pct(r.partial, tot)} %) | {n_(r.none)} ({pct(r.none, tot)} %) |")
    out += ["", "### T13b. Burst overlap × artifact gate", "",
            lab + "Artifact gate = the thesis gate (6 dB SQI from rodrigues2021 R-peaks of the artifact signal, at the learned grid anchor; no SQI = not kept), as T4/T7.", "",
            "| lead | burst overlap | windows | kept | rejected | rejected % |", "|---|---|--:|--:|--:|--:|"]
    for L in ("II", "V2"):
        for b in ("full", "partial", "none"):
            r = A2[(A2.lead == L) & (A2.burst == b)].iloc[0]
            w = r.art_kept + r.art_rejected
            out.append(f"| {L} | {b} | {n_(w)} | {n_(r.art_kept)} | {n_(r.art_rejected)} | {pct(r.art_rejected, w)} |")
        s = A2[A2.lead == L]
        out.append(f"| {L} | **all** | {n_(s.art_kept.sum() + s.art_rejected.sum())} | {n_(s.art_kept.sum())} | {n_(s.art_rejected.sum())} | {pct(s.art_rejected.sum(), s.art_kept.sum() + s.art_rejected.sum())} |")
    out += ["", "### T13c. Baseline gate × artifact gate", "",
            lab + "Baseline gate = the same SQI and threshold on the baseline (original) signal with the rodrigues2021 R-peaks of the baseline signal, same anchor.", "",
            "| lead | burst overlap | windows | base kept / art kept | base kept / art rejected | base rejected / art kept | base rejected / art rejected | baseline gate rejects |",
            "|---|---|--:|--:|--:|--:|--:|--:|"]
    for L in ("II", "V2"):
        for b in ("all", "full", "partial", "none"):
            r = A3[A3.lead == L].iloc[0] if b == "all" else A3b[(A3b.lead == L) & (A3b.burst == b)].iloc[0]
            w = int(sum(r[c] for c in CELLS))
            rej = int(r["base rejected / art kept"] + r["base rejected / art rejected"])
            out.append(f"| {L} | {'**all**' if b == 'all' else b} | {n_(w)} | " + " | ".join(n_(r[c]) for c in CELLS) + f" | {n_(rej)} ({pct(rej, w)} %) |")
    out += ["", "### T13d. Per record–lead pair: windows rejected by each gate", "",
            lab + "No SQI = the baseline SQI is undefined (fewer than 3 usable beats in the 30 s look-back, or the look-back starts before the record); those windows are rejected.", "",
            "| lead | record | windows | baseline gate rejects | % | of which no SQI | artifact gate rejects | % |", "|---|---|--:|--:|--:|--:|--:|--:|"]
    for r in A4.sort_values(["lead", "record"]).itertuples():
        out.append(f"| {r.lead} | {r.record} | {n_(r.windows)} | {n_(r.base_rejected)} | {r.base_rejected_pct:.1f} | {n_(r.base_no_sqi)} | {n_(r.art_rejected)} | {pct(r.art_rejected, r.windows)} |")
    out += ["", "### T13e. Gated-out windows inside gold-standard episodes", "",
            lab + "Inside = window centre within a gold-standard episode of the same lead, [onset_breach_s, end_actual_s] (as T11).", "",
            "| lead | region | windows | baseline gate rejects | % | artifact gate rejects | % |", "|---|---|--:|--:|--:|--:|--:|"]
    for r in A5.itertuples():
        out.append(f"| {r.lead} | {'inside' if r.inside_gs else 'outside'} | {n_(r.windows)} | {n_(r.base_rejected)} | {pct(r.base_rejected, r.windows)} | {n_(r.art_rejected)} | {pct(r.art_rejected, r.windows)} |")

    order = [("baseline", "ungated"), ("baseline", "gated (baseline gate)"), ("artifact", "ungated"), ("artifact", "gated"),
             ("artifact", "ungated, burst full"), ("artifact", "ungated, burst partial"), ("artifact", "ungated, burst none"), ("baseline", "on artifact-gate-kept windows (supplementary)")]
    out += ["", "### T13f. Estimation error, 2 × 2 (and artifact ungated by burst overlap)", "",
            lab + "Estimates against the baseline labels. Baseline ungated = T1; artifact ungated, gated and burst full = T4. Baseline gated (new): baseline estimates on the windows the baseline gate keeps. "
            "Supplementary last row: baseline estimates on the windows the artifact gate keeps (the artifact-gated window set). n = windows with a value (Fiducial: its own covered windows). "
            "MAE, bias, RMSE in mV. Learned: mean ± SD over S1–S3.", "",
            "| lead | pipeline | signal | condition | windows | n | MAE | bias | RMSE |", "|---|---|---|---|--:|--:|--:|--:|--:|"]
    for L in ("II", "V2"):
        for p in MAIN:
            for j, (sig, cond) in enumerate(order):
                q = B[(B.lead == L) & (B.pipeline == p) & (B.signal == sig) & (B.condition == cond)]
                out.append(f"| {L if j == 0 else ''} | {NAME[p] if j == 0 else ''} | {sig} | {cond} | {n_(q.windows.iloc[0])} | {pm(q.n, 0)} | {pm(q.MAE, 4)} | {pm(q.bias, 4)} | {pm(q.RMSE, 4)} |")
    out += ["", "### T13g. Alarms in four conditions (T5 format, both leads)", "",
            "PROSE FSM, alarms of both leads, each scored against the gold-standard episodes of its own lead; counts pooled over the 26 evaluated record–lead pairs; 101 episodes. "
            "Baseline, artifact and artifact gated: the stored tier-1 alarm files (= T5). Baseline gated (new): baseline estimates through the same FSM call with each pipeline's own gate "
            "computed on the baseline signal (learned: SQI at the learned anchor; Fiducial: at its own anchor). Redundant = extra alarms inside an already-detected episode. "
            "Learned: mean ± SD over S1–S3.", "",
            "| pipeline | condition | TP | FP | FN | redundant | precision | recall | F1 | duration Se | duration +P | IoU |", "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for p in ALL:
        for j, c in enumerate(("clean", "basegated", "noisy", "gated")):
            q = C[(C.pipeline == p) & (C.condition == c) & (C.scope == "union")]
            out.append(f"| {NAME[p] if j == 0 else ''} | {COND[c]} | {pm(q.TP, 1)} | {pm(q.FP, 1)} | {pm(q.FN, 1)} | {pm(q.Ignored, 1)} | {pm(q.precision)} | {pm(q.recall)} | {pm(q.F1)} | "
                       f"{pm(q.dur_Se)} | {pm(q.dur_PP)} | {pm(q.IoU)} |")
    out += ["", "### T13h. Alarms per lead in four conditions (T5c format)", "",
            "As T13g, per lead: lead II 69 episodes (14 pairs), lead V2 32 episodes (12 pairs). Learned: mean ± SD over S1–S3.", "",
            "| lead | pipeline | condition | TP | FP | FN | redundant | precision | recall | F1 | duration Se | duration +P | IoU |", "|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for L in ("II", "V2"):
        for p in MAIN:
            for j, c in enumerate(("clean", "basegated", "noisy", "gated")):
                q = C[(C.pipeline == p) & (C.condition == c) & (C.scope == L)]
                out.append(f"| {L if j == 0 and p == 'NK-PR' else ''} | {NAME[p] if j == 0 else ''} | {COND[c]} | {pm(q.TP, 1)} | {pm(q.FP, 1)} | {pm(q.FN, 1)} | {pm(q.Ignored, 1)} | "
                           f"{pm(q.precision)} | {pm(q.recall)} | {pm(q.F1)} | {pm(q.dur_Se)} | {pm(q.dur_PP)} | {pm(q.IoU)} |")
    out += ["", "## Checks", "", "`Tasks/final/runs/step7_t13/CHECKS.txt` (fin_step7_t13.py, run before any output is written):", "", "```", (D / "CHECKS.txt").read_text().rstrip(), "```", ""]
    ind = D / "INDEPENDENT_CHECKS.txt"
    out += ["`Tasks/final/runs/step7_t13/INDEPENDENT_CHECKS.txt` (check_t13_independent.py: separate code with its own SQI, FSM and matching; imports none of the drivers, the scorer or the FSM module):", "", "```",
            ind.read_text().rstrip() if ind.exists() else "(not run yet)", "```", ""]
    dr = sorted(D.glob("DRYRUN_*.txt"))
    if dr:
        out += [f"Dry run before the full run (`{dr[0].name}`):", "", "```", dr[0].read_text().rstrip(), "```", ""]
    head = MD.read_text().split("<!-- tables -->")[0] if MD.exists() else "# T13 gating 2x2\n\n"
    MD.write_text(head + "\n".join(out))


if __name__ == "__main__":
    main()
