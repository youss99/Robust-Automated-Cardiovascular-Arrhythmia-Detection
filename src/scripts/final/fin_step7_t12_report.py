#!/usr/bin/env python3
"""Tables of T12 (fin_step7_t12.py outputs) -> docs/reports/2026-11-29_regression_depth.md (tables part) and partD1_summary.csv.
Reads only Tasks/final/runs/step7_t12/*. Learned: per-seed statistic, then mean ± SD (ddof 1) over S1–S3.
The hand-written part above <!-- tables --> is kept on rerun."""
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("/home/student/GIT/Tasks/final/runs/step7_t12")
MD = Path(__file__).resolve().parents[3] / "docs" / "reports" / "2026-11-29_regression_depth.md"
NAME = {"NK-PR": "Fiducial", "L1": "Learned-1L (pretrained)", "L2": "Learned-2L (pretrained)"}
PIPES = ["NK-PR", "L1", "L2"]
CN = {"clean": "baseline", "gated": "gated"}
CRN = {"≤ -0.1 mV · 1 min": "≤ −0.1 mV · 1 min", "≥ 0.1 mV · 10 min": "≥ +0.1 mV · 10 min", "≥ 0.2 mV · 1 min": "≥ +0.2 mV · 1 min"}


def pm(x, d=3):
    x = np.asarray(x, float)
    if len(x) == 0 or not np.isfinite(x).any():
        return "–"
    if len(x) == 1 or np.all(x == x[0]):
        return f"{x[0]:.{d}f}"
    if not np.isfinite(x).all():
        return "undef. (" + ", ".join("–" if not np.isfinite(v) else f"{v:.{d}f}" for v in x) + ")"
    return f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}"


def q(x, a):
    x = np.asarray(x, float)
    return float(np.nanquantile(x, a)) if np.isfinite(x).any() else np.nan


def mq(stats, d=3):
    s = np.array(stats, float)
    if not np.isfinite(s[:, 0]).any():
        return "–"
    return f"{pm(s[:, 0], d)} [{np.nanmean(s[:, 1]):.{d}f}, {np.nanmean(s[:, 2]):.{d}f}]"


def fmt_n(x):
    return f"{int(x):,}"


def main():
    A = pd.read_csv(D / "partA_fit_all.csv").astype({"seed": str})
    B = pd.read_csv(D / "partB_per_pair_all.csv").astype({"seed": str})
    SH = pd.read_csv(D / "partB_ge020_share_by_record.csv")
    C = pd.read_csv(D / "partC_inside_outside_all.csv").astype({"seed": str})
    D1 = pd.read_csv(D / "partD1_episodes_all.csv").astype({"seed": str})
    D2 = pd.read_csv(D / "partD2_fn_per_pair_all.csv").astype({"seed": str})
    D3 = pd.read_csv(D / "partD3_fp_per_pair_all.csv").astype({"seed": str})
    D3L = pd.read_csv(D / "partD3_fp_longer_3600s.csv").astype({"seed": str})
    out = ["<!-- tables -->", "## Tables", ""]

    # A
    out += ["### T12a. Estimate vs reference: OLS fit (baseline)", "",
            "Set A windows with a value, excluded pairs not scored, 15 records. OLS of estimate on reference (as T1), Pearson r. Fiducial: one run; learned: each seed and mean ± SD. "
            "Outside = windows with reference or estimate outside [−0.6, +0.6] mV (not in the 2D histogram). Histogram: `partA_hist2d_all.csv` (0.01 mV bins, non-empty bins only; "
            "Fiducial and S1); quick-look figure: `Tasks/final/runs/step7_t12/partA_scatter_quicklook.png`.", "",
            "| lead | pipeline | n | slope S1 / S2 / S3 | slope | intercept (mV) | r | outside range |", "|---|---|--:|---|---|---|---|--:|"]
    for L in ("II", "V2"):
        for j, p in enumerate(PIPES):
            a = A[(A.lead == L) & (A.pipeline == p)].sort_values("seed")
            ss = " / ".join(f"{v:.3f}" for v in a.slope) if p != "NK-PR" else "–"
            out.append(f"| {L if j == 0 else ''} | {NAME[p]} | {fmt_n(a.n.iloc[0])} | {ss} | {pm(a.slope)} | {pm(a.intercept, 4)} | {pm(a.r)} | {pm(a.outside_range, 0)} |")
    out.append("")

    # B
    ref = B[(B.pipeline == "L1") & (B.seed == "S1")]
    fid = B[B.pipeline == "NK-PR"].set_index(["record", "lead"])
    out += ["### T12b. Per record–lead pair: reference and gold standard (baseline)", "",
            "The 26 evaluated record–lead pairs. Reference = the window label (median expert ST of the window's beats); |ref| statistics over the labelled windows. "
            "Fiducial coverage = share of labelled windows with a Fiducial value (learned: 100 %).", "",
            "| lead | record | labelled windows | \\|ref\\| median (mV) | \\|ref\\| p95 | \\|ref\\| max | n \\|ref\\| ≥ 0.10 | n \\|ref\\| ≥ 0.20 | GS episodes | Fiducial coverage % |",
            "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for r in ref.itertuples():
        out.append(f"| {r.lead} | {r.record} | {fmt_n(r.n_labelled)} | {r.ref_abs_median:.3f} | {r.ref_abs_p95:.3f} | {r.ref_abs_max:.3f} | {fmt_n(r.n_ref_ge010)} | {fmt_n(r.n_ref_ge020)} | "
                   f"{r.gs_episodes} | {fid.loc[(r.record, r.lead)].coverage_pct:.1f} |")
    out += ["", "Share of all |ref| ≥ 0.20 mV windows by record (records with none omitted):", "", "| lead | record | windows | share % |", "|---|---|--:|--:|"]
    for r in SH[SH.n_ref_ge020 > 0].sort_values(["lead", "share_pct"], ascending=[True, False]).itertuples():
        out.append(f"| {r.lead} | {r.record} | {fmt_n(r.n_ref_ge020)} | {r.share_pct:.1f} |")
    out += ["", f"Totals: II {int(SH[SH.lead == 'II'].lead_total.iloc[0]):,}, V2 {int(SH[SH.lead == 'V2'].lead_total.iloc[0]):,} windows.", ""]

    out += ["### T12c. Per record–lead pair: error (baseline)", "",
            "Windows with a value. MAE and bias in mV. Slope = OLS of estimate on reference; r = Pearson. “undef.” = slope / r not defined (no spread in the reference or estimate, or n < 3); "
            "the reference SD is given so low-spread pairs can be judged. Learned: mean ± SD over S1–S3.", "",
            "| lead | record | ref SD (mV) | " + " | ".join(f"{NAME[p]}: MAE | bias | slope | r" for p in PIPES) + " |", "|---|---|--:|" + "--:|--:|--:|--:|" * len(PIPES)]
    for r in ref.itertuples():
        cells = []
        for p in PIPES:
            b = B[(B.pipeline == p) & (B.record == r.record) & (B.lead == r.lead)]
            cells.append(f"{pm(b.MAE, 4)} | {pm(b.bias, 4)} | {pm(b.slope)} | {pm(b.r)}")
        out.append(f"| {r.lead} | {r.record} | {r.ref_sd:.3f} | " + " | ".join(cells) + " |")
    und = B[B.undefined.notna() & (B.undefined != "")]
    out += ["", f"Pairs with an undefined slope or r: {'none' if und.empty else '; '.join(sorted(set(f'{a} {b} {NAME[c]} ({d})' for a, b, c, d in zip(und.record, und.lead, und.pipeline, und.undefined))))}.", ""]

    out += ["### T12d. Per record–lead pair: alarms (baseline)", "",
            "From the stored tier-1 alarm files (scorer's matcher); TP / FN per gold-standard episode, FP = alarms on that pair overlapping no episode. Summed per lead they equal T5c. "
            "Learned: mean ± SD over S1–S3.", "",
            "| lead | record | GS episodes | " + " | ".join(f"{NAME[p]}: TP | FN | FP" for p in PIPES) + " |", "|---|---|--:|" + "--:|--:|--:|" * len(PIPES)]
    for r in ref.itertuples():
        cells = []
        for p in PIPES:
            b = B[(B.pipeline == p) & (B.record == r.record) & (B.lead == r.lead)]
            cells.append(f"{pm(b.TP, 1)} | {pm(b.FN, 1)} | {pm(b.FP, 1)}")
        out.append(f"| {r.lead} | {r.record} | {r.gs_episodes} | " + " | ".join(cells) + " |")
    out.append("")

    # C
    out += ["### T12e. Error inside vs outside gold-standard episodes", "",
            "Inside = window centre within a gold-standard episode of the same lead, [onset_breach_s, end_actual_s] (as T11). Baseline: all set A windows with a value (sums to T1 n). "
            "Gated: artifact estimates (noise seed 42) against the baseline labels on the windows the 6 dB rodrigues2021 gate keeps at the learned grid anchor (sums to T4 gated n). "
            "Shrinkage = mean of −sign(ref) × (estimate − ref), positive when the estimate is closer to 0 than the reference. mV. Learned: mean ± SD over S1–S3.", "",
            "| condition | lead | pipeline | n inside | MAE inside | bias inside | shrinkage inside | RMSE inside | n outside | MAE outside | bias outside | shrinkage outside | RMSE outside |",
            "|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for c in ("clean", "gated"):
        for L in ("II", "V2"):
            for j, p in enumerate(PIPES):
                i_ = C[(C.condition == c) & (C.lead == L) & (C.pipeline == p) & (C.region == "inside")]
                o_ = C[(C.condition == c) & (C.lead == L) & (C.pipeline == p) & (C.region == "outside")]
                out.append(f"| {CN[c] if j == 0 and L == 'II' else ''} | {L if j == 0 else ''} | {NAME[p]} | {fmt_n(i_.n.iloc[0])} | {pm(i_.MAE, 4)} | {pm(i_.bias, 4)} | {pm(i_.shrink, 4)} | {pm(i_.RMSE, 4)} | "
                           f"{fmt_n(o_.n.iloc[0])} | {pm(o_.MAE, 4)} | {pm(o_.bias, 4)} | {pm(o_.shrink, 4)} | {pm(o_.RMSE, 4)} |")
    out.append("")

    # D1 summary
    rows = []
    for (c, L, cr, p), g in D1.groupby(["condition", "lead", "criterion", "pipeline"]):
        for s, h in g.groupby("seed"):
            for o in ("TP", "FN"):
                z = h[h.outcome == o]
                rows.append(dict(condition=c, lead=L, criterion=cr, pipeline=p, seed=s, outcome=o, n=len(z),
                                 depth_median=q(z.median_past, .5), depth_q1=q(z.median_past, .25), depth_q3=q(z.median_past, .75),
                                 near_median=q(z.near_share, .5), near_q1=q(z.near_share, .25), near_q3=q(z.near_share, .75)))
    S = pd.DataFrame(rows)
    S.to_csv(D / "partD1_summary.csv", index=False)
    out += ["### T12f. Episode depth: TP vs FN", "",
            "Per gold-standard episode, from the window labels inside it ([onset_breach_s, end_actual_s]): depth = median signed distance past the episode's threshold "
            "(positive = past it; mV), near share = share of its labelled windows within 0.025 mV of the threshold. Outcome per pipeline and seed from the stored alarm files (= T11d). "
            "Median [IQR] over the episodes; learned: per-seed median and quartiles, median as mean ± SD over S1–S3, quartiles averaged; n as mean ± SD. "
            "Per-episode values (median and extreme reference, duration): `partD1_episode_depth.csv`.", "",
            "| condition | lead | criterion | pipeline | n TP | n FN | depth TP | depth FN | near share TP | near share FN |", "|---|---|---|---|--:|--:|---|---|---|---|"]
    for c in ("clean", "gated"):
        for L in ("II", "V2"):
            for cr in CRN:
                for j, p in enumerate(PIPES):
                    z = S[(S.condition == c) & (S.lead == L) & (S.criterion == cr) & (S.pipeline == p)]
                    if z.empty:
                        continue
                    tp, fn = z[z.outcome == "TP"], z[z.outcome == "FN"]
                    out.append(f"| {CN[c] if j == 0 else ''} | {L if j == 0 else ''} | {CRN[cr] if j == 0 else ''} | {NAME[p]} | {pm(tp.n, 1)} | {pm(fn.n, 1)} | "
                               f"{mq(tp[['depth_median', 'depth_q1', 'depth_q3']].to_numpy())} | {mq(fn[['depth_median', 'depth_q1', 'depth_q3']].to_numpy())} | "
                               f"{mq(tp[['near_median', 'near_q1', 'near_q3']].to_numpy(), 2)} | {mq(fn[['near_median', 'near_q1', 'near_q3']].to_numpy(), 2)} |")
    out.append("")

    # D2
    pairs = ref[ref.gs_episodes > 0][["record", "lead", "gs_episodes"]]
    out += ["### T12g. FN episodes by record–lead pair", "",
            "Pairs with at least one gold-standard episode. Learned: S1 / S2 / S3 (mean).", "",
            "| lead | record | GS episodes | " + " | ".join(f"{NAME[p]}: {CN[c]}" for c in ("clean", "gated") for p in PIPES) + " |", "|---|---|--:|" + "--:|" * 6]
    for r in pairs.itertuples():
        cells = []
        for c in ("clean", "gated"):
            for p in PIPES:
                z = D2[(D2.condition == c) & (D2.pipeline == p) & (D2.record == r.record) & (D2.lead == r.lead)].sort_values("seed")
                cells.append(f"{int(z.FN.iloc[0])}" if p == "NK-PR" else " / ".join(str(int(v)) for v in z.FN) + f" ({z.FN.mean():.1f})")
        out.append(f"| {r.lead} | {r.record} | {r.gs_episodes} | " + " | ".join(cells) + " |")
    out.append("")

    # D3
    out += ["### T12h. FP alarms by record–lead pair", "",
            "Count and total duration (s) of FP alarms (stored tier-1 alarm files). Pairs with no FP in any pipeline omitted. Learned: mean ± SD over S1–S3 (a seed with no FP on a pair counts as 0).", "",
            "| condition | lead | record | " + " | ".join(f"{NAME[p]}: FP | total s" for p in PIPES) + " |", "|---|---|---|" + "--:|--:|" * len(PIPES)]
    for c in ("clean", "gated"):
        for r in ref.itertuples():
            cells, anyfp = [], False
            for p in PIPES:
                seeds = ["-"] if p == "NK-PR" else ["S1", "S2", "S3"]
                z = D3[(D3.condition == c) & (D3.pipeline == p) & (D3.record == r.record) & (D3.lead == r.lead)].set_index("seed").reindex(seeds).fillna({"FP": 0, "FP_total_s": 0})
                anyfp |= bool(z.FP.sum())
                cells.append(f"{pm(z.FP, 1)} | {pm(z.FP_total_s, 0)}")
            if anyfp:
                out.append(f"| {CN[c]} | {r.lead} | {r.record} | " + " | ".join(cells) + " |")
    out += ["", "FP alarms longer than 3,600 s. Mean label over the alarm's labelled windows; mean estimate over the windows the FSM used (with a value; gated: passing that pipeline's gate). mV.", "",
            "| condition | lead | record | pipeline | seed | criterion | onset (s) | duration (s) | mean label | mean estimate |", "|---|---|---|---|---|---|--:|--:|--:|--:|"]
    for r in D3L.sort_values(["condition", "lead", "record", "pipeline", "seed", "onset_s"]).itertuples():
        out.append(f"| {CN[r.condition]} | {r.lead} | {r.record} | {NAME[r.pipeline]} | {r.seed} | {CRN.get(r.criterion, r.criterion)} | {r.onset_s:,.0f} | {r.duration_s:,.0f} | {r.mean_label:+.3f} | {r.mean_est:+.3f} |")
    out.append("")
    out += ["## Checks", "", "`Tasks/final/runs/step7_t12/CHECKS.txt` (fin_step7_t12.py, run before any output is written):", "", "```", (D / "CHECKS.txt").read_text().rstrip(), "```", ""]
    ind = D / "INDEPENDENT_CHECKS.txt"
    out += ["`Tasks/final/runs/step7_t12/INDEPENDENT_CHECKS.txt` (check_t12_independent.py: separate code, imports none of the drivers or the scorer):", "", "```",
            ind.read_text().rstrip() if ind.exists() else "(not run yet)", "```", ""]
    head = MD.read_text().split("<!-- tables -->")[0] if MD.exists() else "# T12 regression depth\n\n"
    MD.write_text(head + "\n".join(out))


if __name__ == "__main__":
    main()
