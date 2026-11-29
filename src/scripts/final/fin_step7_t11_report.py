#!/usr/bin/env python3
"""Tables of the T11 threshold-crossing analysis (fin_step7_t11.py outputs) -> docs/reports/2026-11-27_threshold_crossing.md (tables part).
Reads only Tasks/final/runs/step7_t11/*.csv, CHECKS.txt, INDEPENDENT_CHECKS.txt. Learned rows: per-seed statistic, then mean ± SD (ddof 1) over S1–S3.
The hand-written observations section above the marker <!-- tables --> is kept on rerun."""
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("/home/student/GIT/Tasks/final/runs/step7_t11")
MD = Path(__file__).resolve().parents[3] / "docs" / "reports" / "2026-11-27_threshold_crossing.md"
NAME = {"NK-PR": "Fiducial", "L1": "Learned-1L (pretrained)", "L2": "Learned-2L (pretrained)", "L1supE2E": "Learned-1L (supervised-only)", "L2supE2E": "Learned-2L (supervised-only)"}
MAIN = ["NK-PR", "L1", "L2"]
ALL = MAIN + ["L1supE2E", "L2supE2E"]
CN = {"clean": "baseline", "gated": "gated"}
TN = {"le-0.1": "≤ −0.1", "ge0.1": "≥ +0.1", "ge0.2": "≥ +0.2"}
CRN = {"≤ -0.1 mV · 1 min": "≤ −0.1 mV · 1 min", "≥ 0.1 mV · 10 min": "≥ +0.1 mV · 10 min", "≥ 0.2 mV · 1 min": "≥ +0.2 mV · 1 min"}


def pm(x, d=3, pct=False):
    x = np.asarray(x, float) * (100 if pct else 1)
    if len(x) == 1 or np.all(x == x[0]):
        return "–" if not np.isfinite(x[0]) else f"{x[0]:.{d}f}"
    if not np.isfinite(x).all():
        return "–"
    return f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}"


def cond_text(c):
    return ("baseline: clean estimates and clean labels, all labelled set A windows" if c == "clean" else
            "gated: artifact estimates (NSTDB em, noise seed 42) against the baseline labels, on the set A windows the 6 dB rodrigues2021 gate keeps (at the learned grid anchor, the same windows for every pipeline, as T4/T7)")


def part1_main(P, out):
    for c in ("clean", "gated"):
        out += [f"### T11a ({CN[c]}). Window-level crossings, all windows", "",
                f"Window set: {cond_text(c)}; excluded record–lead pairs not scored; 15 records. L = label meets the condition, E = estimate meets it (instantaneous comparison, no duration). "
                "Counts on windows with a value. Missed rate = missed / n with L; false rate = false / n without L. "
                "Fiducial: labelled windows with L but no Fiducial value (the FSM skips them) are counted separately, not as missed. "
                "Learned: mean ± SD over S1–S3 (n and n with L are the same for every seed).", "",
                "| lead | threshold | pipeline | n with value | n with L | n with E | missed | missed rate % | false | false rate % | L, no value |",
                "|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|"]
        q0 = P[(P.condition == c) & (P.region == "all")]
        for L in ("II", "V2"):
            for t in TN:
                for j, p in enumerate(ALL):
                    q = q0[(q0.lead == L) & (q0.threshold == t) & (q0.pipeline == p)]
                    out.append(f"| {L if j == 0 else ''} | {TN[t] + ' mV' if j == 0 else ''} | {NAME[p]} | {pm(q.n_value, 0)} | {pm(q.n_L, 0)} | {pm(q.n_E, 1)} | {pm(q.missed, 1)} | "
                               f"{pm(q.missed_rate, 1, True)} | {pm(q.false, 1)} | {pm(q.false_rate, 1, True)} | {pm(q.n_L_no_value, 0) if p == 'NK-PR' else '–'} |")
        out.append("")


def part1_region(P, out):
    for c in ("clean", "gated"):
        out += [f"### T11b ({CN[c]}). Inside vs outside gold-standard episodes", "",
                f"As T11a ({cond_text(c)}). Inside = window centre within a gold-standard episode of the same lead, from its first breach to its end "
                "([onset_breach_s, end_actual_s]); outside = all other windows. Rates in %. Learned: mean ± SD over S1–S3.", "",
                "| lead | threshold | pipeline | n inside | n with L inside | missed rate inside | false rate inside | n outside | n with L outside | missed rate outside | false rate outside |",
                "|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|"]
        q0 = P[P.condition == c]
        for L in ("II", "V2"):
            for t in TN:
                for j, p in enumerate(MAIN):
                    qi = q0[(q0.lead == L) & (q0.threshold == t) & (q0.pipeline == p) & (q0.region == "inside")]
                    qo = q0[(q0.lead == L) & (q0.threshold == t) & (q0.pipeline == p) & (q0.region == "outside")]
                    out.append(f"| {L if j == 0 else ''} | {TN[t] + ' mV' if j == 0 else ''} | {NAME[p]} | {pm(qi.n_value, 0)} | {pm(qi.n_L, 0)} | {pm(qi.missed_rate, 1, True)} | {pm(qi.false_rate, 1, True)} | "
                               f"{pm(qo.n_value, 0)} | {pm(qo.n_L, 0)} | {pm(qo.missed_rate, 1, True)} | {pm(qo.false_rate, 1, True)} |")
        out.append("")


def part1_near(N, out):
    for c in ("clean", "gated"):
        out += [f"### T11c ({CN[c]}). Near-threshold breakdown", "",
                f"As T11a ({cond_text(c)}). Windows binned by the label's distance from the threshold, on the side that meets the condition (L) and the side that does not (not L); "
                "lower bound inclusive. Wrong % = missed rate on the L side, false rate on the not-L side. Mean error = estimate − label (mV); for ≥ conditions a positive error "
                "moves the estimate up (toward meeting), for ≤ −0.1 a negative error moves it toward meeting. n = windows with a value (Fiducial: its own). Learned: mean ± SD over S1–S3.", "",
                "| lead | threshold | side | label distance (mV) | n (learned) | n (Fiducial) | " + " | ".join(f"{NAME[p]}: wrong % | {NAME[p]}: mean error" for p in MAIN) + " |",
                "|---|---|---|---|--:|--:|" + "--:|--:|" * len(MAIN)]
        q0 = N[N.condition == c]
        for L in ("II", "V2"):
            for t in TN:
                first = True
                for side in ("L", "notL"):
                    for lo, hi in ((0.0, 0.025), (0.025, 0.05), (0.05, np.inf)):
                        sel = lambda p: q0[(q0.lead == L) & (q0.threshold == t) & (q0.pipeline == p) & (q0.side == side) & (q0.bin_lo == lo)]
                        rng = f"{lo:.3f}–{hi:.3f}" if np.isfinite(hi) else f"≥ {lo:.3f}"
                        cells = " | ".join(f"{pm(sel(p).rate, 1, True)} | {pm(sel(p).mean_err, 4)}" for p in MAIN)
                        out.append(f"| {L if first else ''} | {TN[t] + ' mV' if first else ''} | {side.replace('notL', 'not L')} | {rng} | {pm(sel('L1').n, 0)} | {pm(sel('NK-PR').n, 0)} | {cells} |")
                        first = False
        out.append("")


def q(x, a):
    return float(np.nanquantile(x, a)) if np.isfinite(x).any() else np.nan


def mq(stats, d=2):
    """stats: list over seeds of (median, q1, q3) -> 'median [q1, q3]' with mean over seeds (SD of the median if > 1 seed)."""
    s = np.array(stats, float)
    if not np.isfinite(s).all():
        if len(s) == 1 and not np.isfinite(s[0]).all():
            return "–"
    med = pm(s[:, 0], d)
    return f"{med} [{np.nanmean(s[:, 1]):.{d}f}, {np.nanmean(s[:, 2]):.{d}f}]"


def part2a(E, out):
    out += ["### T11d. Gold-standard episodes: estimate crossing and persistence, TP vs FN", "",
            "Each of the 101 gold-standard episodes (II 69, V2 32) with its outcome from the stored tier-1 alarm file (scorer's matcher; equals T5c). "
            "Share = fraction of the episode's FSM windows (window centre in [first breach, end]; windows with a value, and in the gated condition windows the pipeline's own FSM gate keeps) "
            "whose estimate meets the episode's own criterion. Persistence = the longest FSM-style run inside the episode, 10 s × (consecutive meeting windows − 1), "
            "skipping windows without a value or rejected by the gate (they neither count nor reset). Reaches = persistence ≥ the criterion's duration (60 s or 600 s). "
            "Label reaches: the same run computed on the window labels (baseline, labelled windows). Median [IQR]; learned: per-seed median and quartiles, "
            "median as mean ± SD over S1–S3, quartiles averaged; counts mean ± SD.", "",
            "| condition | lead | pipeline | TP | FN | share, TP | share, FN | persistence s, TP | persistence s, FN | FN not reaching | FN where label reaches |",
            "|---|---|---|--:|--:|---|---|---|---|--:|--:|"]
    for c in ("clean", "gated"):
        for L in ("II", "V2"):
            for j, p in enumerate(ALL):
                e = E[(E.condition == c) & (E.lead == L) & (E.pipeline == p)]
                st = {o: [] for o in ("TP", "FN")}
                pe = {o: [] for o in ("TP", "FN")}
                cnt = []
                for s, g in e.groupby("seed"):
                    for o in ("TP", "FN"):
                        h = g[g.outcome == o]
                        st[o].append((q(h.share_est_meets, .5), q(h.share_est_meets, .25), q(h.share_est_meets, .75)))
                        pe[o].append((q(h.est_persist_s, .5), q(h.est_persist_s, .25), q(h.est_persist_s, .75)))
                    fn = g[g.outcome == "FN"]
                    cnt.append(((g.outcome == "TP").sum(), len(fn), (~fn.est_reaches).sum(), fn.label_reaches.sum()))
                cnt = np.array(cnt, float)
                out.append(f"| {CN[c] if j == 0 and L == 'II' else ''} | {L if j == 0 else ''} | {NAME[p]} | {pm(cnt[:, 0], 1)} | {pm(cnt[:, 1], 1)} | {mq(st['TP'])} | {mq(st['FN'])} | "
                           f"{mq(pe['TP'], 0)} | {mq(pe['FN'], 0)} | {pm(cnt[:, 2], 1)} | {pm(cnt[:, 3], 1)} |")
    out.append("")
    out += ["### T11e. FN episodes by criterion", "",
            "As T11d, main pipelines. FN count per criterion (mean ± SD over S1–S3 for learned) and, in brackets, how many of them the window labels reach (same run rule). "
            "Episodes per criterion: II ≤ −0.1 mV 65, ≥ +0.1 mV 3, ≥ +0.2 mV 1; V2 ≥ +0.1 mV 30, ≥ +0.2 mV 2 (counts from the gold standard).", "",
            "| condition | lead | criterion | episodes | " + " | ".join(NAME[p] for p in MAIN) + " |", "|---|---|---|--:|" + "---|" * len(MAIN)]
    for c in ("clean", "gated"):
        for L in ("II", "V2"):
            for cr in CRN:
                ne = E[(E.condition == c) & (E.lead == L) & (E.criterion == cr) & (E.pipeline == "NK-PR")]
                if not len(ne):
                    continue
                cells = []
                for p in MAIN:
                    e = E[(E.condition == c) & (E.lead == L) & (E.criterion == cr) & (E.pipeline == p)]
                    a = np.array([((g.outcome == "FN").sum(), ((g.outcome == "FN") & g.label_reaches).sum()) for _, g in e.groupby("seed")], float)
                    cells.append(f"{pm(a[:, 0], 1)} ({pm(a[:, 1], 1)})")
                out.append(f"| {CN[c]} | {L} | {CRN[cr]} | {len(ne)} | " + " | ".join(cells) + " |")
    out.append("")


def part2b(F, out):
    out += ["### T11f. False-positive alarms", "",
            "Every alarm of the stored tier-1 alarm files that overlaps no gold-standard episode of its lead (the scorer's FP; equals T5c). "
            "Duration = end − onset (s). Share = fraction of the alarm's labelled windows (centre in [onset, end]) whose baseline label meets the alarm's criterion "
            "(≤ −0.1 mV, or ≥ +0.1 mV for ≥ +0.1 mV · 10 min). Near 0: the alarm comes from estimates crossing where the label does not; high: the label was past the threshold "
            "but no gold-standard episode was formed. Median [IQR]; learned: as T11d.", "",
            "| condition | lead | pipeline | FP | ≤ −0.1 mV · 1 min | ≥ +0.1 mV · 10 min | duration s | share label meets | share = 0 | share ≥ 0.5 |",
            "|---|---|---|--:|--:|--:|---|---|--:|--:|"]
    for c in ("clean", "gated"):
        for L in ("II", "V2"):
            for j, p in enumerate(MAIN):
                f = F[(F.condition == c) & (F.lead == L) & (F.pipeline == p)]
                seeds = ["S1", "S2", "S3"] if p != "NK-PR" else ["-"]
                cnt, du, sh = [], [], []
                for s in seeds:
                    g = f[f.seed == s]
                    cnt.append((len(g), (g.criterion == "≤ -0.1 mV · 1 min").sum(), g.criterion.str.contains("0.1 mV · 10 min").sum(),
                                (g.share_label_meets == 0).sum(), (g.share_label_meets >= 0.5).sum()))
                    du.append((q(g.duration_s, .5), q(g.duration_s, .25), q(g.duration_s, .75)))
                    sh.append((q(g.share_label_meets, .5), q(g.share_label_meets, .25), q(g.share_label_meets, .75)))
                cnt = np.array(cnt, float)
                out.append(f"| {CN[c] if j == 0 and L == 'II' else ''} | {L if j == 0 else ''} | {NAME[p]} | {pm(cnt[:, 0], 1)} | {pm(cnt[:, 1], 1)} | {pm(cnt[:, 2], 1)} | {mq(du, 0)} | {mq(sh, 3)} | "
                           f"{pm(cnt[:, 3], 1)} | {pm(cnt[:, 4], 1)} |")
    out.append("")


def part2c(Tp, out):
    out += ["### T11g. True-positive alarms: onset and offset against the gold standard", "",
            "The credited alarm of each detected episode (scorer's matcher: the first overlapping alarm by onset). Onset delay = alarm onset − episode onset; "
            "offset difference = alarm end − episode end (s; both after the FSM warm-up, as scored). Late onset = delay > 0; early offset = difference < 0. "
            "One alarm can cover several episodes, which gives large negative delays. Median [IQR]; learned: as T11d.", "",
            "| condition | lead | pipeline | TP | onset delay s | late onset | offset difference s | early offset |", "|---|---|---|--:|---|--:|---|--:|"]
    for c in ("clean", "gated"):
        for L in ("II", "V2"):
            for j, p in enumerate(MAIN):
                f = Tp[(Tp.condition == c) & (Tp.lead == L) & (Tp.pipeline == p)]
                seeds = ["S1", "S2", "S3"] if p != "NK-PR" else ["-"]
                cnt, on, off = [], [], []
                for s in seeds:
                    g = f[f.seed == s]
                    cnt.append((len(g), (g.onset_delay_s > 0).sum(), (g.offset_diff_s < 0).sum()))
                    on.append((q(g.onset_delay_s, .5), q(g.onset_delay_s, .25), q(g.onset_delay_s, .75)))
                    off.append((q(g.offset_diff_s, .5), q(g.offset_diff_s, .25), q(g.offset_diff_s, .75)))
                cnt = np.array(cnt, float)
                out.append(f"| {CN[c] if j == 0 and L == 'II' else ''} | {L if j == 0 else ''} | {NAME[p]} | {pm(cnt[:, 0], 1)} | {mq(on, 0)} | {pm(cnt[:, 1], 1)} | {mq(off, 0)} | {pm(cnt[:, 2], 1)} |")
    out.append("")


def main():
    P = pd.read_csv(D / "part1_crossing_all.csv").astype({"seed": str})
    N = pd.read_csv(D / "part1_near_all.csv").astype({"seed": str})
    E = pd.read_csv(D / "part2a_episodes_all.csv").astype({"seed": str})
    F = pd.read_csv(D / "part2b_fp_alarms_all.csv").astype({"seed": str})
    Tp = pd.read_csv(D / "part2c_tp_alarms_all.csv").astype({"seed": str})
    out = ["<!-- tables -->", "## Tables", ""]
    part1_main(P, out)
    part1_region(P, out)
    part1_near(N, out)
    part2a(E, out)
    part2b(F, out)
    part2c(Tp, out)
    out += ["## Checks", "", "`Tasks/final/runs/step7_t11/CHECKS.txt` (fin_step7_t11.py, run before any output is written):", "", "```",
            (D / "CHECKS.txt").read_text().rstrip(), "```", "",
            "`Tasks/final/runs/step7_t11/INDEPENDENT_CHECKS.txt` (check_t11_independent.py: separate code, imports neither the tier-1 driver nor the scorer):", "", "```",
            (D / "INDEPENDENT_CHECKS.txt").read_text().rstrip(), "```", ""]
    head = MD.read_text().split("<!-- tables -->")[0] if MD.exists() else "# T11 threshold crossing\n\n"
    MD.write_text(head + "\n".join(out))


if __name__ == "__main__":
    main()
