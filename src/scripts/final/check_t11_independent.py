#!/usr/bin/env python3
"""Independent check of T11 (fin_step7_t11.py). Separate code: imports neither fin_step7_tier1 nor nk_core / score_alarms.
Recomputes from the raw stored files: (1) Part 1 headline counts (region all: n_L, n_E, missed, false, L without value) for every
condition x pipeline x seed x lead x threshold; (2) Part 2a TP/FN per episode (plain positive-overlap test against the stored alarm files of the same
record and lead) and the FN episodes whose estimate never reaches the criterion's persistence (own run code); (3) fault injection on both.
Usage: <repo .venv>/bin/python check_t11_independent.py  -> prints and writes Tasks/final/runs/step7_t11/INDEPENDENT_CHECKS.txt"""
import numpy as np
import pandas as pd

RUNS = "/home/student/GIT/Tasks/final/runs"
OUT = f"{RUNS}/step7_t11"
RECS = ['s20011', 's20051', 's20061', 's20071', 's20081', 's20091', 's20101', 's20111', 's20131', 's20141', 's20201', 's20211', 's20221', 's20231', 's20241']
MASK = {("s20091", "II"), ("s20121", "II"), ("s20081", "V2"), ("s20121", "V2"), ("s20221", "V2"), ("s20241", "V2")}
MODES = {"L1": {"II": "lead_II", "V2": "lead_V2"}, "L2": {"II": "two_lead", "V2": "two_lead"},
         "L1supE2E": {"II": "lead_II", "V2": "lead_V2"}, "L2supE2E": {"II": "two_lead", "V2": "two_lead"}}
PIPES = ["NK-PR", "L1", "L2", "L1supE2E", "L2supE2E"]
TH = {"le-0.1": (-0.1, -1), "ge0.1": (0.1, 1), "ge0.2": (0.2, 1)}
CRIT = {"≤ -0.1 mV · 1 min": ("le-0.1", 60), "≥ 0.1 mV · 10 min": ("ge0.1", 600), "≥ 0.2 mV · 1 min": ("ge0.2", 60)}


def meet(x, tn):
    t, d = TH[tn]
    x = np.asarray(x, float)
    with np.errstate(invalid="ignore"):
        return x >= t if d > 0 else x <= t


orc = pd.read_csv("/home/student/GIT/Tasks/phase1/runs/_scores/oracle/oracle_grid.csv.gz")
orc = orc[orc.condition == "clean"].copy()
orc["k"] = orc.window_start_samp // 2500
V = {c: pd.read_csv(f"{RUNS}/step5/nk_values_{c}.csv.gz") for c in ("clean", "noisy42")}
gs = pd.read_csv("/home/student/GIT/transfer_bundle/gs_per_beat.csv")
gs = gs[gs.record.isin(RECS)].reset_index(drop=True)


def seeds(p):
    return ["S1", "S2", "S3"] if p != "NK-PR" else ["-"]


def window_table(pipe, s, L, cond):
    """labelled windows of one lead with estimate p and the T4/T7 gate, masked pairs out."""
    lab = orc[orc.record.isin(RECS)][["record", "k", f"oracle_{L}_mV"]].rename(columns={f"oracle_{L}_mV": "y"})
    lab = lab[[(r, L) not in MASK for r in lab.record] & lab.y.notna()]
    if pipe == "NK-PR":
        v = V["clean" if cond == "clean" else "noisy42"]
        v = v[(v.lead == L) & v.nk_window][["record", "k", "NKPR"]].rename(columns={"NKPR": "p"})
    else:
        pc = "clean" if cond == "clean" else "noisy42"
        v = pd.read_csv(f"{RUNS}/step6/predictions_{pc}/FIN_{pipe}_{MODES[pipe][L]}_{s}__grid.csv.gz")
        v = pd.DataFrame(dict(record=v.record, k=(v.anchor_samp - 2499) // 2500, p=v[f"pred_{L}_mV"]))
    w = lab.merge(v, on=["record", "k"], how="left")
    if cond == "gated":
        g = V["noisy42"][V["noisy42"].lead == L][["record", "k", "sqi_grid"]]
        w = w.merge(g, on=["record", "k"], how="left")
        w = w[w.sqi_grid >= 6.0]  # NaN compares False
    return w


lines, fails = [], 0


def rep(ok, msg):
    global fails
    fails += not ok
    lines.append(("PASS  " if ok else "FAIL  ") + msg)


# (1) Part 1 headline counts
P1 = pd.read_csv(f"{OUT}/part1_crossing_all.csv")
P1 = P1[P1.region == "all"]
mine = []
for cond in ("clean", "gated"):
    for pipe in PIPES:
        for s in seeds(pipe):
            for L in ("II", "V2"):
                w = window_table(pipe, s, L, cond)
                hv = w.p.notna().to_numpy()
                for tn in TH:
                    Ly, Ep = meet(w.y, tn), meet(w.p, tn)
                    mine.append(dict(condition=cond, pipeline=pipe, seed=s, lead=L, threshold=tn, n_windows=len(w), n_value=int(hv.sum()),
                                     n_L=int((Ly & hv).sum()), n_E=int((Ep & hv).sum()), missed=int((Ly & ~Ep & hv).sum()), false=int((~Ly & Ep & hv).sum()),
                                     n_L_no_value=int((Ly & ~hv).sum())))
M = pd.DataFrame(mine)
keys = ["condition", "pipeline", "seed", "lead", "threshold"]
cols = ["n_windows", "n_value", "n_L", "n_E", "missed", "false", "n_L_no_value"]
J = M.merge(P1[keys + cols].astype({"seed": str}), on=keys, suffixes=("_ind", "_t11"), validate="1:1")
diff = [(tuple(r[k] for k in keys), c) for _, r in J.iterrows() for c in cols if r[c + "_ind"] != r[c + "_t11"]]
rep(len(J) == len(M) == 2 * 13 * 2 * 3 and not diff, f"Part 1 headline counts (region all) recomputed: {len(J)} rows x {len(cols)} columns, differences: {len(diff)} {diff[:3]}")
rates = (J.missed_ind / J.n_L_ind).round(12).equals((J.missed_t11 / J.n_L_t11).round(12))
rep(rates, "Part 1 missed rates identical")

# (2) Part 2a outcomes + never-reach
EP = pd.read_csv(f"{OUT}/part2a_episodes_all.csv").astype({"seed": str})


def fsm_seq(pipe, s, L, rec, cond):
    vn = V["noisy42"]
    if pipe == "NK-PR":
        v = V["clean" if cond == "clean" else "noisy42"]
        v = v[(v.record == rec) & (v.lead == L) & v.nk_window].sort_values("k")
        k, e = v.k.to_numpy(), v.NKPR.to_numpy(float)
        if cond == "gated":
            q = vn[(vn.record == rec) & (vn.lead == L)].set_index("anchor_nk").sqi_nk.reindex(v.anchor_nk).to_numpy(float)
    else:
        pc = "clean" if cond == "clean" else "noisy42"
        key = (pipe, s, L, pc)
        if key not in _cache:
            _cache[key] = pd.read_csv(f"{RUNS}/step6/predictions_{pc}/FIN_{pipe}_{MODES[pipe][L]}_{s}__grid.csv.gz")
        v = _cache[key]
        v = v[v.record == rec].sort_values("anchor_samp")
        k, e = ((v.anchor_samp - 2499) // 2500).to_numpy(), v[f"pred_{L}_mV"].to_numpy(float)
        if cond == "gated":
            q = vn[(vn.record == rec) & (vn.lead == L)].set_index("anchor_grid").sqi_grid.reindex(v.anchor_samp).to_numpy(float)
    ok = np.isfinite(e)
    if cond == "gated":
        ok &= np.nan_to_num(q, nan=-np.inf) >= 6.0
    return k, e, ok


_cache = {}
bad_out = bad_reach = n_sets = 0
for cond in ("clean", "gated"):
    for pipe in PIPES:
        for s in seeds(pipe):
            al = pd.read_csv(f"{RUNS}/step7/alarms/" + (f"{pipe}_{s}_{cond}.csv" if s != "-" else f"{pipe}_{cond}.csv"))
            n_sets += 1
            for _, e in gs.iterrows():
                L = e.lead_paper
                a = al[(al.record == e.record) & (al.lead_paper == L)]
                hit = bool(((np.minimum(a.end_actual_s, e.end_actual_s) - np.maximum(a.onset_actual_s, e.onset_actual_s)) > 0).any())
                row = EP[(EP.condition == cond) & (EP.pipeline == pipe) & (EP.seed == s) & (EP.record == e.record) & (EP.lead == L) & (EP.onset_breach_s == e.onset_breach_s)]
                assert len(row) == 1
                row = row.iloc[0]
                bad_out += (row.outcome == "TP") != hit
                if (e.record, L) in MASK:
                    continue
                tn, need = CRIT[e.criterion]
                k, est, ok = fsm_seq(pipe, s, L, e.record, cond)
                c = (k * 2500 + 1250) / 250
                sel = (c >= e.onset_breach_s) & (c <= e.end_actual_s)
                run = best = 0
                for m, o in zip(meet(est[sel], tn), ok[sel]):
                    if o:
                        run = run + 1 if m else 0
                        best = max(best, run)
                reach = best > 0 and 10 * (best - 1) >= need
                bad_reach += bool(row.est_reaches) != reach
rep(bad_out == 0, f"Part 2a TP/FN per episode (plain overlap test): {n_sets} sets x 101 episodes, differences: {bad_out}")
rep(bad_reach == 0, f"Part 2a estimate reaches the criterion's persistence (own run code): differences: {bad_reach}")

# (3) fault injection: the comparisons above must catch a changed value
J2 = J.copy()
J2.loc[J2.index[5], "missed_t11"] += 1
rep(any(r.missed_ind != r.missed_t11 for r in J2.itertuples()), "fault injection: one changed missed count is detected")
def outcome_diffs(EPx, cond="clean", pipe="NK-PR", s="-"):
    """the same plain-overlap comparison as above, for one set, against a given episode table"""
    al = pd.read_csv(f"{RUNS}/step7/alarms/{pipe}_{cond}.csv")
    bad = 0
    for _, e in gs.iterrows():
        a = al[(al.record == e.record) & (al.lead_paper == e.lead_paper)]
        hit = bool(((np.minimum(a.end_actual_s, e.end_actual_s) - np.maximum(a.onset_actual_s, e.onset_actual_s)) > 0).any())
        row = EPx[(EPx.condition == cond) & (EPx.pipeline == pipe) & (EPx.seed == s) & (EPx.record == e.record) & (EPx.lead == e.lead_paper) & (EPx.onset_breach_s == e.onset_breach_s)].iloc[0]
        bad += (row.outcome == "TP") != hit
    return bad


EPf = EP.copy()
i = EPf.index[(EPf.condition == "clean") & (EPf.pipeline == "NK-PR") & (EPf.outcome == "TP")][0]
EPf.loc[i, "outcome"] = "FN"
rep(outcome_diffs(EP) == 0 and outcome_diffs(EPf) == 1, "fault injection: one flipped episode outcome (baseline Fiducial) is detected by the overlap comparison")

txt = "\n".join(lines) + f"\n{'ALL PASS' if fails == 0 else f'{fails} FAILED'}\n"
open(f"{OUT}/INDEPENDENT_CHECKS.txt", "w").write(txt)
print(txt)
