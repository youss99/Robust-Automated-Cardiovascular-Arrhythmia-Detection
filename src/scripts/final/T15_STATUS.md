# T15 status (M4 analysis): resume point for any chat

Canonical file: `src/scripts/final/T15_STATUS.md` (repo); `Tasks/final/runs/step7_t15/STATUS.md` is a symlink to it.

Updated 2026-12-12 by the T15 chat (VM). Read with `~/GIT/handover_t15_2026-12-12.md`, `~/GIT/analysis_definitions_2026-12-12.md` (definitions win), `~/GIT/vm_plan_m4_2026-12-12.md`.

## Decisions by Youss (2026-12-12, in the T15 chat)
- Defaults accepted. Gated Fiducial is report-only in the E check; that check counts labelled windows only. H.1 source: `step7_t14/T14_fiducial_sweep.csv`. H.2: a new block, with `t14_near_threshold` unchanged. Definitions copied to `docs/analysis_definitions_2026-12-12.md` (committed with the report).
- The 3 lead II ≥ +0.1 episodes get a second text line next to the ≥ +0.2 one.
- E outside/touching: span rule (first to last window centre; any overlap with an episode = touching). Report disagreements with the window rule (result: 0).
- H.1 rows: every 5 dB plus 6, 8 and 9 dB, all three estimators (learned at S1). Keep the note on the kept % anchors. Fiducial gated-MAE stays "–" (ask before computing).
- No second-reader agent: the writing chat checks the numbers.

## Done
- Driver `src/scripts/final/fin_step7_t15.py`: CHECKS.txt ALL PASS (runtime ~25 s).
- Independent check `src/scripts/final/check_t15_independent.py`: ALL PASS, both fault injections caught (runtime ~3 min).
- Report generator `src/scripts/final/fin_step7_t15_report.py` -> `docs/reports/2026-12-12_t15_window_sets.md` (tables below `<!-- tables -->`, plus H.1 and H.2 previews).
- Fix 2026-12-12: the FP-alarm/run overlap test is now inclusive (a Fiducial alarm onset lies on the window's end edge); rerun of the whole chain.

## Left
1. DONE 2026-12-12: hand-written part (observations 1–20, checks) written and checked against the tables.
2. DONE 2026-12-12: footnote ¹ under T15e for the gated Fiducial s20141 V2 alarm (run touches the episode, alarm starts after its end); span rule kept (Youss).
3. DONE 2026-12-12: report state committed (scripts, report, figdata, definitions, this file, run_t15.sh). Nothing promoted.
4. DONE 2026-12-12: the writing chat checked every number (all match). Fixes 1–7 and obs 17 applied (report section "Revisions after the writing chat's check");
   part F added to the independent check (ALL PASS). Obs 17 contradicts correction 1 of the definitions (the definitions file is not edited; flagged to Youss).
5. IN PROGRESS: commit the fixes, then `fin_step7_t15_promote.py <that commit>` -> t15_* blocks (appended after the t14 blocks) + T15_*.tex; check_t14_independent.py
   ignores T15 content (patched); sync_thesis.sh appends T15 tables after T14 in all_thesis_tables.tex. Commit, list files, sync, push command.

## Rerun everything
`setsid nohup bash /home/student/GIT/Robust-Automated-Cardiovascular-Arrhythmia-Detection/src/scripts/final/run_t15.sh > /dev/null 2>&1 < /dev/null &` writes `CHAIN_DONE` with the exit codes when finished. The hand-written report head is kept on rerun.
