#!/usr/bin/env python3
"""NeuroKit-detector sensitivity analysis (user, 2026-11-24), Phase B input: noise seed 44 through NeuroKit's default R-peak detector and delineation.

Same protocol as fin_step4_seed44.py (rodrigues2021) and the stored seed 42 / 43 NeuroKit files, through the seed-43 script's own functions
(phase1_lib/c21_step4_seed43.py, unchanged): NSTDB em via ltst_pipeline.noise.contaminate_ecg_with_motion_artifact(seed=44), R-peaks from
nk.ecg_peaks(method="neurokit") on the raw noisy lead (whole record, no cleaning), delineation via c17_delineate.delineate (dwt, W 20 s, H 20 s,
M 3 s, no filter, --formatpeaks_fix). Only the detector differs from fin_step4_seed44.py.

Control first (a failure stops everything): seed 43, neurokit, s20101 lead 1, must reproduce the stored seed-43 R-peaks
(c21_step4/peaks) and the stored delin_noise43_nofilter_neurokit file in every column. The control delineation is the inventory check's output
(same function, same arguments; copied into control/ before launch) and is re-compared here; the R-peaks are re-detected here.
Output: Delineation Data/delin_noise44_nofilter_neurokit/lead_<k>/waves_<rec>_lead<k>.csv; peaks and logs in DATASET NK/final/nk_seed44/
(peaks/, control/, CONTROL.txt, STATUS.tsv, DONE_seed44 or FAILED_seed44). Finished files are skipped on a re-launch.
Usage: setsid nohup python3 -u -W ignore fin_nk_seed44.py <workers> > <log> 2>&1 < /dev/null &"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "phase1_lib"))  # vendored phase-1 code (phase1_lib/MANIFEST.tsv)
import c21_step4_seed43 as C21  # noqa: E402

C17 = C21.C17
OUT = C17.DS / "final" / "nk_seed44"
C21.OUT, C21.PEAKS = OUT, OUT / "peaks"  # the module's functions read these globals: logs and peak files go here, not into c21_step4
DET, SEED = "neurokit", 44
CTL = (DET, 43, "s20101", 1)


def same_frame(a, b):
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    return all(a[c].astype(str).equals(b[c].astype(str)) if a[c].dtype == object else np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), equal_nan=True) for c in a.columns)


def control(workers):
    det, seed, rec, lead = CTL
    p = C21.out_file(det, seed, rec, lead, root=OUT / "control")
    tasks = [] if p.exists() else [("ctl/" + "/".join(map(str, CTL)), det, seed, rec, lead, p)]
    tasks_pk = [] if C21.peak_file(det, seed, rec, lead).exists() else [("ctl-peaks/" + "/".join(map(str, CTL)), det, seed, rec, lead, None)]
    failed = C21.run_records(C21.job, tasks + tasks_pk, workers, need_gb=6.0)
    if failed:
        lines, ok = [f"control job failed: {failed}"], False
    else:
        mine_pk = np.load(C21.peak_file(det, seed, rec, lead))
        stored_pk = np.load(C17.CN / "c21_step4" / "peaks" / f"noisy{seed}_{det}_{rec}_lead{lead}.npy")
        a, b = pd.read_csv(p), pd.read_csv(C21.out_file(det, seed, rec, lead))
        ok_pk, ok_del = np.array_equal(np.sort(mine_pk), np.sort(stored_pk)), same_frame(a, b)
        lines = [f"{det} seed {seed} {rec} lead{lead} R-peaks re-detected: {len(mine_pk)} here, {len(stored_pk)} stored, identical: {ok_pk}",
                 f"{det} seed {seed} {rec} lead{lead} delineation: {len(a)} beats here, {len(b)} stored, identical in every column: {ok_del}"]
        ok = ok_pk and ok_del
    (OUT / "CONTROL.txt").write_text("\n".join(lines) + ("\nPASSED\n" if ok else "\nFAILED: nothing further was started\n"))
    print("\n".join(lines), flush=True)
    return ok


if __name__ == "__main__":
    workers = int(sys.argv[1])
    for d in (OUT, C21.PEAKS):
        d.mkdir(parents=True, exist_ok=True)
    C17.patch_formatpeaks()
    for m in ("DONE_seed44", "FAILED_seed44"):
        (OUT / m).unlink(missing_ok=True)
    if not control(workers):
        (OUT / "FAILED_seed44").write_text("control failed\n")
        sys.exit("control failed")
    tasks = [("/".join((DET, str(SEED), r, str(k))), DET, SEED, r, k, C21.out_file(DET, SEED, r, k)) for r in C17.RECS for k in (0, 1) if not C21.out_file(DET, SEED, r, k).exists()]
    print(len(tasks), "files to do", flush=True)
    failed = C21.run_records(C21.job, tasks, workers, need_gb=6.0)
    if failed:
        (OUT / "FAILED_seed44").write_text(f"failed: {failed}\n")
        sys.exit(f"failed: {failed}")
    (OUT / "DONE_seed44").write_text(f"{time.strftime('%F %T')} done\n")
    print("DONE", flush=True)
