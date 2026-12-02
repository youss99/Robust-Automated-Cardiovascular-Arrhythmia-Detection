#!/usr/bin/env bash
# NeuroKit-detector analysis, Phase B chain (user, 2026-11-24; detached). Each step stops the chain on failure.
#   1 values noisy43 (NK seed-43 delineation exists)   2 wait for fin_nk_seed44.py (DONE_seed44; FAILED stops)   3 values noisy44
#   4 summarise noisy43,noisy44   5 phaseB   6 independent check.   Usage: setsid nohup bash run_nk_phaseB.sh > logs/nk_phaseB.log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")"
V=/home/student/GIT/Robust-Automated-Cardiovascular-Arrhythmia-Detection/.venv/bin/python
D="/home/student/Desktop/Research Data/DATASET NK/final/nk_seed44"
R=/home/student/GIT/Tasks/final/runs/nk_detector
[ -e "$R/DONE_phaseA" ] || { echo "phase A not done"; exit 1; }
echo "$(date '+%F %T') values noisy43"; $V -u -W ignore fin_nk_detector.py values 3 noisy43
echo "$(date '+%F %T') waiting for seed-44 delineation"
until [ -e "$D/DONE_seed44" ]; do [ -e "$D/FAILED_seed44" ] && { echo "seed-44 delineation FAILED"; echo failed > "$R/FAILED_phaseB"; exit 1; }; sleep 60; done
echo "$(date '+%F %T') values noisy44"; $V -u -W ignore fin_nk_detector.py values 3 noisy44
echo "$(date '+%F %T') summarise"; $V -u -W ignore fin_nk_detector.py summarise noisy43,noisy44
echo "$(date '+%F %T') phaseB"; $V -u -W ignore fin_nk_detector.py phaseB
echo "$(date '+%F %T') independent check"; $V -u -W ignore check_nk_detector_independent.py
echo "$(date '+%F %T') DONE"; date > "$R/DONE_chainB"
