#!/bin/bash
# T15 full chain, detached-safe: driver -> independent check -> report tables. Usage: setsid nohup bash run_t15.sh > /dev/null 2>&1 < /dev/null &
# Markers in this folder: DONE_t15 / FAILED_t15 (driver), INDEPENDENT_CHECKS.txt, CHAIN_DONE (end of chain, with exit codes).
D=/home/student/GIT/Tasks/final/runs/step7_t15
S=/home/student/GIT/Robust-Automated-Cardiovascular-Arrhythmia-Detection/src/scripts/final
PY=/home/student/GIT/Robust-Automated-Cardiovascular-Arrhythmia-Detection/.venv/bin/python
rm -f $D/CHAIN_DONE $D/INDEPENDENT_CHECKS.txt
cd $S
$PY -u -W ignore fin_step7_t15.py > $D/run.log 2>&1; a=$?
$PY -u check_t15_independent.py > $D/independent.log 2>&1; b=$?
$PY -u -W ignore fin_step7_t15_report.py > $D/report.log 2>&1; c=$?
echo "$(date '+%F %T') driver=$a independent=$b report=$c" > $D/CHAIN_DONE
