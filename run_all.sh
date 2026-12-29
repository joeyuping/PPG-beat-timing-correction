#!/usr/bin/env bash
# Reproduce every number, table and figure of the paper (see README.md for the data). Run from the repository root:
#     bash run_all.sh
# Trained models are cached in results/models, so an interrupted run resumes where it stopped.
set -euo pipefail
cd "$(dirname "$0")"
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) SEP=';' ;; *) SEP=':' ;; esac
export PYTHONPATH="src${SEP}benchmarks" PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
py() { echo "=== $(date +%H:%M:%S) $*"; python -W ignore "$@"; }

py benchmarks/learners.py run         # Table II, Fig. 2, ablations
py benchmarks/example.py              # Fig. 1
py benchmarks/learners.py features    # five-feature set
py benchmarks/learners.py cost        # Table IV, desktop
py benchmarks/baselines.py            # Kubios correction, direct regression of HRV
py benchmarks/less_strict.py          # Table III, VitalDB baselines
py benchmarks/wearable_ptt.py         # Table III, wearable baselines
py benchmarks/wearable_dalia.py       # Table III, PPG-DaLiA baselines
py benchmarks/gate.py                 # validity gate, processing stages
py benchmarks/sampling_rate.py        # Fig. 3a
py benchmarks/causal.py               # causal CNN, streamed calibrated model
py benchmarks/window_length.py        # 60-s and 120-s windows
py benchmarks/polarity.py             # polarity without the ECG
py benchmarks/agreement.py            # constant and recalibrated baselines, agreement, paired tests
if [ -f data/beats.npz ]; then py benchmarks/systematic_run.py data/beats.npz; fi     # Tables III, V, Fig. 3b
py benchmarks/systematic_report.py    # their summary and tests
py benchmarks/paper_assets.py         # LaTeX tables and PDF figures -> paper/
py benchmarks/extended_tables.py      # extended results -> paper/tables/s_*.tex
