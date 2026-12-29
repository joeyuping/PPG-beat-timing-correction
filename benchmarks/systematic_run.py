#!/usr/bin/env python3
"""Train and score learners on every cohort: python benchmarks/systematic_run.py data/beats.npz [--main] [learner ...]

beats.npz comes from prepare_beats.py. Writes <PPG2ECG_RESULTS>/systematic/*.csv; finished files are kept, so an interrupted
run resumes. --main leaves out the extra seeds and the networks without the RMSSD term.
PPG2ECG_JOBS sets the parallel workers of the feature learners.
"""
import os
import sys
import time
from pathlib import Path

import systematic as S
import systematic_nets as N

LEARNERS = ("ridge", "knn", "hgb", "gradient_boosting", "extra_trees", "random_forest", "cnn", "calibrated")
JOBS = int(os.environ.get("PPG2ECG_JOBS", max(1, (os.cpu_count() or 2) // 2)))
TASKS = ("strict", "skew", "less", "transfer", "indomain", "mixed")


def main(beats, names, extra=True):
    C, out = S.Cohorts(beats).use_folds(), Path(os.environ.get("PPG2ECG_RESULTS", "results")) / "systematic"

    def log(m):
        print(time.strftime("%H:%M:%S"), m, flush=True)

    for n in names:
        net = n in ("cnn", "calibrated")

        def make(seed=S.SEED, **kw):
            return (lambda k: N.Net(n, seed=seed, **kw)) if net else (lambda k: S.feature_learner(n, seed, JOBS))

        S.experiment(C, n, make(), out, TASKS, log=log)
        S.causal(C, n, (N.CausalCalibrated if n == "calibrated" else N.CausalNet) if net else lambda L: S.causal_learner(n, L, jobs=JOBS), out, log=log)
        if not extra:
            continue
        if n not in ("ridge", "knn", "hgb"):
            for seed in (43, 44):
                S.experiment(C, n, make(seed), out, ("strict",), tag=f"_s{seed}", log=log)
        if net:
            S.experiment(C, n, make(weight=0.0), out, ("less", "transfer", "indomain"), tag="_w0", log=log)


if __name__ == "__main__":
    args = [x for x in sys.argv[2:] if x != "--main"]
    main(sys.argv[1], args or LEARNERS, extra="--main" not in sys.argv)
