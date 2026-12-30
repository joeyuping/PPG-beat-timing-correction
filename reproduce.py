#!/usr/bin/env python3
"""Recreate the results of the paper.

    python reproduce.py --check       are the packages and the raw data in place?
    python reproduce.py --tables      tables, figures and every number of the text from the published scores (no data needed)
    python reproduce.py --quick       beats, ridge regression and the calibrated linear model on all datasets, compared with the paper
    python reproduce.py               everything (many hours on a desktop CPU; stops and resumes where it was)
"""
import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reproduced"
B = ROOT / "benchmarks"


def run(*cmd):
    print("\n>>>", " ".join(str(c) for c in cmd), flush=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(B), os.environ.get("PYTHONPATH", "")]))
    subprocess.run([sys.executable, *map(str, cmd)], check=True, env=env, cwd=ROOT)


def check() -> bool:
    sys.path[:0] = [str(ROOT / "src"), str(B)]
    import pandas as pd
    ok = True
    for m in ("numpy", "scipy", "pandas", "sklearn", "joblib", "matplotlib", "torch", "wfdb", "neurokit2"):
        have = importlib.util.find_spec(m) is not None
        ok &= have
        print(f"{'ok     ' if have else 'MISSING'} package {m}")
    from data import DALIA, PTT, VITALDB
    w = pd.read_csv(ROOT / "cohorts/surgery_windows.csv").dropna(subset=["fold"]).window
    n = sum((VITALDB / f"{x}.npz").exists() for x in w)
    for good, text in ((n == len(w), f"VitalDB: {n} of {len(w)} windows in {VITALDB}"),
                       ((PTT / "RECORDS").exists(), f"pulse transit time dataset in {PTT}"),
                       (all((DALIA / f"S{k}/S{k}.pkl").exists() for k in range(1, 16)), f"PPG-DaLiA in {DALIA}")):
        ok &= good
        print(f"{'ok     ' if good else 'MISSING'} {text}")
    return ok


def compare(scores: Path):
    """Median RMSSD error per dataset and method, reproduced against published."""
    import pandas as pd

    def med(f):
        d = pd.read_csv(f)
        return (100 * (d.rmssd / d.rmssd_ref - 1).abs()).groupby([d.set, d.model]).median()

    t = pd.DataFrame({"reproduced": med(scores), "published": med(ROOT / "results/scores.csv.gz")}).dropna().round(1)
    t.to_csv(OUT / "comparison.csv")
    print("\nmedian RMSSD error over recordings (%)\n" + t.to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tables", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.tables:
        return run(B / "paper.py")
    if a.check:
        sys.exit(0 if check() else 1)
    if not check():
        sys.exit("something is missing; see the README")
    OUT.mkdir(exist_ok=True)
    beats = OUT / "beats.npz"
    if not beats.exists():
        run(B / "prepare_beats.py", beats)
    pred, scores = OUT / ("predictions_quick" if a.quick else "predictions"), OUT / ("scores_quick.csv.gz" if a.quick else "scores.csv.gz")
    if a.quick:
        run(B / "train.py", beats, pred, "--learners", "ridge,cal")
        run(B / "score.py", beats, pred, scores)
        return compare(scores)
    run(B / "train.py", beats, pred, "--save-models", OUT / "models")
    run(B / "train.py", beats, pred, "--learners", "cal,cnn", "--protocols", "cv", "--rmssd-weight", "0")
    run(B / "score.py", beats, pred, scores)
    low = OUT / "scores_low_rate.csv.gz"
    if not low.exists():
        run(B / "low_rate.py", OUT / "models", low)
    run(B / "paper.py", "--scores", scores, "--low-rate", low, "--out", OUT / "paper")
    compare(scores)


if __name__ == "__main__":
    main()
