#!/usr/bin/env python3
"""Reproduce the paper from the public data sets.

    python reproduce.py --check            are the packages and the four cohorts in place?
    python reproduce.py                    everything: train, score, tables, figures, comparison with the published numbers
    python reproduce.py --quick            ridge regression and the calibrated linear model only, on all cohorts (Table III)
    python reproduce.py --only beats systematic compare        chosen steps
    python reproduce.py --tables           tables and figures from the published results, no data needed

Results go to reproduced/ (--out), so the published ones in results/ stay as they are. A step whose files exist is skipped and
an interrupted step resumes from its cached models; --force runs finished steps again. How to get the data: README.md.
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = {"PPG2ECG_STRICT": "data/strict_clean427", "PPG2ECG_LESS_STRICT": "data/less_strict",
        "PPG2ECG_PTT": "data/pulse_transit_time_ppg", "PPG2ECG_DALIA": "data/PPG_FieldStudy"}
QUICK = ["ridge", "calibrated"]

# name, script and arguments, files it writes (in the output folder), what it is for
STEPS = [
    ("beats", ["prepare_beats.py", "{out}/beats.npz"], ["beats.npz"], "beat times of all cohorts"),
    ("systematic", ["systematic_run.py", "{out}/beats.npz"], [], "Tables III and V, Fig. 3b: every learner on every cohort"),
    ("learners", ["learners.py", "run"], ["strict_by_window.csv", "strict_summary.csv"], "Table II, Fig. 2"),
    ("features", ["learners.py", "features"], ["feature_sets.csv"], "five-feature set"),
    ("cost", ["learners.py", "cost"], ["desktop_cost.csv"], "Table IV, desktop (times depend on the computer)"),
    ("example", ["example.py"], ["example_window.csv"], "Fig. 1"),
    ("baselines", ["baselines.py"], ["baselines_by_window.csv"], "Table II, Kubios correction and direct regression"),
    ("less_strict", ["less_strict.py"], ["less_strict_by_window.csv"], "Table III, VitalDB baselines"),
    ("ptt", ["wearable_ptt.py"], ["ptt_by_record.csv"], "Table III, finger-clip baselines"),
    ("dalia", ["wearable_dalia.py", "run"], ["dalia_by_window.csv"], "Table III, wrist baselines"),
    ("gate", ["gate.py"], ["gate_accept.csv", "gate_injection.csv", "gate_stages.csv"], "validity gate"),
    ("sampling", ["sampling_rate.py"], ["sampling_rate.csv"], "Fig. 3a"),
    ("causal", ["causal.py"], ["causal.csv"], "streamed offline model (extended results)"),
    ("windows", ["window_length.py"], ["window_length.csv"], "60-s and 120-s windows"),
    ("polarity", ["polarity.py"], ["polarity.csv"], "polarity without the ECG"),
    ("agreement", ["agreement.py"], ["agreement.csv", "concordance.csv", "constant_baseline.csv", "paired_tests.csv"],
     "constant baselines, agreement, paired tests"),
    ("report", ["systematic_report.py"], ["systematic/summary.csv"], "summary and tests of the systematic comparison"),
    ("tables", ["paper_assets.py", "{out}/paper"], ["paper/tables/usecases.tex", "paper/figures/deployment.pdf"], "tables and figures of the paper"),
    ("extended", ["extended_tables.py", "{out}/paper"], ["paper/tables/s_learners.tex"], "extended tables"),
]
NAMES = [s[0] for s in STEPS] + ["compare"]
PACKAGES = {"numpy": "numpy", "pandas": "pandas", "scipy": "scipy", "sklearn": "scikit-learn", "joblib": "joblib", "neurokit2": "neurokit2",
            "torch": "torch", "onnx": "onnx", "onnxruntime": "onnxruntime", "wfdb": "wfdb", "matplotlib": "matplotlib"}


def folder(var):
    return Path(os.environ.get(var, ROOT / DATA[var]))


def check():
    """Print what is missing; True if nothing is."""
    ok = True

    def line(good, text, hint=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  {'ok     ' if good else 'MISSING'} {text}" + ("" if good or not hint else f"\n          {hint}"))

    print("Packages")
    lack = [p for m, p in PACKAGES.items() if importlib.util.find_spec(m) is None]
    line(not lack, "installed" if not lack else ", ".join(lack), 'pip install -e ".[paper]"')
    print("Data (README.md, section Data)")
    for var, listing in (("PPG2ECG_STRICT", "strict_windows.txt"), ("PPG2ECG_LESS_STRICT", "less_strict_windows.txt")):
        d, want = folder(var), set((ROOT / "cohorts" / listing).read_text(encoding="utf-8").split())
        have = {p.name for p in d.glob("*.npz")}
        line(want <= have, f"{var} = {d}: {len(want & have)} of {len(want)} windows", "build it with the commands in README.md")
        if have - want:
            line(False, f"{var}: {len(have - want)} windows that are not in the paper", f"remove them: only the windows in cohorts/{listing} belong here")
    d = folder("PPG2ECG_PTT")
    recs = (d / "RECORDS").read_text().split() if (d / "RECORDS").exists() else []
    n = sum(all((d / f"{r}.{e}").exists() for e in ("hea", "dat", "atr")) for r in recs)
    line(recs and n == len(recs), f"PPG2ECG_PTT = {d}: {n} of {len(recs) or 66} recordings", "https://physionet.org/content/pulse-transit-time-ppg/1.1.0/")
    d = folder("PPG2ECG_DALIA")
    n = sum((d / f"S{i}" / f"S{i}.pkl").exists() for i in range(1, 16))
    line(n == 15, f"PPG2ECG_DALIA = {d}: {n} of 15 subjects", "https://archive.ics.uci.edu/dataset/495/ppg+dalia")
    return ok


def run(script, out, jobs):
    env = {**os.environ, "PPG2ECG_RESULTS": str(out), "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
           "PYTHONPATH": os.pathsep.join(str(ROOT / p) for p in ("src", "benchmarks"))}
    if jobs:
        env["PPG2ECG_JOBS"] = str(jobs)
    for var in DATA:
        env[var] = str(folder(var).resolve())
    cmd = [a.format(out=out) for a in script]
    r = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "benchmarks" / cmd[0]), *cmd[1:]], cwd=ROOT, env=env)
    if r.returncode:
        sys.exit(f"{script[0]} stopped with an error (above). Run the same command again to resume.")


def compare(out):
    """RMSSD error of each learner and use case next to the published value."""
    import pandas as pd
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmarks")]
    import systematic_report as S
    rows = []
    for task, regime, group, how in S.CASES:
        for n in S.LEARNERS:
            new, old = S.load(out / "systematic", task, n), S.load(ROOT / "results" / "systematic", task, n)
            if new is None or old is None:
                continue
            for post in ("clean", "median3"):
                v = []
                for d in (new, old):
                    x = d[(d.group == ("clean, PPG-only polarity" if task == "skew" else group)) & (d.post == post)].set_index("record").err_rmssd.abs()
                    v.append(S.center(S.units(x.to_frame("e"), how), how)["e"])
                rows.append({"use_case": group, "training": regime or "same cohort", "learner": n, "post": post, "reproduced": v[0], "published": v[1]})
    if not rows:
        sys.exit("nothing to compare yet: run the step 'systematic' first")
    d = pd.DataFrame(rows).assign(difference=lambda x: x.reproduced - x.published)
    d.to_csv(out / "comparison.csv", index=False, float_format="%.4g")
    print(d[d.post == "clean"].drop(columns="post").round(2).to_string(index=False))
    a = d.difference.abs()
    print(f"\n{len(d)} values: {(a < 0.005).mean():.0%} equal to 0.01 ms, median difference {a.median():.3f} ms, largest {a.max():.2f} ms"
          f"\nwrote {out / 'comparison.csv'}\nTree ensembles and networks differ slightly between library versions and processors.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="only check packages and data")
    p.add_argument("--quick", action="store_true", help=f"only {' and '.join(QUICK)}, systematic comparison")
    p.add_argument("--tables", action="store_true", help="tables and figures from the published results")
    p.add_argument("--only", nargs="+", choices=NAMES, metavar="STEP", help="steps: " + ", ".join(NAMES))
    p.add_argument("--learners", nargs="+", metavar="NAME", help="learners of the step 'systematic' (default: all eight)")
    p.add_argument("--out", type=Path, default=ROOT / "reproduced", help="output folder (default: reproduced)")
    p.add_argument("--jobs", type=int, help="parallel workers (default: half the cores; fewer need less memory)")
    p.add_argument("--force", action="store_true", help="run finished steps again")
    a = p.parse_args()
    out = a.out.resolve()

    if a.tables:
        for name, script, _, _ in STEPS:
            if name in ("tables", "extended"):
                run([script[0], str(out / "paper")], ROOT / "results", a.jobs)
        return
    if a.check:
        sys.exit(0 if check() else 1)
    steps = a.only or (["beats", "systematic", "compare"] if a.quick else NAMES)
    if any(s not in ("agreement", "report", "tables", "extended", "compare") and not (s == "systematic" and (out / "beats.npz").exists())
           for s in steps) and not check():
        sys.exit("\nInstall or download what is missing, then run this again.")
    out.mkdir(parents=True, exist_ok=True)
    learners = a.learners or (QUICK if a.quick else [])
    for name, script, files, what in STEPS:
        if name not in steps:
            continue
        done = files and all((out / f).exists() for f in files) and name not in ("agreement", "report", "tables", "extended")
        print(f"\n=== {time.strftime('%H:%M:%S')} {name}: {what}" + (" (done, skipped)" if done and not a.force else ""), flush=True)
        if a.force and name == "systematic":
            for n in learners or ["*"]:
                for f in (out / "systematic").glob(f"*_{n}*.csv"):
                    f.unlink()
        if not done or a.force:
            run(script + ((["--main"] if a.quick else []) + learners if name == "systematic" else []), out, a.jobs)
    if "compare" in steps:
        print("\n=== compare with the published results")
        compare(out)


if __name__ == "__main__":
    main()
