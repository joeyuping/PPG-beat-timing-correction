#!/usr/bin/env python3
"""Example patient of Fig. 1 (strict cohort, VitalDB case 5606): 40 beat-to-beat intervals from the ECG, the PPG and the
PPG corrected by the calibrated linear model of the fold that held the patient out.

The patient's uncorrected RMSSD error is near the cohort mean and the corrected error near the cohort median; the 40
beats are the stretch whose RMSSDs are closest to those of the whole 300-s window.

    python benchmarks/example.py            -> results/example_window.csv
"""
import numpy as np
import pandas as pd

from common import RESULTS, strict_fold_models, strict_table
from ppg2ecg.evaluation import case_folds

WINDOW, BEATS = "case5606_start000300_dur0300", 40


def rmssd(x):
    return float(np.sqrt(np.mean(np.diff(x) ** 2)))


def main():
    table = strict_table()
    folds = case_folds(table, 5)
    held_out = dict(zip(table.case, folds))[WINDOW]
    model = strict_fold_models(table, folds, held_out, kinds=("calibrated",))["calibrated"]
    g = table[table.case == WINDOW]
    ecg, ppg = g.ecg_time_s.to_numpy(), g.ppg_time_s.to_numpy()
    ibi = {"ecg_ms": ecg, "ppg_ms": ppg, "corrected_ms": ppg - model.predict_deviation(ppg) / 1000}
    ibi = {k: np.diff(t) * 1000 for k, t in ibi.items()}
    distance = [sum(abs(rmssd(x[i:i + BEATS]) - rmssd(x)) for x in ibi.values()) for i in range(5, len(ecg) - BEATS - 6)]
    i = 5 + int(np.argmin(distance))
    d = pd.DataFrame({"beat": np.arange(1, BEATS + 1), **{k: x[i:i + BEATS] for k, x in ibi.items()}})
    d.to_csv(RESULTS / "example_window.csv", index=False, float_format="%.2f")
    for k, x in ibi.items():
        print(f"{k:13s} RMSSD {rmssd(x):5.2f} ms in the window, {rmssd(x[i:i + BEATS]):5.2f} ms in the {BEATS} beats")


if __name__ == "__main__":
    main()
