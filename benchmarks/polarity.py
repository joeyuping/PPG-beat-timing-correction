#!/usr/bin/env python3
"""Choosing the PPG polarity without the ECG (Supplementary S9).

    ecg       the orientation whose peaks follow the R peaks with the more stable, physiological delay
    skewness  the orientation in which the band-passed PPG is positively skewed (PPG only; used in the paper)

End-to-end RMSSD error of the calibrated model with each rule's peaks: strict cohort (held-out fold models), less strict
windows of patients outside the strict cohort (strict-trained model), wearable dataset (strict-trained model).

    python benchmarks/polarity.py            -> results/polarity.csv
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import (JOBS, LESS, PTT, PTT_CHANNEL, PTT_EXCLUDE, RESULTS, STRICT, detect_ecg_r, e2e_rows, fitted, load_cohort,
                    load_segment, polarity, show, strict_fold_models, strict_table)
from ppg2ecg.detection import ppg_peak_candidates
from ppg2ecg.evaluation import case_folds
from ppg2ecg.vitaldb_cohort import select_ppg_polarity_with_ecg


def rows(cohort, name, ppg, ecg, fs, model):
    R = detect_ecg_r(ecg, fs)
    if len(R) < 30:
        return []
    peaks = {pol: pk for pk, pol, _ in ppg_peak_candidates(ppg, fs)}
    rules = {"ecg": select_ppg_polarity_with_ecg(ppg, R, fs)[1], "skewness": polarity(ppg, fs)}
    return [r for rule, pol in rules.items() if len(peaks[pol]) >= 60
            for r in e2e_rows({"cohort": cohort, "record": name, "rule": rule, "polarity": pol}, peaks[pol], R, fs,
                              {"calibrated": (model, "clean")})]


def vitaldb(cohort, folder, name, model):
    s = load_segment(folder / f"{name}.npz", load_waveforms=True)
    return rows(cohort, name, s.ppg, s.ecg, s.fs, model)


def wearable(rec, model):
    import wfdb
    r = wfdb.rdrecord(str(PTT / rec))
    x = r.p_signal
    return rows("wearable", rec, x[:, r.sig_name.index(PTT_CHANNEL)], x[:, r.sig_name.index("ecg")], float(r.fs), model)


def main():
    table = strict_table()
    folds = case_folds(table, 5)
    fold_of = dict(zip(table.case, folds))
    fm = [strict_fold_models(table, folds, k, kinds=("calibrated",))["calibrated"] for k in range(5)]
    full = fitted("strict/calibrated_all", "calibrated", table)
    patients = {s.subject for s in load_cohort(STRICT, one_per_subject=False)}
    new = [s.name for s in load_cohort(LESS, one_per_subject=False) if s.subject not in patients]
    recs = [r for r in (PTT / "RECORDS").read_text().split() if r not in PTT_EXCLUDE]
    out = Parallel(n_jobs=JOBS)([delayed(vitaldb)("strict", STRICT, n, fm[k]) for n, k in fold_of.items()]
                                + [delayed(vitaldb)("less strict", LESS, n, full) for n in new]
                                + [delayed(wearable)(r, full) for r in recs])
    d = pd.DataFrame([r for x in out for r in x])
    d["abs"] = d.err_rmssd_ms.abs()
    s = d.groupby(["cohort", "rule"])["abs"].agg(n="count", median="median", mean="mean")
    same = d.pivot(index=["cohort", "record"], columns="rule", values="polarity")
    s["same_choice"] = (same.ecg == same.skewness).groupby("cohort").mean().reindex(s.index, level=0)
    s.to_csv(RESULTS / "polarity.csv", float_format="%.5g")
    show(s, 3)


if __name__ == "__main__":
    main()
