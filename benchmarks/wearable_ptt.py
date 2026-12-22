#!/usr/bin/env python3
"""Wearable dataset (22 adults sitting, walking, running; finger clip), end to end, in three training regimes (Table III).

    vitaldb    trained on the whole less strict VitalDB cohort, no wearable data
    in-domain  leave one subject out: trained on the other 21 adults
    mixed      less strict VitalDB cohort + the other 21 adults (calibrated linear model)
    bsn        the BSN 2026 pipeline: gradient boosting on 21 features (strict cohort) + adaptive median-3

    python benchmarks/wearable_ptt.py            -> results/ptt_by_record.csv
"""
import pandas as pd
from joblib import Parallel, delayed

from common import (BASELINES, JOBS, LESS, RESULTS, e2e_rows, fitted, load_cohort, ptt_records, runs_table, show,
                    strict_table)


def held_out(s, recs, vitaldb, shared):
    train = runs_table([v["seg"] for k, v in recs.items() if k.split("_")[0] != s])
    models = {**shared, **{f"in-domain|{m}": (fitted(f"ptt/{m}_without_{s}", m, train, threads=1), "clean")
                           for m in ("calibrated", "cnn")}}
    both = pd.concat([vitaldb[train.columns], train], ignore_index=True)
    models["mixed|calibrated"] = (fitted(f"ptt/mixed_calibrated_without_{s}", "calibrated", both, threads=1), "clean")
    return [r for k, v in recs.items() if k.split("_")[0] == s
            for r in e2e_rows({"record": k, "activity": k.split("_")[1]}, v["peaks"], v["R"], v["fs"], models)]


def main():
    vitaldb, recs = runs_table(load_cohort(LESS)), ptt_records()
    shared = {**BASELINES, "bsn|hgb21+median3": (fitted("strict/hgb21_all", "hgb21", strict_table()), "median3"),
              **{f"vitaldb|{m}": (fitted(f"less_strict/{m}_all", m, vitaldb), "clean") for m in ("calibrated", "cnn")}}
    subjects = sorted({k.split("_")[0] for k in recs}, key=lambda s: int(s[1:]))
    rows = Parallel(n_jobs=JOBS)(delayed(held_out)(s, recs, vitaldb, shared) for s in subjects)
    pd.DataFrame([r for x in rows for r in x]).to_csv(RESULTS / "ptt_by_record.csv", index=False, float_format="%.5g")
    report()


def report():
    d = pd.read_csv(RESULTS / "ptt_by_record.csv")
    d["abs"] = d.err_rmssd_ms.abs()
    g = d.groupby(["stage", "activity"])
    show(pd.concat({"median |err|": g["abs"].median().unstack(), "median err": g.err_rmssd_ms.median().unstack()}, axis=1))


if __name__ == "__main__":
    main()
