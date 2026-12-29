#!/usr/bin/env python3
"""Ultra-short windows: HRV error when each 300 s strict window is cut into 60 s or 120 s pieces.

Models are trained on full 300 s windows of the other folds (patient-level, common.strict_fold_models) and applied
to every non-overlapping piece of the held-out windows; features and windowed predictions are computed on the
piece alone, as a device would. Error is reported in ms and relative to the ECG value (short windows have
less HRV and a noisier reference).

    python benchmarks/window_length.py            -> results/window_length.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import RESULTS, STRICT, strict_fold_models, strict_folds
from ppg2ecg.dataset import Segment, build_table, load_cohort, segment_table
from ppg2ecg.evaluation import score_segment

LENGTHS = (60, 120, 300)
STAGES = {"raw_ppg": "uncorrected", "clean_only": "cleaning only", "adaptive_median3_only": "median-3 only",
          "learned_corrected_then_clean": None}


def pieces(seg: Segment, length_s: float) -> list[Segment]:
    t = seg.ppg_times_s
    out = []
    for i, t0 in enumerate(np.arange(t[0], t[-1] - length_s + 1e-9, length_s)):
        m = (t >= t0) & (t < t0 + length_s)
        if m.sum() >= 30:
            out.append(Segment(name=f"{seg.name}_L{int(length_s)}_{i}", fs=seg.fs, ecg_r_idx=seg.ecg_r_idx[m],
                               ppg_peak_idx=seg.ppg_peak_idx[m], caseid=seg.caseid))
    return out


def main():
    segs = load_cohort(STRICT)
    table = build_table(segs)
    folds = strict_folds(table)
    fold_of = dict(zip(table.case, folds))
    rows = []
    for k in range(5):
        models = strict_fold_models(table, folds, k)
        for seg in [s for s in segs if fold_of.get(s.name) == k]:
            for L in LENGTHS:
                for p in pieces(seg, L):
                    g = segment_table(p)
                    for name, m in models.items():
                        for r in score_segment(g, m.predict_table(g)):
                            if r["stage"] not in STAGES or (STAGES[r["stage"]] and name != "random_forest"):
                                continue
                            label = STAGES[r["stage"]] or name
                            rows.append({"window": seg.name, "piece": p.name, "length_s": L, "method": label,
                                         "fold": k, **{c: r[c] for c in r if c.startswith(("abs_err_", "ecg_"))}})
        print(f"  fold {k} done", flush=True)
    d = pd.DataFrame(rows)
    out = []
    pd.set_option("display.width", 220, "display.float_format", "{:.3f}".format)
    for m in ("rmssd_ms", "sdnn_ms"):
        d[f"rel_{m}"] = d[f"abs_err_{m}"] / d[f"ecg_{m}"] * 100
        s = d.groupby(["method", "length_s"]).agg(mae=(f"abs_err_{m}", "mean"), median=(f"abs_err_{m}", "median"),
                                                  rel_median_pct=(f"rel_{m}", "median"), n=("piece", "nunique"))
        out.append(s.assign(index=m))
        print(f"\n== {m}")
        print(s.unstack("length_s").to_string())
    pd.concat(out).to_csv(RESULTS / "window_length.csv", float_format="%.5g")


if __name__ == "__main__":
    main()
