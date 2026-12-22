#!/usr/bin/env python3
"""Train the shipped models on whole cohorts and write pretrained/*.{pt,onnx}. Held-out errors: README.md, Table III.

    strict      clean VitalDB windows (the shipped files, timed on the ESP32, used all 427; this script uses 412, one per
                patient)
    anesthesia  less strict VitalDB cohort, 884 patients
    finger      wearable dataset, 22 adults sitting, walking and running, finger clip
    wrist       PPG-DaLiA, 15 adults in daily life, wrist

    python benchmarks/export_pretrained.py [strict] [anesthesia] [finger] [wrist]
"""
import sys

from common import LESS, Segment, load_cohort, make, ptt_records, runs_table, strict_table

PLAN = {"strict": ("calibrated", "cnn"), "anesthesia": ("calibrated", "cnn"), "finger": ("calibrated",),
        "wrist": ("calibrated",)}


def table(name):
    if name == "strict":
        return strict_table()
    if name == "anesthesia":
        return runs_table(load_cohort(LESS))
    if name == "finger":
        return runs_table([v["seg"] for v in ptt_records().values()])
    import numpy as np
    from wearable_dalia import BEATS, FS, SUBJECTS
    pairs = {s: np.load(BEATS / f"{s}.npz")["pairs"] for s in SUBJECTS}
    return runs_table([Segment(name=s, fs=FS, ecg_r_idx=p[:, 0], ppg_peak_idx=p[:, 1]) for s, p in pairs.items()])


for name in sys.argv[1:] or PLAN:
    t = table(name)
    for kind in PLAN[name]:
        m = make(kind, threads=2).fit(t)
        m.save(f"pretrained/{kind}_{name}.pt")
        m.export_onnx(f"pretrained/{kind}_{name}.onnx")
        print(f"{kind}_{name}: {t.case.nunique()} training runs, {len(t)} beats", flush=True)
