#!/usr/bin/env python3
"""Download the surgical recordings of the paper from VitalDB: one 300-s window of lead-II ECG and PPG (500 Hz) per case.

    python cohorts/download_vitaldb_windows.py [folder, default data/vitaldb_windows] [--all]

surgery_windows.csv lists the 4,174 windows of the pool (one random window per operation, not from the first or last five
minutes); rows with a fold are the 2,977 used in the paper, and only these are fetched without --all. Interrupted downloads
resume. Needs vitaldb==1.6.0: version 1.7 returns signals shifted by a few hundred milliseconds.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FS, TRACKS = 500, ["SNUADC/ECG_II", "SNUADC/PLETH"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, nargs="?", default=Path(__file__).resolve().parents[1] / "data/vitaldb_windows")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    import vitaldb

    if getattr(vitaldb, "__version__", "1.6.0").startswith("1.7"):
        raise SystemExit("install vitaldb==1.6.0")
    w = pd.read_csv(Path(__file__).with_name("surgery_windows.csv"))
    w = w if a.all else w.dropna(subset=["fold"])
    a.folder.mkdir(parents=True, exist_ok=True)
    for n, x in enumerate(w.itertuples(), 1):
        out = a.folder / f"{x.window}.npz"
        if out.exists():
            continue
        try:
            d = vitaldb.load_case(x.caseid, TRACKS, 1 / FS)
            k = int(round(x.start_s * FS))
            d = d[k:k + 300 * FS]
            assert d.shape == (300 * FS, 2)
        except Exception as e:                                   # network errors: report and go on; run again to retry
            print(f"{x.window}: {type(e).__name__} {e}")
            continue
        np.savez_compressed(out, ecg=d[:, 0].astype(np.float32), ppg=d[:, 1].astype(np.float32), fs=float(FS))
        print(f"[{n}/{len(w)}] {x.window}", flush=True)


if __name__ == "__main__":
    main()
