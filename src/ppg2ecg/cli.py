"""Command line: ``ppg2ecg predict`` and ``ppg2ecg train``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PRETRAINED = Path(__file__).resolve().parents[2] / "pretrained"


def _read(path: Path, fs):
    """('waveform', ppg, fs) or ('times', beat times in s, None)."""
    if path.suffix == ".npz":
        with np.load(path) as z:
            if "ppg" in z.files:
                return "waveform", np.asarray(z["ppg"], float), float(z["fs"]) if "fs" in z.files else fs
            return "times", np.asarray(z["ppg_times_s"], float), None
    df = pd.read_csv(path)
    if "ppg_time_s" in df:
        return "times", df["ppg_time_s"].to_numpy(float), None
    if "ppg" in df:
        return "waveform", df["ppg"].to_numpy(float), fs
    raise SystemExit("the CSV needs a column 'ppg' (waveform) or 'ppg_time_s' (pulse times)")


def predict(a):
    from .correct import correct_beats, correct_ppg
    from .networks import load_model

    kind, x, fs = _read(a.input, a.fs)
    path = a.model or PRETRAINED / ("cnn_shape.onnx" if kind == "waveform" else "calibrated_intervals.onnx")
    if not path.exists():
        raise SystemExit(f"{path} not found; install with 'pip install -e .' from the repository, or pass --model")
    model = load_model(path)
    if kind == "waveform":
        if not fs:
            raise SystemExit("pass the sampling rate with --fs (or store 'fs' in the .npz)")
        res = correct_ppg(model, x, fs, ppg_polarity=a.polarity, gate=a.gate)
    else:
        res = correct_beats(model, x)
    a.out.mkdir(parents=True, exist_ok=True)
    res.beats.to_csv(a.out / "beats.csv", index=False, float_format="%.6g")
    out = {"corrected": res.hrv(), "uncorrected": res.prv(), "coverage": res.coverage()}
    (a.out / "hrv.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    c, u = out["corrected"], out["uncorrected"]
    print(f"RMSSD {c['rmssd_ms']:.1f} ms (uncorrected {u['rmssd_ms']:.1f}), SDNN {c['sdnn_ms']:.1f} ms, HR {c['mean_hr_bpm']:.1f} "
          f"bpm; {out['coverage']:.0%} of the recording used\nwrote {a.out / 'beats.csv'} and {a.out / 'hrv.json'}")


def train(a):
    from .networks import KINDS
    from .pairing import VITALDB_DELAYS
    from .training import prepare_recording

    data = []
    for f in sorted(a.data.glob("*.npz")):
        with np.load(f) as z:
            rec, info = prepare_recording(z["ecg"], z["ppg"], float(z["fs"]), VITALDB_DELAYS if a.vitaldb else None)
        ok = rec is not None and rec.runs
        print(f"{f.stem}: " + (f"delay {info['delay_s']:.2f} s, {sum(map(len, rec.runs))} beats" if ok else f"skipped {info['why']}"))
        if ok:
            data.append(rec.example)
    if not data:
        raise SystemExit("no usable recording")
    m = KINDS[a.model](shape=not a.intervals_only, epochs=a.epochs).fit(data)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    m.save(a.out)
    m.export_onnx(a.out.with_suffix(".onnx"))
    print(f"trained on {len(data)} recordings; wrote {a.out} and {a.out.with_suffix('.onnx')}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ppg2ecg", description="ECG-like beat timing and HRV from PPG")
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("predict", help="PPG waveform or pulse times -> corrected beats and HRV")
    p.add_argument("input", type=Path, help=".npz with ppg and fs (or ppg_times_s), or .csv with a column ppg or ppg_time_s")
    p.add_argument("--fs", type=float, help="sampling rate of a waveform in a .csv")
    p.add_argument("--model", type=Path, help="default: pretrained/cnn_shape.onnx for a waveform, calibrated_intervals.onnx for times")
    p.add_argument("--polarity", default="auto", choices=["auto", "as_recorded", "inverted"])
    p.add_argument("--gate", action="store_true", help="reject segments that do not look like a PPG (wrist, motion)")
    p.add_argument("--out", type=Path, default=Path("ppg2ecg_out"))
    p.set_defaults(func=predict)
    t = sub.add_parser("train", help="fit a model on your own recordings")
    t.add_argument("--data", type=Path, required=True, help="folder of .npz files with ecg, ppg and fs, about five minutes each")
    t.add_argument("--model", default="cnn", choices=["cnn", "calibrated"])
    t.add_argument("--intervals-only", action="store_true", help="do not use the pulse shape")
    t.add_argument("--vitaldb", action="store_true", help="expect the pulse delays of the VitalDB monitors when pairing beats")
    t.add_argument("--epochs", type=int)
    t.add_argument("--out", type=Path, default=Path("model.pt"))
    t.set_defaults(func=train)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
