"""Command-line interface: ``ppg2ecg {gather,cv,train,predict}``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA = Path("data/strict_clean427")


def cmd_gather(a):
    from .vitaldb_cohort import gather_strict_cohort

    caseids = [int(x) for x in a.cases.split(",")] if a.cases else None
    table = gather_strict_cohort(a.out, max_cases=a.max_cases, max_segments=a.max_segments,
                                 scan_first_s=a.scan_first_s, caseids=caseids)
    print(f"saved {len(table)} segments to {a.out}")


def cmd_cv(a):
    from .dataset import build_table, load_cohort
    from .evaluation import cross_validate, paired_comparison, summarize

    models = [m.strip() for m in a.models.split(",") if m.strip()]
    segs = load_cohort(a.data, limit=a.limit)
    table = build_table(segs)
    print(f"{len(table):,} beats from {table.case.nunique()} segments; {a.folds}-fold case-level CV")
    per_case, preds = cross_validate(table, models, n_splits=a.folds, n_estimators=a.n_estimators)
    summary = summarize(per_case)
    a.out.mkdir(parents=True, exist_ok=True)
    per_case.to_csv(a.out / "cv_metrics_by_case.csv", index=False)
    preds.to_csv(a.out / "cv_predictions.csv", index=False)
    summary.to_csv(a.out / "cv_summary.csv", index=False)
    cols = ["model", "stage", "mean_hr_bpm_mae", "sdnn_ms_mae", "rmssd_ms_mae", "pnn50_pct_mae",
            "lf_hf_ratio_mae", "ibi_mae_ms", "beat_time_rmse_ms"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(summary[cols].to_string(index=False))
        learned = [m for m in models if m != "zero"]
        if len(learned) >= 2:
            pc = paired_comparison(per_case, learned[0], learned[1])
            pc.to_csv(a.out / f"paired_{learned[0]}_vs_{learned[1]}.csv", index=False)
            print(f"\npaired comparison after adaptive median-3 ({len(table.case.unique())} segments):")
            print(pc.to_string(index=False))
    print(f"wrote {a.out}")


def cmd_train(a):
    from .dataset import build_table, load_cohort
    from .model import create_model

    table = build_table(load_cohort(a.data, limit=a.limit))
    kwargs = {"n_estimators": a.n_estimators} if a.model == "random_forest" else {}
    if a.model in ("cnn", "calibrated"):
        kwargs = {"epochs": a.epochs} if a.epochs else {}
    model = create_model(a.model, **kwargs).fit(table)
    torch_model = a.model in ("cnn", "calibrated")
    out = a.out or Path("models") / (f"{a.model}.pt" if torch_model else f"{a.model}.joblib")
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    print(f"trained {a.model} on {len(table):,} beats / {table.case.nunique()} segments -> {out}")
    if torch_model:
        model.export_onnx(out.with_suffix(".onnx"))
        print(f"exported {out.with_suffix('.onnx')}")


def _read_input(path: Path, fs: float | None):
    """Return ('waveform', ppg, fs) or ('times', beat_times_s, None)."""
    if path.suffix == ".npz":
        with np.load(path) as z:
            if "ppg" in z.files:
                return "waveform", np.asarray(z["ppg"], float), float(z["fs"]) if "fs" in z.files else fs
            return "times", np.asarray(z["ppg_times_s"], float), None
    df = pd.read_csv(path)
    if "ppg_time_s" in df.columns:
        return "times", df["ppg_time_s"].to_numpy(float), None
    if "ppg" in df.columns:
        return "waveform", df["ppg"].to_numpy(float), fs
    raise ValueError("input CSV needs a 'ppg' (waveform) or 'ppg_time_s' (beat times) column")


def cmd_predict(a):
    from .model import load_model
    from .pipeline import correct_beat_times, process_ppg

    model = load_model(a.model)
    kind, x, fs = _read_input(a.input, a.fs)
    post = "none" if a.no_smooth else a.post
    if kind == "waveform":
        if not fs:
            raise SystemExit("waveform input needs a sampling rate: pass --fs (or store 'fs' in the .npz)")
        res = process_ppg(model, x, fs, post=post, polarity=a.ppg_polarity, gate=not a.no_gate)
    else:
        res = correct_beat_times(model, x, post=post)
    a.out.mkdir(parents=True, exist_ok=True)
    res.beats().to_csv(a.out / "beats.csv", index=False)
    if res.quality is not None:
        res.quality.to_csv(a.out / "quality.csv", index=False)
        print(f"validity gate: {res.valid.mean():.0%} of beats accepted "
              f"({res.quality.ok.mean():.0%} of 8 s segments)" if len(res.valid) else "validity gate: no beats")
    hrv = res.hrv()
    (a.out / "hrv.json").write_text(json.dumps(hrv, indent=2), encoding="utf-8")
    print(json.dumps(hrv, indent=2))
    print(f"wrote {a.out / 'beats.csv'} and {a.out / 'hrv.json'}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ppg2ecg", description="ECG-like beat timing / HRV from PPG")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gather", help="download VitalDB and build the strict-clean cohort")
    g.add_argument("--out", type=Path, default=Path("data/strict_clean_rebuilt"))
    g.add_argument("--max-cases", type=int, default=None, help="screen only the first N VitalDB cases")
    g.add_argument("--max-segments", type=int, default=None)
    g.add_argument("--cases", default="", help="comma-separated VitalDB case IDs to screen")
    g.add_argument("--scan-first-s", type=float, default=3600.0)
    g.set_defaults(func=cmd_gather)

    c = sub.add_parser("cv", help="case-level k-fold cross-validation")
    c.add_argument("--data", type=Path, default=DEFAULT_DATA)
    c.add_argument("--out", type=Path, default=Path("results/cv"))
    c.add_argument("--models", default="zero,calibrated",
                   help="comma list of: random_forest,hgb,ridge,cnn,calibrated,zero")
    c.add_argument("--folds", type=int, default=5)
    c.add_argument("--n-estimators", type=int, default=100)
    c.add_argument("--limit", type=int, default=None, help="use only the first N segments (smoke test)")
    c.set_defaults(func=cmd_cv)

    t = sub.add_parser("train", help="fit a model on the whole cohort")
    t.add_argument("--data", type=Path, default=DEFAULT_DATA)
    t.add_argument("--out", type=Path, default=None,
                   help="default: models/<model>.joblib (models/<model>.pt + .onnx for cnn / calibrated)")
    t.add_argument("--model", default="calibrated", choices=["calibrated", "cnn", "random_forest", "hgb", "ridge"])
    t.add_argument("--n-estimators", type=int, default=100)
    t.add_argument("--epochs", type=int, default=None, help="cnn / calibrated (defaults: 60 / 150)")
    t.add_argument("--limit", type=int, default=None)
    t.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="PPG waveform or beat times -> corrected beats + HRV")
    p.add_argument("input", type=Path, help=".npz (ppg + fs, or ppg_times_s) or .csv (ppg or ppg_time_s column)")
    p.add_argument("--model", type=Path, default=Path(__file__).resolve().parents[2] / "pretrained" / "calibrated_finger.onnx",
                   help="default: calibrated linear model for finger PPG in awake adults; see pretrained/README.md for "
                        "the others. .onnx (onnxruntime only), .pt (torch) or .joblib (sklearn)")
    p.add_argument("--fs", type=float, default=None, help="PPG sampling rate (Hz) for waveform input")
    p.add_argument("--out", type=Path, default=Path("results/predict"))
    p.add_argument("--post", default="clean", choices=["clean", "median3", "none"],
                   help="IBI post-processing after correction: artifact cleaning (default), cleaning + adaptive "
                        "median-3, or none")
    p.add_argument("--no-smooth", action="store_true", help="same as --post none")
    p.add_argument("--no-gate", action="store_true",
                   help="waveform input: skip the validity gate (by default beats in segments that do not look like "
                        "a PPG waveform are excluded; per-segment decisions are written to quality.csv)")
    p.add_argument("--ppg-polarity", default="auto", choices=["auto", "as_recorded", "inverted"],
                   help="waveform orientation; set it if known (auto can pick troughs on inverted signals)")
    p.set_defaults(func=cmd_predict)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
