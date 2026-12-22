#!/usr/bin/env python3
"""Gather pilot VitalDB ECG+PPG segments for PPG-to-ECG timing work.

This script:
1. Finds VitalDB cases containing SNUADC/ECG_II and SNUADC/PLETH.
2. Loads candidate cases at 500 Hz.
3. Searches fixed-length windows for usable ECG and PPG waveforms.
4. Detects ECG R peaks and PPG systolic peaks using prominence peak picking.
5. Saves a small set of clean pilot segments plus QC metadata.

The screening is intentionally conservative and lightweight; it is meant to
bootstrap the ppg2ecg project, not to be the final publication QC pipeline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import vitaldb
import neurokit2 as nk
from scipy import signal

FS = 500.0
TRACKS = ["SNUADC/ECG_II", "SNUADC/PLETH"]


@dataclass
class WindowQC:
    caseid: int
    start_s: float
    duration_s: float
    finite_frac_ecg: float
    finite_frac_ppg: float
    ecg_std: float
    ppg_std: float
    n_ecg_peaks: int
    n_ppg_peaks: int
    hr_ecg_bpm: float
    hr_ppg_bpm: float
    matched_beats: int
    median_delay_ms: float
    mad_delay_ms: float
    rmse_delay_to_median_ms: float
    score: float


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad if mad > 1e-12 else np.nanstd(x)
    if not np.isfinite(scale) or scale < 1e-12:
        scale = 1.0
    return (x - med) / scale


def fill_nans(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if np.isfinite(x).all():
        return x
    idx = np.arange(len(x))
    good = np.isfinite(x)
    if good.sum() < 2:
        return np.zeros_like(x)
    y = x.copy()
    y[~good] = np.interp(idx[~good], idx[good], x[good])
    return y


def bandpass(x: np.ndarray, lo: float, hi: float, fs: float = FS, order: int = 3) -> np.ndarray:
    y = fill_nans(x)
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, y)


def detect_ecg_r(ecg: np.ndarray, fs: float = FS) -> np.ndarray:
    """Detect ECG R peaks with NeuroKit2.

    Keep this boring and standard for the pilot set: clean ECG with NK2, then
    call ``nk.ecg_peaks``. This replaces the custom QRS-energy detector after
    visual review showed that ad-hoc rules were too easy to debug endlessly.
    """
    raw = fill_nans(ecg)
    try:
        clean = nk.ecg_clean(raw, sampling_rate=fs, method="neurokit")
        _signals, info = nk.ecg_peaks(clean, sampling_rate=fs, method="neurokit", correct_artifacts=False)
        peaks = np.asarray(info.get("ECG_R_Peaks", []), dtype=int)
    except Exception:
        return np.array([], dtype=int)
    peaks = peaks[(peaks >= 0) & (peaks < len(raw))]
    if len(peaks) <= 1:
        return peaks
    # Defensive de-duplication; NK2 should already enforce refractory period.
    keep = [int(peaks[0])]
    min_sep = int(0.30 * fs)
    clean_z = robust_z(clean)
    for p in peaks[1:]:
        if p - keep[-1] >= min_sep:
            keep.append(int(p))
        elif abs(clean_z[p]) > abs(clean_z[keep[-1]]):
            keep[-1] = int(p)
    return np.array(keep, dtype=int)


def _ppg_peak_options(ppg: np.ndarray, fs: float = FS) -> list[tuple[np.ndarray, np.ndarray, dict, float]]:
    """Return prominence-based PPG peak options for both polarities."""
    ybase = bandpass(ppg, 0.5, 8.0, fs, order=3)
    options = []
    for sign in (1.0, -1.0):
        y = robust_z(sign * ybase)
        prom = max(0.45, float(np.nanpercentile(np.abs(y), 75)) * 0.35)
        peaks, props = signal.find_peaks(
            y,
            distance=int(0.35 * fs),
            prominence=prom,
            width=(int(0.04 * fs), int(0.80 * fs)),
        )
        prominences = props.get("prominences", np.array([], dtype=float))
        base_score = len(peaks) + 0.25 * float(np.nanmedian(prominences)) if len(peaks) else -1e9
        options.append((peaks.astype(int), y, props, base_score))
    return options


def detect_ppg_peaks(ppg: np.ndarray, fs: float = FS, ecg_peaks: np.ndarray | None = None) -> np.ndarray:
    """Detect PPG peaks using PPG evidence only.

    ``ecg_peaks`` remains accepted solely for backwards-compatible callers; it
    is deliberately ignored. ECG must not select PPG orientation.
    """
    options = _ppg_peak_options(ppg, fs)
    return max(options, key=lambda x: x[3])[0]

def match_ppg_to_ecg(ecg_peaks: np.ndarray, ppg_peaks: np.ndarray, fs: float = FS) -> np.ndarray:
    """Pair each PPG systolic peak to the preceding ECG R peak with plausible PTT."""
    if len(ecg_peaks) == 0 or len(ppg_peaks) == 0:
        return np.empty((0, 2), dtype=int)
    pairs = []
    j = 0
    for pp in ppg_peaks:
        while j + 1 < len(ecg_peaks) and ecg_peaks[j + 1] < pp:
            j += 1
        dt = (pp - ecg_peaks[j]) / fs
        # Systolic PPG peaks are later than tangent feet, so allow a wider delay.
        if 0.10 <= dt <= 0.55:
            pairs.append((ecg_peaks[j], pp))
    # Drop duplicate ECG matches, keeping the earliest matching PPG peak.
    out = []
    seen = set()
    for ep, pp in pairs:
        if ep not in seen:
            out.append((ep, pp))
            seen.add(ep)
    return np.array(out, dtype=int)


def qc_window(caseid: int, start: int, seg: np.ndarray, fs: float = FS) -> tuple[WindowQC, np.ndarray, np.ndarray, np.ndarray] | None:
    ecg = seg[:, 0]
    ppg = seg[:, 1]
    finite_ecg = float(np.isfinite(ecg).mean())
    finite_ppg = float(np.isfinite(ppg).mean())
    if finite_ecg < 0.98 or finite_ppg < 0.98:
        return None
    if np.nanstd(ecg) < 1e-6 or np.nanstd(ppg) < 1e-6:
        return None
    ecg_peaks = detect_ecg_r(ecg, fs)
    ppg_peaks = detect_ppg_peaks(ppg, fs, ecg_peaks=ecg_peaks)
    dur = len(seg) / fs
    if len(ecg_peaks) < dur * 0.6 or len(ppg_peaks) < dur * 0.6:
        return None
    hr_ecg = 60.0 * len(ecg_peaks) / dur
    hr_ppg = 60.0 * len(ppg_peaks) / dur
    if not (35 <= hr_ecg <= 140 and 35 <= hr_ppg <= 140):
        return None
    pairs = match_ppg_to_ecg(ecg_peaks, ppg_peaks, fs)
    if len(pairs) < min(len(ecg_peaks), len(ppg_peaks)) * 0.80:
        return None
    delays_ms = (pairs[:, 1] - pairs[:, 0]) / fs * 1000.0
    med = float(np.nanmedian(delays_ms))
    if not (120.0 <= med <= 500.0):
        return None
    mad = float(np.nanmedian(np.abs(delays_ms - med)))
    rmse = float(np.sqrt(np.nanmean((delays_ms - med) ** 2)))
    # Conservative clean-window score: high coverage, low delay scatter, plausible match count.
    score = float(len(pairs) - 2.0 * rmse - 5.0 * mad - abs(hr_ecg - hr_ppg))
    qc = WindowQC(
        caseid=caseid,
        start_s=start / fs,
        duration_s=dur,
        finite_frac_ecg=finite_ecg,
        finite_frac_ppg=finite_ppg,
        ecg_std=float(np.nanstd(ecg)),
        ppg_std=float(np.nanstd(ppg)),
        n_ecg_peaks=int(len(ecg_peaks)),
        n_ppg_peaks=int(len(ppg_peaks)),
        hr_ecg_bpm=float(hr_ecg),
        hr_ppg_bpm=float(hr_ppg),
        matched_beats=int(len(pairs)),
        median_delay_ms=med,
        mad_delay_ms=mad,
        rmse_delay_to_median_ms=rmse,
        score=score,
    )
    return qc, ecg_peaks, ppg_peaks, pairs


def save_segment(outdir: Path, caseid: int, start: int, seg: np.ndarray, qc: WindowQC, ecg_peaks: np.ndarray, ppg_peaks: np.ndarray, pairs: np.ndarray) -> None:
    stem = f"case{caseid:04d}_start{int(qc.start_s):06d}_dur{int(qc.duration_s):04d}"
    npz_path = outdir / f"{stem}.npz"
    t = np.arange(len(seg)) / FS
    np.savez_compressed(
        npz_path,
        fs=FS,
        t=t,
        ecg=seg[:, 0].astype(np.float32),
        ppg=seg[:, 1].astype(np.float32),
        ecg_r_idx=ecg_peaks.astype(np.int32),
        ppg_peak_idx=ppg_peaks.astype(np.int32),
        # Backward-compatible alias for older plotting/analysis scripts.
        ppg_foot_idx=ppg_peaks.astype(np.int32),
        matched_pairs_idx=pairs.astype(np.int32),
        track_names=np.array(TRACKS),
        caseid=caseid,
        start_s=qc.start_s,
    )
    meta_path = outdir / f"{stem}.json"
    meta = asdict(qc)
    meta["npz"] = str(npz_path)
    meta["tracks"] = TRACKS
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cases", type=int, default=12)
    ap.add_argument("--segments", type=int, default=5)
    ap.add_argument("--duration-s", type=float, default=300.0)
    ap.add_argument("--stride-s", type=float, default=300.0)
    ap.add_argument("--outdir", type=Path, default=Path("data/raw/vitaldb_pilot"))
    ap.add_argument("--exclude-cases", type=str, default="", help="Comma-separated VitalDB case IDs to skip")
    ap.add_argument("--allow-multiple-per-case", action="store_true", help="Allow top segments to include repeated case IDs")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    meta_dir = Path("data/metadata")
    meta_dir.mkdir(parents=True, exist_ok=True)

    print("Finding VitalDB cases with", TRACKS)
    cases = vitaldb.find_cases(TRACKS)
    cases = list(map(int, cases))
    exclude_cases = {int(x) for x in args.exclude_cases.split(",") if x.strip()}
    if exclude_cases:
        cases = [c for c in cases if c not in exclude_cases]
    (meta_dir / "vitaldb_cases_with_snuadc_ecgii_pleth.json").write_text(json.dumps(cases), encoding="utf-8")
    print(f"Found {len(cases)} cases; screening first {args.max_cases}")

    all_qc: list[dict] = []
    selected: list[tuple[float, int, int, np.ndarray, WindowQC, np.ndarray, np.ndarray, np.ndarray]] = []
    best_by_case: dict[int, tuple[float, int, int, np.ndarray, WindowQC, np.ndarray, np.ndarray, np.ndarray]] = {}
    win_n = int(round(args.duration_s * FS))
    stride_n = int(round(args.stride_s * FS))

    for caseid in cases[: args.max_cases]:
        print(f"Loading case {caseid} ...", flush=True)
        try:
            arr = vitaldb.load_case(caseid, TRACKS, interval=1 / FS)
        except Exception as e:
            print(f"  load failed: {e}")
            continue
        if arr is None or arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < win_n:
            print(f"  unusable shape: {None if arr is None else arr.shape}")
            continue
        print(f"  shape={arr.shape}, duration={arr.shape[0]/FS/60:.1f} min")
        # Screen up to first 60 minutes to keep pilot quick and avoid very long loops.
        max_start = min(arr.shape[0] - win_n, int(3600 * FS))
        for start in range(0, max_start + 1, stride_n):
            seg = arr[start : start + win_n, :]
            try:
                result = qc_window(caseid, start, seg)
            except Exception as e:
                print(f"    window {start/FS:.0f}s QC error: {e}")
                continue
            if result is None:
                continue
            qc, ecg_peaks, ppg_feet, pairs = result
            all_qc.append(asdict(qc))
            print(
                f"    good window start={qc.start_s:.0f}s matched={qc.matched_beats} "
                f"delay={qc.median_delay_ms:.1f}±MAD{qc.mad_delay_ms:.1f}ms score={qc.score:.1f}"
            )
            item = (qc.score, caseid, start, seg.copy(), qc, ecg_peaks, ppg_feet, pairs)
            if args.allow_multiple_per_case:
                selected.append(item)
                selected = sorted(selected, key=lambda x: x[0], reverse=True)[: args.segments]
            else:
                if caseid not in best_by_case or qc.score > best_by_case[caseid][0]:
                    best_by_case[caseid] = item

    qc_df = pd.DataFrame(all_qc).sort_values("score", ascending=False) if all_qc else pd.DataFrame()
    qc_csv = meta_dir / "vitaldb_pilot_window_qc.csv"
    qc_df.to_csv(qc_csv, index=False)

    if not args.allow_multiple_per_case:
        selected = sorted(best_by_case.values(), key=lambda x: x[0], reverse=True)[: args.segments]

    print(f"Saving top {len(selected)} pilot segments to {args.outdir}")
    for _, caseid, start, seg, qc, ecg_peaks, ppg_feet, pairs in selected:
        save_segment(args.outdir, caseid, start, seg, qc, ecg_peaks, ppg_feet, pairs)

    summary = {
        "tracks": TRACKS,
        "fs": FS,
        "cases_available_after_exclusions": len(cases),
        "excluded_cases": sorted(exclude_cases),
        "cases_screened": min(args.max_cases, len(cases)),
        "qc_windows_found": len(all_qc),
        "segments_saved": len(selected),
        "allow_multiple_per_case": bool(args.allow_multiple_per_case),
        "qc_csv": str(qc_csv),
        "outdir": str(args.outdir),
    }
    (meta_dir / "vitaldb_pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
