"""Build the strict-clean ECG/PPG training cohort from VitalDB.

For each VitalDB case with ``SNUADC/ECG_II`` and ``SNUADC/PLETH`` (500 Hz),
non-overlapping 300 s windows are screened and the best-scoring window that
passes every strict QC rule is kept (one window per case):

- ECG and PPG >= 99.5% finite, non-flat; HR 35-140 bpm on both signals
- ECG R peaks (NeuroKit2) and PPG systolic peaks (prominence detector) match
  exactly one-to-one; at most two unmatched detections per signal, and only at
  the segment boundaries. VitalDB PLETH is sometimes inverted, so the PPG
  polarity is chosen with the ECG (:func:`select_ppg_polarity_with_ecg`); this
  is label construction only - inference never uses ECG.
- ECG IBI artifact cleaner removes 0 intervals; max adjacent ECG IBI jump <= 180 ms
- median ECG->PPG peak delay 120-500 ms; delay MAD <= 25 ms; p95 |delay - median| <= 90 ms
- PPG IBI artifact cleaner removes <= 3% of intervals
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .detection import detect_ecg_r, exact_match_ppg_to_ecg, match_ppg_to_ecg, ppg_peak_candidates
from .ibi import clean_ibi_nan

FS = 500.0
TRACKS = ["SNUADC/ECG_II", "SNUADC/PLETH"]
# Cases with unusable PPG found during the original screening.
DEFAULT_EXCLUDED_CASES = (20, 38, 102, 136)


@dataclass
class StrictWindowQC:
    caseid: int
    start_s: float
    duration_s: float
    n_beats: int
    hr_ecg_bpm: float
    hr_ppg_bpm: float
    ppg_polarity: str
    median_delay_ms: float
    mad_delay_ms: float
    p95_abs_delay_dev_ms: float
    ecg_ibi_max_abs_diff_ms: float
    ppg_ibi_removed_pct: float
    score: float


def select_ppg_polarity_with_ecg(ppg: np.ndarray, ecg_peaks: np.ndarray, fs: float = FS):
    """Pick the PPG peak train (as-recorded or inverted) that best matches the ECG.

    score = n_matched - 3 * MAD(delay) + 0.05 * detector_score, with a large
    penalty if the median ECG->PPG delay is outside 120-450 ms. This is the rule
    that produced the shipped cohort. Returns ``(ppg_peaks, polarity)``.
    """
    best = (np.array([], dtype=int), "as_recorded", -1e18)
    for peaks, polarity, det_score in ppg_peak_candidates(ppg, fs):
        pairs = match_ppg_to_ecg(ecg_peaks, peaks, fs)
        if len(pairs) == 0:
            score = det_score - 1e6
        else:
            delays_ms = (pairs[:, 1] - pairs[:, 0]) / fs * 1000.0
            med = float(np.nanmedian(delays_ms))
            mad = float(np.nanmedian(np.abs(delays_ms - med)))
            penalty = 0.0 if 120.0 <= med <= 450.0 else 1000.0 + abs(med - 280.0)
            score = len(pairs) - 3.0 * mad - penalty + 0.05 * det_score
        if score > best[2]:
            best = (peaks, polarity, score)
    return best[0], best[1]


def qc_window_strict(caseid: int, start_idx: int, ecg: np.ndarray, ppg: np.ndarray, fs: float = FS):
    """Apply the strict QC to one window.

    Returns ``(qc, ecg_r_idx, ppg_peak_idx)`` with equal-length, one-to-one
    matched peak arrays, or ``None`` if the window is rejected.
    """
    if np.isfinite(ecg).mean() < 0.995 or np.isfinite(ppg).mean() < 0.995:
        return None
    if np.nanstd(ecg) < 1e-6 or np.nanstd(ppg) < 1e-6:
        return None
    dur = len(ecg) / fs
    ecg_peaks = detect_ecg_r(ecg, fs)
    if len(ecg_peaks) < dur * 0.6:
        return None
    ppg_peaks, polarity = select_ppg_polarity_with_ecg(ppg, ecg_peaks, fs)
    return _strict_match_qc(caseid, start_idx, dur, ecg_peaks, ppg_peaks, polarity, fs)


def _strict_match_qc(caseid, start_idx, dur, ecg_peaks, ppg_peaks, polarity, fs):
    hr_ecg = 60.0 * len(ecg_peaks) / dur
    hr_ppg = 60.0 * len(ppg_peaks) / dur
    if not (35 <= hr_ecg <= 140 and 35 <= hr_ppg <= 140):
        return None
    pairs = exact_match_ppg_to_ecg(ecg_peaks, ppg_peaks, fs)
    if len(pairs) == 0:
        return None
    ecg_peaks, ppg_peaks = pairs[:, 0].astype(int), pairs[:, 1].astype(int)

    ecg_ibi = np.diff(ecg_peaks / fs) * 1000.0
    _, ecg_keep = clean_ibi_nan(ecg_ibi)
    max_jump = float(np.max(np.abs(np.diff(ecg_ibi))))
    if (~ecg_keep).sum() > 0 or max_jump > 180.0:
        return None

    delays_ms = (ppg_peaks - ecg_peaks) / fs * 1000.0
    med = float(np.median(delays_ms))
    if not (120.0 <= med <= 500.0):
        return None
    dev = np.abs(delays_ms - med)
    mad = float(np.median(dev))
    p95 = float(np.percentile(dev, 95))
    if mad > 25.0 or p95 > 90.0:
        return None

    _, ppg_keep = clean_ibi_nan(np.diff(ppg_peaks / fs) * 1000.0)
    ppg_removed_pct = float((~ppg_keep).sum() / len(ppg_keep) * 100.0)
    if ppg_removed_pct > 3.0:
        return None

    score = float(len(pairs) - 4.0 * mad - 1.5 * p95 - abs(hr_ecg - hr_ppg))
    qc = StrictWindowQC(
        caseid=int(caseid), start_s=start_idx / fs, duration_s=dur, n_beats=int(len(pairs)),
        hr_ecg_bpm=hr_ecg, hr_ppg_bpm=hr_ppg, ppg_polarity=polarity, median_delay_ms=med,
        mad_delay_ms=mad, p95_abs_delay_dev_ms=p95, ecg_ibi_max_abs_diff_ms=max_jump,
        ppg_ibi_removed_pct=ppg_removed_pct, score=score,
    )
    return qc, ecg_peaks, ppg_peaks


def segment_name(caseid: int, start_s: float, duration_s: float) -> str:
    return f"case{caseid:04d}_start{int(start_s):06d}_dur{int(duration_s):04d}"


def save_segment(outdir: Path, ecg: np.ndarray, ppg: np.ndarray, ecg_r_idx: np.ndarray,
                 ppg_peak_idx: np.ndarray, caseid: int, start_s: float, fs: float = FS) -> Path:
    """Write one segment in the compact ``.npz`` format read by :func:`ppg2ecg.dataset.load_segment`."""
    path = Path(outdir) / f"{segment_name(caseid, start_s, len(ecg) / fs)}.npz"
    np.savez_compressed(
        path, fs=float(fs), ecg=np.asarray(ecg, np.float32), ppg=np.asarray(ppg, np.float32),
        ecg_r_idx=np.asarray(ecg_r_idx, np.int32), ppg_peak_idx=np.asarray(ppg_peak_idx, np.int32),
        caseid=int(caseid), start_s=float(start_s),
    )
    return path


def gather_strict_cohort(outdir: Path, max_cases: int | None = None, max_segments: int | None = None,
                         duration_s: float = 300.0, scan_first_s: float = 3600.0,
                         excluded_cases=DEFAULT_EXCLUDED_CASES, caseids=None, verbose: bool = True) -> pd.DataFrame:
    """Download VitalDB cases and save one strict-QC window per case.

    Screens non-overlapping ``duration_s`` windows within the first
    ``scan_first_s`` seconds of each case. Writes ``<outdir>/*.npz`` plus
    ``segments.csv`` (QC of saved segments) and ``gather_summary.json``.
    """
    import vitaldb  # optional dependency: pip install "ppg2ecg[vitaldb]"

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if caseids is None:
        caseids = [int(c) for c in vitaldb.find_cases(TRACKS)]
        caseids = [c for c in caseids if c not in set(excluded_cases)]
    caseids = list(caseids)[:max_cases] if max_cases else list(caseids)
    win = int(round(duration_s * FS))
    scan = int(round(scan_first_s * FS)) if scan_first_s > 0 else None
    saved = []
    for k, caseid in enumerate(caseids, 1):
        if max_segments and len(saved) >= max_segments:
            break
        try:
            arr = vitaldb.load_case(caseid, TRACKS, interval=1 / FS)
        except Exception as e:  # network / missing track
            if verbose:
                print(f"[{k}/{len(caseids)}] case {caseid}: load failed ({e})")
            continue
        if arr is None or arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < win:
            continue
        max_start = arr.shape[0] - win if scan is None else min(arr.shape[0] - win, scan)
        best = None
        for start in range(0, max_start + 1, win):
            seg = arr[start : start + win]
            try:
                res = qc_window_strict(caseid, start, seg[:, 0], seg[:, 1])
            except Exception:
                continue
            if res is not None and (best is None or res[0].score > best[0].score):
                best = (*res, seg)
        if best is None:
            if verbose:
                print(f"[{k}/{len(caseids)}] case {caseid}: no strict window")
            continue
        qc, e_idx, p_idx, seg = best
        path = save_segment(outdir, seg[:, 0], seg[:, 1], e_idx, p_idx, caseid, qc.start_s)
        saved.append({"segment": path.stem, **asdict(qc)})
        if verbose:
            print(f"[{k}/{len(caseids)}] case {caseid}: saved {path.name} ({qc.n_beats} beats, "
                  f"delay {qc.median_delay_ms:.0f}+/-{qc.mad_delay_ms:.1f} ms)")
    table = pd.DataFrame(saved)
    table.to_csv(outdir / "segments.csv", index=False)
    summary = {"tracks": TRACKS, "fs": FS, "cases_screened": len(caseids), "segments_saved": len(saved),
               "duration_s": duration_s, "scan_first_s": scan_first_s, "excluded_cases": list(excluded_cases)}
    (outdir / "gather_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return table
