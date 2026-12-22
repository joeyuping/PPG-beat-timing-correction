#!/usr/bin/env python3
"""Gather one random interior VitalDB ECG/PPG segment per case.

Selection rule for this experiment is intentionally relaxed:
- choose one random 300 s segment per case
- exclude the first and last edge region (default 300 s / 5 min)
- do not require strict QC for segment selection

For downstream analysis, the script still runs the current ECG/PPG detectors and
retains the plausible one-to-one ECG->PPG matched beat sequence. Files with too
few retained matched beats are reported in metadata and omitted from the
analysis-ready output directory.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import vitaldb

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from gather_vitaldb_pilot import FS, TRACKS, detect_ecg_r, detect_ppg_peaks, match_ppg_to_ecg, save_segment  # noqa: E402
from ppg_dominant_regular_path import select_dominant_regular_peaks  # noqa: E402
from beat_source_matching import match_by_source_order  # noqa: E402


@dataclass
class RandomInteriorAttempt:
    caseid: int
    case_duration_s: float
    eligible: bool
    start_s: float | None
    duration_s: float
    finite_frac_ecg: float | None
    finite_frac_ppg: float | None
    ecg_std: float | None
    ppg_std: float | None
    n_ecg_detected: int | None
    n_ppg_detected: int | None
    matched_beats: int | None
    retained_ecg_to_detected_ratio: float | None
    retained_ppg_to_detected_ratio: float | None
    median_delay_ms: float | None
    mad_delay_ms: float | None
    saved_analysis_ready: bool
    failure_reason: str | None


@dataclass
class SaveQC:
    caseid: int
    start_s: float
    duration_s: float


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cases", type=int, default=7000)
    ap.add_argument("--duration-s", type=float, default=300.0)
    ap.add_argument("--exclude-edge-s", type=float, default=300.0)
    ap.add_argument("--random-seed", type=int, default=42)
    ap.add_argument("--min-matched-beats", type=int, default=20)
    ap.add_argument("--min-retained-ratio", type=float, default=0.80, help="Minimum retained matched-beat ratio vs detected ECG and detected PPG beats for a segment to be considered reasonable")
    ap.add_argument("--min-finite-frac", type=float, default=0.95, help="Minimum finite-sample fraction required in both ECG and PPG")
    ap.add_argument("--min-ecg-std", type=float, default=1e-4, help="Minimum ECG std to reject near-flat/no-signal segments")
    ap.add_argument("--min-ppg-std", type=float, default=1e-4, help="Minimum PPG std to reject near-flat/no-signal segments")
    ap.add_argument("--outdir", type=Path, required=True, help="Analysis-ready output dir containing retained exact matched beat sequences")
    ap.add_argument("--metadata-prefix", type=str, required=True)
    ap.add_argument("--ppg-peak-finder", choices=["legacy", "drpp"], default="legacy", help="PPG-only peak extractor: legacy prominence picker or Dominant-Regular Peak Path (DRPP).")
    ap.add_argument("--exclude-cases", type=str, default="")
    ap.add_argument("--case-list-file", type=Path, default=None, help="Optional newline-delimited list of case IDs to use instead of all matching VitalDB cases")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    meta_dir = ROOT / "data" / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    print("Finding VitalDB cases with", TRACKS)
    if args.case_list_file is not None:
        cases = [int(line.strip()) for line in args.case_list_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        cases = list(map(int, vitaldb.find_cases(TRACKS)))
    exclude_cases = {int(x) for x in args.exclude_cases.split(",") if x.strip()}
    if exclude_cases:
        cases = [c for c in cases if c not in exclude_cases]
    cases = cases[: min(args.max_cases, len(cases))]
    print(f"Found {len(cases)} cases after exclusions")

    win_n = int(round(args.duration_s * FS))
    edge_n = int(round(args.exclude_edge_s * FS))

    attempts: list[dict] = []
    saved = 0

    for idx, caseid in enumerate(cases, 1):
        print(f"[{idx}/{len(cases)}] Loading case {caseid} ...", flush=True)
        try:
            arr = vitaldb.load_case(caseid, TRACKS, interval=1 / FS)
        except Exception as e:
            attempts.append(asdict(RandomInteriorAttempt(
                caseid=caseid,
                case_duration_s=np.nan,
                eligible=False,
                start_s=None,
                duration_s=args.duration_s,
                finite_frac_ecg=None,
                finite_frac_ppg=None,
                ecg_std=None,
                ppg_std=None,
                n_ecg_detected=None,
                n_ppg_detected=None,
                matched_beats=None,
                retained_ecg_to_detected_ratio=None,
                retained_ppg_to_detected_ratio=None,
                median_delay_ms=None,
                mad_delay_ms=None,
                saved_analysis_ready=False,
                failure_reason=f"load_failed:{type(e).__name__}",
            )))
            print(f"  load failed: {e}")
            continue

        if arr is None or arr.ndim != 2 or arr.shape[1] != 2:
            attempts.append(asdict(RandomInteriorAttempt(
                caseid=caseid,
                case_duration_s=np.nan if arr is None else arr.shape[0] / FS,
                eligible=False,
                start_s=None,
                duration_s=args.duration_s,
                finite_frac_ecg=None,
                finite_frac_ppg=None,
                ecg_std=None,
                ppg_std=None,
                n_ecg_detected=None,
                n_ppg_detected=None,
                matched_beats=None,
                retained_ecg_to_detected_ratio=None,
                retained_ppg_to_detected_ratio=None,
                median_delay_ms=None,
                mad_delay_ms=None,
                saved_analysis_ready=False,
                failure_reason="unusable_shape",
            )))
            print(f"  unusable shape: {None if arr is None else arr.shape}")
            continue

        n = arr.shape[0]
        case_duration_s = n / FS
        min_start = edge_n
        max_start = n - win_n - edge_n
        if max_start < min_start:
            attempts.append(asdict(RandomInteriorAttempt(
                caseid=caseid,
                case_duration_s=case_duration_s,
                eligible=False,
                start_s=None,
                duration_s=args.duration_s,
                finite_frac_ecg=None,
                finite_frac_ppg=None,
                ecg_std=None,
                ppg_std=None,
                n_ecg_detected=None,
                n_ppg_detected=None,
                matched_beats=None,
                retained_ecg_to_detected_ratio=None,
                retained_ppg_to_detected_ratio=None,
                median_delay_ms=None,
                mad_delay_ms=None,
                saved_analysis_ready=False,
                failure_reason="too_short_for_edge_exclusion",
            )))
            print("  too short for interior segment")
            continue

        case_rng = np.random.default_rng(np.random.SeedSequence([args.random_seed, int(caseid)]))
        start = int(case_rng.integers(min_start, max_start + 1))
        seg = arr[start : start + win_n, :]
        ecg = seg[:, 0]
        ppg = seg[:, 1]
        finite_frac_ecg = float(np.isfinite(ecg).mean())
        finite_frac_ppg = float(np.isfinite(ppg).mean())
        ecg_std = float(np.nanstd(ecg))
        ppg_std = float(np.nanstd(ppg))

        if (
            finite_frac_ecg < args.min_finite_frac
            or finite_frac_ppg < args.min_finite_frac
            or not np.isfinite(ecg_std)
            or not np.isfinite(ppg_std)
            or ecg_std < args.min_ecg_std
            or ppg_std < args.min_ppg_std
        ):
            reason_parts = []
            if finite_frac_ecg < args.min_finite_frac or finite_frac_ppg < args.min_finite_frac:
                reason_parts.append("low_finite_fraction")
            if (not np.isfinite(ecg_std)) or ecg_std < args.min_ecg_std:
                reason_parts.append("ecg_flat_or_invalid")
            if (not np.isfinite(ppg_std)) or ppg_std < args.min_ppg_std:
                reason_parts.append("ppg_flat_or_invalid")
            failure_reason = "+".join(reason_parts) if reason_parts else "precheck_failed"
            attempts.append(asdict(RandomInteriorAttempt(
                caseid=caseid,
                case_duration_s=case_duration_s,
                eligible=True,
                start_s=start / FS,
                duration_s=args.duration_s,
                finite_frac_ecg=finite_frac_ecg,
                finite_frac_ppg=finite_frac_ppg,
                ecg_std=ecg_std,
                ppg_std=ppg_std,
                n_ecg_detected=None,
                n_ppg_detected=None,
                matched_beats=None,
                retained_ecg_to_detected_ratio=None,
                retained_ppg_to_detected_ratio=None,
                median_delay_ms=None,
                mad_delay_ms=None,
                saved_analysis_ready=False,
                failure_reason=failure_reason,
            )))
            print(
                f"  rejected before detection start={start/FS:.1f}s finite=({finite_frac_ecg:.3f},{finite_frac_ppg:.3f}) "
                f"std=({ecg_std:.6f},{ppg_std:.6f}) reason={failure_reason}"
            )
            continue

        try:
            ecg_detected = detect_ecg_r(ecg, FS)
            if args.ppg_peak_finder == "drpp":
                ppg_detected, _drpp_score, _drpp_audit = select_dominant_regular_peaks(ppg, FS)
            else:
                # ECG argument is retained only for API compatibility; the legacy
                # detector now ignores it for PPG polarity selection.
                ppg_detected = detect_ppg_peaks(ppg, FS, ecg_peaks=ecg_detected)
            pairs = (match_by_source_order(ecg_detected, ppg_detected, FS) if args.ppg_peak_finder == "drpp" else match_ppg_to_ecg(ecg_detected, ppg_detected, FS))
        except Exception as e:
            attempts.append(asdict(RandomInteriorAttempt(
                caseid=caseid,
                case_duration_s=case_duration_s,
                eligible=True,
                start_s=start / FS,
                duration_s=args.duration_s,
                finite_frac_ecg=finite_frac_ecg,
                finite_frac_ppg=finite_frac_ppg,
                ecg_std=ecg_std,
                ppg_std=ppg_std,
                n_ecg_detected=None,
                n_ppg_detected=None,
                matched_beats=None,
                retained_ecg_to_detected_ratio=None,
                retained_ppg_to_detected_ratio=None,
                median_delay_ms=None,
                mad_delay_ms=None,
                saved_analysis_ready=False,
                failure_reason=f"detect_failed:{type(e).__name__}",
            )))
            print(f"  detect failed: {e}")
            continue

        retained_ecg = pairs[:, 0].astype(int) if len(pairs) else np.array([], dtype=int)
        retained_ppg = pairs[:, 1].astype(int) if len(pairs) else np.array([], dtype=int)
        delays_ms = (retained_ppg - retained_ecg) / FS * 1000.0 if len(pairs) else np.array([], dtype=float)
        median_delay_ms = float(np.nanmedian(delays_ms)) if len(delays_ms) else np.nan
        mad_delay_ms = float(np.nanmedian(np.abs(delays_ms - median_delay_ms))) if len(delays_ms) else np.nan
        retained_ecg_ratio = float(len(retained_ecg) / len(ecg_detected)) if len(ecg_detected) else np.nan
        retained_ppg_ratio = float(len(retained_ppg) / len(ppg_detected)) if len(ppg_detected) else np.nan
        retained_min_ratio = min(retained_ecg_ratio, retained_ppg_ratio) if np.isfinite(retained_ecg_ratio) and np.isfinite(retained_ppg_ratio) else np.nan
        ok = (
            len(retained_ecg) >= args.min_matched_beats
            and np.isfinite(retained_min_ratio)
            and retained_min_ratio >= args.min_retained_ratio
        )

        if ok:
            qc = SaveQC(
                caseid=caseid,
                start_s=start / FS,
                duration_s=args.duration_s,
            )
            save_segment(
                args.outdir,
                caseid,
                start,
                seg,
                qc,
                retained_ecg,
                retained_ppg,
                np.column_stack([retained_ecg, retained_ppg]).astype(int),
            )
            saved += 1
            print(
                f"  saved start={start/FS:.1f}s matched={len(retained_ecg)} "
                f"ecg={len(ecg_detected)} ppg={len(ppg_detected)} delay={median_delay_ms:.1f}±MAD{mad_delay_ms:.1f}ms"
            )
        else:
            if len(retained_ecg) < args.min_matched_beats:
                fail_reason = "too_few_matched_beats"
            elif not np.isfinite(retained_min_ratio):
                fail_reason = "invalid_retained_ratio"
            else:
                fail_reason = "retained_ratio_below_threshold"
            print(
                f"  not analysis-ready start={start/FS:.1f}s matched={len(retained_ecg)} "
                f"ecg={len(ecg_detected)} ppg={len(ppg_detected)} "
                f"retained=({retained_ecg_ratio:.3f},{retained_ppg_ratio:.3f}) reason={fail_reason}"
            )

        attempts.append(asdict(RandomInteriorAttempt(
            caseid=caseid,
            case_duration_s=case_duration_s,
            eligible=True,
            start_s=start / FS,
            duration_s=args.duration_s,
            finite_frac_ecg=finite_frac_ecg,
            finite_frac_ppg=finite_frac_ppg,
            ecg_std=ecg_std,
            ppg_std=ppg_std,
            n_ecg_detected=int(len(ecg_detected)),
            n_ppg_detected=int(len(ppg_detected)),
            matched_beats=int(len(retained_ecg)),
            retained_ecg_to_detected_ratio=retained_ecg_ratio,
            retained_ppg_to_detected_ratio=retained_ppg_ratio,
            median_delay_ms=median_delay_ms,
            mad_delay_ms=mad_delay_ms,
            saved_analysis_ready=bool(ok),
            failure_reason=None if ok else fail_reason,
        )))

    attempts_df = pd.DataFrame(attempts)
    attempts_csv = meta_dir / f"{args.metadata_prefix}_attempts.csv"
    attempts_df.to_csv(attempts_csv, index=False)
    saved_df = attempts_df[attempts_df["saved_analysis_ready"] == True].copy()  # noqa: E712
    failure_counts = (
        attempts_df["failure_reason"].fillna("saved").value_counts().to_dict()
        if not attempts_df.empty else {}
    )
    saved_matched = saved_df["matched_beats"].dropna() if "matched_beats" in saved_df else pd.Series(dtype=float)
    saved_min_ratio = (
        saved_df[["retained_ecg_to_detected_ratio", "retained_ppg_to_detected_ratio"]].min(axis=1).dropna()
        if not saved_df.empty else pd.Series(dtype=float)
    )
    summary = {
        "tracks": TRACKS,
        "ppg_peak_finder": args.ppg_peak_finder,
        "fs": FS,
        "cases_available_after_exclusions": len(cases),
        "excluded_cases": sorted(exclude_cases),
        "cases_attempted": len(cases),
        "duration_s": args.duration_s,
        "exclude_edge_s": args.exclude_edge_s,
        "random_seed": args.random_seed,
        "min_matched_beats_for_analysis_ready": args.min_matched_beats,
        "min_retained_ratio_for_analysis_ready": args.min_retained_ratio,
        "min_finite_frac": args.min_finite_frac,
        "min_ecg_std": args.min_ecg_std,
        "min_ppg_std": args.min_ppg_std,
        "analysis_ready_segments_saved": saved,
        "analysis_ready_fraction": (float(saved) / len(cases)) if cases else None,
        "failure_reason_counts": failure_counts,
        "saved_matched_beats_median": float(saved_matched.median()) if len(saved_matched) else None,
        "saved_matched_beats_p05": float(saved_matched.quantile(0.05)) if len(saved_matched) else None,
        "saved_matched_beats_p25": float(saved_matched.quantile(0.25)) if len(saved_matched) else None,
        "saved_matched_beats_p75": float(saved_matched.quantile(0.75)) if len(saved_matched) else None,
        "saved_min_retained_ratio_median": float(saved_min_ratio.median()) if len(saved_min_ratio) else None,
        "saved_min_retained_ratio_p05": float(saved_min_ratio.quantile(0.05)) if len(saved_min_ratio) else None,
        "attempts_csv": str(attempts_csv),
        "outdir": str(args.outdir),
        "selection_rule": "one random segment per case; not from first or last 5 minutes; no strict QC required for selection; ignore unreasonable/noisy segments via minimal non-degenerate signal checks and matched-beat coverage threshold",
    }
    summary_path = meta_dir / f"{args.metadata_prefix}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
