"""Load matched ECG/PPG segments and build the supervised per-beat table.

Learning target per beat ``i`` (ECG R peak and PPG systolic peak matched 1:1):

    delay_ms[i]     = (ppg_time[i] - ecg_time[i]) * 1000
    deviation_ms[i] = delay_ms[i] - median(delay_ms)        # per segment

The constant delay (pulse arrival time) is irrelevant for IBI/HRV, so only the
beat-to-beat *dynamic* deviation is learned. Correcting PPG beat times by the
predicted deviation makes PPG IBIs ECG-like.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .features import ibi_context_features


SUBJECT_MAP = Path(__file__).resolve().parents[2] / "data" / "vitaldb_case_subject.csv"
_subjects: dict[int, int] | None = None


def subject_of(caseid: int | None) -> str:
    """VitalDB subject (patient) id for a case id. One patient can have several cases (surgeries), so
    cross-validation must group by subject, not case. Falls back to the case id if unknown."""
    global _subjects
    if caseid is None:
        return "unknown"
    if _subjects is None:
        _subjects = (dict(pd.read_csv(SUBJECT_MAP)[["caseid", "subjectid"]].values) if SUBJECT_MAP.exists() else {})
    sid = _subjects.get(int(caseid))
    return f"subject{int(sid)}" if sid is not None else f"case{int(caseid)}"


@dataclass
class Segment:
    name: str
    fs: float
    ecg_r_idx: np.ndarray
    ppg_peak_idx: np.ndarray
    ecg: np.ndarray | None = None
    ppg: np.ndarray | None = None
    caseid: int | None = None

    @property
    def subject(self) -> str:
        return subject_of(self.caseid)

    @property
    def ecg_times_s(self) -> np.ndarray:
        return self.ecg_r_idx / self.fs

    @property
    def ppg_times_s(self) -> np.ndarray:
        return self.ppg_peak_idx / self.fs


def load_segment(path: str | Path, load_waveforms: bool = False) -> Segment:
    """Read a segment ``.npz`` with ``fs``, ``ecg_r_idx`` and ``ppg_peak_idx`` (1:1 matched)."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        ecg_idx = np.asarray(z["ecg_r_idx"], dtype=int)
        ppg_idx = np.asarray(z["ppg_peak_idx"], dtype=int)
        if len(ecg_idx) != len(ppg_idx):
            raise ValueError(f"{path.name}: ECG/PPG peak arrays must be matched 1:1")
        return Segment(
            name=path.stem, fs=float(z["fs"]), ecg_r_idx=ecg_idx, ppg_peak_idx=ppg_idx,
            ecg=np.asarray(z["ecg"], float) if load_waveforms else None,
            ppg=np.asarray(z["ppg"], float) if load_waveforms else None,
            caseid=int(z["caseid"]) if "caseid" in z.files else None,
        )


def load_cohort(data_dir: str | Path, limit: int | None = None,
                one_per_subject: bool | None = None) -> list[Segment]:
    """Load the segments in ``data_dir``, sorted by name (i.e. by case id).

    ``one_per_subject`` keeps only each patient's first segment (lowest case id), so every patient
    contributes one recording. ``None`` reads the ``PPG2ECG_ONE_PER_SUBJECT`` environment variable,
    which lets the benchmark scripts run on the deduplicated cohort unchanged.
    """
    paths = sorted(Path(data_dir).glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"no .npz segments in {data_dir}")
    segs = [load_segment(p) for p in paths]
    if one_per_subject is None:
        one_per_subject = os.environ.get("PPG2ECG_ONE_PER_SUBJECT", "") not in ("", "0")
    if one_per_subject:
        seen: set[str] = set()
        segs = [s for s in segs if not (s.subject in seen or seen.add(s.subject))]
    return segs[:limit]


def segment_table(seg: Segment) -> pd.DataFrame:
    """Per-beat rows for one segment: identifiers, times, target and features."""
    ecg_t, ppg_t = seg.ecg_times_s, seg.ppg_times_s
    delay_ms = (ppg_t - ecg_t) * 1000.0
    base = pd.DataFrame({
        "case": seg.name,
        "subject": seg.subject,
        "beat_index": np.arange(len(ppg_t)),
        "ecg_time_s": ecg_t,
        "ppg_time_s": ppg_t,
        "deviation_ms": delay_ms - np.median(delay_ms),
    })
    return pd.concat([base, ibi_context_features(ppg_t)], axis=1)


def build_table(segments: list[Segment], min_beats: int = 20) -> pd.DataFrame:
    parts = [segment_table(s) for s in segments if len(s.ppg_peak_idx) >= min_beats]
    return pd.concat(parts, ignore_index=True)
