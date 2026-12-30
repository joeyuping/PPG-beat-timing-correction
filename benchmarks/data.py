"""The prepared beats of all recordings, the paths of the raw data, and the test protocol shared by all scripts.

Environment variables (all optional): PPG2ECG_VITALDB (default data/vitaldb_windows), PPG2ECG_PTT
(data/pulse_transit_time_ppg), PPG2ECG_DALIA (data/PPG_FieldStudy), PPG2ECG_JOBS (parallel workers, default half the cores).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ppg2ecg.shape import PulseTrain
from ppg2ecg.training import PairedRecording

ROOT = Path(__file__).resolve().parents[1]
VITALDB = Path(os.environ.get("PPG2ECG_VITALDB", ROOT / "data/vitaldb_windows"))
PTT = Path(os.environ.get("PPG2ECG_PTT", ROOT / "data/pulse_transit_time_ppg"))
DALIA = Path(os.environ.get("PPG2ECG_DALIA", ROOT / "data/PPG_FieldStudy"))
JOBS = int(os.environ.get("PPG2ECG_JOBS", max(1, (os.cpu_count() or 2) // 2)))
SETS = ("surgery", "finger clip", "wrist")


@dataclass
class Recording(PairedRecording):
    name: str = ""
    set: str = ""
    subject: str = ""
    activity: str = ""
    fold: int = 0
    strict: bool = False


def save(path, recordings: list[Recording]):
    out = {}
    for r in recordings:
        p = r.train
        runs = np.array([[v[0], v[-1] + 1] for v in r.runs], int).reshape(-1, 2)
        for k, v in dict(P=p.times_s, ok=p.ok, of=p.shape.astype(np.float32), z=p.descriptors, y=r.deviation_ms, ri=r.r_index,
                         ie=r.ecg_ibi_ms, runs=runs,
                         meta=np.array([r.set, r.subject, r.activity, str(r.fold), str(r.strict)])).items():
            out[f"{r.name}#{k}"] = v
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)


def load(path) -> list[Recording]:
    z, d = np.load(path), {}
    for k in z.files:
        n, f = k.split("#")
        d.setdefault(n, {})[f] = z[k]
    out = []
    for n, q in d.items():
        s, sub, act, fold, strict = q["meta"][:5]
        p = PulseTrain(q["P"], q["ok"].astype(bool), q["of"].astype(np.float32), q["z"], np.arange(len(q["P"])))
        out.append(Recording(p, q["y"], q["ri"], q["ie"], [np.arange(a, b) for a, b in q["runs"]],
                             n, str(s), str(sub), str(act), int(fold), strict == "True"))
    return out
