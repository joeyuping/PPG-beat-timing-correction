"""ECG-permitted post-selection source-beat pairing utilities.

Functions here are called only after a PPG-only peak train has been fixed.
"""
from __future__ import annotations
import numpy as np


def _offset_mode(ecg: np.ndarray, ppg: np.ndarray, fs: float, search_s: float=1.5, bin_s: float=.020) -> float:
    """Find the most populated constant time-offset branch without assuming PTT."""
    diffs=[]
    for e in ecg:
        lo=np.searchsorted(ppg,e-int(search_s*fs)); hi=np.searchsorted(ppg,e+int(search_s*fs),side='right')
        if hi>lo: diffs.extend((ppg[lo:hi]-e)/fs)
    if not diffs: return 0.
    d=np.asarray(diffs,float); edges=np.arange(-search_s,search_s+bin_s,bin_s); h,_=np.histogram(d,edges); k=int(np.argmax(h)); center=(edges[k]+edges[k+1])/2
    near=d[np.abs(d-center)<=bin_s]; return float(np.median(near)) if len(near) else float(center)


def match_by_time_offset(ecg_peaks: np.ndarray, ppg_peaks: np.ndarray, fs: float, tolerance_s: float=.16) -> np.ndarray:
    """One-to-one monotone matching with robust constant-offset estimation.

    A modal delay branch is estimated from all locally possible ECG--PPG pairs.
    A linear two-pointer pass then permits insertions/deletions while preserving
    monotonic source order. The offset is re-estimated from provisional matches
    and the pass is repeated once. ECG is never used before PPG peak selection.
    """
    e=np.asarray(ecg_peaks,int);p=np.asarray(ppg_peaks,int)
    if len(e)<3 or len(p)<3:return np.empty((0,2),int)
    off=_offset_mode(e,p,fs)
    pairs=np.empty((0,2),int)
    for _ in range(2):
        i=j=0; out=[]
        while i<len(e) and j<len(p):
            residual=(p[j]-e[i])/fs-off
            if abs(residual)<=tolerance_s:
                out.append((e[i],p[j]));i+=1;j+=1
            elif residual<0: j+=1  # extra/early PPG candidate
            else: i+=1             # missing/late PPG candidate
        if not out: break
        pairs=np.asarray(out,int); off=float(np.median((pairs[:,1]-pairs[:,0])/fs))
    return pairs


def match_by_source_order(ecg_peaks: np.ndarray, ppg_peaks: np.ndarray, fs: float, max_shift: int=5, residual_limit_s: float=.18) -> np.ndarray:
    """Backward-compatible alias for robust offset-aware monotone matching."""
    return match_by_time_offset(ecg_peaks,ppg_peaks,fs,tolerance_s=residual_limit_s)
