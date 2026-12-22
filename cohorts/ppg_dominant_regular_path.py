#!/usr/bin/env python3
"""PPG-only one-dominant-peak-per-beat extraction.

Dominant-Regular Peak Path (DRPP) keeps a temporally regular path through
permissive local maxima. It deliberately receives no ECG input.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any
import numpy as np
from scipy import signal


@dataclass(frozen=True)
class DRPPScore:
    polarity: str
    sign: float
    score: float
    period_s: float
    acf_confidence: float
    n_candidates: int
    n_selected: int
    coverage: float
    ibi_mad_fraction: float
    median_normalized_beat_area: float
    median_local_prominence: float


def _fill(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    good = np.isfinite(x)
    if good.all(): return x
    if good.sum() < 2: return np.zeros_like(x)
    out = x.copy(); ix = np.arange(len(x)); out[~good] = np.interp(ix[~good], ix[good], x[good])
    return out


def _bandpass(x: np.ndarray, fs: float, high: float) -> np.ndarray:
    sos = signal.butter(3, [0.5, high], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, _fill(x))


def estimate_period_s(ppg: np.ndarray, fs: float) -> tuple[float, float]:
    """Polarity-invariant dominant period from the coarse waveform ACF."""
    y = _bandpass(ppg, fs, 3.0); y = y - np.mean(y)
    n = len(y); acf = signal.fftconvolve(y, y[::-1], mode="full")[n-1:]
    acf /= max(acf[0], 1e-12)
    lo, hi = int(.35 * fs), min(len(acf)-1, int(2.0 * fs))
    peaks, _ = signal.find_peaks(acf[lo:hi], distance=max(1, int(.12 * fs)))
    if len(peaks):
        k = lo + peaks[np.argmax(acf[lo:hi][peaks])]
    else:
        k = lo + int(np.argmax(acf[lo:hi]))
    return float(k / fs), float(acf[k])


def _areas(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    if len(p) < 4: return np.array([], float)
    b = np.r_[0, ((p[:-1] + p[1:]) // 2), len(y)]; vals=[]
    for i in range(1, len(p)-1):
        z=y[int(b[i]):int(b[i+1])]; span=float(np.max(z)-np.min(z)) if len(z) else 0.
        if span > 1e-9: vals.append(float(np.mean((z-np.min(z))/span)))
    return np.asarray(vals,float)


def _path_for_sign(detail: np.ndarray, fs: float, period: float, sign: float) -> tuple[np.ndarray, DRPPScore]:
    y = sign * detail
    scale = max(1.4826*np.median(np.abs(y-np.median(y))), 1e-9)
    z = (y-np.median(y))/scale
    # Intentionally permissive; the path, not the detector, removes close secondary extrema.
    p, prop = signal.find_peaks(z, distance=max(1,int(.10*fs)), prominence=.25, width=(max(1,int(.025*fs)), int(.9*fs)))
    p=p.astype(int); prom=np.asarray(prop.get('prominences',[]),float)
    if len(p)<3:
        q=DRPPScore('as_recorded' if sign>0 else 'inverted',sign,-1e6,period,0.,len(p),0,0.,1.,1.,0.)
        return p,q
    # Normalize prominence within +/- 2 expected periods to handle perfusion drift.
    local=np.empty(len(p))
    radius=int(2*period*fs)
    for j,pk in enumerate(p):
        near=prom[np.abs(p-pk)<=radius]; local[j]=prom[j]/max(np.median(near),1e-6)
    slope=np.gradient(z)*fs
    rise=np.array([max(0., float(np.max(slope[max(0,x-int(.25*period*fs)):x+1]))) for x in p])
    rise/=max(np.median(rise[rise>0]) if np.any(rise>0) else 1.,1e-6)
    quality=np.clip(np.log1p(local),0,3.0)+.20*np.clip(rise,0,3.0)
    # DP edges are restricted to one beat or an occasional single missed beat.
    d=quality.copy(); prev=np.full(len(p),-1,int)
    min1,max1=.60*period,1.45*period; max2=2.55*period
    for j in range(len(p)):
        for i in range(j-1,-1,-1):
            dt=(p[j]-p[i])/fs
            if dt>max2: break
            if dt<min1: continue
            if dt<=max1: trans=-1.8*abs(dt/period-1.)
            else: trans=-1.25-1.8*abs(dt/period-2.)
            candidate=d[i]+quality[j]+trans
            if candidate>d[j]: d[j]=candidate;prev[j]=i
    end=int(np.argmax(d)); path=[]
    while end>=0: path.append(p[end]);end=prev[end]
    path=np.asarray(path[::-1],int)
    ibi=np.diff(path)/fs
    mad=float(np.median(np.abs(ibi-np.median(ibi)))/max(np.median(ibi),1e-6)) if len(ibi) else 1.
    expected=max(1.,len(y)/(period*fs)); coverage=min(1.,len(path)/expected)
    area=_areas(y,path); area_med=float(np.median(area)) if len(area) else 1.
    # Normalise path value per selected beat; coverage blocks a sparse strong-peak path.
    score=float(d[np.argmax(d)]/max(len(path),1)+1.25*coverage-1.2*mad-3.5*area_med)
    q=DRPPScore('as_recorded' if sign>0 else 'inverted',sign,score,period,0.,len(p),len(path),coverage,mad,area_med,float(np.median(local)))
    return path,q


def select_dominant_regular_peaks(ppg: np.ndarray, fs: float, confidence_margin: float=.15) -> tuple[np.ndarray, DRPPScore, dict[str,Any]]:
    """ECG-free polarity selection and one-peak-per-beat path extraction."""
    period,acf=estimate_period_s(ppg,fs); detail=_bandpass(ppg,fs,8.0)
    plus,sp=_path_for_sign(detail,fs,period,1.); minus,sm=_path_for_sign(detail,fs,period,-1.)
    sp=DRPPScore(**{**asdict(sp),'acf_confidence':acf});sm=DRPPScore(**{**asdict(sm),'acf_confidence':acf})
    peaks,w,l=(plus,sp,sm) if sp.score>=sm.score else (minus,sm,sp)
    audit={'as_recorded':asdict(sp),'inverted':asdict(sm),'score_margin':float(w.score-l.score),'confidence':'confident' if w.score-l.score>=confidence_margin and acf>=.15 else 'ambiguous'}
    return peaks,w,audit
