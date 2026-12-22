"""Calibrated linear model: per-beat linear in the IBI context, weights set per recording.

    deviation_i = w(z) . x_i + b(z)

- ``x_i``: centered PPG IBIs around beat ``i`` (prev, next, prev2, next2), scaled by 50 ms.
- ``z``: six PPG-only statistics of the recording/window: median IBI, log SD, log RMSSD,
  lag-1 autocorrelation of the IBIs and of their first differences, log(RMSSD/SD).
- ``w(z) = w0 + MLP(z)``: a global linear model plus a 16-unit tanh correction (202 parameters).

Trained with Huber + the same RMSSD-aware term as the CNN. Training needs ``torch``; the exported ONNX model runs with
onnxruntime only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .features import feature_matrix

XCOLS = ["raw_prev_ms_centered", "raw_next_ms_centered", "raw_prev2_ms_centered", "raw_next2_ms_centered"]
ZNAMES = ["median_ibi_s", "log_sd", "log_rmssd", "ac1_ibi", "ac1_dibi", "log_rmssd_over_sd"]
X_SCALE, DEV_SCALE = 50.0, 20.0
SEED = 42


def descriptors(ppg_times_s: np.ndarray) -> np.ndarray:
    """The six recording-level PPG statistics ``z`` (float64, shape (6,))."""
    ibi = np.diff(np.asarray(ppg_times_s, float)) * 1000.0
    if len(ibi) < 4:
        return np.zeros(len(ZNAMES))
    c, d = ibi - np.median(ibi), np.diff(ibi)
    sd, rm = max(np.std(ibi, ddof=1), 1e-3), max(np.sqrt(np.mean(d**2)), 1e-3)

    def ac1(v):
        return float(np.corrcoef(v[:-1], v[1:])[0, 1]) if len(v) > 3 and np.std(v) > 0 else 0.0

    return np.array([np.median(ibi) / 1000.0, np.log(sd), np.log(rm), ac1(c), ac1(d), np.log(rm / sd)])


def beat_inputs(ppg_times_s: np.ndarray) -> np.ndarray:
    """Per-beat linear inputs ``x`` (n_beats, 4), NaN edges filled with 0 (= segment median)."""
    return np.nan_to_num(feature_matrix(ppg_times_s, XCOLS)) / X_SCALE


def _torch():
    import torch
    from torch import nn

    return torch, nn


def build_network(hidden: int = 16):
    torch, nn = _torch()

    class CalibratedLinear(nn.Module):
        def __init__(self):
            super().__init__()
            nx, nz = len(XCOLS), len(ZNAMES)
            self.base = nn.Parameter(torch.zeros(nx + 1))
            self.hyper = nn.Sequential(nn.Linear(nz, hidden), nn.Tanh(), nn.Linear(hidden, nx + 1))
            nn.init.zeros_(self.hyper[-1].weight)
            nn.init.zeros_(self.hyper[-1].bias)
            self.register_buffer("z_mean", torch.zeros(nz))
            self.register_buffer("z_std", torch.ones(nz))

        def weights(self, z):  # raw z (B, nz) -> (B, nx + 1)
            return self.base + self.hyper((z - self.z_mean) / self.z_std)

        def forward(self, x, z):  # x (B, T, nx), raw z (B, nz) -> deviation in DEV_SCALE units (B, T)
            w = self.weights(z)
            return (x * w[:, None, :-1]).sum(-1) + w[:, None, -1]

    return CalibratedLinear()


class CalibratedLinearModel:
    name = "calibrated"

    def __init__(self, epochs: int = 150, lr: float = 1e-2, rmssd_weight: float = 2.0, hidden: int = 16,
                 batch: int = 32, seed: int = SEED, threads: int | None = None):
        self.epochs, self.lr, self.rmssd_weight, self.hidden = epochs, lr, rmssd_weight, hidden
        self.batch, self.seed, self.threads = batch, seed, threads
        self.net = None

    @staticmethod
    def _segments(table: pd.DataFrame) -> list[dict]:
        segs = []
        for _, idx in table.groupby("case", sort=False).indices.items():
            t = table["ppg_time_s"].to_numpy(float)[idx]
            segs.append({"x": beat_inputs(t), "z": descriptors(t), "ibi": np.r_[0.0, np.diff(t) * 1000.0],
                         "y": table["deviation_ms"].to_numpy(float)[idx] / DEV_SCALE})
        return segs

    def fit(self, table: pd.DataFrame) -> "CalibratedLinearModel":
        torch, nn = _torch()
        if self.threads:
            torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        segs = self._segments(table)
        net = build_network(self.hidden)
        Z = np.array([s["z"] for s in segs])
        net.z_mean.copy_(torch.tensor(Z.mean(0), dtype=torch.float32))
        net.z_std.copy_(torch.tensor(Z.std(0) + 1e-9, dtype=torch.float32))
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        huber = nn.HuberLoss(delta=1.0, reduction="none")

        def pad(batch, key, T):
            arr = np.zeros((len(batch), T) + batch[0][key].shape[1:], np.float32)
            for i, s in enumerate(batch):
                arr[i, : len(s[key])] = s[key]
            return torch.from_numpy(arr)

        for _ in range(self.epochs):
            order = rng.permutation(len(segs))
            for b0 in range(0, len(segs), self.batch):
                bt = [segs[i] for i in order[b0 : b0 + self.batch]]
                T = max(len(s["y"]) for s in bt)
                x, y, ibi = pad(bt, "x", T), pad(bt, "y", T), pad(bt, "ibi", T)
                mask = pad([{"m": np.ones(len(s["y"]))} for s in bt], "m", T)
                z = torch.tensor(np.array([s["z"] for s in bt]), dtype=torch.float32)
                out = net(x, z)
                loss = (huber(out, y) * mask).sum() / mask.sum()
                if self.rmssd_weight > 0:
                    m2 = (mask[:, 1:] * mask[:, :-1])[:, 1:]
                    cor = ibi[:, 1:] - torch.diff(out, dim=1) * DEV_SCALE
                    ecg = ibi[:, 1:] - torch.diff(y, dim=1) * DEV_SCALE

                    def rmssd(v):
                        dv = torch.diff(v, dim=1) * m2
                        return torch.sqrt((dv**2).sum(1) / m2.sum(1).clamp(min=1) + 1e-6)

                    loss = loss + self.rmssd_weight * torch.mean(torch.abs(rmssd(cor) - rmssd(ecg))) / DEV_SCALE
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        self.net = net.eval()
        return self

    def predict_deviation(self, ppg_times_s: np.ndarray) -> np.ndarray:
        torch, _ = _torch()
        x = torch.from_numpy(beat_inputs(ppg_times_s).astype(np.float32))[None]
        z = torch.from_numpy(descriptors(ppg_times_s).astype(np.float32))[None]
        with torch.no_grad():
            return self.net(x, z).numpy().ravel().astype(float) * DEV_SCALE

    def predict_table(self, table: pd.DataFrame) -> np.ndarray:
        out = np.zeros(len(table))
        t = table["ppg_time_s"].to_numpy(float)
        for _, idx in table.groupby("case", sort=False).indices.items():
            out[idx] = self.predict_deviation(t[idx])
        return out

    def recording_weights(self, ppg_times_s: np.ndarray) -> dict:
        """The linear weights (ms deviation per ms IBI) and intercept (ms) chosen for this recording."""
        torch, _ = _torch()
        with torch.no_grad():
            w = self.net.weights(torch.from_numpy(descriptors(ppg_times_s).astype(np.float32))[None]).numpy()[0]
        return {**{c: float(w[j]) * DEV_SCALE / X_SCALE for j, c in enumerate(XCOLS)},
                "intercept_ms": float(w[-1]) * DEV_SCALE}

    def save(self, path: str | Path) -> None:
        torch, _ = _torch()
        torch.save({"kind": "calibrated", "hidden": self.hidden, "state_dict": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path: str | Path) -> "CalibratedLinearModel":
        torch, _ = _torch()
        blob = torch.load(path, map_location="cpu", weights_only=True)
        obj = cls(hidden=blob["hidden"])
        obj.net = build_network(blob["hidden"])
        obj.net.load_state_dict(blob["state_dict"])
        obj.net.eval()
        return obj

    def export_onnx(self, path: str | Path) -> None:
        """ONNX with inputs ``x`` (1, n_beats, 4) and raw ``z`` (1, 6); output ``deviation`` (1, n_beats) / 20 ms."""
        torch, _ = _torch()
        torch.onnx.export(self.net, (torch.zeros(1, 500, len(XCOLS)), torch.zeros(1, len(ZNAMES))), str(path),
                          input_names=["x", "z"], output_names=["deviation"],
                          dynamic_axes={"x": {1: "n_beats"}, "deviation": {1: "n_beats"}}, opset_version=17,
                          dynamo=False)


class OnnxCalibratedModel:
    """Inference-only calibrated linear model via ONNX Runtime (no torch needed)."""

    name = "calibrated_onnx"

    def __init__(self, path: str | Path, threads: int = 1):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def predict_deviation(self, ppg_times_s: np.ndarray) -> np.ndarray:
        x = beat_inputs(ppg_times_s).astype(np.float32)[None]
        z = descriptors(ppg_times_s).astype(np.float32)[None]
        return self.sess.run(None, {"x": x, "z": z})[0].ravel().astype(float) * DEV_SCALE
