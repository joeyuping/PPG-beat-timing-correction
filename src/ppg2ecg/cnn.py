"""Feature-free alternative: dilated 1D CNN on the raw PPG IBI sequence.

Input is the per-beat PPG IBI sequence of a segment (centred on its median,
scaled by 50 ms); output is the per-beat deviation. No handcrafted features.
Training adds an RMSSD-aware term to the Huber loss so the corrected IBI
sequence keeps ECG-like beat-to-beat variability. Requires ``torch``
(``pip install "ppg2ecg[cnn]"``); exported models run with ONNX Runtime.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

IBI_SCALE = 50.0
DEV_SCALE = 20.0
CROP = 256
SEED = 42


def ibi_input(ppg_times_s: np.ndarray) -> np.ndarray:
    """Per-beat normalised IBI (IBI ending at each beat; first beat = segment median)."""
    ibi = np.diff(np.asarray(ppg_times_s, float)) * 1000.0
    med = np.median(ibi) if len(ibi) else 0.0
    return (np.r_[med, ibi] - med) / IBI_SCALE


def _torch():
    import torch
    from torch import nn

    return torch, nn


def build_network(channels: int = 32, kernel: int = 5, dilations=(1, 2, 4, 8, 16), residual: bool = False):
    """Stack of 'same'-padded dilated Conv1d + GELU layers and a 1x1 head.

    Receptive field = 1 + (kernel - 1) * sum(dilations) beats. With ``residual``,
    every layer after the first adds its input back (x + GELU(conv(x))).
    """
    torch, nn = _torch()

    class DilatedCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.convs = nn.ModuleList(
                nn.Conv1d(1 if i == 0 else channels, channels, kernel_size=kernel,
                          padding=(kernel - 1) // 2 * d, dilation=d)
                for i, d in enumerate(dilations))
            self.act = nn.GELU()
            self.head = nn.Conv1d(channels, 1, kernel_size=1)

        def forward(self, x):  # (B, 1, T) -> (B, T)
            for i, conv in enumerate(self.convs):
                h = self.act(conv(x))
                x = x + h if residual and i > 0 else h
            return self.head(x).squeeze(1)

    return DilatedCNN()


def _crops(seqs: list[tuple[np.ndarray, np.ndarray]], length: int = CROP, stride: int = CROP // 2,
           tail: bool = False):
    """Fixed-length training crops; ``tail`` adds a crop ending at each sequence's last beat."""
    xs, ys = [], []
    for x, y in seqs:
        n = len(x)
        starts = list(range(0, max(1, n - length), stride))
        if tail and n > length and starts[-1] != n - length:
            starts.append(n - length)
        for start in starts:
            sx, sy = x[start : start + length], y[start : start + length]
            if len(sx) < length:
                sx = np.pad(sx, (0, length - len(sx)), mode="edge")
                sy = np.pad(sy, (0, length - len(sy)), mode="edge")
            xs.append(sx)
            ys.append(sy)
    return np.asarray(xs, np.float32), np.asarray(ys, np.float32)


class CNNDeviationModel:
    name = "cnn"
    ARCH_KEYS = ("channels", "kernel", "dilations", "residual")

    def __init__(self, epochs: int = 60, lr: float = 3e-3, rmssd_weight: float = 2.0, channels: int = 32,
                 kernel: int = 5, dilations=(1, 2, 4, 8, 16), residual: bool = False, batch: int = 64,
                 crop: int = CROP, crop_stride: int | None = None, tail_crop: bool = False,
                 weight_decay: float = 0.0, seed: int = SEED, threads: int | None = None):
        self.epochs, self.lr, self.rmssd_weight, self.batch = epochs, lr, rmssd_weight, batch
        self.channels, self.kernel, self.dilations, self.residual = channels, kernel, tuple(dilations), residual
        self.crop, self.crop_stride, self.tail_crop = crop, crop_stride or crop // 2, tail_crop
        self.weight_decay, self.seed, self.threads = weight_decay, seed, threads
        self.net = None

    def arch(self) -> dict:
        return {k: getattr(self, k) for k in self.ARCH_KEYS}

    def fit(self, table: pd.DataFrame) -> "CNNDeviationModel":
        torch, nn = _torch()
        if self.threads:
            torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        seqs = [(ibi_input(g["ppg_time_s"].to_numpy(float)), g["deviation_ms"].to_numpy(float) / DEV_SCALE)
                for _, g in table.groupby("case", sort=False)]
        X, Y = _crops(seqs, self.crop, self.crop_stride, self.tail_crop)
        X, Y = torch.from_numpy(X).unsqueeze(1), torch.from_numpy(Y)
        net = build_network(**self.arch())
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        huber = nn.HuberLoss(delta=1.0)

        def rmssd(ibi):
            d = torch.diff(ibi, dim=-1)
            return torch.sqrt(torch.mean(d * d, dim=-1) + 1e-6)

        for _ in range(self.epochs):
            net.train()
            perm = torch.randperm(len(X))
            for i in range(0, len(X), self.batch):
                xb, yb = X[perm[i : i + self.batch]], Y[perm[i : i + self.batch]]
                opt.zero_grad()
                out = net(xb)
                loss = huber(out, yb)
                if self.rmssd_weight > 0:
                    ibi = xb.squeeze(1)[:, 1:] * IBI_SCALE  # ms, up to a constant
                    ecg_ibi = ibi - torch.diff(yb, dim=-1) * DEV_SCALE
                    cor_ibi = ibi - torch.diff(out, dim=-1) * DEV_SCALE
                    loss = loss + self.rmssd_weight * torch.mean(torch.abs(rmssd(cor_ibi) - rmssd(ecg_ibi))) / DEV_SCALE
                loss.backward()
                opt.step()
            sched.step()
        self.net = net.eval()
        return self

    def predict_deviation(self, ppg_times_s: np.ndarray) -> np.ndarray:
        torch, _ = _torch()
        x = torch.from_numpy(ibi_input(ppg_times_s).astype(np.float32))[None, None]
        with torch.no_grad():
            return self.net(x).numpy().ravel().astype(float) * DEV_SCALE

    def predict_table(self, table: pd.DataFrame) -> np.ndarray:
        out = np.zeros(len(table))
        for _, idx in table.groupby("case", sort=False).indices.items():
            out[idx] = self.predict_deviation(table["ppg_time_s"].to_numpy(float)[idx])
        return out

    def save(self, path: str | Path) -> None:
        torch, _ = _torch()
        torch.save({"kind": "cnn", **self.arch(), "state_dict": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path: str | Path) -> "CNNDeviationModel":
        torch, _ = _torch()
        blob = torch.load(path, map_location="cpu", weights_only=True)
        arch = {k: blob[k] for k in cls.ARCH_KEYS if k in blob}
        obj = cls(**arch)
        obj.net = build_network(**obj.arch())
        state = blob["state_dict"]
        if any(k.startswith("net.") for k in state):  # checkpoints saved before the layers were named
            n = len(obj.dilations)
            names = {2 * i: f"convs.{i}" for i in range(n)} | {2 * n: "head"}
            state = {f"{names[int(k.split('.')[1])]}.{k.split('.')[2]}": v for k, v in state.items()}
        obj.net.load_state_dict(state)
        obj.net.eval()
        return obj

    def export_onnx(self, path: str | Path) -> None:
        """Export for edge runtimes (ONNX Runtime Mobile, etc.); input ``ibi`` shape (1, 1, n_beats)."""
        torch, _ = _torch()
        dummy = torch.zeros(1, 1, 500)
        torch.onnx.export(self.net, dummy, str(path), input_names=["ibi"], output_names=["deviation"],
                          dynamic_axes={"ibi": {2: "n_beats"}, "deviation": {1: "n_beats"}}, opset_version=17,
                          dynamo=False)


class OnnxDeviationModel:
    """Inference-only CNN via ONNX Runtime (no torch needed)."""

    name = "cnn_onnx"

    def __init__(self, path: str | Path, threads: int = 1):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def predict_deviation(self, ppg_times_s: np.ndarray) -> np.ndarray:
        x = ibi_input(ppg_times_s).astype(np.float32)[None, None]
        return self.sess.run(None, {"ibi": x})[0].ravel().astype(float) * DEV_SCALE
