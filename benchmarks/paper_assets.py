#!/usr/bin/env python3
"""LaTeX tables and PDF figures of the paper from the CSV files in results/ (no data or training needed).

    python benchmarks/paper_assets.py [output folder, default paper]      -> <folder>/tables, <folder>/figures

Table II (learners), Table III (robustness), Table IV (deploy); Fig. 1 (example), Fig. 2 (tradeoff), Fig. 3 (deployment). Tables I and V
are descriptive. Run benchmarks/agreement.py first.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import RESULTS

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GREEN, GREY = "#2a6fdb", "#d9822b", "#3a9a5b", "#8c8c8c"
BSN = "~\\cite{changTowardECGEquivalentHRV2026}"


def num(x, nd=2):
    return "---" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def signed(x, nd=2):
    return f"{x:+.{nd}f}".replace("-", "$-$") if np.isfinite(x) else "---"


def bold_min(values, nd=2, skip=()):
    v = np.array(values, float)
    use = np.array([i not in skip and np.isfinite(x) for i, x in enumerate(v)])
    best = round(np.min(v[use]), nd)
    return ["\\textbf{" + num(x, nd) + "}" if u and round(x, nd) == best else num(x, nd) for x, u in zip(v, use)]


def bold_max(values, nd=2):
    best = round(max(values), nd)
    return ["\\textbf{" + num(x, nd) + "}" if round(x, nd) == best else num(x, nd) for x in values]


def write(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def learners(tab):
    s = pd.read_csv(RESULTS / "strict_summary.csv").set_index(["model", "post"])
    b = pd.read_csv(RESULTS / "baselines_by_window.csv").set_index("stage").filter(like="err_")
    mae, bias = b.abs().groupby("stage").mean(), b.groupby("stage").mean()
    ccc = pd.read_csv(RESULTS / "concordance.csv").set_index("model").ccc_rmssd
    g = pd.read_csv(RESULTS / "agreement.csv").set_index(["method", "index"])
    rows = [("constant", "Constant$^{a}$"), ("uncorrected", "Uncorrected PRV, no cleaning"),
            ("cleaned", "Uncorrected PRV, cleaned"), ("median3", "Adaptive median-3"), ("recalibrated", "Recalibrated median-3$^{b}$"),
            ("kubios", "Kubios correction~\\cite{lipponenRobustAlgorithm2019}"),
            ("direct_rf", "Direct regression (13)$^{c}$"), None,
            ("ridge", "Ridge (21)"), ("knn", "$k$-NN (21)"), ("hgb", "HGB (21)" + BSN),
            ("gradient_boosting", "Gradient boosting (21)"), ("extra_trees", "Extra trees (21)"),
            ("random_forest_21", "Random forest (21)"), ("random_forest_5", "Random forest (5)"), None,
            ("cnn_w2", "Dilated CNN"), ("calibrated_w2", "Calibrated linear")]
    keys = [r for r in rows if r]
    at = {"uncorrected": ("uncorrected", "none"), "cleaned": ("uncorrected", "clean"), "median3": ("uncorrected", "median3")}
    free = ("constant", "recalibrated")                    # estimate one index at a time, no beats
    plain = tuple(i for i, (k, _) in enumerate(keys) if k in at or k in free)      # not in the running for bold
    base = ("kubios", "direct_rf")                         # no corrected beat times

    def get(c):
        kind, _, index = c.partition("_")
        other = {"mae": mae, "bias": bias}.get(kind)
        return [(g.loc[(k, index), kind] if kind in g and (k, index) in g.index else np.nan) if k in free
                else np.nan if k in base and other is None else other.loc[k, f"err_{index}"] if k in base
                else s.loc[at.get(k, (k, "clean")), c] for k, _ in keys]

    time = get("beat_time_rmse_ms")
    for i in (2, 3):                                       # re-integrated cleaned or smoothed intervals drift
        time[i] = np.nan
    cols = [bold_min(get("mae_mean_hr_bpm"), 3, plain), bold_min(get("mae_sdnn_ms"), 2, plain),
            bold_min(get("mae_rmssd_ms"), 2, plain), [signed(x) for x in get("bias_rmssd_ms")],
            bold_max([ccc[k] for k, _ in keys]),
            bold_min(get("mae_hf_power_ms2"), 2, plain), bold_min(get("mae_lf_hf_ratio"), 2, plain),
            bold_min(time, 1, plain),
            bold_min([mae.loc["kubios+med3", "err_rmssd_ms"] if k == "kubios" else np.nan if k in at or k in base or k in free
                      else s.loc[(k, "median3"), "mae_rmssd_ms"] for k, _ in keys], 2, plain)]
    lines = [r"\setlength{\tabcolsep}{2.6pt}", r"\begin{tabular}{@{}lccccccccc@{}}", r"\toprule",
             r" & Mean HR & SDNN & \multicolumn{3}{c}{RMSSD} & HF & LF/HF & Beat time & RMSSD \\", r"\cmidrule(lr){4-6}",
             r" & (bpm) & (ms) & MAE & bias & CCC & (ms$^2$) & & RMSE (ms) & + median-3 \\", r"\midrule"]
    i = 0
    for r in rows:
        if r is None:
            lines.append(r"\midrule")
            continue
        lines.append(r[1] + " & " + " & ".join(c[i] for c in cols) + r" \\")
        i += 1
    write(tab / "learners.tex", lines + [r"\bottomrule", r"\end{tabular}"])


def robustness(tab):
    """Tables III and V: every learner on every cohort, results/systematic (systematic.py)."""
    import systematic_report
    systematic_report.latex(RESULTS / "systematic", tab)


def deploy(tab):
    """Desktop: ONNX Runtime, one thread. ESP32: median over eight windows; flash = weights + model code (symbol sizes,
    xtensa nm); RAM = working buffers for the longest window."""
    desk = pd.read_csv(RESULTS / "desktop_cost.csv").set_index("model")
    rows = [r for r in json.loads((ROOT / "embedded/esp32/results/esp32s.json").read_text(encoding="utf-8"))
            if r["type"] == "latency"]
    ms = {m: np.median([r["median_us"] for r in rows if r["model"] == m]) / 1000 for m in ("calibrated", "cnn")}
    n, shared = max(r["beats"] for r in rows), 75 + 164
    flash = {"calibrated": 856 + 1152 + shared, "cnn": 83384 + 814 + 114 + shared}
    ram = {"calibrated": 4 * n, "cnn": 2 * 32 * 4 * n + 4 * n + 4104}
    kb = lambda b: f"{b / 1e3:.1f}" if b < 1e4 else f"{b / 1e3:.0f}"  # noqa: E731
    lines = [r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{Desktop} & \multicolumn{3}{c}{ESP32} \\", r"\cmidrule(lr){3-4}\cmidrule(l){5-7}",
             r"Model & Parameters & Size & Time & Flash & RAM & Time \\", r"\midrule"]
    for k, name, par in (("calibrated", "Calibrated linear", "202"), ("cnn", "Dilated CNN", "20.8k")):
        lines.append(rf"{name} & {par} & {desk.size_kb[k]:.2g} kB & {desk.median_ms_per_window[k]:.2f} ms & {kb(flash[k])} kB"
                     rf" & {kb(ram[k])} kB & {ms[k]:.{2 if ms[k] < 10 else 0}f} ms \\")
    rf = desk.loc["random_forest_5"]
    lines.append(rf"Random forest (5) & {rf.parameters_or_nodes / 1e6:.1f}M nodes & {rf.size_kb / 1e3:.0f} MB &"
                 rf" {rf.median_ms_per_window:.0f} ms & \multicolumn{{3}}{{c}}{{does not fit}} \\")
    write(tab / "deploy.tex", lines + [r"\bottomrule", r"\end{tabular}"])


def style(ax, title):
    ax.grid(alpha=0.25, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, loc="left", fontsize=8)


def example(plt, out):
    d = pd.read_csv(RESULTS / "example_window.csv")
    fig, ax = plt.subplots(figsize=(3.4, 1.9), constrained_layout=True)
    ax.plot(d.beat, d.ppg_ms, "-", color=GREY, lw=1.0, label="PPG, uncorrected")
    ax.plot(d.beat, d.ecg_ms, "k-", lw=1.4, label="ECG")
    ax.plot(d.beat, d.corrected_ms, "-", color=BLUE, lw=1.6, label="PPG, corrected")
    ax.set(xlabel="Beat", ylabel="Interval (ms)", xlim=(0, len(d) + 1))
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    style(ax, "")
    fig.savefig(out / "example.pdf")


LABEL = {("(a)", "gradient_boosting"): (-4, 2, "right"), ("(a)", "hgb"): (-4, -8, "right"), ("(b)", "hgb"): (-5, -7, "right"),
         ("(b)", "knn"): (-5, -2, "right"), ("(a)", "knn"): (-2, 5, "center"), ("(b)", "ridge"): (5, -3, "left")}


def tradeoff(plt, out):
    s = pd.read_csv(RESULTS / "strict_summary.csv")
    s = s[s.post == "clean"].set_index("model")
    names = {"ridge": "Ridge", "knn": "kNN", "hgb": "HGB", "gradient_boosting": "GB", "extra_trees": "ET",
             "random_forest_21": "RF"}
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)
    for ax, y, label, title in ((axs[0], "mae_rmssd_ms", "RMSSD MAE (ms)", "(a)"),
                                (axs[1], "bias_rmssd_ms", "RMSSD bias (ms)", "(b)")):
        f = s.loc[list(names)]
        ax.scatter(f.beat_time_rmse_ms, f[y], s=18, c=GREY, zorder=2, label="Feature learners (squared loss)")
        for k, r in f.iterrows():
            dx, dy, ha = LABEL.get((title, k), (4, 2, "left"))
            ax.annotate(names[k], (r.beat_time_rmse_ms, r[y]), fontsize=6.5, color="#555", xytext=(dx, dy), ha=ha,
                        textcoords="offset points")
        for k, col, name in (("calibrated", BLUE, "Calibrated linear"), ("cnn", ORANGE, "Dilated CNN")):
            g = s.loc[[f"{k}_w{w}" for w in ("0", "0.5", "1", "2", "4")]]
            ax.plot(g.beat_time_rmse_ms, g[y], "-o", color=col, ms=4, lw=1.5, zorder=3, label=f"{name}, $\\lambda$ = 0…4")
            ax.annotate("$\\lambda$ = 0", (g.beat_time_rmse_ms.iloc[0], g[y].iloc[0]), fontsize=6.5, color=col,
                        xytext=(4, -3), textcoords="offset points")
        ax.set_xlabel("Beat-time RMSE (ms)")
        ax.set_ylabel(label)
        style(ax, title)
    axs[1].axhline(0, color="k", lw=0.6)
    axs[0].set_xlim(right=9.95)
    axs[1].set_xlim(right=9.95)
    fig.legend(*axs[0].get_legend_handles_labels(), fontsize=6.5, frameon=False, ncol=3, loc="outside upper center")
    fig.savefig(out / "tradeoff.pdf")


def deployment(plt, out):
    sr = pd.read_csv(RESULTS / "sampling_rate.csv")
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 4.2), constrained_layout=True)
    rates = ["32", "64", "128", "250", "500"]
    x = np.arange(len(rates))
    for m, col, name in (("calibrated", BLUE, "Calibrated linear"), ("cnn", ORANGE, "Dilated CNN"),
                         ("random_forest", GREEN, "Random forest (5)")):
        for interp, ls in ((True, "-"), (False, ":")):
            r = sr[(sr.setting == "trained@500") & (sr.model == m) & (sr.interp == interp)].iloc[0]
            a.plot(x, r[rates].to_numpy(float), ls, marker="o", ms=3.5, color=col, lw=1.4, label=name if interp else None)
    for n, lab in (("ridge", None), ("knn", None), ("hgb", None), ("gradient_boosting", None), ("extra_trees", "Other feature learners"),
                   ("random_forest", "Random forest (5)"), ("cnn", "Dilated CNN"), ("calibrated", "Calibrated linear")):
        g = pd.read_csv(RESULTS / "systematic" / f"causal_{n}.csv")
        g = g.assign(a=g.err_rmssd.abs()).groupby("lookahead").a.mean()
        col = {"random_forest": GREEN, "cnn": ORANGE, "calibrated": BLUE}.get(n, GREY)
        b.plot(g.index, g, "-o", ms=3.5 if col != GREY else 2.5, color=col, lw=1.4 if col != GREY else 0.9, label=lab)
    a.plot([], [], "k-", lw=1, label="parabolic interpolation")
    a.plot([], [], "k:", lw=1, label="no interpolation")
    a.set_xticks(x, rates)
    a.set(xlabel="PPG sampling rate (Hz)", ylabel="RMSSD MAE (ms)", ylim=(1.2, 3.4))
    a.legend(fontsize=6.2, frameon=False, ncol=2, loc="upper right")
    b.set_yscale("log")
    b.set_yticks([1.5, 2, 3, 5, 7, 10], ["1.5", "2", "3", "5", "7", "10"])
    b.minorticks_off()
    b.set_xticks([0, 1, 2])
    b.set(xlabel="Look-ahead (beats)", ylabel="RMSSD MAE (ms)")
    b.legend(fontsize=5.8, frameon=False, loc="upper right", ncol=2, columnspacing=1, handlelength=1.5)
    b.set_ylim(1.25, 26)
    style(a, "(a)")
    style(b, "(b)")
    fig.savefig(out / "deployment.pdf")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "pdf.fonttype": 42})
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "paper")
    for sub in ("tables", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for f in (learners, robustness, deploy):
        f(out / "tables")
    for f in (example, tradeoff, deployment):
        f(plt, out / "figures")
    print("wrote", out / "tables", "and", out / "figures")


if __name__ == "__main__":
    main()
