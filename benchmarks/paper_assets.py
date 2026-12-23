#!/usr/bin/env python3
"""LaTeX tables and PDF figures of the paper from the CSV files in results/ (no data or training needed).

    python benchmarks/paper_assets.py [output folder, default paper]      -> <folder>/tables, <folder>/figures

Table II (learners), Table III (robustness), Table IV (deploy); Fig. 1 (example), Fig. 2 (tradeoff), Fig. 3 (deployment). Tables I and V
are descriptive.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import RESULTS
from wearable_dalia import summary as dalia_summary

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


def write(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def learners(tab):
    s = pd.read_csv(RESULTS / "strict_summary.csv").set_index(["model", "post"])
    b = pd.read_csv(RESULTS / "baselines_by_window.csv").set_index("stage").filter(like="err_")
    mae, bias = b.abs().groupby("stage").mean(), b.groupby("stage").mean()
    rows = [("uncorrected", "Uncorrected PRV"), ("median3", "Adaptive median-3"),
            ("kubios", "Kubios correction~\\cite{lipponenRobustAlgorithm2019}"),
            ("direct_rf", "Direct regression (13)~\\cite{xuRealtimeIntelligentOndevice2024}"), None,
            ("ridge", "Ridge (21)"), ("knn", "$k$-NN (21)"), ("hgb", "HGB (21)" + BSN),
            ("gradient_boosting", "Gradient boosting (21)"), ("extra_trees", "Extra trees (21)"),
            ("random_forest_21", "Random forest (21)"), ("random_forest_5", "Random forest (5)"), None,
            ("cnn_w2", "Dilated CNN"), ("calibrated_w2", "Calibrated linear")]
    keys = [r for r in rows if r]
    at = {"uncorrected": ("uncorrected", "none"), "median3": ("uncorrected", "median3")}
    base = ("kubios", "direct_rf")                         # no corrected beat times

    def get(c):
        kind, _, index = c.partition("_")
        other = {"mae": mae, "bias": bias}.get(kind)
        return [np.nan if k in base and other is None else other.loc[k, f"err_{index}"] if k in base
                else s.loc[at.get(k, (k, "clean")), c] for k, _ in keys]

    time = get("beat_time_rmse_ms")
    time[1] = np.nan                                       # re-integrated smoothed intervals drift
    cols = [bold_min(get("mae_mean_hr_bpm"), 3, (0, 1)), bold_min(get("mae_sdnn_ms"), 2, (0, 1)),
            bold_min(get("mae_rmssd_ms"), 2, (0, 1)), [signed(x) for x in get("bias_rmssd_ms")],
            bold_min(get("mae_hf_power_ms2"), 2, (0, 1)), bold_min(get("mae_lf_hf_ratio"), 2, (0, 1)),
            bold_min(time, 1, (0, 1)),
            bold_min([mae.loc["kubios+med3", "err_rmssd_ms"] if k == "kubios" else np.nan if k in at or k in base
                      else s.loc[(k, "median3"), "mae_rmssd_ms"] for k, _ in keys], 2, (0, 1))]
    lines = [r"\setlength{\tabcolsep}{2.6pt}", r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
             r" & Mean HR & SDNN & \multicolumn{2}{c}{RMSSD} & HF & LF/HF & Beat time & RMSSD \\", r"\cmidrule(lr){4-5}",
             r" & (bpm) & (ms) & MAE & bias & (ms$^2$) & & RMSE (ms) & + median-3 \\", r"\midrule"]
    i = 0
    for r in rows:
        if r is None:
            lines.append(r"\midrule")
            continue
        lines.append(r[1] + " & " + " & ".join(c[i] for c in cols) + r" \\")
        i += 1
    write(tab / "learners.tex", lines + [r"\bottomrule", r"\end{tabular}"])


def robustness(tab):
    v = pd.read_csv(RESULTS / "less_strict_by_window.csv")
    n = v.drop_duplicates("window").rhythm.value_counts()
    v = v.assign(abs=v.err_rmssd_ms.abs()).groupby(["stage", "rhythm"])["abs"].median().unstack()
    p = pd.read_csv(RESULTS / "ptt_by_record.csv")
    p = p.assign(abs=p.err_rmssd_ms.abs()).groupby(["stage", "activity"])["abs"].median().unstack()
    d = dalia_summary(5)
    rows = [("Uncorrected PRV$^{a}$", "clean_only", "clean_only", "clean_only"),
            ("Adaptive median-3", "median3_only", "median3_only", "median3_only"),
            r"\textit{Trained on VitalDB}",
            ("HGB (21) + median-3" + BSN + "$^{b}$", None, "bsn|hgb21+median3", "bsn|hgb21+median3"),
            ("Dilated CNN", "cnn", "vitaldb|cnn", "vitaldb|cnn"),
            ("Calibrated linear", "calibrated", "vitaldb|calibrated", "vitaldb|calibrated"),
            r"\textit{Trained in domain (held-out subjects)}",
            ("Dilated CNN", None, "in-domain|cnn", "in-domain|cnn"),
            ("Calibrated linear", None, "in-domain|calibrated", "in-domain|calibrated"),
            r"\textit{Trained on VitalDB + wearable data (held-out subjects)}",
            ("Dilated CNN", None, None, "mixed|cnn"),
            ("Calibrated linear", None, "mixed|calibrated", "mixed|calibrated")]
    lines = [r"\setlength{\tabcolsep}{2.4pt}", r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{Less strict VitalDB, by rhythm} & \multicolumn{3}{c}{Wearable (PTT), by activity}"
             r" & \multicolumn{2}{c}{PPG-DaLiA (5 min)} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-9}",
             f" & Sinus ({n['sinus']}) & Ectopy ({n['ectopy']}) & Irreg.\\ ({n['irregular']}) & Sit & Walk & Run"
             r" & MAE & bias \\", r"\midrule"]
    for r in rows:
        if isinstance(r, str):
            lines += [r"\midrule", r"\multicolumn{9}{@{}l}{" + r + r"} \\"]
            continue
        label, a, b, c = r
        lines.append(" & ".join([label] + [num(v.loc[a, k]) if a else "---" for k in ("sinus", "ectopy", "irregular")]
                                + [num(p.loc[b, k], 1) if b else "---" for k in ("sit", "walk", "run")]
                                + [num(d.loc[c, "abs_rmssd"], 1), signed(d.loc[c, "err_rmssd_ms"], 1)]) + r" \\")
    write(tab / "robustness.tex", lines + [r"\bottomrule", r"\end{tabular}"])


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
            ax.annotate(names[k], (r.beat_time_rmse_ms, r[y]), fontsize=6.5, color="#555", xytext=(3, 2),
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
    axs[0].legend(fontsize=6.5, frameon=False, loc="upper right")
    fig.savefig(out / "tradeoff.pdf")


def deployment(plt, out):
    sr, ca = pd.read_csv(RESULTS / "sampling_rate.csv"), pd.read_csv(RESULTS / "causal.csv")
    ca = ca[ca.post == "clean"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 4.2), constrained_layout=True)
    rates = ["32", "64", "128", "250", "500"]
    x = np.arange(len(rates))
    for m, col, name, causal in (("calibrated", BLUE, "Calibrated linear", "calibrated_stream"),
                                 ("cnn", ORANGE, "Dilated CNN", "cnn_causal"),
                                 ("random_forest", GREEN, "Random forest (5)", "rf_causal")):
        for interp, ls in ((True, "-"), (False, ":")):
            r = sr[(sr.setting == "trained@500") & (sr.model == m) & (sr.interp == interp)].iloc[0]
            a.plot(x, r[rates].to_numpy(float), ls, marker="o", ms=3.5, color=col, lw=1.4, label=name if interp else None)
        g = ca[ca.model == causal].sort_values("lookahead")
        b.plot(g.lookahead.astype(int), g.rmssd_mae, "-o", ms=3.5, color=col, lw=1.4, label=name)
        b.axhline(ca[ca.model == f"offline_{m}"].rmssd_mae.iloc[0], color=col, lw=0.8, ls="--")
    a.plot([], [], "k-", lw=1, label="parabolic interpolation")
    a.plot([], [], "k:", lw=1, label="no interpolation")
    a.set_xticks(x, rates)
    a.set(xlabel="PPG sampling rate (Hz)", ylabel="RMSSD MAE (ms)", ylim=(1.2, 3.4))
    a.legend(fontsize=6.2, frameon=False, ncol=2, loc="upper right")
    b.set_yscale("log")
    b.set_yticks([1.5, 2, 3, 5, 7], ["1.5", "2", "3", "5", "7"])
    b.minorticks_off()
    b.set_xticks([0, 1, 2])
    b.set(xlabel="Look-ahead (beats)", ylabel="RMSSD MAE (ms)")
    b.legend(fontsize=6.2, frameon=False, loc="upper right", title="dashed: offline", title_fontsize=6.2)
    style(a, "(a)")
    style(b, "(b)")
    fig.savefig(out / "deployment.pdf")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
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
