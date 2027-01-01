#!/usr/bin/env python3
"""Tables II-VI, Figs. 1-2 (and the example of the visual summary) and every number of the Results section from the scores in results/ (no raw data needed).

    python benchmarks/paper.py [--scores results/scores.csv.gz] [--out paper]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"ridge": "Ridge", "knn": "$k$-NN", "rf": "Random forest", "et": "Extra trees", "gb": "Gradient boosting",
         "hgb": "Histogram boosting", "cal": "Calibrated linear", "cnn": "Dilated CNN"}
SIZE = {"ridge": ("22", "40"), "knn": ("250k beats", "250k beats"), "rf": ("4.7M", "5.1M"), "et": ("15.0M", "15.5M"),
        "gb": ("3.0k", "3.0k"), "hgb": ("10.7k", "10.7k"), "cal": ("202", "718"), "cnn": ("20.8k", "21.8k")}
INDICES = ("hr", "sdnn", "rmssd", "lf", "hf", "lfhf")
GREY, BLUE, ORANGE = "#7A8794", "#1F5FA8", "#D9822B"


def holm(p):
    p = np.asarray(p, float)
    o, q = np.argsort(p), np.empty(len(p))
    q[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return q


def paired(a, b):
    d = (a - b).dropna()
    return wilcoxon(d).pvalue if len(d) > 5 and (d != 0).any() else 1.0


class Surgery:
    """Per-patient values and errors (percent of the ECG value), with the two baselines fitted on the training folds."""

    def __init__(self, d):
        d = d[d.set == "surgery"]
        self.ref = d[d.model == "raw"].set_index("rec").sort_index()
        self.v = {k: d.pivot(index="rec", columns="model", values=k) for k in INDICES + ("pos_rms", "pos_rms_used")}
        for k in INDICES:
            t, m = self.ref[f"{k}_ref"], self.v[k]["median3"]
            const, recal = pd.Series(np.nan, t.index), pd.Series(np.nan, t.index)
            for f in self.ref.fold.unique():
                te = self.ref.fold == f
                tr = ~te & (t > 0) & (m > 0)
                b = np.polyfit(np.log(m[tr]), np.log(t[tr]), 1)
                const[te], recal[te] = t[tr].median(), np.exp(np.polyval(b, np.log(m[te])))
            self.v[k]["constant"], self.v[k]["recalibrated"] = const, recal
        self.e = {k: self.v[k].div(self.ref[f"{k}_ref"], axis=0).sub(1).abs() * 100 for k in INDICES}
        rng = np.random.default_rng(0)
        self.boot = rng.integers(0, len(self.ref), (1000, len(self.ref)))

    def ratio(self, m, k="rmssd"):
        return self.v[k][m] / self.ref[f"{k}_ref"]

    def within(self, m):
        return 100 * self.ratio(m).between(1 / 1.5, 1.5)

    def ci(self, x, f=np.nanmedian):
        x = x.reindex(self.ref.index).to_numpy()
        return np.percentile([f(x[i]) for i in self.boot], [2.5, 97.5])


def wearable(d, s):
    """Median error per subject (rows) and method (columns), with a constant from the other subjects in the same activity."""
    d = d[d.set == s]
    r = d[d.model == "raw"].set_index("rec")
    c = r.reset_index().assign(model="constant")
    c["rmssd"] = [r[(r["sub"] != x["sub"]) & (r.act == x.act)].rmssd_ref.median() for _, x in c.iterrows()]
    d = pd.concat([d, c])
    return d.assign(e=(d.rmssd / d.rmssd_ref - 1).abs() * 100).groupby(["sub", "model"]).e.median().unstack(), d


def typical(d, same=False):
    """Typical RMSSD error (%): per subject (rows; a surgical patient is one recording), by (timing point, method)."""
    a, b = ("rmssd_same", "rmssd_same_ref") if same else ("rmssd", "rmssd_ref")
    return d.assign(e=(d[a] / d[b] - 1).abs() * 100, model=d.model.str.replace("_surgery|_transfer", "", regex=True)
                    ).groupby(["sub", "point", "model"]).e.median().unstack([1, 2])


def recalibrated(d, m):
    """The output of a learner after a robust log-linear fit (least absolute errors) on the patients of the other folds."""
    x = d[d.model == m].set_index("rec")
    u, t, f = np.log(x.rmssd.to_numpy()), np.log(x.rmssd_ref.to_numpy()), x.fold.to_numpy()
    o, good = np.full(len(x), np.nan), np.isfinite(u) & np.isfinite(t)
    for k in np.unique(f):
        A, y, w = np.c_[np.ones(len(u)), u][good & (f != k)], t[good & (f != k)], 1.0
        for _ in range(60):
            w = np.broadcast_to(w, y.shape)
            b = np.linalg.lstsq(A * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
            w = 1 / np.maximum(np.abs(y - A @ b), 1e-3)
        o[f == k] = np.exp(b[0] + b[1] * u[f == k])
    return pd.Series(100 * np.abs(o / x.rmssd_ref.to_numpy() - 1), x.index)


# -------------------------------------------------------------------------------------------------------- tables
POINTS = {"peak": "Peak", "half": "Half height", "slope": "Steepest upstroke", "foot": "Foot"}


def table_points(P):
    """``P``: dataset -> (error as scored, error over the same beats)."""
    L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}ll" + "cc" * 3 + "@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{Surgery} & \multicolumn{2}{c}{Finger clip} & \multicolumn{2}{c@{}}{Wrist} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}", r"Correction & Pulse timed at & all & same & all & same & all & same \\"]
    groups = [("raw", "None", POINTS), ("median3", "Median-3", POINTS)] + [(m, n, ("peak", "slope")) for m, n in (
        ("cal", "Calibrated, I"), ("cal_shape", "Calibrated, I+S"), ("cnn", "CNN, I"), ("cnn_shape", "CNN, I+S"))]
    med = {s: [x.median() for x in v] for s, v in P.items()}
    best = {(s, i): min(med[s][i][p, m] for m, _, pts in groups for p in pts) for s in P for i in (0, 1)}
    for m, n, pts in groups:
        L.append(r"\midrule" if m in ("raw", "median3", "cal") else r"\addlinespace[1pt]")
        for p in pts:
            c = [(med[s][i][p, m], best[s, i]) for s in P for i in (0, 1)]
            L.append(f"{n if p == 'peak' else ''} & {POINTS[p]} & " + " & ".join(rf"\textbf{{{v:.1f}}}" if v == b else f"{v:.1f}" for v, b in c) + r" \\")
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}"])


def table_harm(before, after):
    """Who gets better and who gets worse, by the error before correction."""
    L = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule", r"Uncorrected & & Made & \multicolumn{2}{c@{}}{Typical error (\%)} \\",
         r"\cmidrule(l){4-5}", r"error & Patients & worse (\%) & before & after \\", r"\midrule"]
    before = before.round(6)                                    # scores are stored with few digits; keeps exact limits in the lower row
    for lo, hi, n in ((-1, 10, r"$\le$10\%"), (10, 20, r"10--20\%"), (20, 50, r"20--50\%"), (50, 100, r"50--100\%"), (100, np.inf, r"$>$100\%"), (-1, np.inf, "All")):
        k = (before > lo) & (before <= hi)
        if n == "All":
            L.append(r"\midrule")
        w = 100 * (after[k] > before[k]).mean()
        L.append(f"{n} & {k.sum():,} & {w:.1f} & {before[k].median():.1f} & {after[k].median():.1f} " + r"\\")
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}"])


def table_learners(S):
    cols = {"rmssd": "{:.1f}", "within": "{:.0f}", "sdnn": "{:.1f}", "hf": "{:.0f}", "lfhf": "{:.0f}", "pos_rms": "{:.1f}"}

    def value(m, c):
        return S.within(m).mean() if c == "within" else S.v["pos_rms"][m].median() if c == "pos_rms" else S.e[c][m].median()

    models = [f"{m}{s}_surgery" for m in NAMES for s in ("", "_shape")]
    best = {c: (max if c == "within" else min)(value(m, c) for m in models) for c in cols}

    def cell(m, c):
        x = value(m, c)
        t = cols[c].format(x)
        return rf"\textbf{{{t}}}" if x == best[c] else t

    L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lrr" + "cc" * 6 + "@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{Size} & \multicolumn{2}{c}{RMSSD error (\%)} & \multicolumn{2}{c}{Within $1.5\times$ (\%)} & "
         r"\multicolumn{2}{c}{SDNN error (\%)} & \multicolumn{2}{c}{HF error (\%)} & \multicolumn{2}{c}{LF/HF error (\%)} & "
         r"\multicolumn{2}{c}{Beat time (ms)} \\", "".join(rf"\cmidrule(lr){{{a}-{a + 1}}}" for a in range(2, 16, 2)),
         " & I & I+S" * 7 + r" \\", r"\midrule"]
    for m, n in (("constant", "Constant$^{a}$"), ("raw", "Uncorrected PRV"), ("median3", "Adaptive median-3"),
                 ("recalibrated", "Recalibrated median-3$^{b}$")):
        v = ["---" if c == "pos_rms" and m != "raw" else cols[c].format(value(m, c)) for c in cols]
        L.append(n + r" & \multicolumn{2}{c}{---} & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{x}}}" for x in v) + r" \\")
    L.append(r"\midrule")
    for m, n in NAMES.items():
        n += r"~\cite{changTowardECGEquivalentHRV2026}" if m == "hgb" else ""
        L.append(f"{n} & " + " & ".join(SIZE[m]) + " & " + " & ".join(cell(f"{m}{s}_surgery", c) for c in cols for s in ("", "_shape")) + r" \\")
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}"])


def table_upstroke(U, cW):
    """All eight learners with pulses timed at the steepest upstroke. ``U``: dataset -> typical errors there; ``cW``: constants for the wearables."""
    med = {s: u.median() for s, u in U.items()}
    cols = [("surgery", "{}{}", 1)] + [(s, t, 0) for s, own in (("finger clip", "finger_clip"), ("wrist", "wrist")) for t in ("{}{}_" + own, "{}{}")]
    low = {s: min(med[s][t.format(m, x)] for q, t, _ in cols if q == s for m in NAMES for x in ("", "_shape")) for s in U}
    L = [r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{@{}l" + "cc" * 5 + "@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{Surgery} & \multicolumn{4}{c}{Finger clip (22)} & \multicolumn{4}{c@{}}{Wrist (15)} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-7}\cmidrule(l){8-11}", r"Trained on & \multicolumn{2}{c}{Surgery}" + r" & \multicolumn{2}{c}{Own} & \multicolumn{2}{c}{Surgery}" * 2 + r" \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(l){10-11}", " & I & I+S" * 5 + r" \\", r"\midrule"]
    for m, n in (("constant", "Constant$^{a}$"), ("raw", "Uncorrected PRV"), ("median3", "Adaptive median-3")):
        v = [cW[s] if m == "constant" else med[s][m] for s in U]
        L.append(n + " & " + " & ".join(rf"\multicolumn{{{w}}}{{c}}{{{x:.0f}}}" for w, x in zip((2, 4, 4), v)) + r" \\")
    L.append(r"\midrule")
    for m, n in NAMES.items():
        v = [(med[s][t.format(m, x)], low[s]) for s, t, _ in cols for x in ("", "_shape")]
        L.append(f"{n} & " + " & ".join(rf"\textbf{{{a:.0f}}}" if a == b else f"{a:.0f}" for a, b in v) + r" \\")
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}"])


A_ROWS = (("raw", "Uncorrected PRV"), ("median3", "Adaptive median-3"), ("cal", "Calibrated, I"), ("cal_shape", "Calibrated, I+S"), ("cnn", "CNN, I"), ("cnn_shape", "CNN, I+S"))


def table_activity(A, U):
    """Errors on the finger clip by activity, and how many subjects a correction made worse or left far off."""
    a = A.median().unstack("act")
    L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{Finger clip, error (\%)} & \multicolumn{2}{c}{Made worse} & \multicolumn{2}{c@{}}{Worst subject (\%)} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}", r" & sit & walk & run & finger & wrist & finger & wrist \\", r"\midrule"]
    for m, n in A_ROWS:
        c = [rf"\textbf{{{a[k][m]:.1f}}}" if a[k][m] == a[k][[q for q, _ in A_ROWS]].min() else f"{a[k][m]:.1f}" for k in ("sit", "walk", "run")]
        F, W = U["finger clip"], U["wrist"]
        c += ["---", "---"] if m == "raw" else [f"{(u[m] > u['raw']).sum()}/{len(u)}" for u in (F, W)]
        L.append(f"{n} & " + " & ".join(c + [f"{u[m].max():.0f}" for u in (F, W)]) + r" \\" + (r" \midrule" if m == "median3" else ""))
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}"])


# ------------------------------------------------------------------------------------------------------- figures
def fig_range(plt, S, out, panels, name):
    """RMSSD from the PPG against the ECG over the whole range, one point per patient; medians and middle halves of equal steps."""
    t = S.ref.rmssd_ref
    edges = np.exp(np.linspace(np.log(1.9), np.log(170), 10))
    fig, axes = plt.subplots(1, len(panels), figsize=(7.1, 2.85), layout="constrained", sharex=True, sharey=True)
    lim = np.array([1.2, 260])
    for ax, (m, title, c) in zip(axes, panels):
        y = S.v["rmssd"][m]
        band = ax.fill_between(lim, lim / 1.5, lim * 1.5, color="#ECECEC", lw=0, zorder=0)
        eq, = ax.plot(lim, lim, color="#444444", lw=0.9, ls="--", zorder=1)
        ax.scatter(t, y.clip(lim[0] * 1.03, lim[1] / 1.03), s=3.5, color=c, alpha=0.28, lw=0, rasterized=True, zorder=2)
        for lo, hi in zip(edges[:-1], edges[1:]):
            k = (t >= lo) & (t < hi)
            q = np.nanpercentile(y[k], [25, 50, 75])
            med = ax.errorbar(np.sqrt(lo * hi), q[1], [[q[1] - q[0]], [q[2] - q[1]]], fmt="o", color="black", mfc="white", mew=1.1, ms=4.2, lw=1.1, capsize=2, zorder=3)
        r = np.corrcoef(np.log(t), np.log(y))[0, 1]
        ax.text(0.97, 0.04, f"{S.within(m).mean():.0f}% within 1.5×\nr = {r:.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5)
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, title=title, aspect="equal")
        for f in (ax.set_xticks, ax.set_yticks):
            f([2, 5, 10, 20, 50, 100, 200], ["2", "5", "10", "20", "50", "100", "200"])
        ax.minorticks_off()
    axes[0].set_ylabel("RMSSD from PPG (ms)")
    axes[len(axes) // 2].set_xlabel("RMSSD from ECG (ms)")
    fig.legend([eq, band, med], ["Equal to ECG", "Within 1.5×", "Median and middle half of patients"], loc="outside lower center", ncols=3)
    fig.savefig(out / name, dpi=400)


def figures(S, example, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.bbox": "tight"})
    b = pd.read_csv(example)
    fig, ax = plt.subplots(figsize=(3.35, 2.0), layout="constrained")
    ax.plot(b.beat, b.ppg, "-o", color=ORANGE, lw=1, ms=2.2, label="PPG, uncorrected")
    ax.plot(b.beat, b.corrected, color=BLUE, lw=1.6, label="PPG, corrected")
    ax.plot(b.beat, b.ecg, "--", color="#111111", lw=1.1, label="ECG")
    ax.set(xlabel="Beat", ylabel="Interval (ms)")
    fig.legend(loc="outside upper center", ncols=3, handlelength=1.6, columnspacing=1)
    fig.savefig(out / "example.pdf")

    e, pos = S.e["rmssd"], S.v["pos_rms"].median()
    med = e.median()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.95, 2.8), layout="constrained", width_ratios=(1.1, 1))
    order = sorted(NAMES, key=lambda m: med[f"{m}_shape_surgery"])
    for y, m in zip(range(7, -1, -1), order):
        for s, c, mk, dy in (("", GREY, "o", 0.13), ("_shape", BLUE, "D", -0.13)):
            lo, hi = S.ci(e[f"{m}{s}_surgery"])
            ax.plot([lo, hi], [y + dy] * 2, color=c, lw=1.3)
            ax.plot(med[f"{m}{s}_surgery"], y + dy, mk, color=c, ms=4.5)
    for m, t, ha, dx in (("median3", "Median-3", "left", 4), ("recalibrated", "Recalibrated", "right", -4)):
        ax.axvline(med[m], color="#999999", ls=":", lw=1, zorder=0)
        ax.annotate(t, (med[m], 7.6), (dx, 1), textcoords="offset points", ha=ha, va="bottom", fontsize=7.5, color="#6B6B6B")
    ax.set_yticks(range(7, -1, -1), [NAMES[m] for m in order])
    ax.set(xlabel="Typical RMSSD error (%)", ylim=(-0.5, 7.6), xlim=(14, 48))

    def at(m, s):
        return pos[f"{m}{s}_surgery"], med[f"{m}{s}_surgery"]

    for m in NAMES:
        net = m in ("cnn", "cal")
        bx.plot(*zip(at(m, ""), at(m, "_shape")), color=BLUE if net else "#B5BCC4", lw=1.2 if net else 0.8, zorder=1)
        bx.plot(*at(m, ""), "o", color=GREY, ms=4.5)
        bx.plot(*at(m, "_shape"), "D", color=BLUE, ms=4.5)
        if net:
            bx.plot(*zip(at(m, "_lam0"), at(m, "_shape_lam0")), "--", color=BLUE, lw=0.9, zorder=1)
            bx.plot(*at(m, "_lam0"), "o", mfc="white", mec=GREY, ms=5)
            bx.plot(*at(m, "_shape_lam0"), "D", mfc="white", mec=BLUE, ms=5)
    for m, s, t, dx, dy, ha in (("cnn", "", "CNN", 6, -3, "left"), ("cal", "", "Calibrated", 4, 5, "right"), ("cnn", "_shape", "CNN", 6, -6, "left"),
                                ("cal", "_shape", "Calibrated", -6, -4, "right"), ("knn", "_shape", "$k$-NN", 6, -3, "left"),
                                ("ridge", "", "Ridge", 6, -3, "left"), ("cnn", "_shape_lam0", "CNN, $\\lambda$=0", -6, 2, "right"),
                                ("cal", "_shape_lam0", "Calibrated, $\\lambda$=0", -6, -3, "right"), ("et", "_shape", "Extra trees", -6, -6, "right")):
        bx.annotate(t, at(m, s), (dx, dy), textcoords="offset points", ha=ha, fontsize=7.5, color="#333333")
    bx.set(xlabel="Beat-time error (ms)", ylabel="Typical RMSSD error (%)", xlim=(5.8, 9.6), ylim=(14, 45))
    key = [plt.Line2D([], [], ls="", marker=mk, color=c, mfc=f, ms=4.5, label=t) for mk, c, f, t in (
        ("o", GREY, GREY, "Intervals"), ("D", BLUE, BLUE, "Intervals + pulse shape"), ("s", "#444444", "white", "Open: trained without the RMSSD term ($\\lambda$=0)"))]
    fig.legend(handles=key, loc="outside upper center", ncols=3)
    ax.text(-0.40, 1.02, "a", transform=ax.transAxes, weight="bold", fontsize=9.5)
    bx.text(-0.16, 1.02, "b", transform=bx.transAxes, weight="bold", fontsize=9.5)
    fig.savefig(out / "learners.pdf")

    fig_range(plt, S, out, (("raw", "Uncorrected PPG", ORANGE), ("cnn_surgery", "CNN, intervals only", GREY), ("cnn_shape_surgery", "CNN + pulse shape", BLUE)), "range.pdf")
    plt.close("all")


# --------------------------------------------------------------------------------------------- numbers in the text
def numbers(S, W, low) -> str:
    o, e = [], S.e["rmssd"]

    def med(m, k="rmssd"):
        lo, hi = S.ci(S.e[k][m])
        return f"{S.e[k][m].median():.1f}% ({lo:.1f}-{hi:.1f})"

    o.append(f"SURGERY, {len(S.ref)} patients; medians with 95% bootstrap intervals")
    for m in ("raw", "median3", "recalibrated", "constant", "cal_surgery", "cnn_surgery", "cal_shape_surgery", "cnn_shape_surgery"):
        r = np.log(S.ratio(m))
        o.append(f"  {m:20s} RMSSD error {med(m)}, within 1.5x {S.within(m).mean():.0f}%, limits of agreement x{np.exp(r.mean() - 1.96 * r.std()):.2f} to x{np.exp(r.mean() + 1.96 * r.std()):.2f}")
    for k in ("rmssd", "sdnn"):
        p = holm([paired(S.e[k][f"{m}_shape_surgery"], S.e[k][f"{m}_surgery"]) for m in NAMES])
        o.append(f"  pulse shape, {k}: " + ", ".join(f"{m} {S.e[k][f'{m}_surgery'].median():.1f} -> {S.e[k][f'{m}_shape_surgery'].median():.1f} (p={q:.1g})" for m, q in zip(NAMES, p)))
    others = [m for m in e if m != "cnn_shape_surgery" and m.endswith("_shape_surgery")]
    o.append(f"  CNN with shape against each other learner with shape: largest adjusted p {max(holm([paired(e['cnn_shape_surgery'], e[m]) for m in others])):.1g}")
    q = pd.qcut(S.ref.rmssd_ref, 4)
    o.append("  CNN with shape, median bias by quarter of ECG RMSSD: " + ", ".join(f"{100 * (v - 1):+.0f}%" for v in S.ratio("cnn_shape_surgery").groupby(q, observed=True).median()))
    st = S.ref.strict.astype(bool)
    o.append(f"  strict subset ({st.sum()}): CNN with shape {e['cnn_shape_surgery'][st].median():.1f}%, within 1.5x {S.within('cnn_shape_surgery')[st].mean():.0f}%")
    o.append("  trained on beat timing alone: " + ", ".join(f"{m} {e[f'{m}_lam0_surgery'].median():.1f}% at {S.v['pos_rms'][f'{m}_lam0_surgery'].median():.1f} ms" for m in ("cnn", "cnn_shape", "cal", "cal_shape")))
    o.append(f"    CNN, with against without shape: p={paired(e['cnn_shape_lam0_surgery'], e['cnn_lam0_surgery']):.1g}")
    m20 = [m for m in e if m.endswith("_surgery")]
    r = spearmanr(S.v["pos_rms"][m20].median(), e[m20].median())
    o.append(f"  beat-time against RMSSD error over {len(m20)} models: Spearman {r.statistic:.2f}, p={r.pvalue:.2f}")
    raw_t = S.v["pos_rms"]
    o.append(f"  beat-time error, median ms: uncorrected {raw_t['raw'].median():.1f}; without -> with shape: " + ", ".join(
        f"{m} {raw_t[f'{m}_surgery'].median():.1f} -> {raw_t[f'{m}_shape_surgery'].median():.1f}" for m in NAMES)
        + f"; largest adjusted p {max(holm([paired(raw_t[f'{m}_shape_surgery'], raw_t[f'{m}_surgery']) for m in NAMES])):.2g}")
    used_t = S.v["pos_rms_used"]
    o.append(f"  the same over the beats used for HRV: uncorrected {used_t['raw'].median():.1f}; " + ", ".join(
        f"{m} {used_t[f'{m}_surgery'].median():.1f} -> {used_t[f'{m}_shape_surgery'].median():.1f}" for m in NAMES)
        + f"; largest adjusted p {max(holm([paired(used_t[f'{m}_shape_surgery'], used_t[f'{m}_surgery']) for m in NAMES])):.2g}")
    irr = S.ref.irregular >= 0.05
    for n, k in ((f"irregular rhythm ({irr.sum()})", irr), (f"other patients ({(~irr).sum()})", ~irr)):
        o.append(f"  {n}: uncorrected {e['raw'][k].median():.1f}%, median-3 {e['median3'][k].median():.1f}%; " + ", ".join(
            f"{m} {e[f'{m}_surgery'][k].median():.1f} -> {e[f'{m}_shape_surgery'][k].median():.1f} (p={paired(e[f'{m}_shape_surgery'][k], e[f'{m}_surgery'][k]):.1g})" for m in NAMES))
    for s, (u, d) in W.items():
        b = d.groupby(["sub", "model"]).pos_rms.median().unstack()
        o.append(f"\n{s.upper()}, beat-time error, trained on surgery, median ms: uncorrected {b['raw'].median():.1f}; " + ", ".join(
            f"{m} {b[f'{m}_transfer'].median():.1f} -> {b[f'{m}_shape_transfer'].median():.1f}" for m in NAMES)
            + f"; largest adjusted p {max(holm([paired(b[f'{m}_shape_transfer'], b[f'{m}_transfer']) for m in NAMES])):.2g}")
        tag, main = s.replace(" ", "_"), "cnn_shape_transfer"
        g = np.random.default_rng(0).integers(0, len(u), (2000, len(u)))
        lo, hi = np.percentile(np.median(u[main].to_numpy()[g], 1), [2.5, 97.5])
        o.append(f"\n{s.upper()}, {len(u)} subjects; CNN with shape trained on surgery {u[main].median():.1f}% ({lo:.1f}-{hi:.1f})")
        base = ["raw", "median3", "constant", "cnn_transfer"]
        o.append("  against " + ", ".join(f"{m} {u[m].median():.1f}% (p={q:.2g})" for m, q in zip(base, holm([paired(u[main], u[m]) for m in base]))))
        if s == "finger clip":
            x = d[d.model == main]
            o.append("  by activity: " + ", ".join(f"{a} {v:.1f}%" for a, v in ((x.rmssd / x.rmssd_ref - 1).abs() * 100).groupby(x.act).median().items()))
        else:
            x = d[d.model == main]
            v = ((x.rmssd / x.rmssd_ref - 1).abs() * 100).groupby(pd.cut(x.used, [0, 0.35, 0.55, 1]), observed=True).median()
            o.append("  by usable share of the window: " + ", ".join(f"{a} {b:.0f}%" for a, b in v.items()))
        for g_ in (tag, "transfer"):
            c = sum(u[f"{m}_shape_{g_}"] - u[f"{m}_{g_}"] for m in NAMES) / len(NAMES)
            o.append(f"  shape, mean over learners, trained on {'surgery' if g_ == 'transfer' else 'the same dataset'}: {c.median():+.1f} points (p={wilcoxon(c).pvalue:.2g})")
        c = sum(u[f"{m}{x}_{tag}"] - u[f"{m}{x}_transfer"] for m in NAMES for x in ("", "_shape")) / 16
        o.append(f"  own minus surgery training, mean over learners: {c.median():+.1f} points (p={wilcoxon(c).pvalue:.2g})")
    if low is not None:
        o.append("\nSAMPLING RATE, median RMSSD error (%)")
        low = low.assign(e=(low.rmssd / low.rmssd_ref - 1).abs() * 100)
        o.append(low.groupby(["rate", "model"]).e.median().unstack().round(1).to_string())
    return "\n".join(o)


def more_numbers(S, d, P, variants) -> str:
    o, e = ["\nRECALIBRATED on the other folds, RMSSD error (%), intervals -> with shape"], S.e["rmssd"]
    r = {(m, x): recalibrated(d[d.set == "surgery"], f"{m}{x}_surgery") for m in NAMES for x in ("", "_shape")}
    p = holm([paired(r[m, "_shape"], r[m, ""]) for m in NAMES])
    o += [f"  {m}: {r[m, ''].median():.1f} -> {r[m, '_shape'].median():.1f} (adjusted p={q:.2g}, better in {100 * (r[m, '_shape'] < r[m, '']).mean():.0f}%)" for m, q in zip(NAMES, p)]
    c = holm([paired(r["cnn", "_shape"], r[m, "_shape"]) for m in NAMES if m != "cnn"])
    o.append(f"  CNN with shape against each other learner with shape: largest adjusted p {max(c):.1g}")
    b, a = e["raw"], e["cnn_shape_surgery"]
    o.append(f"\nWHO GETS WORSE with the CNN with shape: {100 * (a > b).mean():.0f}% of patients")
    for lo in (0.05, 0.20):
        k = S.ref.irregular >= lo
        o.append(f"  at least {100 * lo:.0f}% irregular intervals ({k.sum()}): " + ", ".join(f"{m} {e[m][k].median():.1f}%" for m in ("raw", "median3", "cnn_shape_surgery", "cal_shape_surgery")))
    q = S.ratio("cnn_shape_surgery", "sdnn")
    g = np.log(q)
    o.append(f"  SDNN, CNN with shape: off by more than 10% in {100 * ((q - 1).abs() > 0.1).mean():.0f}%, by more than 20% in {100 * ((q - 1).abs() > 0.2).mean():.0f}% of patients; "
             f"limits of agreement x{np.exp(g.mean() - 1.96 * g.std()):.2f} to x{np.exp(g.mean() + 1.96 * g.std()):.2f}")
    i = d[d.set == "surgery"].pivot(index="rec", columns="model", values="int_rms")
    o.append("  interval error, median ms: " + ", ".join(f"{m} {i[m].median():.1f}" for m in ("raw", "cnn_surgery", "cnn_shape_surgery")) + f"; better with the CNN with shape in {100 * (i.cnn_shape_surgery < i.raw).mean():.0f}%")
    o.append("\nTIMING POINT, typical RMSSD error (%): as scored | over the same beats")
    learned = ["cal", "cal_shape", "cnn", "cnn_shape"]
    for s, (u, v) in P.items():
        o.append(f"  {s} ({len(u)})")
        for p_ in POINTS:
            o.append(f"    {p_:5s} " + ", ".join(f"{m} {u[p_, m].median():.1f} | {v[p_, m].median():.1f}" for m in ("raw", "median3", *learned) if (p_, m) in u))
        for name, x in (("as scored", u), ("same beats", v)):
            o.append(f"    {name}, steepest upstroke, against median-3 there, adjusted p: " + ", ".join(
                f"{m} {t:.2g}" for m, t in zip(learned, holm([paired(x["slope", m], x["slope", "median3"]) for m in learned]))))
            o.append(f"    {name}, steepest upstroke against peak, adjusted p: " + ", ".join(
                f"{m} {t:.2g}" for m, t in zip(["raw", "median3", *learned], holm([paired(x["slope", m], x["peak", m]) for m in ["raw", "median3", *learned]]))))
            o.append(f"    {name}, CNN with shape, steepest upstroke: against the peak version of median-3 p={paired(x['slope', 'cnn_shape'], x['peak', 'median3']):.2g}")
        g = np.random.default_rng(0).integers(0, len(u), (2000, len(u)))
        o.append("    steepest upstroke, 95% intervals: " + ", ".join("{} {:.1f}-{:.1f}".format(m, *np.nanpercentile(np.nanmedian(u["slope", m].to_numpy()[g], 1), [2.5, 97.5])) for m in ("raw", "median3", *learned)))
    if variants is not None:
        v = variants.assign(e=(variants.rmssd / variants.rmssd_ref - 1).abs() * 100)
        x = v[v.set == "surgery"].pivot(index="rec", columns="model", values="e")
        t = v[v.set == "surgery"].pivot(index="rec", columns="model", values="pos_rms")
        o.append("\nVARIANTS in surgery: RMSSD error (%), beat-time error (ms)")
        o += [f"  {m}: {x[m].median():.1f}, {t[m].median():.1f}" for m in x if m not in ("raw", "median3")]
        for n in ("cnn", "cal"):
            o.append(f"  {n}: timing only against intervals p={paired(x[f'{n}_shape_timing_surgery'], e[f'{n}_surgery']):.2g}, form only against intervals p={paired(x[f'{n}_shape_form_surgery'], e[f'{n}_surgery']):.2g}, "
                     f"all six against timing p={paired(e[f'{n}_shape_surgery'], x[f'{n}_shape_timing_surgery']):.2g}, all six against form p={paired(e[f'{n}_shape_surgery'], x[f'{n}_shape_form_surgery']):.2g}")
        for s in ("finger clip", "wrist"):
            w = v[v.set == s].groupby(["sub", "model"]).e.median().unstack().median()
            o.append(f"  {s}: " + ", ".join(f"{m} {w[m]:.1f}" for m in w.index))
    return "\n".join(o)


def upstroke_numbers(U, V, A, R, pts) -> str:
    """Tests behind the upstroke tables. ``U``, ``V``: errors as scored and over the same beats; ``R``: recalibrated errors in surgery."""
    both = [m + x for m in NAMES for x in ("", "_shape")]
    o = ["\nALL EIGHT LEARNERS AT THE STEEPEST UPSTROKE"]
    for s, u in U.items():
        for n, x in (("as scored", u), ("same beats", V[s])):
            q = holm([paired(x[m], x["median3"]) for m in both])
            o.append(f"  {s}, {n}: median-3 {x['median3'].median():.1f}; " + ", ".join(f"{m} {x[m].median():.1f} (p={p:.2g})" for m, p in zip(both, q)) + "  [against median-3, adjusted over 16]")
        q = holm([paired(u[f"{m}_shape"], u[m]) for m in NAMES])
        o.append(f"  {s}, shape against intervals alone, adjusted p: " + ", ".join(f"{m} {p:.2g}" for m, p in zip(NAMES, q)))
        best = min(both, key=lambda m: u[m].median())
        rest = [m for m in both if m != best]
        o.append(f"  {s}, best {best}, against the others, adjusted p: " + ", ".join(f"{m} {p:.2g}" for m, p in zip(rest, holm([paired(u[best], u[m]) for m in rest]))))
    for s, own in (("finger clip", "finger_clip"), ("wrist", "wrist")):
        u = U[s]
        c = sum(u[f"{m}_{own}"] - u[m] for m in both) / 16
        g = np.random.default_rng(0).integers(0, len(u), (2000, len(u)))
        q = holm([paired(u[f"{m}_{own}"], u["median3"]) for m in both])
        o.append(f"  {s}, trained on the same dataset: " + ", ".join("{} {:.1f} ({:.1f}-{:.1f}; p={:.2g})".format(m, u[f"{m}_{own}"].median(), *np.percentile(np.median(u[f"{m}_{own}"].to_numpy()[g], 1), [2.5, 97.5]), p)
                                                                         for m, p in zip(both, q)) + "  [against median-3, adjusted over 16]")
        o.append(f"  {s}, own minus surgery training, mean over learners: {c.median():+.1f} points (p={wilcoxon(c).pvalue:.2g}); shape, own training, lower in "
                 f"{sum(u[f'{m}_shape_{own}'].median() < u[f'{m}_{own}'].median() for m in NAMES)} of 8 learners")
    o.append("  recalibrated, surgery: " + ", ".join(f"{m} {x.median():.1f}" for m, x in R.items()))
    q = holm([paired(R["cnn_shape"], R[m]) for m in both if m != "cnn_shape"])
    o.append(f"    CNN with shape against every other, largest adjusted p {max(q):.2g}; shape against intervals, adjusted p: "
             + ", ".join(f"{m} {p:.2g}" for m, p in zip(NAMES, holm([paired(R[f'{m}_shape'], R[m]) for m in NAMES]))))
    o.append("FINGER CLIP BY ACTIVITY, steepest upstroke, median error (%) and unadjusted p against median-3")
    for k in ("sit", "walk", "run"):
        o.append(f"  {k} ({A[k, 'raw'].notna().sum()}): " + ", ".join(f"{m} {A[k, m].median():.1f} (p={paired(A[k, m], A[k, 'median3']):.2g})" for m in ("raw", "median3", *both, *(f"{m}_finger_clip" for m in both))))
    x = pts[(pts.point == "slope") & (pts.set == "wrist")]
    o.append(f"WRIST at the upstroke: {x.rec.nunique()} windows, usable {100 * x[x.model == 'raw'].used.median():.0f}%; mean absolute RMSSD error, ms: "
             + ", ".join(f"{m} {(x[x.model.isin([m, m + '_transfer'])].pipe(lambda z: (z.rmssd - z.rmssd_ref).abs())).mean():.1f}" for m in ("raw", "median3", *both)))
    return "\n".join(o)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, default=ROOT / "results/scores.csv.gz")
    ap.add_argument("--low-rate", type=Path, default=ROOT / "results/scores_low_rate.csv.gz")
    ap.add_argument("--points", type=Path, default=ROOT / "results/scores_points.csv.gz")
    ap.add_argument("--variants", type=Path, default=ROOT / "results/scores_variants.csv.gz")
    ap.add_argument("--example", type=Path, default=ROOT / "results/example_beats.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "paper")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(a.scores, low_memory=False)
    S, W = Surgery(d), {s: wearable(d, s) for s in ("finger clip", "wrist")}
    (a.out / "table_learners.tex").write_text(table_learners(S))
    t = numbers(S, W, pd.read_csv(a.low_rate) if a.low_rate.exists() else None)
    (a.out / "table_harm.tex").write_text(table_harm(S.e["rmssd"]["raw"], S.e["rmssd"]["cnn_shape_surgery"]))
    if a.points.exists():
        x = d[d.model.isin(["raw", "median3"]) | d.model.str.fullmatch(r"(cnn|cal)(_shape)?_(surgery|transfer)")].assign(point="peak")
        x = x[(x.set == "surgery") | ~x.model.str.endswith("_surgery")]
        x = pd.concat([x, pd.read_csv(a.points, low_memory=False)])
        P = {s: (typical(x[x.set == s]), typical(x[x.set == s], same=True)) for s in ("surgery", "finger clip", "wrist")}
        (a.out / "table_points.tex").write_text(table_points(P))
        pts = pd.read_csv(a.points, low_memory=False)
        U, V = ({s: v[i]["slope"] for s, v in P.items()} for i in (0, 1))
        y = pts[(pts.point == "slope") & (pts.set == "finger clip")]
        A = y.assign(e=(y.rmssd / y.rmssd_ref - 1).abs() * 100, model=y.model.str.replace("_transfer", "")).pivot_table(index="sub", columns=["act", "model"], values="e")
        (a.out / "table_upstroke.tex").write_text(table_upstroke(U, {s: W[s][0]["constant"].median() if s in W else S.e["rmssd"]["constant"].median() for s in U}))
        (a.out / "table_activity.tex").write_text(table_activity(A, U))
        sl = pts[(pts.point == "slope") & (pts.set == "surgery")]
        R = {m + x: recalibrated(sl, f"{m}{x}_surgery") for m in NAMES for x in ("", "_shape")}
        t += "\n" + more_numbers(S, d, P, pd.read_csv(a.variants, low_memory=False) if a.variants.exists() else None) + "\n" + upstroke_numbers(U, V, A, R, pts)
    (a.out / "numbers.txt").write_text(t + "\n")
    print(t)
    figures(S, a.example, a.out)
    print(f"\nwrote the tables, figures and numbers.txt to {a.out}")


if __name__ == "__main__":
    main()
