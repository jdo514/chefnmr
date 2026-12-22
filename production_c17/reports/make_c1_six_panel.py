#!/usr/bin/env python3
"""Generate the C1 six-panel ChefNMR figure in the established C1/C2 reference style.

Usage on indium (where actual C1 evaluator summaries exist):
  cd ~/spec2mol-chefnmr
  ./venv/bin/python reports/make_c1_six_panel.py \\
    --root . --out reports/experimental_c1_c2_stats_20261110/absolute_figures

This is read-only: it loads the 8 original C1 results/*/summary.csv files.
No inference, HTCondor changes, or modification of training files.

For a provisional visual proof when complete C1 values are not locally present:
  python make_c1_six_panel.py --preview --out /tmp/c1_sixpanel
This intentionally leaves four panels marked as unavailable rather than
fabricating the missing measurements.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator

RUN = "aug723_ref728_experimental_full_v1"
NS = {"bmrb100": 79, "specteach": 213}
C1_COUNTS = {
    ("bmrb100", 0, "augmented"): (24, 45),
    ("bmrb100", 0, "reference"): (15, 31),
    ("bmrb100", 2, "augmented"): (29, 43),
    ("bmrb100", 2, "reference"): (15, 27),
    ("specteach", 0, "augmented"): (135, 185),
    ("specteach", 0, "reference"): (102, 153),
    ("specteach", 2, "augmented"): (147, 182),
    ("specteach", 2, "reference"): (115, 146),
}
METRICS = [
    ("top1_exact", "Top-1 exact structure match"),
    ("oracle_top10", "Oracle Top-10 coverage"),
    ("oracle_top5", "Oracle Top-5 coverage"),
    ("first_tanimoto", "First-candidate Tanimoto similarity"),
    ("best_tanimoto", "Best-of-10 Tanimoto similarity"),
    ("valid_fraction", "Chemically valid generated candidates"),
]
TEAL = "#087E8B"
DARK = "#29323C"
CONNECT = "#A9B3BB"
GRID = "#E5EAED"
MUTED = "#647078"
WHITE = "#FFFFFF"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11.2,
    "axes.titlesize": 14.4, "axes.titleweight": "bold", "axes.labelsize": 12,
    "xtick.labelsize": 10.5, "ytick.labelsize": 11.5,
    "figure.facecolor": WHITE, "axes.facecolor": WHITE,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "savefig.facecolor": WHITE,
    "axes.spines.top": False, "axes.spines.right": False,
})


def read_actual_c1(root: Path):
    base = root / "logs" / "experimental_comparisons" / RUN / "results"
    data, rows = {}, []
    for ds, n in NS.items():
        for cfg in (0, 2):
            for model in ("augmented", "reference"):
                path = base / f"{ds}_{model}_cfg{cfg}" / "summary.csv"
                if not path.is_file():
                    raise FileNotFoundError(f"C1 source summary not found: {path}")
                with path.open(newline="") as f:
                    items = list(csv.DictReader(f))
                # Only the NMR-informed, shuffled order condition, as in the published C1 figure.
                matches = [r for r in items if r.get("condition") == "experimental"
                           and r.get("atom_order") == "shuffled"]
                if len(matches) != 1:
                    raise ValueError(f"Expected one supplied-spectrum shuffled row in {path}, got {len(matches)}")
                r = matches[0]
                if r.get("dataset", "").lower() != ds or int(r.get("n_molecules", -1)) != n:
                    raise ValueError(f"Dataset/n mismatch in {path}")
                vals = {}
                for key, _ in METRICS:
                    field = ("valid_candidate_fraction" if key == "valid_fraction"
                             and "valid_fraction" not in r else key)
                    if field not in r:
                        raise ValueError(f"Missing metric {field} in {path}")
                    v = float(r[field])
                    if not (0.0 <= v <= 1.0):
                        raise ValueError(f"Metric out of range {field}={v} in {path}")
                    vals[key] = v
                top1, oracle10 = C1_COUNTS[ds, cfg, model]
                if abs(vals["top1_exact"] * n - top1) > 0.00001:
                    raise ValueError(f"Top-1 aggregate check failed: {path}")
                if abs(vals["oracle_top10"] * n - oracle10) > 0.00001:
                    raise ValueError(f"Oracle10 aggregate check failed: {path}")
                if not (vals["top1_exact"] <= vals["oracle_top5"] + 1e-9
                        <= vals["oracle_top10"] + 2e-9):
                    raise ValueError(f"Oracle rank consistency failed in {path}")
                data[ds, cfg, model] = vals
                rows.append({"dataset": ds, "cfg": cfg, "model": model, "n_molecules": n,
                             **vals, "source": str(path),
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
                print(f"VERIFIED {ds:9s} CFG{cfg} {model:9s}: Top1={top1}/{n}, Oracle10={oracle10}/{n}")
    print("PASS: all eight original C1 summary files verified; all six metrics available")
    print("C1_SUMMARY_CSV_BEGIN")
    print("dataset,cfg,model,top1_exact,oracle_top10,oracle_top5,first_tanimoto,best_tanimoto,valid_fraction")
    for row in rows:
        print(",".join([str(row[k]) for k in
             ("dataset", "cfg", "model", "top1_exact", "oracle_top10",
              "oracle_top5", "first_tanimoto", "best_tanimoto", "valid_fraction")]))
    print("C1_SUMMARY_CSV_END")
    return data, rows


def preview_c1():
    data = {}
    for (ds, cfg, model), (top1, oracle10) in C1_COUNTS.items():
        n = NS[ds]
        data[ds, cfg, model] = {"top1_exact": top1 / n, "oracle_top10": oracle10 / n}
    return data


def draw_panel(ax, data, metric, letter, preview):
    positions = (3.2, 2.24, 0.70, -0.26)
    cats = (("bmrb100", 0), ("bmrb100", 2), ("specteach", 0), ("specteach", 2))
    for y, (ds, cfg) in zip(positions, cats):
        if metric not in data[ds, cfg, "reference"] or metric not in data[ds, cfg, "augmented"]:
            continue
        ref = data[ds, cfg, "reference"][metric] * 100
        aug = data[ds, cfg, "augmented"][metric] * 100
        ax.plot((ref, aug), (y, y), color=CONNECT, linewidth=3.0, solid_capstyle="round", zorder=3)
        ax.scatter([ref], [y], s=108, facecolor=WHITE, edgecolor=DARK, linewidth=1.95, zorder=5)
        ax.scatter([aug], [y], s=108, facecolor=TEAL, edgecolor=TEAL, linewidth=0, zorder=6)
        delta = aug - ref
        # Percentage points are appropriate for accuracy/validity; ×100 Tanimoto uses score points.
        unit = "pts" if "tanimoto" in metric else "pp"
        ax.annotate(f"{delta:+.1f} {unit}", xy=(max(ref, aug), y), xytext=(7.5, 0),
                    textcoords="offset points", ha="left", va="center",
                    fontweight="bold", fontsize=10.6,
                    color=TEAL if delta >= 0 else DARK, clip_on=False, zorder=7)
    if preview and not any(metric in data[ds, cfg, "reference"] for ds, cfg in cats):
        ax.text(.50, .48, "C1 measurements are on indium\nRun the included script there to populate this panel",
                ha="center", va="center", transform=ax.transAxes, fontsize=11.3,
                color=MUTED, linespacing=1.75, style="italic")
    ax.axhline(1.46, color=GRID, linewidth=1.2, zorder=1)
    ax.set_xlim(0, 122)
    ax.set_ylim(-.85, 3.84)
    ax.set_yticks(positions, ["BMRB100   ·   CFG 0", "BMRB100   ·   CFG 2",
                              "SpecTeach   ·   CFG 0", "SpecTeach   ·   CFG 2"])
    ax.tick_params(axis="y", labelsize=11.5)
    ax.xaxis.set_major_locator(FixedLocator([0, 20, 40, 60, 80, 100]))
    ax.set_xticklabels(["0", "20", "40", "60", "80", "100"])
    ax.grid(axis="x", color=GRID, linewidth=1.05, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#D0D9DE")
    ax.tick_params(axis="both", length=0, pad=7, colors=DARK)
    title = dict(METRICS)[metric]
    ax.set_title(f"{letter}   {title}", loc="left", pad=22,
                 fontsize=14.3, fontweight="bold", color="#000000")
    xlabel = "Mean Tanimoto similarity (×100)" if "tanimoto" in metric else "Performance (%)"
    ax.set_xlabel(xlabel, labelpad=14, fontsize=12, color="#15181A")


def save_figure(data, out: Path, preview=False):
    fig, axes = plt.subplots(3, 2, figsize=(17.4, 15.4))
    fig.subplots_adjust(left=.18, right=.967, bottom=.088, top=.863, wspace=.55, hspace=.77)
    for idx, (ax, (metric, _)) in enumerate(zip(axes.flat, METRICS)):
        draw_panel(ax, data, metric, chr(65 + idx), preview)
    fig.suptitle("C1  |  ChefNMR benchmark performance across six metrics" +
                 ("  [INCOMPLETE PREVIEW]" if preview else ""),
                 x=.058, y=.981, ha="left", fontsize=20.3, fontweight="bold", color=DARK)
    fig.text(.058, .95, "Augmented epoch 723 (741,888 steps)   |   Reference-only epoch 728 (725,089 steps)",
             fontsize=11.6, color=DARK)
    fig.text(.058, .926, "Supplied NMR spectra   |   BMRB100: experimental (n=79)   ·   SpecTeach: synthetic (n=213)",
             fontsize=11.5, color=MUTED)
    handles = [
        Line2D([], [], marker="o", linestyle="none", markerfacecolor=WHITE, markeredgecolor=DARK,
               markeredgewidth=2, markersize=10, label="Reference-only"),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor=TEAL, markeredgecolor=TEAL,
               markersize=10, label="Augmented")]
    fig.legend(handles=handles, ncol=2, loc="upper right", bbox_to_anchor=(.969, .965),
               frameon=False, columnspacing=2.6, handletextpad=.9, fontsize=12)
    fig.text(.058, .037, "Labels: augmented − reference-only (percentage points for rates; ×100 score points for Tanimoto). Ten candidates, 50 diffusion steps, shuffled atom order.",
             fontsize=9.1, color=MUTED)
    fig.text(.058, .021, "Oracle Top-5/10: target among first 5/10 candidates; validity: fraction of generated candidates passing chemical validity checks.",
             fontsize=9.1, color=MUTED)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(out.with_suffix("." + ext), dpi=190, facecolor=WHITE)
    plt.close(fig)
    print("WROTE", out.with_suffix(".pdf"))


def save_latex(outdir):
    latex = r'''% Include \usepackage{graphicx} in your preamble.
% Upload Fig_C1_all6_reference_style.pdf to Overleaf/figures/.
\begin{figure}[htbp]
    \centering
    \includegraphics[width=\textwidth]{figures/Fig_C1_all6_reference_style.pdf}
    \caption{\textbf{ChefNMR Checkpoint-1 performance on supplied NMR spectra.}
    Absolute performance of the augmented model (teal filled circles; epoch 723, 741,888 optimizer steps)
    and the reference-only model (dark outlined circles; epoch 728, 725,089 steps) on BMRB100
    (experimental spectra; $n=79$ molecules) and SpecTeach (synthetic spectra; $n=213$ molecules),
    at classifier-free guidance (CFG) strengths 0 and 2. Panels show (A) Top-1 exact structure match,
    (B) Oracle Top-10, (C) Oracle Top-5, (D) mean first-candidate Tanimoto similarity,
    (E) mean best-of-ten Tanimoto similarity, and (F) chemically valid candidate fraction.
    Gray lines connect paired model results; labels indicate augmented minus reference-only performance.
    Accuracy and validity differences are expressed in percentage points (pp), whereas Tanimoto values
    and their differences are scaled by 100 and expressed as score points (pts).
    Each molecule was evaluated using ten candidates, 50 diffusion steps, shuffled atom order,
    and an identical inference seed. Oracle metrics require knowledge of the target structure.}
    \label{fig:c1_sixmetrics}
\end{figure}
'''
    (outdir / "Fig_C1_all6_reference_style_overleaf.tex").write_text(latex)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("figures/C1"))
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    if args.preview:
        data = preview_c1()
        stem = "Fig_C1_all6_INCOMPLETE_PREVIEW"
    else:
        data, rows = read_actual_c1(args.root)
        stem = "Fig_C1_all6_reference_style"
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "Fig_C1_all6_source_metrics.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    save_figure(data, args.out / stem, preview=args.preview)
    save_latex(args.out)


if __name__ == "__main__":
    main()
