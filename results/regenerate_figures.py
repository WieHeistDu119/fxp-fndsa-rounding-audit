#!/usr/bin/env python3
"""Regenerate Figures 1-3 of the paper directly from results/*.csv."""

import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "paper"

plt.rcParams.update({
    "font.size": 9.5,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.8,
    "figure.dpi": 220,
})


def make_fig1():
    rows = list(csv.DictReader(open(RES / "leaf_anatomy_n512_s25051201.csv")))
    rows.sort(key=lambda r: int(r["call_index"]))
    x = [int(r["call_index"]) for r in rows]
    eb = [float(r["Ebox_log2"]) for r in rows]
    el = [float(r["El2_log2"]) for r in rows]
    er = [None if float(r["maxerr_log2"]) < -100 else float(r["maxerr_log2"]) for r in rows]

    fig, ax = plt.subplots(figsize=(6.6, 3.3), constrained_layout=True)
    ax.plot(x, eb, lw=0.9, color="#111111", label=r"$E^{\mathrm{box}}$ (deterministic $\ell_1$ bound)")
    ax.plot(x, er, lw=0.75, color="#777777", alpha=0.85, label=r"$E^{\mathrm{runtime}}$ (observed max runtime error)")
    ax.plot(x, el, lw=1.1, color="#333333", ls="--", label=r"$E^{\ell_2}$ (i.i.d. random-walk $\sigma$)")
    dbmin = min(rows, key=lambda r: float(r["db"]))
    ax.annotate(
        "min-gap leaf ($c = 11$)",
        xy=(int(dbmin["call_index"]), float(dbmin["Ebox_log2"])),
        xytext=(120, -47.8), bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", lw=0.9, color="#111111"),
        fontsize=8.5,
        color="#111111",
    )
    ax.set_xlabel("Sampler leaf call index $c$")
    ax.set_ylabel(r"$\log_2$ center error (real units)")
    ax.set_xlim(0, len(x))
    ax.set_ylim(-49.2, -28.0)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#cccccc")
    fig.savefig(OUT / "fig1_leaf_anatomy.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig2():
    rows = list(csv.DictReader(open(RES / "bitwidth_sweep_table.csv")))
    curves = [
        ("box", r"$E^{\mathrm{box}}$ (deterministic $\ell_1$)", "#111111", "-", "s"),
        ("l2_6sigma", r"$6E^{\ell_2}$ (i.i.d. $6\sigma$ heuristic)", "#444444", "--", "^"),
        ("total", r"$E^{\mathrm{total}}$ (end-to-end observed)", "#666666", "-.", "o"),
        ("runtime", r"$E^{\mathrm{runtime}}$ (runtime-only observed)", "#999999", ":", "d"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.95), sharey=True, constrained_layout=True)
    titles = {"n512_s25051201": "Falcon-512 (F512-1)", "n1024_s25102401": "Falcon-1024 (F1024-1)"}
    for ax, key in zip(axes, ("n512_s25051201", "n1024_s25102401")):
        rs = sorted([r for r in rows if r["key_id"] == key], key=lambda r: int(r["f_sign"]))
        fs = [int(r["f_sign"]) for r in rs]
        for c, lbl, col, ls, mk in curves:
            ax.plot(fs, [float(r[f"margin_bits128_{c}"]) for r in rs],
                    color=col, ls=ls, marker=mk, ms=3.5, lw=1.1, label=lbl)
        ax.axhline(0, color="#111111", lw=1.1)
        for v, lsv in ((45, ":"), (48, "--"), (60, "-.")):
            ax.axvline(v, color="#888888", lw=0.7, ls=lsv)
        ax.set_title(titles[key], fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Fractional bit-width $f$")
    axes[0].set_ylabel("Rényi margin at $Q_s = 2^{64}$ (bits)")
    axes[0].legend(fontsize=7.3, loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc")
    fig.savefig(OUT / "fig2_renyi_sweep.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig3():
    rows = list(csv.DictReader(open(RES / "fips206_mixed_precision_table.csv")))
    archs = [
        ("A_uniform_64", "Uniform 64-bit (64 / 64)"),
        ("B_fips206_mixed", "Mixed (32-bit tree / 64-bit sign)"),
        ("C_fxp_baseline", "Baseline (45 / 45)"),
    ]
    key_labels = {
        "n512_s25051201": "F512-1",
        "n512_s25051202": "F512-2",
        "n1024_s25102401": "F1024-1",
    }
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.75), sharey=True, constrained_layout=True)
    for ax, (a, title) in zip(axes, archs):
        rs = [r for r in rows if r["architecture"] == a]
        x = np.arange(len(rs))
        w = 0.25
        ax.bar(x - w, [float(r["total_median_log2"]) for r in rs], w,
               color="#1f1f1f", label="Total error")
        ax.bar(x, [float(r["const_median_log2"]) for r in rs], w,
               color="#737373", label="Tree / constant error")
        ax.bar(x + w, [float(r["runtime_median_log2"]) for r in rs], w,
               color="#bdbdbd", edgecolor="#333333", linewidth=0.5, label="Runtime rounding error")
        ax.set_xticks(x)
        ax.set_xticklabels([key_labels.get(r["key_id"], r["key_id"]) for r in rs], fontsize=8.0)
        ax.set_title(title, fontsize=8.8, fontweight="bold")
    axes[0].set_ylabel(r"Median $\log_2$ center error (real units)")
    axes[0].legend(fontsize=7.3, loc="lower left", frameon=True, facecolor="white", edgecolor="#cccccc")
    fig.savefig(OUT / "fig3_mixed_decomp.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Regenerated Figures 1-3 in paper/.")
