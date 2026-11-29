#!/usr/bin/env python3
"""Regenerate the benchmark figures embedded in README.md."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"
ACCENT = "#e4572e"
INK = "#202124"
MUTED = "#73777f"
GRID = "#e4e5e7"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.hashsalt": "fastlambert-next",
    }
)


def finish(fig: plt.Figure, name: str) -> None:
    ASSETS.mkdir(exist_ok=True)
    metadata = {"Creator": "Fastlambert Next", "Date": "2026-11-01"}
    svg_path = ASSETS / f"{name}.svg"
    fig.savefig(svg_path, bbox_inches="tight", metadata=metadata)
    svg_path.write_text(
        "\n".join(line.rstrip() for line in svg_path.read_text().splitlines()) + "\n"
    )
    fig.savefig(
        ASSETS / f"{name}.png", dpi=180, bbox_inches="tight", metadata=metadata
    )
    plt.close(fig)


def throughput_plot() -> None:
    rows = []
    with (RESULTS / "timing_summary.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["seed"] == "202611011337":
                rows.append(row)

    method_order = [
        "v2_avx512_batch",
        "ivLam2_native_batch",
        "ivLam2",
        "PyKEP_assembled",
        "v1_scalar",
        "v2_scalar",
        "Gooding_fixed",
    ]
    method_label = {
        "v2_avx512_batch": "Fastlambert Next (AVX-512)",
        "ivLam2_native_batch": "ivLam2 native batch",
        "ivLam2": "ivLam2 individual",
        "PyKEP_assembled": "PyKEP assembled kernel",
        "v1_scalar": "Fastlambert v1 scalar",
        "v2_scalar": "Fastlambert Next scalar",
        "Gooding_fixed": "Gooding (FAT)",
    }
    workloads = [("0", "Mixed"), ("1", "Short elliptic"), ("2", "Broad time")]
    lookup = {(r["scenario"], r["method"]): float(r["median_ns"]) for r in rows}

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.7), sharex=True, sharey=True)
    y = np.arange(len(method_order))
    for ax, (scenario, title) in zip(axes, workloads):
        throughput = [1000.0 / lookup[(scenario, method)] for method in method_order]
        colors = [ACCENT] + ["#b7bac0"] * (len(method_order) - 1)
        bars = ax.barh(y, throughput, color=colors, height=0.68)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("million full solves / second")
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        for bar, value in zip(bars, throughput):
            ax.text(
                value + 0.3,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}",
                va="center",
                fontsize=8.5,
                color=INK,
            )
    axes[0].set_yticks(y, [method_label[m] for m in method_order])
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 27)
    fig.suptitle(
        "Single-thread batch throughput",
        x=0.075,
        y=1.02,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.075,
        0.965,
        "AMD EPYC 9V74 · 131,072 transfers/workload · median of 15 randomized rounds",
        ha="left",
        color=MUTED,
    )
    fig.subplots_adjust(wspace=0.16)
    finish(fig, "throughput-comparison")


def accuracy_plot() -> None:
    data = json.loads((RESULTS / "precision_final.json").read_text())
    summary = data["all"]
    failures = data["failures"]
    methods = [
        ("v2_batch_error", "Fastlambert Next (AVX-512)"),
        ("v2_error", "Fastlambert Next scalar"),
        ("ivLam2_error", "ivLam2 v2.50"),
        ("v1_error", "Fastlambert v1"),
        ("Gooding_error", "Gooding (FAT)"),
        ("Izzo_FAT_error", "Izzo (FAT)"),
    ]
    median_digits = [-math.log10(summary[key]["p50"]) for key, _ in methods]
    p99_digits = [-math.log10(summary[key]["p99"]) for key, _ in methods]
    failure_values = [failures[key] for key, _ in methods]
    labels = [label for _, label in methods]
    y = np.arange(len(methods))

    fig, (ax, ax_fail) = plt.subplots(
        1,
        2,
        figsize=(12.5, 5.4),
        sharey=True,
        gridspec_kw={"width_ratios": [2.2, 1]},
    )
    ax.hlines(y, p99_digits, median_digits, color="#c6c8cd", linewidth=3, zorder=1)
    ax.scatter(median_digits, y, s=42, color="#8b8e94", label="median", zorder=2)
    ax.scatter(
        p99_digits,
        y,
        s=55,
        marker="D",
        color=[ACCENT if i == 0 else INK for i in range(len(y))],
        label="p99",
        zorder=3,
    )
    ax.set_xlim(0, 17)
    ax.set_xlabel("−log₁₀(relative velocity error) · larger is better")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="lower right", ncol=2)

    colors = [ACCENT] + ["#b7bac0"] * (len(methods) - 1)
    bars = ax_fail.barh(y, failure_values, color=colors, height=0.62)
    ax_fail.set_xlabel("failed / rejected cases")
    ax_fail.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax_fail.set_axisbelow(True)
    ax_fail.spines[["top", "right", "left"]].set_visible(False)
    ax_fail.tick_params(axis="y", length=0)
    for bar, value in zip(bars, failure_values):
        ax_fail.text(
            value + 12,
            bar.get_y() + bar.get_height() / 2,
            str(value),
            va="center",
            fontsize=9,
        )
    ax_fail.set_xlim(0, 760)

    fig.suptitle(
        "High-precision accuracy and robustness",
        x=0.075,
        y=1.02,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.075,
        0.965,
        "10,436 cases against an independent 80-decimal-digit oracle · adversarial tails included",
        ha="left",
        color=MUTED,
    )
    fig.subplots_adjust(wspace=0.12)
    finish(fig, "accuracy-comparison")


if __name__ == "__main__":
    throughput_plot()
    accuracy_plot()
