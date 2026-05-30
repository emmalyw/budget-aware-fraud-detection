"""
visualization.py
================

Plotting helpers. All figures are written to disk (no interactive display) so
the experiment is reproducible in headless environments.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from evaluation import BudgetMetrics  # noqa: E402


def plot_budget_curves(
    baseline_sweep: list[BudgetMetrics],
    improved_sweep: list[BudgetMetrics],
    out_path: str,
) -> str:
    """Dollar-recall vs budget for baseline vs improved model."""
    bf = [m.budget_frac for m in baseline_sweep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(
        bf, [m.dollar_recall_at_k for m in baseline_sweep],
        "o-", label="Baseline (P-ranking)",
    )
    ax1.plot(
        bf, [m.dollar_recall_at_k for m in improved_sweep],
        "s-", label="Budget-aware (E[loss])",
    )
    ax1.set_xscale("log")
    ax1.set_xlabel("Alert budget (fraction reviewed)")
    ax1.set_ylabel("Dollar recall @ budget")
    ax1.set_title("Fraud dollars recovered vs budget")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(
        bf, [m.count_recall_at_k for m in baseline_sweep],
        "o-", label="Baseline (P-ranking)",
    )
    ax2.plot(
        bf, [m.count_recall_at_k for m in improved_sweep],
        "s-", label="Budget-aware (E[loss])",
    )
    ax2.set_xscale("log")
    ax2.set_xlabel("Alert budget (fraction reviewed)")
    ax2.set_ylabel("Count recall @ budget")
    ax2.set_title("Fraud count caught vs budget")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def plot_drift_effect(
    blocks: np.ndarray,
    baseline_recall_by_block: dict[int, float],
    improved_recall_by_block: dict[int, float],
    out_path: str,
) -> str:
    """Per-time-block dollar recall, to visualize drift robustness."""
    bs = sorted(baseline_recall_by_block.keys())

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(
        bs, [baseline_recall_by_block[b] for b in bs],
        "o-", label="Baseline (static threshold)",
    )
    ax.plot(
        bs, [improved_recall_by_block[b] for b in bs],
        "s-", label="Budget-aware + recalibration",
    )
    ax.set_xlabel("Time block (later = more drift)")
    ax.set_ylabel("Dollar recall @ budget")
    ax.set_title("Robustness to concept drift over time")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path
