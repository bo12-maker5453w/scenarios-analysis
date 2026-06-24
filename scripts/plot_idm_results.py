from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = PROJECT_ROOT / "data" / "selections" / "manual_30_idm_status.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "figures" / "final_30_idm"


def read_rows() -> list[dict[str, str]]:
    with INPUT_CSV.open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    rows.sort(key=lambda row: float(row["interaction_gamma_0.95"]), reverse=True)
    return rows


def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(average_ranks(x), average_ranks(y))[0, 1])


def fit_logistic(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    feature = np.log1p(x)
    mean = float(feature.mean())
    std = float(feature.std()) if float(feature.std()) > 1e-9 else 1.0
    z = (feature - mean) / std
    design = np.column_stack([np.ones_like(z), z])
    beta = np.zeros(2, dtype=float)
    ridge = 1e-4
    for _ in range(80):
        linear = np.clip(design @ beta, -40.0, 40.0)
        probability = 1.0 / (1.0 + np.exp(-linear))
        weight = np.maximum(probability * (1.0 - probability), 1e-6)
        gradient = design.T @ (y - probability) - ridge * beta
        hessian = design.T @ (design * weight[:, None]) + ridge * np.eye(2)
        step = np.linalg.solve(hessian, gradient)
        beta += step
        if float(np.linalg.norm(step)) < 1e-6:
            break

    x_grid = np.linspace(float(x.min()), float(x.max()), 180)
    z_grid = (np.log1p(x_grid) - mean) / std
    probability_grid = 1.0 / (1.0 + np.exp(-np.clip(beta[0] + beta[1] * z_grid, -40.0, 40.0)))
    return x_grid, probability_grid


def scenario_label(name: str) -> str:
    return name.replace("_1_T-1", "")


def plot_failure_probability(rows: list[dict[str, str]]) -> Path:
    x = np.asarray([float(row["interaction_gamma_0.95"]) for row in rows], dtype=float)
    y = np.asarray([int(row["planning_failed"]) for row in rows], dtype=int)
    rho = spearman(x, y)
    x_grid, probability_grid = fit_logistic(x, y.astype(float))

    fig, ax = plt.subplots(figsize=(7.8, 4.9), dpi=150)
    success = y == 0
    failed = y == 1
    ax.scatter(
        x[success],
        y[success],
        s=56,
        color="#39a84a",
        edgecolor="black",
        linewidth=0.65,
        alpha=0.95,
        label="success",
        zorder=3,
    )
    ax.scatter(
        x[failed],
        y[failed],
        s=56,
        color="#e44242",
        edgecolor="black",
        linewidth=0.65,
        alpha=0.95,
        label="failed",
        zorder=3,
    )
    ax.plot(
        x_grid,
        probability_grid,
        color="#1677b9",
        linewidth=2.3,
        label="fitted failure probability",
        zorder=4,
    )
    ax.text(0.045, 0.79, f"rho={rho:.2f}", transform=ax.transAxes, fontsize=13)
    ax.set_xlabel("Interaction intensity", fontsize=13)
    ax.set_ylabel("")
    ax.set_xlim(0.0, max(2.65, float(x.max()) + 0.08))
    ax.set_ylim(-0.12, 1.12)
    ax.set_xticks(np.arange(0.0, 2.6 + 0.001, 0.5))
    ax.set_yticks([0, 1])
    ax.grid(True, color="#d9d9d9", linewidth=0.8, alpha=0.55)
    ax.legend(frameon=False, fontsize=10, loc="center left", bbox_to_anchor=(0.035, 0.51))
    ax.tick_params(labelsize=12)
    for spine in ax.spines.values():
        spine.set_linewidth(1.1)
    fig.tight_layout()
    output_path = OUTPUT_DIR / "interaction_vs_idm_failure_manual_30.png"
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_sorted_bar(rows: list[dict[str, str]]) -> Path:
    labels = [scenario_label(row["scenario"]) for row in rows]
    x = np.asarray([float(row["interaction_gamma_0.95"]) for row in rows], dtype=float)
    failed = np.asarray([int(row["planning_failed"]) for row in rows], dtype=bool)
    colors = np.where(failed, "#e44242", "#61bf5b")

    y_pos = np.arange(len(rows))
    fig_height = max(7.8, 0.235 * len(rows) + 1.4)
    fig, ax = plt.subplots(figsize=(8.9, fig_height), dpi=150)
    bars = ax.barh(
        y_pos,
        x,
        color=colors,
        edgecolor="#555555",
        linewidth=0.8,
        height=0.74,
        alpha=0.98,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Interaction intensity", fontsize=13)
    ax.set_ylabel("Scenario", fontsize=13)
    ax.set_xlim(0.0, max(2.75, float(x.max()) + 0.35))
    ax.set_xticks(np.arange(0.0, 2.6 + 0.001, 0.5))
    ax.grid(True, axis="x", color="#d9d9d9", linewidth=0.8, alpha=0.55)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=11)
    for spine in ax.spines.values():
        spine.set_linewidth(1.1)

    for bar, value in zip(bars, x):
        ax.text(
            float(value) + 0.025,
            bar.get_y() + bar.get_height() / 2.0,
            f"{value:.3f}",
            va="center",
            ha="left",
            fontsize=8,
            color="#222222",
        )

    fig.tight_layout()
    output_path = OUTPUT_DIR / "interaction_sorted_with_idm_failure_manual_30.png"
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_rows()
    scatter_path = plot_failure_probability(rows)
    bar_path = plot_sorted_bar(rows)
    print(scatter_path)
    print(bar_path)


if __name__ == "__main__":
    main()
