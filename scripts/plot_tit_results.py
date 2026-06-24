from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DETAIL_CSV = PROJECT_ROOT / "outputs" / "evaluation" / "final_30" / "manual_30_cv_tit_detail.csv"
CURRENT_STATUS_CSV = PROJECT_ROOT / "data" / "selections" / "manual_30_idm_status.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "figures" / "final_30_tit"


def ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranked = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranked[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return ranked


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def auc_score(score: np.ndarray, label: np.ndarray) -> float:
    positive = score[label == 1]
    negative = score[label == 0]
    if len(positive) == 0 or len(negative) == 0:
        return float("nan")
    wins = 0.0
    for value in positive:
        wins += float(np.sum(value > negative))
        wins += 0.5 * float(np.sum(value == negative))
    return float(wins / (len(positive) * len(negative)))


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


def read_rows() -> list[dict[str, str]]:
    with CURRENT_STATUS_CSV.open("r", newline="", encoding="utf-8-sig") as file:
        current_by_name = {row["scenario"]: row for row in csv.DictReader(file)}
    with DETAIL_CSV.open("r", newline="", encoding="utf-8-sig") as file:
        rows = [row for row in csv.DictReader(file) if row["cv_tit_status"] == "success"]
    for row in rows:
        current = current_by_name[row["scenario"]]
        row["planning_failed"] = current["planning_failed"]
        row["planning_success"] = current["planning_success"]
    return rows


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_rows()
    tit = np.asarray([float(row["cv_tit"]) for row in rows], dtype=float)
    failed = np.asarray([int(row["planning_failed"]) for row in rows], dtype=int)
    success = failed == 0
    x_grid, probability_grid = fit_logistic(tit, failed.astype(float))

    fig, ax = plt.subplots(figsize=(7.8, 4.9), dpi=150)
    ax.scatter(tit[success], failed[success], s=56, color="#39a84a", edgecolor="black", linewidth=0.65, alpha=0.95, label="success", zorder=3)
    ax.scatter(tit[~success], failed[~success], s=56, color="#e44242", edgecolor="black", linewidth=0.65, alpha=0.95, label="failed", zorder=3)
    ax.plot(
        x_grid,
        probability_grid,
        color="#1677b9",
        linewidth=2.3,
        label="fitted failure probability",
        zorder=4,
    )
    ax.text(
        0.045,
        0.79,
        f"rho={spearman(tit, failed):.2f}",
        transform=ax.transAxes,
        fontsize=13,
    )
    ax.set_xlabel("TIT", fontsize=13)
    ax.set_ylabel("")
    ax.set_xlim(0.0, max(8.2, float(tit.max()) + 0.3))
    ax.set_ylim(-0.12, 1.12)
    ax.set_xticks(np.arange(0.0, max(8.0, float(tit.max())) + 0.001, 1.0))
    ax.set_yticks([0, 1])
    ax.grid(True, color="#d9d9d9", linewidth=0.8, alpha=0.55)
    ax.legend(frameon=False, fontsize=10, loc="center left", bbox_to_anchor=(0.035, 0.51))
    ax.tick_params(labelsize=12)
    for spine in ax.spines.values():
        spine.set_linewidth(1.1)
    fig.tight_layout()
    output_path = OUTPUT_DIR / "manual_30_tit_failure_relation.png"
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(output_path)
    print(f"rho={spearman(tit, failed):.6f}")
    print(f"auc={auc_score(tit, failed):.6f}")


if __name__ == "__main__":
    main()
