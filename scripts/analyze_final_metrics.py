from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DETAIL_CSV = PROJECT_ROOT / "outputs" / "evaluation" / "final_30" / "manual_30_cv_tit_detail.csv"
CURRENT_STATUS_CSV = PROJECT_ROOT / "data" / "selections" / "manual_30_idm_status.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "evaluation" / "final_30"
TOP_KS = [5, 10, 15, 20]


def read_rows() -> list[dict[str, str]]:
    with CURRENT_STATUS_CSV.open("r", newline="", encoding="utf-8-sig") as file:
        current_by_name = {row["scenario"]: row for row in csv.DictReader(file)}
    with DETAIL_CSV.open("r", newline="", encoding="utf-8-sig") as file:
        rows = [row for row in csv.DictReader(file) if row["cv_tit_status"] == "success"]
    for row in rows:
        current = current_by_name.get(row["scenario"])
        if current:
            row["interaction_gamma_0.95"] = current["interaction_gamma_0.95"]
            row["planning_failed"] = current["planning_failed"]
            row["planning_success"] = current["planning_success"]
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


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


def metric_values(rows: list[dict[str, str]], key: str) -> np.ndarray:
    return np.asarray([float(row[key]) for row in rows], dtype=float)


def labels(rows: list[dict[str, str]]) -> np.ndarray:
    return np.asarray([int(row["planning_failed"]) for row in rows], dtype=int)


def topk_rows(rows: list[dict[str, str]], metric_key: str, k: int) -> list[dict[str, str]]:
    return sorted(rows, key=lambda row: float(row[metric_key]), reverse=True)[:k]


def scenario_list(rows: list[dict[str, str]]) -> str:
    return ";".join(row["scenario"] for row in rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_rows()
    failed = labels(rows)
    total_failure_rate = float(np.mean(failed))

    metrics = [
        ("interaction", "interaction_gamma_0.95", "Interaction intensity"),
        ("cv_tit", "cv_tit", "TIT"),
    ]

    summary_rows = []
    topk_summary_rows = []
    topk_detail_rows = []
    for metric_id, metric_key, metric_label in metrics:
        score = metric_values(rows, metric_key)
        summary_rows.append(
            {
                "metric": metric_id,
                "metric_label": metric_label,
                "scenario_count": len(rows),
                "failure_count": int(np.sum(failed)),
                "spearman_metric_failure": spearman(score, failed),
                "auc_by_metric": auc_score(score, failed),
                "mean_metric_success": float(np.mean(score[failed == 0])),
                "mean_metric_failure": float(np.mean(score[failed == 1])),
            }
        )

        for k in TOP_KS:
            selected = topk_rows(rows, metric_key, k)
            selected_failed = labels(selected)
            failure_count = int(np.sum(selected_failed))
            failure_rate = float(np.mean(selected_failed))
            topk_summary_rows.append(
                {
                    "metric": metric_id,
                    "metric_label": metric_label,
                    "top_k": k,
                    "failure_count": failure_count,
                    "success_count": k - failure_count,
                    "failure_rate": failure_rate,
                    "failure_rate_lift": failure_rate / total_failure_rate if total_failure_rate > 0 else float("nan"),
                    "topk_scenarios": scenario_list(selected),
                }
            )
            for rank, selected_row in enumerate(selected, start=1):
                topk_detail_rows.append(
                    {
                        "metric": metric_id,
                        "metric_label": metric_label,
                        "top_k": k,
                        "rank_within_metric": rank,
                        "scenario": selected_row["scenario"],
                        "metric_value": float(selected_row[metric_key]),
                        "interaction_gamma_0.95": float(selected_row["interaction_gamma_0.95"]),
                        "cv_tit": float(selected_row["cv_tit"]),
                        "planning_failed": int(selected_row["planning_failed"]),
                    }
                )

    write_csv(OUTPUT_DIR / "manual_30_metric_failure_correlation_summary.csv", summary_rows)
    write_csv(OUTPUT_DIR / "manual_30_metric_topk_failure_rate.csv", topk_summary_rows)
    write_csv(OUTPUT_DIR / "manual_30_metric_topk_ranked_detail.csv", topk_detail_rows)

    # Correlation/AUC comparison. Group by statistic; legend denotes the metric.
    statistic_names = ["Spearman rho", "AUC"]
    interaction_row = next(row for row in summary_rows if row["metric"] == "interaction")
    tit_row = next(row for row in summary_rows if row["metric"] == "cv_tit")
    interaction_values = [
        float(interaction_row["spearman_metric_failure"]),
        float(interaction_row["auc_by_metric"]),
    ]
    tit_values = [
        float(tit_row["spearman_metric_failure"]),
        float(tit_row["auc_by_metric"]),
    ]
    x = np.arange(len(statistic_names))
    width = 0.34
    fig, ax = plt.subplots(figsize=(5.8, 4.0), dpi=180)
    ax.bar(
        x - width / 2,
        interaction_values,
        width,
        label="Interaction intensity",
        color="#1677b9",
        edgecolor="black",
        linewidth=0.6,
    )
    ax.bar(
        x + width / 2,
        tit_values,
        width,
        label="TIT",
        color="#f58518",
        edgecolor="black",
        linewidth=0.6,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(statistic_names)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, axis="y", color="#d9d9d9", linewidth=0.8, alpha=0.55)
    ax.legend(frameon=False, fontsize=9)
    for xpos, value in zip(x - width / 2, interaction_values):
        ax.text(xpos, value + 0.025, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    for xpos, value in zip(x + width / 2, tit_values):
        ax.text(xpos, value + 0.025, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "manual_30_metric_correlation_auc_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Top-k failure-rate comparison.
    fig2, ax2 = plt.subplots(figsize=(6.4, 4.2), dpi=180)
    topk = np.asarray(TOP_KS, dtype=int)
    for metric_id, _, metric_label in metrics:
        values = [
            float(row["failure_rate"])
            for row in topk_summary_rows
            if row["metric"] == metric_id
        ]
        ax2.plot(topk, values, marker="o", linewidth=2.0, markersize=6, label=metric_label)
        for xpos, value in zip(topk, values):
            ax2.text(xpos, value + 0.025, f"{value:.2f}", ha="center", va="bottom", fontsize=9)
    ax2.set_xticks(topk)
    ax2.set_xlabel("Top-k", fontsize=11)
    ax2.set_ylabel("Failure rate", fontsize=11)
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True, color="#d9d9d9", linewidth=0.8, alpha=0.55)
    ax2.legend(frameon=False, fontsize=9)
    fig2.tight_layout()
    fig2.savefig(OUTPUT_DIR / "manual_30_topk_failure_rate_comparison.png", bbox_inches="tight")
    plt.close(fig2)

    print(OUTPUT_DIR / "manual_30_metric_failure_correlation_summary.csv")
    print(OUTPUT_DIR / "manual_30_metric_topk_failure_rate.csv")
    print(OUTPUT_DIR / "manual_30_metric_topk_ranked_detail.csv")
    print(OUTPUT_DIR / "manual_30_metric_correlation_auc_comparison.png")
    print(OUTPUT_DIR / "manual_30_topk_failure_rate_comparison.png")
    for row in summary_rows:
        print(row)
    for row in topk_summary_rows:
        print(row["metric"], row["top_k"], row["failure_count"], row["failure_rate"])


if __name__ == "__main__":
    main()
