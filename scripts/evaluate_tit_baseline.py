from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from commonroad.common.file_reader import CommonRoadFileReader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCENARIO_DIR = PROJECT_ROOT / "scenarios"
INPUT_CSV = PROJECT_ROOT / "data" / "selections" / "manual_30_idm_status.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "evaluation" / "final_30"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    rows.sort(key=lambda row: float(row["interaction_gamma_0.95"]), reverse=True)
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
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def auc_score(score: np.ndarray, label: np.ndarray) -> float:
    mask = np.isfinite(score) & np.isfinite(label)
    score = score[mask]
    label = label[mask]
    positive = score[label == 1]
    negative = score[label == 0]
    if len(positive) == 0 or len(negative) == 0:
        return float("nan")
    wins = 0.0
    for value in positive:
        wins += float(np.sum(value > negative))
        wins += 0.5 * float(np.sum(value == negative))
    return float(wins / (len(positive) * len(negative)))


def choose_planning_problem(planning_problem_set):
    return next(iter(planning_problem_set.planning_problem_dict.values()))


def find_scenario_path(scenario_name: str) -> Path:
    matches = sorted(SCENARIO_DIR.rglob(f"{scenario_name}.xml"))
    if not matches:
        raise FileNotFoundError(f"Scenario not found: {scenario_name}.xml")
    return matches[0]


def velocity_vector(speed: float, orientation: float) -> np.ndarray:
    return np.asarray([speed * math.cos(orientation), speed * math.sin(orientation)], dtype=float)


def cv_ego_state(initial_state, step: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
    position = np.asarray(initial_state.position, dtype=float)
    speed = float(getattr(initial_state, "velocity", 0.0))
    orientation = float(getattr(initial_state, "orientation", 0.0))
    velocity = velocity_vector(speed, orientation)
    return position + velocity * dt * step, velocity


def obstacle_velocity(obstacle_state) -> np.ndarray:
    return velocity_vector(
        float(getattr(obstacle_state, "velocity", 0.0)),
        float(getattr(obstacle_state, "orientation", 0.0)),
    )


def obstacle_length(obstacle) -> float:
    shape = getattr(obstacle, "obstacle_shape", None)
    return float(getattr(shape, "length", 4.5))


def ttc_radial(
    ego_pos: np.ndarray,
    ego_vel: np.ndarray,
    obs_pos: np.ndarray,
    obs_vel: np.ndarray,
    ego_length: float,
    obs_length: float,
    eps: float = 1e-6,
) -> float:
    rel_pos = obs_pos - ego_pos
    center_distance = float(np.linalg.norm(rel_pos))
    if center_distance < eps:
        return 0.0
    gap = center_distance - 0.5 * (ego_length + obs_length)
    if gap <= 0:
        return 0.0
    rel_vel = obs_vel - ego_vel
    distance_rate = float(np.dot(rel_pos, rel_vel) / center_distance)
    closing_speed = -distance_rate
    if closing_speed <= eps:
        return math.inf
    return gap / closing_speed


def compute_cv_tit(
    scenario,
    initial_state,
    start_step: int,
    end_step: int,
    ttc_threshold: float,
    ego_length: float,
) -> dict[str, Any]:
    dt = float(scenario.dt)
    tit = 0.0
    min_ttc_global = math.inf
    risk_steps = 0
    valid_steps = 0
    critical_ids: list[int] = []

    for step in range(start_step, end_step + 1):
        ego_pos, ego_vel = cv_ego_state(initial_state, step, dt)
        step_values: list[tuple[float, int]] = []
        for obstacle in scenario.dynamic_obstacles:
            obs_state = obstacle.state_at_time(step)
            if obs_state is None:
                continue
            ttc = ttc_radial(
                ego_pos=ego_pos,
                ego_vel=ego_vel,
                obs_pos=np.asarray(obs_state.position, dtype=float),
                obs_vel=obstacle_velocity(obs_state),
                ego_length=ego_length,
                obs_length=obstacle_length(obstacle),
            )
            if math.isfinite(ttc):
                step_values.append((ttc, int(obstacle.obstacle_id)))

        if not step_values:
            continue

        valid_steps += 1
        min_ttc, obstacle_id = min(step_values, key=lambda item: item[0])
        min_ttc_global = min(min_ttc_global, min_ttc)
        if 0.0 <= min_ttc <= ttc_threshold:
            tit += (ttc_threshold - min_ttc) * dt
            risk_steps += 1
            critical_ids.append(obstacle_id)

    return {
        "cv_tit": float(tit),
        "cv_min_ttc": min_ttc_global if math.isfinite(min_ttc_global) else "",
        "cv_risk_steps": int(risk_steps),
        "cv_valid_steps": int(valid_steps),
        "cv_critical_obstacle_ids": ";".join(str(x) for x in sorted(set(critical_ids))),
    }


def evaluate_one(row: dict[str, str], start_step: int, end_step: int, ttc_threshold: float, ego_length: float) -> dict[str, Any]:
    scenario_name = row["scenario"]
    result: dict[str, Any] = {
        "rank_by_interaction": int(row["rank_by_interaction"]),
        "scenario": scenario_name,
        "interaction_gamma_0.95": float(row["interaction_gamma_0.95"]),
        "planning_failed": int(row["planning_failed"]),
        "planning_success": int(row["planning_success"]),
        "cv_tit": "",
        "cv_min_ttc": "",
        "cv_risk_steps": "",
        "cv_valid_steps": "",
        "cv_critical_obstacle_ids": "",
        "cv_tit_status": "",
    }
    try:
        scenario, planning_problem_set = CommonRoadFileReader(str(find_scenario_path(scenario_name))).open()
        planning_problem = choose_planning_problem(planning_problem_set)
        metrics = compute_cv_tit(
            scenario=scenario,
            initial_state=planning_problem.initial_state,
            start_step=start_step,
            end_step=end_step,
            ttc_threshold=ttc_threshold,
            ego_length=ego_length,
        )
        result.update(metrics)
        result["cv_tit_status"] = "success"
    except Exception as exc:
        result["cv_tit_status"] = f"exception: {type(exc).__name__}: {exc}"
    return result


def plot_metric_failure(ax, score: np.ndarray, failed: np.ndarray, title: str, x_label: str) -> None:
    success = failed == 0
    ax.scatter(score[success], failed[success], s=52, color="#39a84a", edgecolor="black", linewidth=0.6, label="success", zorder=3)
    ax.scatter(score[~success], failed[~success], s=52, color="#e44242", edgecolor="black", linewidth=0.6, label="failed", zorder=3)
    ax.text(
        0.045,
        0.78,
        f"rho={spearman(score, failed):.2f}\nAUC={auc_score(score, failed):.2f}",
        transform=ax.transAxes,
        fontsize=11,
    )
    ax.set_title(title, fontsize=12)
    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylim(-0.12, 1.12)
    ax.set_yticks([0, 1])
    ax.grid(True, color="#d9d9d9", linewidth=0.8, alpha=0.55)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)


def plot_comparison(output_dir: Path, rows: list[dict[str, Any]], suffix: str = "") -> None:
    valid = [row for row in rows if row["cv_tit_status"] == "success"]
    interaction = np.asarray([float(row["interaction_gamma_0.95"]) for row in valid], dtype=float)
    cv_tit = np.asarray([float(row["cv_tit"]) for row in valid], dtype=float)
    failed = np.asarray([int(row["planning_failed"]) for row in valid], dtype=int)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.3), dpi=180, sharey=True)
    plot_metric_failure(axes[0], interaction, failed, "Proposed interaction intensity", "Interaction intensity")
    plot_metric_failure(axes[1], cv_tit, failed, "TIT baseline", "TIT")
    axes[0].set_ylabel("Planning result", fontsize=12)
    axes[0].set_yticklabels(["success", "failure"])
    axes[1].legend(frameon=False, fontsize=9, loc="center right")
    fig.tight_layout()
    fig.savefig(output_dir / f"manual_30{suffix}_interaction_vs_cv_tit_failure_comparison.png", bbox_inches="tight")
    plt.close(fig)

    metrics = ["Interaction", "TIT"]
    rho_values = [spearman(interaction, failed), spearman(cv_tit, failed)]
    auc_values = [auc_score(interaction, failed), auc_score(cv_tit, failed)]
    positions = np.arange(len(metrics))
    width = 0.35
    fig2, ax2 = plt.subplots(figsize=(5.8, 4.0), dpi=180)
    ax2.bar(positions - width / 2, rho_values, width, label="Spearman rho", color="#1677b9", edgecolor="black", linewidth=0.6)
    ax2.bar(positions + width / 2, auc_values, width, label="AUC", color="#f58518", edgecolor="black", linewidth=0.6)
    ax2.set_xticks(positions)
    ax2.set_xticklabels(metrics)
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True, axis="y", color="#d9d9d9", linewidth=0.8, alpha=0.55)
    ax2.legend(frameon=False, fontsize=9)
    for x_pos, value in zip(positions - width / 2, rho_values):
        ax2.text(x_pos, value + 0.025, f"{value:.2f}", ha="center", va="bottom", fontsize=9)
    for x_pos, value in zip(positions + width / 2, auc_values):
        ax2.text(x_pos, value + 0.025, f"{value:.2f}", ha="center", va="bottom", fontsize=9)
    fig2.tight_layout()
    fig2.savefig(output_dir / f"manual_30{suffix}_metric_effectiveness_summary.png", bbox_inches="tight")
    plt.close(fig2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare proposed interaction intensity against TIT on manual 30 scenarios.")
    parser.add_argument("--input-csv", type=Path, default=INPUT_CSV)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--start-step", type=int, default=11)
    parser.add_argument("--end-step", type=int, default=30)
    parser.add_argument("--ttc-threshold", type=float, default=4.0)
    parser.add_argument("--ego-length", type=float, default=4.5)
    parser.add_argument("--top-n", type=int, default=0, help="Use only the top N scenarios by interaction intensity.")
    parser.add_argument("--reuse-detail", action="store_true", help="Reuse an existing detail CSV instead of recomputing TIT.")
    args = parser.parse_args()

    input_rows = read_rows(args.input_csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = args.output_dir / "manual_30_cv_tit_detail.csv"
    if args.reuse_detail and detail_path.exists():
        with detail_path.open("r", newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
    else:
        rows = [
            evaluate_one(
                row,
                start_step=args.start_step,
                end_step=args.end_step,
                ttc_threshold=args.ttc_threshold,
                ego_length=args.ego_length,
            )
            for row in input_rows
        ]
        write_csv(detail_path, rows)

    rows.sort(key=lambda row: float(row["interaction_gamma_0.95"]), reverse=True)
    if args.top_n > 0:
        rows = rows[: args.top_n]
        suffix = f"_top{args.top_n}"
        write_csv(args.output_dir / f"manual_30_top{args.top_n}_cv_tit_detail.csv", rows)
    else:
        suffix = ""

    valid = [row for row in rows if row["cv_tit_status"] == "success"]
    interaction = np.asarray([float(row["interaction_gamma_0.95"]) for row in valid], dtype=float)
    cv_tit = np.asarray([float(row["cv_tit"]) for row in valid], dtype=float)
    failed = np.asarray([int(row["planning_failed"]) for row in valid], dtype=float)
    summary = [
        {
            "scenario_count": len(rows),
            "cv_tit_success_count": len(valid),
            "cv_tit_failed_count": len(rows) - len(valid),
            "failure_count": int(np.sum(failed)),
            "success_count": int(len(failed) - np.sum(failed)),
            "ttc_threshold": args.ttc_threshold,
            "spearman_interaction_failure": spearman(interaction, failed),
            "auc_by_interaction": auc_score(interaction, failed),
            "spearman_cv_tit_failure": spearman(cv_tit, failed),
            "auc_by_cv_tit": auc_score(cv_tit, failed),
            "mean_interaction_success": float(np.mean(interaction[failed == 0])) if np.any(failed == 0) else "",
            "mean_interaction_failure": float(np.mean(interaction[failed == 1])) if np.any(failed == 1) else "",
            "mean_cv_tit_success": float(np.mean(cv_tit[failed == 0])) if np.any(failed == 0) else "",
            "mean_cv_tit_failure": float(np.mean(cv_tit[failed == 1])) if np.any(failed == 1) else "",
        }
    ]
    summary_path = args.output_dir / f"manual_30{suffix}_metric_effectiveness_summary.csv"
    write_csv(summary_path, summary)
    plot_comparison(args.output_dir, rows, suffix=suffix)

    print(summary[0])
    print(detail_path if not suffix else args.output_dir / f"manual_30_top{args.top_n}_cv_tit_detail.csv")
    print(summary_path)
    print(args.output_dir / f"manual_30{suffix}_interaction_vs_cv_tit_failure_comparison.png")
    print(args.output_dir / f"manual_30{suffix}_metric_effectiveness_summary.png")


if __name__ == "__main__":
    main()
