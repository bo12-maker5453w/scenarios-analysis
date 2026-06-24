from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from commonroad.common.file_reader import CommonRoadFileReader
from commonroad_idm_planner.idm_easy_api import solve_planning_problem
from commonroad_idm_planner.util.collision.collision_checks import (
    colliding_obstacles_id_at_step,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCENARIO_DIR = PROJECT_ROOT / "scenarios"
RESULT_ROOT = PROJECT_ROOT / "outputs" / "interaction"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "evaluation" / "idm"
DEFAULT_EXCLUDED_SCENARIOS = {
    "DEU_Flensburg-53_1_T-1",
    "DEU_Flensburg-38_1_T-1",
    "DEU_Flensburg-30_1_T-1",
    "DEU_Lohmar-39_1_T-1",
    "DEU_Lohmar-54_1_T-1",
}


def load_interaction_result(scenario_name: str) -> dict[str, Any]:
    path = RESULT_ROOT / scenario_name / f"{scenario_name}_interaction_summary.json"
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def find_scenario_path(scenario_name: str) -> Path:
    matches = sorted(SCENARIO_DIR.rglob(f"{scenario_name}.xml"))
    if not matches:
        raise FileNotFoundError(f"Scenario not found: {scenario_name}.xml")
    return matches[0]


def scenario_names(limit: int | None = None, excluded: set[str] | None = None) -> list[str]:
    excluded = excluded or set()
    names = sorted({path.stem for path in SCENARIO_DIR.rglob("DEU_*.xml")})
    names = [
        name
        for name in names
        if (RESULT_ROOT / name / f"{name}_interaction_summary.json").exists()
        and name not in excluded
    ]
    if limit is not None and limit > 0:
        return names[:limit]
    return names


def choose_planning_problem(planning_problem_set):
    return next(iter(planning_problem_set.planning_problem_dict.values()))


def state_time_step(state) -> int:
    return int(getattr(state, "time_step"))


def trajectory_final_step(planner) -> int | None:
    trajectory = getattr(planner, "trajectory_over_scenario", None)
    if trajectory is None or not getattr(trajectory, "state_list", None):
        return None
    return max(state_time_step(state) for state in trajectory.state_list)


def state_by_time_step(planner) -> dict[int, Any]:
    trajectory = getattr(planner, "trajectory_over_scenario", None)
    if trajectory is None or not getattr(trajectory, "state_list", None):
        return {}
    return {state_time_step(state): state for state in trajectory.state_list}


def state_velocity(state) -> float:
    return float(getattr(state, "velocity", 0.0))


def planning_behavior_metrics(planner, start_step: int, end_step: int, dt: float) -> dict[str, Any]:
    states = state_by_time_step(planner)
    window_states = [states[step] for step in range(start_step, end_step + 1) if step in states]
    if not window_states:
        return {
            "avg_speed_11_30": "",
            "min_speed_11_30": "",
            "max_deceleration_11_30": "",
            "low_speed_steps_11_30": "",
            "travel_distance_11_30": "",
            "covered_steps_11_30": 0,
        }

    velocities = np.asarray([state_velocity(state) for state in window_states], dtype=float)
    finite_mask = np.isfinite(velocities)
    if not np.any(finite_mask):
        return {
            "avg_speed_11_30": "",
            "min_speed_11_30": "",
            "max_deceleration_11_30": "",
            "max_deceleration_clipped_11_30": "",
            "low_speed_steps_11_30": "",
            "travel_distance_11_30": "",
            "covered_steps_11_30": int(len(window_states)),
        }
    velocities = np.maximum(velocities[finite_mask], 0.0)
    window_states = [state for state, keep in zip(window_states, finite_mask) if keep]
    max_deceleration = 0.0
    if len(velocities) >= 2 and dt > 0:
        accelerations = np.diff(velocities) / dt
        max_deceleration = abs(float(np.min(accelerations))) if np.min(accelerations) < 0 else 0.0
    max_deceleration_clipped = min(max_deceleration, 8.0)

    positions = np.asarray([state.position for state in window_states], dtype=float)
    travel_distance = 0.0
    if len(positions) >= 2:
        travel_distance = float(np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1)))

    return {
        "avg_speed_11_30": float(np.mean(velocities)),
        "min_speed_11_30": float(np.min(velocities)),
        "max_deceleration_11_30": max_deceleration,
        "max_deceleration_clipped_11_30": max_deceleration_clipped,
        "low_speed_steps_11_30": int(np.sum(velocities < 0.5)),
        "travel_distance_11_30": travel_distance,
        "covered_steps_11_30": int(len(window_states)),
    }


def check_collision_in_window(scenario, planner, start_step: int, end_step: int):
    states = state_by_time_step(planner)
    vehicle_width = float(planner.config.vehicle_width)
    vehicle_length = float(planner.config.vehicle_length)

    for step in range(start_step, end_step + 1):
        state = states.get(step)
        if state is None:
            continue
        obstacle_ids = colliding_obstacles_id_at_step(
            scenario=scenario,
            step=step,
            ego_position=np.asarray(state.position, dtype=float),
            ego_orientation=float(state.orientation),
            ego_width=vehicle_width,
            ego_length=vehicle_length,
        )
        if obstacle_ids:
            return True, step, obstacle_ids
    return False, None, []


def remove_dynamic_obstacles(scenario):
    scenario_without_dynamic = copy.deepcopy(scenario)
    dynamic_obstacles = list(scenario_without_dynamic.dynamic_obstacles)
    if dynamic_obstacles:
        scenario_without_dynamic.remove_obstacle(dynamic_obstacles)
    return scenario_without_dynamic


def evaluate_free_flow_baseline(scenario, planning_problem, planning_cycle_max: int, start_step: int, end_step: int):
    row = {
        "free_planner_success": 0,
        "free_failure_reason": "",
        "free_avg_speed_11_30": "",
        "free_min_speed_11_30": "",
        "free_travel_distance_11_30": "",
    }
    try:
        free_scenario = remove_dynamic_obstacles(scenario)
        free_planner = solve_planning_problem(
            scenario=free_scenario,
            planning_problem=planning_problem,
            planning_cycle_max=planning_cycle_max,
            ignore_static_obstacles=True,
        )
        final_step = trajectory_final_step(free_planner)
        if final_step is None:
            row["free_failure_reason"] = "no_trajectory"
            return row
        if final_step < end_step:
            row["free_failure_reason"] = "trajectory_shorter_than_prediction_horizon"
            return row
        metrics = planning_behavior_metrics(free_planner, start_step, end_step, float(scenario.dt))
        row["free_avg_speed_11_30"] = metrics["avg_speed_11_30"]
        row["free_min_speed_11_30"] = metrics["min_speed_11_30"]
        row["free_travel_distance_11_30"] = metrics["travel_distance_11_30"]
        row["free_planner_success"] = 1
        row["free_failure_reason"] = "success"
        return row
    except Exception as exc:
        row["free_failure_reason"] = f"planner_exception: {type(exc).__name__}: {exc}"
        return row


def add_ablation_metrics(row: dict[str, Any]) -> None:
    row["avg_speed_reduction_by_obstacles_11_30"] = ""
    row["travel_distance_loss_by_obstacles_11_30"] = ""
    row["min_speed_reduction_by_obstacles_11_30"] = ""
    if row.get("free_planner_success") != 1:
        return
    required = [
        "avg_speed_11_30",
        "travel_distance_11_30",
        "min_speed_11_30",
        "free_avg_speed_11_30",
        "free_travel_distance_11_30",
        "free_min_speed_11_30",
    ]
    if any(row.get(key, "") == "" for key in required):
        return
    try:
        row["avg_speed_reduction_by_obstacles_11_30"] = max(
            0.0, float(row["free_avg_speed_11_30"]) - float(row["avg_speed_11_30"])
        )
        row["travel_distance_loss_by_obstacles_11_30"] = max(
            0.0, float(row["free_travel_distance_11_30"]) - float(row["travel_distance_11_30"])
        )
        row["min_speed_reduction_by_obstacles_11_30"] = max(
            0.0, float(row["free_min_speed_11_30"]) - float(row["min_speed_11_30"])
        )
    except (TypeError, ValueError):
        return


def evaluate_one(scenario_name: str, planning_cycle_max: int) -> dict[str, Any]:
    interaction = load_interaction_result(scenario_name)
    stats = interaction["interaction_stats"]
    steps = interaction["steps"]
    start_step = int(steps["prediction_start_step"]) + 1
    end_step = int(steps["prediction_start_step"]) + int(
        interaction["parameters"]["prediction_horizon_steps"]
    )

    scenario_path = find_scenario_path(scenario_name)
    scenario, planning_problem_set = CommonRoadFileReader(str(scenario_path)).open()
    planning_problem = choose_planning_problem(planning_problem_set)

    row: dict[str, Any] = {
        "scenario": scenario_name,
        "cumulative_interaction": float(stats["cumulative_discounted_intensity"]),
        "max_interaction": float(
            max(step["total_interaction_intensity"] for step in stats["per_step"])
        ),
        "prediction_start_step": int(steps["prediction_start_step"]),
        "evaluation_start_step": start_step,
        "evaluation_end_step": end_step,
        "planning_success": 0,
        "planning_failed": 1,
        "failure_reason": "",
        "collision_step": "",
        "collision_obstacles": "",
        "trajectory_final_step": "",
        "goal_reached": 0,
        "runtime_seconds": 0.0,
        "avg_speed_11_30": "",
        "min_speed_11_30": "",
        "max_deceleration_11_30": "",
        "max_deceleration_clipped_11_30": "",
        "low_speed_steps_11_30": "",
        "travel_distance_11_30": "",
        "covered_steps_11_30": "",
        "free_planner_success": "",
        "free_failure_reason": "",
        "free_avg_speed_11_30": "",
        "free_min_speed_11_30": "",
        "free_travel_distance_11_30": "",
        "avg_speed_reduction_by_obstacles_11_30": "",
        "travel_distance_loss_by_obstacles_11_30": "",
        "min_speed_reduction_by_obstacles_11_30": "",
    }

    tic = time.perf_counter()
    try:
        planner = solve_planning_problem(
            scenario=scenario,
            planning_problem=planning_problem,
            planning_cycle_max=planning_cycle_max,
            ignore_static_obstacles=True,
        )
        row["runtime_seconds"] = time.perf_counter() - tic
        final_step = trajectory_final_step(planner)
        row["trajectory_final_step"] = "" if final_step is None else int(final_step)
        row["goal_reached"] = int(bool(getattr(planner, "is_goal_reached", False)))

        if final_step is None:
            row["failure_reason"] = "no_trajectory"
            row.update(evaluate_free_flow_baseline(scenario, planning_problem, planning_cycle_max, start_step, end_step))
            add_ablation_metrics(row)
            return row
        if final_step < end_step:
            row.update(planning_behavior_metrics(planner, start_step, end_step, float(scenario.dt)))
            row["failure_reason"] = "trajectory_shorter_than_prediction_horizon"
            row.update(evaluate_free_flow_baseline(scenario, planning_problem, planning_cycle_max, start_step, end_step))
            add_ablation_metrics(row)
            return row

        row.update(planning_behavior_metrics(planner, start_step, end_step, float(scenario.dt)))
        row.update(evaluate_free_flow_baseline(scenario, planning_problem, planning_cycle_max, start_step, end_step))
        add_ablation_metrics(row)
        collision, collision_step, obstacle_ids = check_collision_in_window(
            scenario=scenario,
            planner=planner,
            start_step=start_step,
            end_step=end_step,
        )
        if collision:
            row["failure_reason"] = "collision_in_prediction_window"
            row["collision_step"] = int(collision_step)
            row["collision_obstacles"] = ";".join(str(item) for item in obstacle_ids)
            return row

        row["planning_success"] = 1
        row["planning_failed"] = 0
        row["failure_reason"] = "success"
        return row
    except Exception as exc:
        row["runtime_seconds"] = time.perf_counter() - tic
        row["failure_reason"] = f"planner_exception: {type(exc).__name__}: {exc}"
        return row


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else [
        "scenario",
        "cumulative_interaction",
        "max_interaction",
        "prediction_start_step",
        "evaluation_start_step",
        "evaluation_end_step",
        "planning_success",
        "planning_failed",
        "failure_reason",
        "collision_step",
        "collision_obstacles",
        "trajectory_final_step",
        "goal_reached",
        "runtime_seconds",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    index = 0
    while index < len(values):
        end = index + 1
        while end < len(values) and sorted_values[end] == sorted_values[index]:
            end += 1
        average_rank = (index + 1 + end) / 2.0
        ranks[order[index:end]] = average_rank
        index = end
    return ranks


def spearman_correlation(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    rx = average_ranks(x)
    ry = average_ranks(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def auc_score(x: np.ndarray, y: np.ndarray) -> float:
    positive = x[y == 1]
    negative = x[y == 0]
    if len(positive) == 0 or len(negative) == 0:
        return float("nan")
    wins = 0.0
    total = len(positive) * len(negative)
    for pos in positive:
        wins += float(np.sum(pos > negative))
        wins += 0.5 * float(np.sum(pos == negative))
    return wins / total


def pearson_correlation(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def fit_logistic_curve(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    if len(np.unique(y)) < 2:
        x_grid = np.linspace(float(x.min()), float(x.max()), 120)
        probability = np.full_like(x_grid, float(np.mean(y)), dtype=float)
        return x_grid, probability, {"beta0": float("nan"), "beta1": float("nan")}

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
    linear_grid = np.clip(beta[0] + beta[1] * z_grid, -40.0, 40.0)
    probability_grid = 1.0 / (1.0 + np.exp(-linear_grid))
    return x_grid, probability_grid, {"beta0": float(beta[0]), "beta1": float(beta[1])}


def write_logistic_fit_outputs(rows: list[dict[str, Any]]) -> None:
    x = np.asarray([float(row["cumulative_interaction"]) for row in rows], dtype=float)
    y = np.asarray([int(row["planning_failed"]) for row in rows], dtype=int)
    names = [str(row["scenario"]) for row in rows]

    x_grid, probability_grid, coefficients = fit_logistic_curve(x, y)
    fit_rows = [
        {
            "cumulative_interaction": float(x_value),
            "failure_probability": float(probability),
        }
        for x_value, probability in zip(x_grid, probability_grid)
    ]
    write_csv(OUTPUT_DIR / "idm_failure_logistic_fit.csv", fit_rows)

    summary_rows = [
        {
            "scenario_count": int(len(rows)),
            "failure_count": int(y.sum()),
            "success_count": int(len(y) - y.sum()),
            "failure_rate_overall": float(y.mean()) if len(y) else 0.0,
            "spearman_interaction_failure": spearman_correlation(x, y),
            "auc_by_interaction": auc_score(x, y),
            "logistic_beta0": coefficients["beta0"],
            "logistic_beta1": coefficients["beta1"],
        }
    ]
    write_csv(OUTPUT_DIR / "idm_failure_correlation_summary.csv", summary_rows)

    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=240)
    success = y == 0
    failed = y == 1
    rng = np.random.default_rng(20260506)
    jitter = rng.uniform(-0.035, 0.035, size=len(y))

    ax.scatter(
        x[success],
        y[success] + jitter[success],
        s=42,
        color="#2ca02c",
        edgecolor="black",
        linewidth=0.4,
        alpha=0.82,
        label="success",
        zorder=3,
    )
    ax.scatter(
        x[failed],
        y[failed] + jitter[failed],
        s=42,
        color="#d62728",
        edgecolor="black",
        linewidth=0.4,
        alpha=0.82,
        label="failed",
        zorder=3,
    )
    ax.plot(
        x_grid,
        probability_grid,
        color="#1f77b4",
        linewidth=2.2,
        label="fitted failure probability",
        zorder=4,
    )

    for name, x_value, y_value in zip(names, x, y):
        if y_value == 1 and x_value >= np.percentile(x, 80):
            ax.text(x_value, y_value + 0.055, name.replace("_1_T-1", ""), fontsize=6, rotation=25)

    ax.set_xlabel("Cumulative interaction intensity")
    ax.set_ylabel("Planning failure / probability")
    ax.set_ylim(-0.12, 1.12)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["success", "failure"])
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "interaction_vs_idm_planner_failure.png", bbox_inches="tight")
    plt.close(fig)


def numeric_column(rows: list[dict[str, Any]], key: str) -> tuple[np.ndarray, np.ndarray]:
    x_values = []
    y_values = []
    for row in rows:
        value = row.get(key, "")
        if value == "":
            continue
        x_value = float(row["cumulative_interaction"])
        y_value = float(value)
        if not np.isfinite(x_value) or not np.isfinite(y_value):
            continue
        x_values.append(x_value)
        y_values.append(y_value)
    return np.asarray(x_values, dtype=float), np.asarray(y_values, dtype=float)


def minmax_normalized(values: np.ndarray, inverse: bool = False) -> np.ndarray:
    if len(values) == 0:
        return values
    min_value = float(np.min(values))
    max_value = float(np.max(values))
    if max_value - min_value < 1e-9:
        normalized = np.zeros_like(values, dtype=float)
    else:
        normalized = (values - min_value) / (max_value - min_value)
    return 1.0 - normalized if inverse else normalized


def add_conservativeness_score(rows: list[dict[str, Any]]) -> None:
    valid_rows = [
        row
        for row in rows
        if row.get("avg_speed_11_30", "") != ""
        and row.get("travel_distance_11_30", "") != ""
        and row.get("max_deceleration_clipped_11_30", "") != ""
        and row.get("low_speed_steps_11_30", "") != ""
    ]
    if not valid_rows:
        return

    avg_speed = np.asarray([float(row["avg_speed_11_30"]) for row in valid_rows], dtype=float)
    distance = np.asarray([float(row["travel_distance_11_30"]) for row in valid_rows], dtype=float)
    decel = np.asarray([float(row["max_deceleration_clipped_11_30"]) for row in valid_rows], dtype=float)
    low_speed = np.asarray([float(row["low_speed_steps_11_30"]) for row in valid_rows], dtype=float)

    score = (
        0.35 * minmax_normalized(avg_speed, inverse=True)
        + 0.35 * minmax_normalized(distance, inverse=True)
        + 0.20 * minmax_normalized(decel)
        + 0.10 * minmax_normalized(low_speed)
    )

    for row, value in zip(valid_rows, score):
        row["planning_conservativeness_score"] = float(value)
    for row in rows:
        row.setdefault("planning_conservativeness_score", "")


def write_behavior_outputs(rows: list[dict[str, Any]]) -> None:
    metrics = [
        ("avg_speed_11_30", "Average speed"),
        ("min_speed_11_30", "Minimum speed"),
        ("max_deceleration_clipped_11_30", "Maximum deceleration"),
        ("low_speed_steps_11_30", "Low-speed steps"),
        ("travel_distance_11_30", "Travel distance"),
        ("planning_conservativeness_score", "Conservativeness score"),
        ("avg_speed_reduction_by_obstacles_11_30", "Speed reduction by obstacles"),
        ("travel_distance_loss_by_obstacles_11_30", "Distance loss by obstacles"),
        ("min_speed_reduction_by_obstacles_11_30", "Minimum-speed reduction"),
    ]

    summary_rows = []
    for key, label in metrics:
        x, y = numeric_column(rows, key)
        summary_rows.append(
            {
                "metric": key,
                "metric_label": label,
                "valid_count": int(len(y)),
                "pearson_interaction_metric": pearson_correlation(x, y),
                "spearman_interaction_metric": spearman_correlation(x, y),
                "metric_mean": float(np.mean(y)) if len(y) else float("nan"),
                "metric_min": float(np.min(y)) if len(y) else float("nan"),
                "metric_max": float(np.max(y)) if len(y) else float("nan"),
            }
        )
    write_csv(OUTPUT_DIR / "idm_behavior_correlation_summary.csv", summary_rows)

    plot_metrics = [
        ("avg_speed_11_30", "Average speed"),
        ("travel_distance_11_30", "Travel distance"),
        ("planning_conservativeness_score", "Conservativeness score"),
        ("avg_speed_reduction_by_obstacles_11_30", "Speed reduction by obstacles"),
        ("travel_distance_loss_by_obstacles_11_30", "Distance loss by obstacles"),
        ("min_speed_reduction_by_obstacles_11_30", "Minimum-speed reduction"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.0), dpi=230)
    axes_flat = axes.ravel()
    for ax, (key, label) in zip(axes_flat, plot_metrics):
        x, y = numeric_column(rows, key)
        failed = np.asarray(
            [
                int(row["planning_failed"])
                for row in rows
                if row.get(key, "") != ""
            ],
            dtype=bool,
        )
        colors = np.where(failed, "#d62728", "#2ca02c")
        ax.scatter(x, y, s=36, c=colors, edgecolor="black", linewidth=0.35, alpha=0.82)
        if len(x) >= 2 and np.std(x) > 0 and np.std(y) > 0:
            coeff = np.polyfit(np.log1p(x), y, 1)
            x_grid = np.linspace(float(x.min()), float(x.max()), 160)
            y_grid = coeff[0] * np.log1p(x_grid) + coeff[1]
            ax.plot(x_grid, y_grid, color="#1f77b4", linewidth=1.8)
            rho = spearman_correlation(x, y)
            ax.text(0.03, 0.93, f"rho={rho:.2f}", transform=ax.transAxes, fontsize=8)
        ax.set_xlabel("Cumulative interaction intensity", fontsize=8)
        ax.set_ylabel(label, fontsize=8)
        ax.grid(True, alpha=0.25, linewidth=0.6)
        ax.tick_params(labelsize=8)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "interaction_vs_idm_behavior_metrics.png", bbox_inches="tight")
    plt.close(fig)

    fig_ablation, axes_ablation = plt.subplots(1, 3, figsize=(12.0, 3.8), dpi=240)
    ablation_metrics = [
        ("avg_speed_reduction_by_obstacles_11_30", "Speed reduction by obstacles"),
        ("travel_distance_loss_by_obstacles_11_30", "Distance loss by obstacles"),
        ("min_speed_reduction_by_obstacles_11_30", "Minimum-speed reduction"),
    ]
    for ax, (key, label) in zip(axes_ablation, ablation_metrics):
        x, y = numeric_column(rows, key)
        failed = np.asarray(
            [
                int(row["planning_failed"])
                for row in rows
                if row.get(key, "") != "" and np.isfinite(float(row[key]))
            ],
            dtype=bool,
        )
        colors = np.where(failed, "#d62728", "#2ca02c")
        ax.scatter(x, y, s=40, c=colors, edgecolor="black", linewidth=0.35, alpha=0.85)
        if len(x) >= 2 and np.std(x) > 0 and np.std(y) > 0:
            coeff = np.polyfit(np.log1p(x), y, 1)
            x_grid = np.linspace(float(x.min()), float(x.max()), 160)
            y_grid = coeff[0] * np.log1p(x_grid) + coeff[1]
            ax.plot(x_grid, y_grid, color="#1f77b4", linewidth=1.9)
            ax.text(0.03, 0.91, f"rho={spearman_correlation(x, y):.2f}", transform=ax.transAxes, fontsize=8)
        ax.set_xlabel("Cumulative interaction intensity", fontsize=8)
        ax.set_ylabel(label, fontsize=8)
        ax.grid(True, alpha=0.25, linewidth=0.6)
        ax.tick_params(labelsize=8)
    fig_ablation.tight_layout()
    fig_ablation.savefig(OUTPUT_DIR / "interaction_vs_idm_obstacle_response.png", bbox_inches="tight")
    plt.close(fig_ablation)

    x, y = numeric_column(rows, "planning_conservativeness_score")
    failed = np.asarray(
        [
            int(row["planning_failed"])
            for row in rows
            if row.get("planning_conservativeness_score", "") != ""
            and np.isfinite(float(row["planning_conservativeness_score"]))
        ],
        dtype=bool,
    )
    fig2, ax2 = plt.subplots(figsize=(7.0, 4.3), dpi=240)
    colors = np.where(failed, "#d62728", "#2ca02c")
    ax2.scatter(x, y, s=42, c=colors, edgecolor="black", linewidth=0.4, alpha=0.85)
    if len(x) >= 2 and np.std(x) > 0 and np.std(y) > 0:
        coeff = np.polyfit(np.log1p(x), y, 1)
        x_grid = np.linspace(float(x.min()), float(x.max()), 160)
        y_grid = coeff[0] * np.log1p(x_grid) + coeff[1]
        ax2.plot(x_grid, y_grid, color="#1f77b4", linewidth=2.0)
        ax2.text(
            0.03,
            0.93,
            f"rho={spearman_correlation(x, y):.2f}",
            transform=ax2.transAxes,
            fontsize=9,
        )
    ax2.scatter([], [], s=42, c="#2ca02c", edgecolor="black", linewidth=0.4, label="success")
    ax2.scatter([], [], s=42, c="#d62728", edgecolor="black", linewidth=0.4, label="failed")
    ax2.set_xlabel("Cumulative interaction intensity")
    ax2.set_ylabel("Planning conservativeness score")
    ax2.grid(True, alpha=0.25, linewidth=0.6)
    ax2.legend(frameon=False, fontsize=8)
    fig2.tight_layout()
    fig2.savefig(OUTPUT_DIR / "interaction_vs_idm_conservativeness.png", bbox_inches="tight")
    plt.close(fig2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--planning-cycle-max", type=int, default=3)
    parser.add_argument(
        "--include-extreme",
        action="store_true",
        help="Include the five extreme high-interaction scenarios in statistics.",
    )
    args = parser.parse_args()

    logging.getLogger("cr_idm").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    excluded = set() if args.include_extreme else DEFAULT_EXCLUDED_SCENARIOS
    names = scenario_names(limit=args.limit, excluded=excluded)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    if excluded:
        print("Excluded scenarios:")
        for name in sorted(excluded):
            print(f"- {name}")
    for index, name in enumerate(names, start=1):
        print(f"[{index:02d}/{len(names):02d}] evaluating {name}", flush=True)
        rows.append(evaluate_one(name, planning_cycle_max=args.planning_cycle_max))

    add_conservativeness_score(rows)

    detail_path = OUTPUT_DIR / "idm_planner_vs_interaction_detail.csv"
    write_csv(detail_path, rows)
    write_logistic_fit_outputs(rows)
    write_behavior_outputs(rows)

    print(detail_path)
    print(OUTPUT_DIR / "idm_failure_logistic_fit.csv")
    print(OUTPUT_DIR / "idm_failure_correlation_summary.csv")
    print(OUTPUT_DIR / "interaction_vs_idm_planner_failure.png")
    print(OUTPUT_DIR / "idm_behavior_correlation_summary.csv")
    print(OUTPUT_DIR / "interaction_vs_idm_behavior_metrics.png")
    print(OUTPUT_DIR / "interaction_vs_idm_obstacle_response.png")
    print(OUTPUT_DIR / "interaction_vs_idm_conservativeness.png")


if __name__ == "__main__":
    main()
