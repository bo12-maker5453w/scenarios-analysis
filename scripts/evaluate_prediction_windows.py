"""
Evaluate Wale-Net inference windows on CommonRoad scenarios.

The script compares different history/prediction window settings using the same
pretrained Wale-Net weights and reports ADE, FDE and Gaussian NLL against the
future trajectory stored in the CommonRoad scenario.
"""

import argparse
import json
import math
import os
import sys
import traceback
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from commonroad.common.file_reader import CommonRoadFileReader  # type: ignore

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WALE_NET_ROOT = os.path.join(PROJECT_ROOT, "wale_net")
if os.path.isdir(WALE_NET_ROOT) and WALE_NET_ROOT not in sys.path:
    sys.path.insert(0, WALE_NET_ROOT)

from mod_prediction import WaleNet  # type: ignore  # noqa: E402

EPS = 1e-8


def find_xml_path(target_name: str, root_dir: str) -> Optional[str]:
    for root, _, files in os.walk(root_dir):
        if f"{target_name}.xml" in files:
            return os.path.join(root, f"{target_name}.xml")
    return None


def parse_window(value: str) -> Tuple[int, int]:
    parts = value.replace("x", ":").replace(",", ":").split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("窗口格式应为 history:horizon，例如 30:30")
    history, horizon = int(parts[0]), int(parts[1])
    if history <= 0 or horizon <= 0:
        raise argparse.ArgumentTypeError("history 和 horizon 必须为正整数")
    return history, horizon


def obstacle_position_at(obstacle, time_step: int) -> Optional[np.ndarray]:
    traj = obstacle.prediction.trajectory.state_list
    if 0 <= time_step < len(traj):
        pos = getattr(traj[time_step], "position", None)
        if pos is not None:
            return np.asarray(pos, dtype=float)[:2]
    return None


def obstacle_has_window(obstacle, start_step: int, horizon: int) -> bool:
    traj = obstacle.prediction.trajectory.state_list
    return start_step >= 0 and start_step + horizon < len(traj)


def ground_truth_future(obstacle, start_step: int, horizon: int) -> np.ndarray:
    return np.asarray(
        [obstacle_position_at(obstacle, step) for step in range(start_step + 1, start_step + horizon + 1)],
        dtype=float,
    )


def gaussian_nll(point: np.ndarray, mean: np.ndarray, covariance: np.ndarray) -> float:
    cov = np.asarray(covariance, dtype=float)
    if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
        cov = np.eye(2, dtype=float) * 4.0
    cov = cov + np.eye(2, dtype=float) * 1e-6
    det = max(float(np.linalg.det(cov)), EPS)
    inv = np.linalg.inv(cov)
    diff = point - mean
    mahal = float(diff.T @ inv @ diff)
    return 0.5 * (mahal + math.log(det) + 2.0 * math.log(2.0 * math.pi))


def configure_predictor_window(predictor: WaleNet, history: int, horizon: int) -> None:
    predictor.pred_common_args["in_length"] = int(history)
    predictor.pred_common_args["out_length"] = int(horizon)
    predictor.net.args["in_length"] = int(history)
    predictor.net.args["out_length"] = int(horizon)
    predictor.net.out_length = int(horizon)


def select_obstacle_ids(scenario, time_step: int, horizon: int, topk: int) -> List[int]:
    ids = []
    for obstacle in scenario.dynamic_obstacles:
        if obstacle_has_window(obstacle, time_step, horizon):
            ids.append(int(obstacle.obstacle_id))
    ids.sort()
    if topk > 0:
        return ids[:topk]
    return ids


def valid_time_steps(scenario, history: int, horizon: int, stride: int, max_samples: int) -> List[int]:
    max_final = max(
        len(obstacle.prediction.trajectory.state_list) for obstacle in scenario.dynamic_obstacles
    )
    candidates = list(range(history, max(0, max_final - horizon - 1), stride))
    valid = [t for t in candidates if select_obstacle_ids(scenario, t, horizon, topk=1)]
    if max_samples > 0:
        return valid[:max_samples]
    return valid


def evaluate_window(scenario, history: int, horizon: int, stride: int, max_samples: int, topk: int) -> Dict[str, object]:
    predictor = WaleNet(scenario, verbose=False)
    configure_predictor_window(predictor, history, horizon)

    records = []
    time_steps = valid_time_steps(scenario, history, horizon, stride, max_samples)

    for time_step in time_steps:
        obstacle_ids = select_obstacle_ids(scenario, time_step, horizon, topk)
        if not obstacle_ids:
            continue

        try:
            prediction = predictor.step(time_step, obstacle_ids)
        except Exception as exc:
            records.append({"time_step": time_step, "error": str(exc)})
            continue

        for obstacle_id in obstacle_ids:
            if obstacle_id not in prediction:
                continue

            obstacle = scenario.obstacle_by_id(obstacle_id)
            gt = ground_truth_future(obstacle, time_step, horizon)
            pos = np.asarray(prediction[obstacle_id].get("pos_list", []), dtype=float)
            cov = np.asarray(prediction[obstacle_id].get("cov_list", []), dtype=float)
            length = min(len(gt), len(pos), horizon)
            if length <= 0:
                continue

            gt = gt[:length, :2]
            pos = pos[:length, :2]
            errors = np.linalg.norm(pos - gt, axis=1)
            nll_values = []
            for idx in range(length):
                if cov.ndim == 3 and idx < len(cov):
                    covariance = cov[idx]
                else:
                    covariance = np.eye(2, dtype=float) * 4.0
                nll_values.append(gaussian_nll(gt[idx], pos[idx], covariance))

            records.append(
                {
                    "time_step": int(time_step),
                    "obstacle_id": int(obstacle_id),
                    "ade": float(np.mean(errors)),
                    "fde": float(errors[-1]),
                    "nll": float(np.mean(nll_values)),
                    "num_steps": int(length),
                }
            )

    valid_records = [record for record in records if "ade" in record]
    if valid_records:
        ade_values = np.asarray([record["ade"] for record in valid_records], dtype=float)
        fde_values = np.asarray([record["fde"] for record in valid_records], dtype=float)
        nll_values = np.asarray([record["nll"] for record in valid_records], dtype=float)
        summary = {
            "num_predictions": int(len(valid_records)),
            "mean_ade": float(np.mean(ade_values)),
            "median_ade": float(np.median(ade_values)),
            "mean_fde": float(np.mean(fde_values)),
            "median_fde": float(np.median(fde_values)),
            "mean_nll": float(np.mean(nll_values)),
            "median_nll": float(np.median(nll_values)),
        }
    else:
        summary = {
            "num_predictions": 0,
            "mean_ade": None,
            "median_ade": None,
            "mean_fde": None,
            "median_fde": None,
            "mean_nll": None,
            "median_nll": None,
        }

    return {
        "history_steps": int(history),
        "prediction_horizon_steps": int(horizon),
        "time_steps": [int(step) for step in time_steps],
        "summary": summary,
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="对比 Wale-Net 不同历史/预测窗口的预测效果")
    parser.add_argument("scenario", help="场景名称，不带 .xml")
    parser.add_argument("--windows", nargs="+", type=parse_window, default=[(30, 30), (20, 20)], help="窗口列表，例如 30:30 20:20")
    parser.add_argument("--stride", type=int, default=10, help="评估起点采样间隔，单位为场景步")
    parser.add_argument("--max-samples", type=int, default=8, help="每个窗口最多评估多少个起点；0 表示不限制")
    parser.add_argument("--topk", type=int, default=5, help="每个起点最多评估多少辆车；0 表示全部")
    parser.add_argument(
        "--output-dir",
        default=os.path.join(PROJECT_ROOT, "outputs", "evaluation", "prediction_windows"),
        help="输出目录",
    )
    args = parser.parse_args()

    cwd = PROJECT_ROOT
    xml_file = find_xml_path(args.scenario, os.path.join(cwd, "scenarios"))
    if xml_file is None:
        raise FileNotFoundError(f"找不到场景文件: {args.scenario}.xml")

    scenario, _ = CommonRoadFileReader(xml_file).open()
    results = {
        "scenario_name": args.scenario,
        "xml_file": xml_file,
        "scenario_dt": float(scenario.dt),
        "windows": {},
    }

    for history, horizon in args.windows:
        key = f"{history}->{horizon}"
        print(f"评估窗口 {key} ...")
        results["windows"][key] = evaluate_window(
            scenario=scenario,
            history=history,
            horizon=horizon,
            stride=max(1, args.stride),
            max_samples=args.max_samples,
            topk=args.topk,
        )
        print(json.dumps(results["windows"][key]["summary"], ensure_ascii=False, indent=2))

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, f"{args.scenario}_walenet_window_eval.json")
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    print(f"评估完成: {output_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"运行出错: {exc}")
        traceback.print_exc()
        sys.exit(1)
