"""

纯交互强度量化脚本

==================

功能:

  1. 加载 CommonRoad 场景并计算 ego 可达集

  2. 选取 ego 周围关键交互车辆

  3. 基于“ego 可达域 × 周车概率分布 × 相对逼近权重”量化交互强度

  4. 仅导出交互统计 JSON

时间对齐:

  - 可达集可从场景起点开始计算;

  - 概率预测需要历史轨迹输入;

  - 因此只在历史窗口满足后开始计算交互强度。

"""

import os

import sys

import json

import math

import argparse

import traceback

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from matplotlib.path import Path

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WALE_NET_ROOT = os.path.join(PROJECT_ROOT, "wale_net")
if os.path.isdir(WALE_NET_ROOT) and WALE_NET_ROOT not in sys.path:
    sys.path.insert(0, WALE_NET_ROOT)

try:
    from mod_prediction import WaleNet  # type: ignore
except Exception:
    WaleNet = None  # type: ignore

from commonroad.common.file_reader import CommonRoadFileReader  # type: ignore

from commonroad_reach.data_structure.configuration_builder import ConfigurationBuilder  # type: ignore

from commonroad_reach.data_structure.reach.reach_interface import ReachableSetInterface  # type: ignore

from commonroad_route_planner.route_planner import RoutePlanner  # type: ignore

EPS = 1e-8

def find_xml_path(target_name: str, root_dir: str) -> Optional[str]:

    for root, _, files in os.walk(root_dir):

        if f"{target_name}.xml" in files:

            return os.path.join(root, f"{target_name}.xml")

    return None

def infer_scene_mode(scenario_name: str, xml_file: str) -> str:

    lower = f"{scenario_name} {xml_file}".lower()

    if "a9" in lower or "highway" in lower or "motorway" in lower:

        return "highway"

    return "intersection"

def apply_vehicle_profile(config, scene_mode: str, steps: Optional[int]) -> None:

    if scene_mode == "highway":

        config.planning.coordinate_system = "CVLN"

        config.vehicle.ego.v_max = 36.1

        config.vehicle.ego.v_min = 20.0

        config.vehicle.ego.a_max = 2.0

        config.vehicle.ego.a_min = -5.0

        config.vehicle.ego.a_lat_max = 1.5

        config.vehicle.ego.v_lat_max = 1.5

        config.vehicle.ego.v_lat_min = -1.5

    else:

        config.planning.coordinate_system = "CART" # 路口强制使用笛卡尔系以兼容复杂拓扑

        config.vehicle.ego.v_max = 36.1             # 提高限速以兼容真实录制场景

        config.vehicle.ego.v_min = 0.0

        config.vehicle.ego.v_lon_min = 0.0

        config.vehicle.ego.a_max = 2.0

        config.vehicle.ego.a_min = -5.0

        config.vehicle.ego.a_lat_max = 1.0

        config.vehicle.ego.v_lat_max = 5.0

        config.vehicle.ego.v_lat_min = -5.0

    if steps is not None:

        config.planning.steps_computation = steps

    config.general.save_plots = False

    config.general.save_gif = False

    config.update()

def collect_route_lanelet_ids(config) -> List[int]:

    route_planner = RoutePlanner(config.scenario.lanelet_network, config.planning_problem)

    routes = route_planner.plan_routes()

    lanelet_ids = set()

    for route in routes:

        lanelet_ids.update(int(lanelet_id) for lanelet_id in route.lanelet_ids)

    return sorted(lanelet_ids)

def apply_intersection_route_filter(config) -> List[int]:

    try:

        lanelet_ids = collect_route_lanelet_ids(config)

        if lanelet_ids:

            config.update(list_ids_lanelets=lanelet_ids)

        return lanelet_ids

    except Exception as exc:

        print(f"⚠️  交叉口路线 lanelet 过滤失败，继续使用未过滤路网: {exc}")

        return []

def state_position(state) -> Optional[Tuple[float, float]]:

    if state is None or getattr(state, "position", None) is None:

        return None

    pos = state.position

    return float(pos[0]), float(pos[1])

def distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:

    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def get_state_at_time(dynamic_obstacle, time_step: int):

    traj = dynamic_obstacle.prediction.trajectory.state_list

    if 0 <= time_step < len(traj):

        return traj[time_step]

    return None

def get_occupancy_vertices(dynamic_obstacle, time_step: int):

    occ = dynamic_obstacle.prediction.occupancy_at_time_step(time_step)

    if occ is None or getattr(occ, "shape", None) is None:

        return None

    shape = occ.shape

    if hasattr(shape, "vertices"):

        return shape.vertices

    return None

def select_interaction_obstacles(scenario, ego_pos: Tuple[float, float], topk: int, initial_step: int) -> List[int]:

    scored = []

    for obs in scenario.dynamic_obstacles:

        st = get_state_at_time(obs, initial_step)

        pos = state_position(st)

        if pos is None:

            continue

        scored.append((distance(ego_pos, pos), obs.obstacle_id))

    scored.sort(key=lambda x: x[0])

    if topk > 0:

        return [oid for _, oid in scored[:topk]]

    else:

        return [oid for _, oid in scored]

def state_velocity_vector(state) -> Optional[np.ndarray]:

    pos = state_position(state)

    if pos is None:

        return None

    if hasattr(state, "velocity_y") and getattr(state, "velocity_y") is not None:

        vx = float(getattr(state, "velocity", 0.0) or 0.0)

        vy = float(getattr(state, "velocity_y", 0.0) or 0.0)

        return np.array([vx, vy], dtype=float)

    speed = float(getattr(state, "velocity", 0.0) or 0.0)

    orientation = float(getattr(state, "orientation", 0.0) or 0.0)

    return np.array([speed * math.cos(orientation), speed * math.sin(orientation)], dtype=float)

def extract_polygon_vertices_from_node(node) -> List[np.ndarray]:

    polygons: List[np.ndarray] = []

    for attr in ["position_rectangle", "polygon", "shape", "occupancy", "drivable_area"]:

        obj = getattr(node, attr, None)

        if obj is None:

            continue

        if hasattr(obj, "vertices"):

            vertices = np.asarray(obj.vertices, dtype=float)

            if vertices.ndim == 2 and vertices.shape[0] >= 3:

                polygons.append(vertices)

        if hasattr(obj, "shapes"):

            for sub_shape in getattr(obj, "shapes"):

                if hasattr(sub_shape, "vertices"):

                    vertices = np.asarray(sub_shape.vertices, dtype=float)

                    if vertices.ndim == 2 and vertices.shape[0] >= 3:

                        polygons.append(vertices)

    p_lon_min = getattr(node, "p_lon_min", None)

    p_lon_max = getattr(node, "p_lon_max", None)

    p_lat_min = getattr(node, "p_lat_min", None)

    p_lat_max = getattr(node, "p_lat_max", None)

    if all(value is not None for value in [p_lon_min, p_lon_max, p_lat_min, p_lat_max]):

        polygons.append(np.array([

            [float(p_lon_min), float(p_lat_min)],

            [float(p_lon_max), float(p_lat_min)],

            [float(p_lon_max), float(p_lat_max)],

            [float(p_lon_min), float(p_lat_max)],

        ], dtype=float))

    return polygons

def get_reachable_set_polygons(reach_interface, step: int) -> List[np.ndarray]:

    polygons: List[np.ndarray] = []

    for node in reach_interface.reachable_set_at_step(step):

        polygons.extend(extract_polygon_vertices_from_node(node))

    return polygons

def polygon_area(vertices: np.ndarray) -> float:

    x = vertices[:, 0]

    y = vertices[:, 1]

    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

def polygon_centroid(vertices: np.ndarray) -> np.ndarray:

    area = polygon_area(vertices)

    if area < EPS:

        return vertices.mean(axis=0)

    cross = vertices[:, 0] * np.roll(vertices[:, 1], -1) - np.roll(vertices[:, 0], -1) * vertices[:, 1]

    denom = 3.0 * np.sum(cross)

    if abs(denom) < EPS:

        return vertices.mean(axis=0)

    cx = np.sum((vertices[:, 0] + np.roll(vertices[:, 0], -1)) * cross)

    cy = np.sum((vertices[:, 1] + np.roll(vertices[:, 1], -1)) * cross)

    return np.array([cx / denom, cy / denom], dtype=float)

def aggregate_polygons_centroid(polygons: Sequence[np.ndarray]) -> Optional[np.ndarray]:

    if not polygons:

        return None

    weighted_sum = np.zeros(2, dtype=float)

    total_area = 0.0

    for polygon in polygons:

        area = polygon_area(polygon)

        if area < EPS:

            continue

        weighted_sum += area * polygon_centroid(polygon)

        total_area += area

    if total_area < EPS:

        return np.vstack(polygons).mean(axis=0)

    return weighted_sum / total_area

def compute_ego_reference_trajectory(reach_interface, dt: float) -> Dict[int, Dict[str, List[float]]]:

    centers: Dict[int, np.ndarray] = {}

    for step in range(reach_interface.step_start, reach_interface.step_end + 1):

        center = aggregate_polygons_centroid(get_reachable_set_polygons(reach_interface, step))

        if center is not None:

            centers[step] = center

    reference: Dict[int, Dict[str, List[float]]] = {}

    for step, center in centers.items():

        prev_center = centers.get(step - 1, center)

        next_center = centers.get(step + 1, center)

        if step - 1 in centers and step + 1 in centers:

            velocity = (next_center - prev_center) / (2.0 * dt)

        elif step - 1 in centers:

            velocity = (center - prev_center) / dt

        elif step + 1 in centers:

            velocity = (next_center - center) / dt

        else:

            velocity = np.zeros(2, dtype=float)

        reference[step] = {"position": center.tolist(), "velocity": velocity.tolist()}

    return reference

def compute_covariance_from_occupancy(vertices: Optional[np.ndarray], orientation: float) -> np.ndarray:

    if vertices is not None and len(vertices) >= 3:

        center = vertices.mean(axis=0)

        centered = vertices - center

        cov = np.cov(centered.T)

        return cov + np.eye(2) * 0.25

    c = math.cos(orientation)

    s = math.sin(orientation)

    rotation = np.array([[c, -s], [s, c]], dtype=float)

    diag = np.diag([2.5 ** 2, 1.0 ** 2])

    return rotation @ diag @ rotation.T

def build_obstacle_distribution(dynamic_obstacle, time_step: int) -> Optional[Dict[str, np.ndarray]]:

    state = get_state_at_time(dynamic_obstacle, time_step)

    pos = state_position(state)

    if state is None or pos is None:

        return None

    velocity = state_velocity_vector(state)

    if velocity is None:

        velocity = np.zeros(2, dtype=float)

    orientation = float(getattr(state, "orientation", 0.0) or 0.0)

    covariance = compute_covariance_from_occupancy(get_occupancy_vertices(dynamic_obstacle, time_step), orientation)

    covariance += np.eye(2) * 1e-6

    return {

        "mean": np.asarray(pos, dtype=float),

        "covariance": covariance,

        "velocity": velocity,

    }

def build_obstacle_distribution_from_walenet(prediction_result: Dict[int, Dict[str, np.ndarray]], obstacle_id: int, future_index: int, prediction_dt: float) -> Optional[Dict[str, np.ndarray]]:

    pred = prediction_result.get(int(obstacle_id))

    if pred is None:

        return None

    pos_list = np.asarray(pred.get("pos_list", []), dtype=float)

    cov_list = np.asarray(pred.get("cov_list", []), dtype=float)

    if future_index < 0 or future_index >= len(pos_list):

        return None

    mean = np.asarray(pos_list[future_index], dtype=float)

    if mean.shape[0] < 2 or not np.all(np.isfinite(mean[:2])):

        return None

    if cov_list.ndim == 3 and future_index < len(cov_list):

        covariance = np.asarray(cov_list[future_index], dtype=float)

    else:

        covariance = np.eye(2, dtype=float) * 4.0

    if covariance.shape != (2, 2) or not np.all(np.isfinite(covariance)):

        covariance = np.eye(2, dtype=float) * 4.0

    covariance = covariance + np.eye(2, dtype=float) * 1e-6

    if future_index > 0 and future_index < len(pos_list):

        velocity = (pos_list[future_index] - pos_list[future_index - 1]) / prediction_dt

    elif future_index + 1 < len(pos_list):

        velocity = (pos_list[future_index + 1] - pos_list[future_index]) / prediction_dt

    else:

        velocity = np.zeros(2, dtype=float)

    return {

        "mean": mean[:2],

        "covariance": covariance,

        "velocity": np.asarray(velocity[:2], dtype=float),

    }


def gaussian_density(points: np.ndarray, mean: np.ndarray, covariance: np.ndarray) -> np.ndarray:

    diff = points - mean

    inv_cov = np.linalg.inv(covariance)

    exponent = np.einsum("...i,ij,...j->...", diff, inv_cov, diff)

    det_cov = max(float(np.linalg.det(covariance)), EPS)

    norm = 1.0 / (2.0 * math.pi * math.sqrt(det_cov))

    return norm * np.exp(-0.5 * exponent)

def grid_points_for_polygon(vertices: np.ndarray, resolution: float) -> Tuple[np.ndarray, float]:

    xs = np.arange(float(np.min(vertices[:, 0])), float(np.max(vertices[:, 0])) + resolution, resolution)

    ys = np.arange(float(np.min(vertices[:, 1])), float(np.max(vertices[:, 1])) + resolution, resolution)

    if xs.size == 0 or ys.size == 0:

        return np.empty((0, 2), dtype=float), resolution * resolution

    xx, yy = np.meshgrid(xs, ys)

    samples = np.column_stack([xx.ravel(), yy.ravel()])

    mask = Path(vertices).contains_points(samples, radius=1e-9)

    return samples[mask], resolution * resolution

def integrate_probability_over_polygons(polygons: Sequence[np.ndarray], mean: np.ndarray, covariance: np.ndarray, grid_resolution: float) -> Tuple[float, float]:

    total_mass = 0.0

    total_area = 0.0

    for polygon in polygons:

        area = polygon_area(polygon)

        if area < EPS:

            continue

        points, cell_area = grid_points_for_polygon(polygon, grid_resolution)

        if points.size == 0:

            density = gaussian_density(polygon_centroid(polygon).reshape(1, 2), mean, covariance)[0]

            total_mass += density * area

            total_area += area

            continue

        total_mass += float(np.sum(gaussian_density(points, mean, covariance)) * cell_area)

        total_area += area

    return total_mass, total_area

def relative_approach_weight(ego_position: np.ndarray, ego_velocity: np.ndarray, obstacle_mean: np.ndarray, obstacle_velocity: np.ndarray) -> float:

    relative_position = obstacle_mean - ego_position

    relative_velocity = obstacle_velocity - ego_velocity

    denom = np.linalg.norm(relative_position) * np.linalg.norm(relative_velocity) + EPS

    return max(0.0, -float(np.dot(relative_position, relative_velocity)) / denom)

def resolve_prediction_start_step(scenario_dt: float, history_seconds: float, history_steps: Optional[int]) -> int:

    if history_steps is not None:

        return max(0, int(history_steps))

    if history_seconds > 0.0:

        return max(0, int(math.ceil(history_seconds / scenario_dt)))

    return 10

def compute_interaction_intensity(reach_interface, scenario, obstacle_ids: Sequence[int], dt_scale: int, dt: float, grid_resolution: float, normalize_by_area: bool, gamma: float, prediction_start_step: int, prediction_result: Dict[int, Dict[str, np.ndarray]], prediction_horizon_steps: int) -> Dict[str, object]:

    ego_reference = compute_ego_reference_trajectory(reach_interface, dt)

    per_step_results = []

    cumulative_discounted = 0.0

    per_obstacle_discounted: Dict[int, float] = {int(oid): 0.0 for oid in obstacle_ids}

    first_valid_reach_step = max(reach_interface.step_start, int(math.ceil((prediction_start_step + 1) / max(1, dt_scale))))

    last_valid_reach_step = min(reach_interface.step_end, int(math.floor((prediction_start_step + prediction_horizon_steps) / max(1, dt_scale))))

    for step in range(first_valid_reach_step, last_valid_reach_step + 1):

        polygons = get_reachable_set_polygons(reach_interface, step)

        ego_info = ego_reference.get(step)

        scenario_time_step = step * dt_scale

        if not polygons or ego_info is None or scenario_time_step <= prediction_start_step:

            continue

        ego_position = np.asarray(ego_info["position"], dtype=float)

        ego_velocity = np.asarray(ego_info["velocity"], dtype=float)

        total_area = sum(polygon_area(polygon) for polygon in polygons)

        obstacle_results = []

        total_step_intensity = 0.0

        total_step_base_mass = 0.0

        for oid in obstacle_ids:

            future_index = int(scenario_time_step - prediction_start_step - 1)

            distribution = build_obstacle_distribution_from_walenet(prediction_result, int(oid), future_index, scenario.dt)

            if distribution is None:

                continue

            base_mass, area = integrate_probability_over_polygons(polygons, distribution["mean"], distribution["covariance"], grid_resolution)

            base_value = base_mass / (area + EPS) if normalize_by_area else base_mass

            alpha = relative_approach_weight(ego_position, ego_velocity, distribution["mean"], distribution["velocity"])

            intensity = alpha * base_value

            obstacle_results.append({

                "obstacle_id": int(oid),

                "prediction_future_index": int(future_index),

                "mean": distribution["mean"].tolist(),

                "velocity": distribution["velocity"].tolist(),

                "alpha": float(alpha),

                "probability_mass": float(base_mass),

                "reachable_area": float(area),

                "base_value": float(base_value),

                "intensity": float(intensity),

            })

            total_step_intensity += intensity

            total_step_base_mass += base_mass

            time_weight = gamma ** future_index

            per_obstacle_discounted[int(oid)] += time_weight * intensity

        time_weight = gamma ** int(scenario_time_step - prediction_start_step - 1)

        cumulative_discounted += time_weight * total_step_intensity

        obstacle_results.sort(key=lambda item: item["intensity"], reverse=True)

        per_step_results.append({

            "reach_step": int(step),

            "scenario_time_step": int(scenario_time_step),

            "time_seconds": float(scenario_time_step * scenario.dt),

            "ego_reference_position": ego_position.tolist(),

            "ego_reference_velocity": ego_velocity.tolist(),

            "ego_reachable_area": float(total_area),

            "total_probability_mass": float(total_step_base_mass),

            "total_interaction_intensity": float(total_step_intensity),

            "obstacles": obstacle_results,

        })

    obstacle_summary = [

        {"obstacle_id": int(oid), "discounted_intensity": float(value)}

        for oid, value in sorted(per_obstacle_discounted.items(), key=lambda item: item[1], reverse=True)

    ]

    return {

        "normalize_by_area": normalize_by_area,

        "grid_resolution": grid_resolution,

        "discount_gamma": gamma,

        "prediction_start_step": int(prediction_start_step),

        "prediction_start_time_seconds": float(prediction_start_step * scenario.dt),

        "per_step": per_step_results,

        "cumulative_discounted_intensity": float(cumulative_discounted),

        "per_obstacle_discounted_summary": obstacle_summary,

    }

def run_interaction_quantification(scenario_name: str, cwd: str, steps: Optional[int], topk: int, grid_resolution: float, normalize_by_area: bool, gamma: float, history_seconds: float, history_steps: Optional[int], prediction_horizon_steps: int) -> str:

    scenarios_root = os.path.join(cwd, "scenarios")

    output_root = os.path.join(cwd, "outputs", "interaction")

    os.makedirs(output_root, exist_ok=True)

    xml_file = find_xml_path(scenario_name, scenarios_root)

    if not xml_file:

        raise FileNotFoundError(f"找不到场景文件: {scenario_name}.xml")

    scene_mode = infer_scene_mode(scenario_name, xml_file)

    builder = ConfigurationBuilder()

    config = builder.build_configuration(scenario_name)

    config.general.path_scenarios = os.path.dirname(xml_file)

    config.general.path_output = output_root

    apply_vehicle_profile(config, scene_mode, steps)

    route_lanelet_ids = apply_intersection_route_filter(config) if scene_mode == "intersection" else []

    if route_lanelet_ids:

        print(f"📍 交叉口路线 lanelet 过滤: {route_lanelet_ids}")

    reach_interface = ReachableSetInterface(config)

    reach_interface.compute_reachable_sets()

    scenario, _ = CommonRoadFileReader(xml_file).open()

    dt_scale = max(1, round(config.planning.dt / scenario.dt))

    prediction_start_step = resolve_prediction_start_step(scenario.dt, history_seconds, history_steps)

    ego_initial = config.planning_problem.initial_state

    ego_pos = state_position(ego_initial)

    if ego_pos is None:

        raise RuntimeError("无法获取 ego 初始位置")

    obstacle_ids = select_interaction_obstacles(scenario, ego_pos, topk=topk, initial_step=0)

    if WaleNet is None:

        raise RuntimeError("无法导入 Wale-Net，请确认根目录下的 wale_net 存在且依赖已安装")

    predictor = WaleNet(scenario, verbose=False)
    predictor.pred_common_args["in_length"] = int(prediction_start_step)
    predictor.pred_common_args["out_length"] = int(prediction_horizon_steps)
    predictor.net.args["in_length"] = int(prediction_start_step)
    predictor.net.args["out_length"] = int(prediction_horizon_steps)
    predictor.net.out_length = int(prediction_horizon_steps)

    prediction_result = predictor.step(int(prediction_start_step), obstacle_ids)
    valid_prediction_ids = sorted(int(oid) for oid in prediction_result.keys())
    print(f"🔮 Wale-Net预测起点: step={prediction_start_step}, 历史步数={prediction_start_step}, 预测步数={prediction_horizon_steps}, 有效预测车辆={valid_prediction_ids}")

    scenario_output_dir = os.path.join(output_root, scenario_name)

    os.makedirs(scenario_output_dir, exist_ok=True)

    interaction_stats = compute_interaction_intensity(

        reach_interface=reach_interface,

        scenario=scenario,

        obstacle_ids=obstacle_ids,

        dt_scale=dt_scale,

        dt=config.planning.dt,

        grid_resolution=grid_resolution,

        normalize_by_area=normalize_by_area,

        gamma=gamma,

        prediction_start_step=prediction_start_step,

        prediction_result=prediction_result,

        prediction_horizon_steps=prediction_horizon_steps,

    )

    result = {

        "scenario_name": scenario_name,

        "xml_file": xml_file,

        "scene_mode": scene_mode,
        "route_lanelet_ids": route_lanelet_ids,

        "selected_obstacle_ids": obstacle_ids,

        "steps": {

            "reach_step_start": reach_interface.step_start,

            "reach_step_end": reach_interface.step_end,

            "reach_count": reach_interface.step_end - reach_interface.step_start + 1,

            "scenario_dt": scenario.dt,

            "reach_dt": config.planning.dt,

            "dt_scale": dt_scale,

            "prediction_start_step": prediction_start_step,

            "prediction_start_time_seconds": prediction_start_step * scenario.dt,

        },

        "parameters": {

            "topk": topk,

            "dt": config.planning.dt,

            "grid_resolution": grid_resolution,

            "normalize_by_area": normalize_by_area,

            "discount_gamma": gamma,

            "history_seconds": history_seconds,

            "history_steps": history_steps,

            "prediction_horizon_steps": prediction_horizon_steps,

            "wale_net_in_length": prediction_start_step,

            "wale_net_out_length": prediction_horizon_steps,



        },

        "output_dir": scenario_output_dir,

        "interaction_stats": interaction_stats,

    }

    json_path = os.path.join(scenario_output_dir, f"{scenario_name}_interaction_summary.json")

    with open(json_path, "w", encoding="utf-8") as f:

        json.dump(result, f, ensure_ascii=False, indent=2)

    return json_path

def main():

    parser = argparse.ArgumentParser(description="CommonRoad 纯交互强度量化工具")

    parser.add_argument("scenario", help="场景名称，不带 .xml")

    parser.add_argument("--steps", type=int, default=30, help="可达集计算步数，默认覆盖10步历史+20步预测")

    parser.add_argument("--topk", type=int, default=0, help="选择距离 ego 最近的前 k 辆车；0 或负数表示计算所有有效车辆")

    parser.add_argument("--grid-resolution", type=float, default=0.5, help="概率积分网格分辨率，单位 m")

    parser.add_argument("--normalize-by-area", action="store_true", help="使用单位可达域面积风险密度")

    parser.add_argument("--gamma", type=float, default=0.95, help="累计交互强度时间折扣因子")

    parser.add_argument("--history-seconds", type=float, default=0.0, help="预测器需要的历史轨迹时长，单位 s；默认使用 history_steps")

    parser.add_argument("--history-steps", type=int, default=10, help="Wale-Net历史观测步数，默认10步")

    parser.add_argument("--prediction-horizon-steps", type=int, default=20, help="Wale-Net未来预测步数，默认20步")

    args = parser.parse_args()

    cwd = PROJECT_ROOT

    try:

        output_path = run_interaction_quantification(

            args.scenario,

            cwd,

            args.steps,

            args.topk,

            args.grid_resolution,

            args.normalize_by_area,

            args.gamma,

            args.history_seconds,

            args.history_steps,

            args.prediction_horizon_steps,

        )

        print(f"✅ 交互强度量化完成: {output_path}")

    except Exception as e:

        print(f"❌ 运行出错: {e}")

        traceback.print_exc()

        sys.exit(1)

if __name__ == "__main__":

    main()

