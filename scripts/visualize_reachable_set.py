import os
import argparse
import glob
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection

from commonroad.common.file_reader import CommonRoadFileReader
from commonroad.visualization.mp_renderer import MPRenderer
from commonroad_reach.data_structure.configuration_builder import ConfigurationBuilder
from commonroad_reach.data_structure.reach.reach_interface import ReachableSetInterface
from commonroad_route_planner.route_planner import RoutePlanner

try:
    from shapely.geometry import Polygon as ShapelyPolygon
    from shapely.geometry import MultiPolygon, GeometryCollection
    from shapely.ops import unary_union
except ImportError:
    ShapelyPolygon = None
    MultiPolygon = None
    GeometryCollection = None
    unary_union = None


def find_xml_path(target_name: str, root_dir: str):
    for root, _, files in os.walk(root_dir):
        if f"{target_name}.xml" in files:
            return os.path.join(root, f"{target_name}.xml")
    matches = glob.glob(os.path.join(root_dir, "**", f"*{target_name}*.xml"), recursive=True)
    return matches[0] if matches else None


def apply_intersection_vehicle_profile(config, steps=None, v_lat_bound=5.0):
    config.planning.coordinate_system = "CART"
    config.vehicle.ego.v_max = 20.0
    config.vehicle.ego.v_min = 0.0
    config.vehicle.ego.v_lon_min = 0.0
    config.vehicle.ego.a_max = 2.0
    config.vehicle.ego.a_min = -5.0
    config.vehicle.ego.a_lat_max = 1.0
    config.vehicle.ego.v_lat_max = float(v_lat_bound)
    config.vehicle.ego.v_lat_min = -float(v_lat_bound)

    if steps is not None:
        config.planning.steps_computation = steps

    config.general.save_plots = False
    config.general.save_gif = False
    config.update()


def apply_route_filter(config):
    try:
        route_planner = RoutePlanner(config.scenario.lanelet_network, config.planning_problem)
        routes = route_planner.plan_routes()
        lanelet_ids = set()
        for route in routes:
            lanelet_ids.update(int(lanelet_id) for lanelet_id in route.lanelet_ids)
        lanelet_ids = sorted(lanelet_ids)
        if lanelet_ids:
            config.update(list_ids_lanelets=lanelet_ids)
            print(f"Route lanelets: {lanelet_ids}")
        return lanelet_ids
    except Exception as exc:
        print(f"Route filter failed, use original lanelet network: {exc}")
        return []


def extract_polygon_vertices_from_node(node):
    polygons = []

    for attr in ["position_rectangle", "polygon", "shape", "occupancy", "drivable_area"]:
        obj = getattr(node, attr, None)
        if obj is None:
            continue

        if hasattr(obj, "vertices"):
            vertices = np.asarray(obj.vertices, dtype=float)
            if vertices.ndim == 2 and vertices.shape[0] >= 3:
                polygons.append(vertices)

        if hasattr(obj, "shapes"):
            for sub_shape in obj.shapes:
                if hasattr(sub_shape, "vertices"):
                    vertices = np.asarray(sub_shape.vertices, dtype=float)
                    if vertices.ndim == 2 and vertices.shape[0] >= 3:
                        polygons.append(vertices)

    p_lon_min = getattr(node, "p_lon_min", None)
    p_lon_max = getattr(node, "p_lon_max", None)
    p_lat_min = getattr(node, "p_lat_min", None)
    p_lat_max = getattr(node, "p_lat_max", None)

    if all(value is not None for value in [p_lon_min, p_lon_max, p_lat_min, p_lat_max]):
        polygons.append(
            np.array(
                [
                    [float(p_lon_min), float(p_lat_min)],
                    [float(p_lon_max), float(p_lat_min)],
                    [float(p_lon_max), float(p_lat_max)],
                    [float(p_lon_min), float(p_lat_max)],
                ],
                dtype=float,
            )
        )

    return polygons


def get_reachable_set_polygons(reach_interface, step):
    polygons = []
    for node in reach_interface.reachable_set_at_step(step):
        polygons.extend(extract_polygon_vertices_from_node(node))
    return polygons


def expand_route_lanelets_with_same_direction_neighbors(scenario, lanelet_ids, expansion_depth=1):
    expanded_ids = set(int(lanelet_id) for lanelet_id in lanelet_ids)
    frontier = set(expanded_ids)

    for _ in range(max(0, int(expansion_depth))):
        next_frontier = set()
        for lanelet_id in frontier:
            lanelet = scenario.lanelet_network.find_lanelet_by_id(int(lanelet_id))
            if lanelet is None:
                continue

            if lanelet.adj_left is not None and lanelet.adj_left_same_direction:
                next_frontier.add(int(lanelet.adj_left))
            if lanelet.adj_right is not None and lanelet.adj_right_same_direction:
                next_frontier.add(int(lanelet.adj_right))

        next_frontier.difference_update(expanded_ids)
        expanded_ids.update(next_frontier)
        frontier = next_frontier
        if not frontier:
            break

    return sorted(expanded_ids)


def build_route_corridor(scenario, lanelet_ids, expansion_depth=1):
    if ShapelyPolygon is None or unary_union is None:
        print("Route corridor clipping skipped: shapely is not installed.")
        return None

    corridor_lanelet_ids = expand_route_lanelets_with_same_direction_neighbors(
        scenario, lanelet_ids, expansion_depth=expansion_depth
    )
    added_lanelets = sorted(set(corridor_lanelet_ids) - set(int(lanelet_id) for lanelet_id in lanelet_ids))
    if added_lanelets:
        print(f"Same-direction adjacent lanelets added to corridor: {added_lanelets}")

    lanelet_polygons = []
    for lanelet_id in corridor_lanelet_ids:
        lanelet = scenario.lanelet_network.find_lanelet_by_id(int(lanelet_id))
        if lanelet is None:
            continue
        vertices = np.asarray(lanelet.polygon.vertices, dtype=float)
        if vertices.ndim != 2 or vertices.shape[0] < 3:
            continue
        polygon = ShapelyPolygon(vertices)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if not polygon.is_empty and polygon.area > 1e-6:
            lanelet_polygons.append(polygon)

    if not lanelet_polygons:
        print("Route corridor clipping skipped: no valid route lanelet polygons.")
        return None

    corridor = unary_union(lanelet_polygons)
    if not corridor.is_valid:
        corridor = corridor.buffer(0)
    print(f"Route corridor clipping enabled with {len(lanelet_polygons)} lanelet polygons.")
    return corridor


def shapely_geometry_to_vertices(geometry):
    if geometry is None or geometry.is_empty:
        return []

    if ShapelyPolygon is not None and isinstance(geometry, ShapelyPolygon):
        vertices = np.asarray(geometry.exterior.coords[:-1], dtype=float)
        return [vertices] if vertices.shape[0] >= 3 else []

    if MultiPolygon is not None and isinstance(geometry, MultiPolygon):
        polygons = []
        for sub_geometry in geometry.geoms:
            polygons.extend(shapely_geometry_to_vertices(sub_geometry))
        return polygons

    if GeometryCollection is not None and isinstance(geometry, GeometryCollection):
        polygons = []
        for sub_geometry in geometry.geoms:
            polygons.extend(shapely_geometry_to_vertices(sub_geometry))
        return polygons

    return []


def clip_polygons_to_corridor(polygons, corridor):
    if corridor is None or ShapelyPolygon is None:
        return polygons

    clipped_polygons = []
    for vertices in polygons:
        if len(vertices) < 3:
            continue
        polygon = ShapelyPolygon(vertices)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if polygon.is_empty or polygon.area <= 1e-6:
            continue
        intersection = polygon.intersection(corridor)
        clipped_polygons.extend(shapely_geometry_to_vertices(intersection))

    return clipped_polygons


def compute_plot_limits(scenario, margin=8.0, reach_polygons=None, focus_on_reach=True):
    all_vertices = []

    if focus_on_reach and reach_polygons:
        for vertices in reach_polygons:
            all_vertices.extend(vertices)

    if not all_vertices:
        for lanelet in scenario.lanelet_network.lanelets:
            all_vertices.extend(lanelet.polygon.vertices)

    all_vertices = np.asarray(all_vertices)
    x_min, y_min = np.min(all_vertices, axis=0) - margin
    x_max, y_max = np.max(all_vertices, axis=0) + margin
    return x_min, x_max, y_min, y_max


def draw_ego_initial_position(ax, planning_problem):
    position = getattr(planning_problem.initial_state, "position", None)
    if position is None:
        return
    position = np.asarray(position, dtype=float)
    ax.scatter(
        position[0],
        position[1],
        s=95,
        marker="*",
        color="#d62728",
        edgecolor="white",
        linewidth=0.9,
        zorder=80,
    )


def visualize_overlay(
    scenario_name,
    steps=None,
    selected_steps=None,
    v_lat_bound=5.0,
    full_scene=False,
    clip_to_route=True,
    route_expansion_depth=1,
):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    scenarios_root = os.path.join(project_root, "scenarios")
    output_dir = os.path.join(project_root, "outputs", "figures", "reachability")
    os.makedirs(output_dir, exist_ok=True)

    xml_file = find_xml_path(scenario_name, scenarios_root)
    if xml_file is None:
        raise FileNotFoundError(f"Cannot find scenario XML: {scenario_name}.xml")

    scenario, planning_problem_set = CommonRoadFileReader(xml_file).open()

    builder = ConfigurationBuilder()
    config = builder.build_configuration(scenario_name)
    config.general.path_scenarios = os.path.dirname(xml_file)
    config.general.path_scenario = xml_file
    config.general.path_output = output_dir

    apply_intersection_vehicle_profile(config, steps=steps, v_lat_bound=v_lat_bound)
    route_lanelet_ids = apply_route_filter(config)
    route_corridor = (
        build_route_corridor(scenario, route_lanelet_ids, expansion_depth=route_expansion_depth)
        if clip_to_route
        else None
    )
    config.update()

    reach_interface = ReachableSetInterface(config)
    reach_interface.compute_reachable_sets()

    if selected_steps is None:
        start = max(1, int(reach_interface.step_start))
        end = int(reach_interface.step_end)
        selected_steps = np.linspace(start, end, min(6, end - start + 1), dtype=int).tolist()
    else:
        selected_steps = [int(step) for step in selected_steps if int(step) > 0]
        if not selected_steps:
            raise ValueError("selected_steps must contain at least one positive reach step.")

    polygons_by_step = {}
    all_reach_polygons = []
    for step in selected_steps:
        raw_polygons = get_reachable_set_polygons(reach_interface, int(step))
        polygons = clip_polygons_to_corridor(raw_polygons, route_corridor)
        polygons_by_step[int(step)] = polygons
        all_reach_polygons.extend(polygons)
        print(f"Step {step}: {len(raw_polygons)} raw polygons, {len(polygons)} plotted polygons")

    fig, ax = plt.subplots(figsize=(12, 9))

    renderer = MPRenderer(ax=ax)
    renderer.draw_params.time_begin = 0
    scenario.draw(renderer)
    renderer.render()

    cmap = plt.get_cmap("viridis")
    norm_steps = np.linspace(0.15, 0.95, len(selected_steps))

    for idx, step in enumerate(selected_steps):
        polygons = polygons_by_step.get(int(step), [])
        patches = [MplPolygon(vertices, closed=True) for vertices in polygons]
        if not patches:
            continue

        color = cmap(norm_steps[idx])
        collection = PatchCollection(
            patches,
            facecolor=color,
            edgecolor="black",
            alpha=0.42,
            linewidth=1.2,
            zorder=20 + idx,
            label=f"step {step}, t={step * config.planning.dt:.1f}s",
        )
        ax.add_collection(collection)

    x_min, x_max, y_min, y_max = compute_plot_limits(
        scenario,
        margin=8.0,
        reach_polygons=all_reach_polygons,
        focus_on_reach=not full_scene,
    )
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal", adjustable="box")
    draw_ego_initial_position(ax, next(iter(planning_problem_set.planning_problem_dict.values())))
    ax.set_axis_off()

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor="#d62728",
            markeredgecolor="white",
            markersize=11,
            label="Initial position",
        )
    ]
    handles.extend(
        plt.Line2D(
            [0],
            [0],
            color=cmap(norm_steps[idx]),
            lw=8,
            alpha=0.65,
            label=f"step {step}, t={step * config.planning.dt:.1f}s",
        )
        for idx, step in enumerate(selected_steps)
    )
    ax.legend(handles=handles, loc="best")

    suffix = "full_scene" if full_scene else "focused"
    if clip_to_route:
        suffix = f"{suffix}_route_clipped"
    png_path = os.path.join(output_dir, f"{scenario_name}_ego_reach_overlay_{suffix}.png")
    svg_path = os.path.join(output_dir, f"{scenario_name}_ego_reach_overlay_{suffix}.svg")

    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved PNG: {png_path}")
    print(f"Saved SVG: {svg_path}")
    print(f"Reach steps: {reach_interface.step_start} -> {reach_interface.step_end}")
    print(f"Selected steps: {selected_steps}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize ego reachable set overlay for thesis figures.")
    parser.add_argument("scenario", help="CommonRoad scenario name without .xml")
    parser.add_argument("--steps", type=int, default=30, help="Reachable set computation steps")
    parser.add_argument("--v-lat-bound", type=float, default=5.0, help="Absolute bound for lateral velocity component in CART mode")
    parser.add_argument("--full-scene", action="store_true", help="Show the whole lanelet network instead of focusing on reachable sets")
    parser.add_argument("--no-route-clip", action="store_true", help="Disable clipping reachable sets by route lanelet corridor")
    parser.add_argument(
        "--route-expansion-depth",
        type=int,
        default=1,
        help="Number of same-direction adjacent-lane expansion layers for the route clipping corridor",
    )
    parser.add_argument(
        "--selected-steps",
        type=int,
        nargs="*",
        default=None,
        help="Selected positive reach steps to overlay, e.g. --selected-steps 5 10 15 20 25 30. Step 0 is treated as the initial position and is skipped.",
    )

    args = parser.parse_args()
    visualize_overlay(
        args.scenario,
        steps=args.steps,
        selected_steps=args.selected_steps,
        v_lat_bound=args.v_lat_bound,
        full_scene=args.full_scene,
        clip_to_route=not args.no_route_clip,
        route_expansion_depth=args.route_expansion_depth,
    )
