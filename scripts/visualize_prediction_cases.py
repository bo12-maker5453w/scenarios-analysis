import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from commonroad.common.file_reader import CommonRoadFileReader
from commonroad.visualization.mp_renderer import MPRenderer


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
WALE_NET_ROOT = PROJECT_ROOT / "wale_net"
if str(WALE_NET_ROOT) not in sys.path:
    sys.path.insert(0, str(WALE_NET_ROOT))

from mod_prediction import WaleNet  # noqa: E402
from mod_prediction.utils.visualization import draw_uncertain_predictions  # noqa: E402


DEFAULT_SCENARIOS = [
    "ITA_Siderno-5_4_T-1",
    "DEU_Muehlhausen-1_4_T-1",
    "ESP_PriegodeCordoba-2_4_T-1",
    "DEU_Guetersloh-4_2_T-1",
]


def find_xml_path(scenario_name, search_dir):
    for root, _, files in os.walk(search_dir):
        if f"{scenario_name}.xml" in files:
            return Path(root) / f"{scenario_name}.xml"
    raise FileNotFoundError(f"{scenario_name}.xml not found in {search_dir}")


def scenario_bounds(scenario, margin=12.0):
    vertices = []
    for lanelet in scenario.lanelet_network.lanelets:
        vertices.extend(lanelet.polygon.vertices)
    vertices = np.asarray(vertices)
    lower = np.min(vertices, axis=0) - margin
    upper = np.max(vertices, axis=0) + margin
    return [lower[0], upper[0]], [lower[1], upper[1]]


def build_online_args(out_length):
    config_path = SCRIPT_DIR / "mod_prediction" / "configs" / "best_config.json"
    temp_config_name = f"best_config_out{out_length}.json"
    temp_config_path = SCRIPT_DIR / "mod_prediction" / "configs" / temp_config_name
    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)
    config["out_length"] = out_length
    with temp_config_path.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)

    return {
        "pred_config_path": f"mod_prediction/configs/{temp_config_name}",
        "pred_model_path": "mod_prediction/trained_models/best_model.tar",
        "gpu": "",
        "min_obs_length": 0,
        "on_pred_learn_method": None,
        "on_pred_horizon": None,
        "on_lr": None,
        "on_pred_learn_density": None,
        "online_layer": None,
        "on_loss": None,
        "on_optimizer": None,
        "on_train_loss_th": None,
    }


def draw_case(ax, scenario_name, time_step, out_length, scenarios_dir, panel_label):
    xml_path = find_xml_path(scenario_name, scenarios_dir)
    scenario, _ = CommonRoadFileReader(str(xml_path)).open()
    predictor = WaleNet(
        scenario,
        mpl_backend="agg",
        online_args=build_online_args(out_length),
        verbose=False,
    )
    obstacle_list = [
        obj.obstacle_id
        for obj in scenario.dynamic_obstacles
        if obj.prediction.occupancy_at_time_step(time_step)
    ]
    predictions = predictor.step(time_step, obstacle_list)

    renderer = MPRenderer(ax=ax)
    renderer.draw_params.time_begin = time_step
    scenario.draw(renderer)
    renderer.render()
    draw_uncertain_predictions(predictions, ax)

    view_x, view_y = scenario_bounds(scenario)
    ax.set_xlim(view_x)
    ax.set_ylim(view_y)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(
        0.02,
        0.96,
        panel_label,
        transform=ax.transAxes,
        fontsize=13,
        fontfamily="Times New Roman",
        va="top",
        ha="left",
        color="black",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", nargs="+", default=DEFAULT_SCENARIOS)
    parser.add_argument("--time-step", type=int, default=10)
    parser.add_argument("--out-length", type=int, default=20)
    parser.add_argument(
        "--scenarios-dir",
        type=Path,
        default=PROJECT_ROOT / "scenarios",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "outputs"
        / "figures"
        / "prediction_random_test_50_3"
        / "four_test_prediction_visualization.png",
    )
    args = parser.parse_args()

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.reshape(-1)
    panel_labels = ["(a)", "(b)", "(c)", "(d)"]
    for ax, scenario_name, panel_label in zip(axes, args.scenarios[:4], panel_labels):
        draw_case(
            ax,
            scenario_name,
            time_step=args.time_step,
            out_length=args.out_length,
            scenarios_dir=args.scenarios_dir,
            panel_label=panel_label,
        )
    for ax in axes[len(args.scenarios[:4]) :]:
        ax.axis("off")

    plt.tight_layout(pad=0.6, w_pad=0.3, h_pad=0.3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
