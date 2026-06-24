from __future__ import annotations

import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCENARIOS_DIR = PROJECT_ROOT / "scenarios"
INPUT_ROOT = PROJECT_ROOT / "outputs" / "interaction"
OUTPUT_CSV = INPUT_ROOT / "sumo_topk0_interaction_summary.csv"


def main() -> None:
    rows = []
    scenario_names = sorted({path.stem for path in SCENARIOS_DIR.rglob("*.xml")})
    for scenario_name in scenario_names:
        json_path = INPUT_ROOT / scenario_name / f"{scenario_name}_interaction_summary.json"
        if not json_path.exists():
            rows.append(
                {
                    "scenario": scenario_name,
                    "status": "missing",
                    "cumulative_interaction": "",
                    "valid_obstacle_count": "",
                    "top_obstacle_id": "",
                    "top_obstacle_interaction": "",
                    "peak_time_step": "",
                    "peak_time_seconds": "",
                    "peak_interaction": "",
                    "topk": "",
                    "grid_resolution": "",
                    "prediction_start_step": "",
                    "prediction_horizon_steps": "",
                }
            )
            continue

        data = json.loads(json_path.read_text(encoding="utf-8"))
        params = data.get("parameters", {})
        stats = data.get("interaction_stats", {})
        per_step = stats.get("per_step", [])
        obstacle_summary = stats.get("per_obstacle_discounted_summary", [])
        top_obstacle = obstacle_summary[0] if obstacle_summary else {}
        peak = max(per_step, key=lambda item: item.get("total_interaction_intensity", 0.0), default={})

        rows.append(
            {
                "scenario": scenario_name,
                "status": "ok",
                "cumulative_interaction": stats.get("cumulative_discounted_intensity", ""),
                "valid_obstacle_count": len(obstacle_summary),
                "top_obstacle_id": top_obstacle.get("obstacle_id", ""),
                "top_obstacle_interaction": top_obstacle.get("discounted_intensity", ""),
                "peak_time_step": peak.get("scenario_time_step", ""),
                "peak_time_seconds": peak.get("time_seconds", ""),
                "peak_interaction": peak.get("total_interaction_intensity", ""),
                "topk": params.get("topk", ""),
                "grid_resolution": params.get("grid_resolution", ""),
                "prediction_start_step": params.get("history_steps", ""),
                "prediction_horizon_steps": params.get("prediction_horizon_steps", ""),
            }
        )

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(OUTPUT_CSV)
    print(f"rows={len(rows)}")


if __name__ == "__main__":
    main()
