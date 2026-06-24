# Intersection Multi-Vehicle Interaction Analysis

本科毕业设计配套代码：基于 CommonRoad 场景，使用主车时空可达集和 Wale-Net 周车概率轨迹预测，量化交叉口多车交互强度，并通过 IDM 规划器与 TIT 基线进行验证。

## 项目结构

```text
.
├─ scripts/                  # 项目入口：量化、评估、统计和绘图
├─ scenarios/                # CommonRoad XML 场景，按来源分类
├─ data/selections/          # 论文最终实验使用的固定场景与标签
├─ results/final_evaluation/ # 论文最终统计表和代表性图片
├─ docs/figures/             # 方法与可达集说明图
├─ wale_net/                 # Wale-Net 源码、配置和预训练权重
├─ licenses/                 # CommonRoad 场景许可证
└─ default_vehicle.yaml      # commonroad-reach 车辆配置
```

Wale-Net 保留为根目录下的独立模块 `wale_net/`，其原始许可证、配置和模型结构不变。项目专用的 Wale-Net 可视化入口统一放在 `scripts/`。

## 环境

建议使用 Python 3.10，并在虚拟环境中安装依赖：

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

CommonRoad 的各组件对 Python、NumPy 和规划器版本较敏感。如果已有能运行 `commonroad-reach` 与 `commonroad-idm-planner` 的毕设环境，优先继续使用该环境。

## 主要命令

计算单个场景的交互强度：

```bash
python scripts/quantify_interaction.py DEU_Flensburg-39_1_T-1 --steps 30 --history-steps 10 --prediction-horizon-steps 20 --gamma 0.95
```

评估 Wale-Net 预测窗口：

```bash
python scripts/evaluate_prediction_windows.py DEU_Flensburg-39_1_T-1 --windows 10:20 20:20
```

批量执行 IDM 规划器验证：

```bash
python scripts/evaluate_idm_planner.py
```

复现论文最终 30 场景的 TIT 与指标比较：

```bash
python scripts/evaluate_tit_baseline.py
python scripts/analyze_final_metrics.py
python scripts/plot_idm_results.py
python scripts/plot_tit_results.py
```

运行产生的 JSON、CSV 和图片统一写入 `outputs/`，该目录不会提交到 Git。论文最终采用的固定结果保存在 `results/final_evaluation/`。

## 核心脚本

- `quantify_interaction.py`：可达集、Wale-Net 概率预测与交互强度积分。
- `evaluate_idm_planner.py`：IDM 规划成功/失败及行为指标验证。
- `evaluate_tit_baseline.py`：恒速外推下的 TIT 基线计算。
- `analyze_final_metrics.py`：Spearman、AUC 与 Top-k 失败率统计。
- `visualize_reachable_set.py`：主车可达集与路线约束可视化。
- `visualize_prediction_cases.py`、`visualize_prediction_dataset.py`：预测结果示例图。

## 数据与第三方代码

场景来自 CommonRoad benchmark；许可证见 `licenses/COMMONROAD-SCENARIOS-LICENSE.txt`。Wale-Net 代码来自 TUMFTM/Wale-Net，原始说明和 MIT 许可证保留在 `wale_net/`。详情见 `THIRD_PARTY_NOTICES.md`。

本仓库未为新增项目代码声明单独的开源许可证；公开发布前可根据学校和作者要求补充。
