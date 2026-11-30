# 肺癌风险预测模型对比与 SHAP 可解释性分析 — 实验代码

《Comparison of Machine Learning Models for Lung Cancer Risk Prediction and
SHAP-Based Interpretability Analysis》（修订稿）全部实验的可复现代码。
随机种子固定为 42（数据划分、交叉验证、自举重采样、SHAP 子采样）。

## 重要声明

数据集为**合成数据**（50,000 行，特征来自预设分布，结局由风险特征的线性
组合概率生成）。本代码仅支持方法学对比与 SHAP 审计，**不构成临床证据**，
不得用于真实人群的诊断或个体风险评估。

## 环境要求

- Python **3.11**
- 依赖版本与稿件 2.7 节（Reproducibility）一致，见 `requirements.txt`：
  scikit-learn 1.9.1, XGBoost 3.2.0, SHAP 0.51.0, NumPy 2.4.6, pandas 3.1.1,
  SciPy 1.17.1
- 内存 ≥ 8 GB；完整流程在 8 核机器上约 30–60 分钟

## 部署与运行

```bash
# 1) 解压后进入项目目录
cd lung_cancer_ml_benchmark

# 2) 建议使用虚拟环境
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3) 数据文件已随包附带（data/lung_cancer_dataset.csv）。
#    如需替换，放在 data/ 下或通过环境变量指定：
#    export DATA_PATH=/path/to/lung_cancer_dataset.csv

# 4) 一键运行全部 7 个步骤
bash run_all.sh

# 或分步运行（顺序执行，依赖上一步的输出）：
python src/01_prepare_data.py
python src/02_feature_selection.py
python src/03_tune_models.py
python src/04_evaluate_models.py
python src/05_threshold_calibration.py
python src/06_shap_analysis.py
python src/07_figures_tables.py
```

## 冒烟测试（约 2–3 分钟）

正式运行前可先验证环境：

```bash
SMOKE=1 bash run_all.sh
```

`SMOKE=1` 时使用 8% 子样本、缩减的搜索网格与较少的自举/SHAP 重复次数，
输出写入同一 `outputs/` 目录（仅用于验证流程连通，数值无发表意义）。

## 工程结构

```
lung_cancer_ml_benchmark/
├── README.md
├── requirements.txt              # 固定版本依赖
├── run_all.sh                    # 一键运行
├── data/lung_cancer_dataset.csv  # 合成数据集（50,000 行）
└── src/
    ├── pipeline_core.py          # 公共配置：种子、特征、网格、无泄漏流水线、
    │                             #   DeLong 检验、自举 CI、EPS/TIFF 输出
    ├── 01_prepare_data.py        # 先划分→RF 插补(仅训练集,不含结局)→编码→标准化
    ├── 02_feature_selection.py   # LASSO/RFE 策略 + 两种特征集性能对比 (tableB)
    ├── 03_tune_models.py         # 5 折网格搜索调参，六模型同等调参力度
    ├── 04_evaluate_models.py     # 5×5 重复 CV + 测试集评估 + 自举 CI
    │                             #   + DeLong/McNemar(Holm) (table3, tableE)
    ├── 05_threshold_calibration.py  # OOF 阈值调优/灵敏度约束/类别加权/校准
    │                             #   (tableF, tableG, table4=稿件表5)
    ├── 06_shap_analysis.py       # SHAP 20 次子采样稳定性 + gain 对比 (tableH)
    └── 07_figures_tables.py      # 渲染稿件图 2–9（PNG/EPS/TIFF 三种格式）
```

## 输出与稿件对应关系

| 代码输出 (outputs/tables/) | 稿件位置 |
|---|---|
| table3_revised_performance.csv | **Table 3**（调参后性能 + 95% CI） |
| table4_revised_xgb_confusion.csv | **Table 5**（两个工作点的混淆矩阵） |
| tableH_shap_rank_stability.csv | **Table 6**（SHAP 排名稳定性，20×1,000） |
| tableB_feature_set_comparison.csv | 2.3.1 节（全 9 特征 vs RFE-5） |
| tableC_tuning_summary.csv | 3.1 节（调参概要） |
| tableE_delong_mcnemar.csv | 3.1 节（DeLong/McNemar，Holm 校正） |
| tableF_imbalance_thresholds.csv / tableF_class_weighted.csv | 3.3 节（阈值/类别加权） |
| tableG_brier.csv | 3.3 节（Brier 分数） |
| best_params.json + pipeline_core.param_grids() | **Table 4**（搜索空间与选中配置） |
| table1/table2（数据集与特征说明） | **Table 1 / Table 2**（静态描述表） |

| 代码输出 (outputs/figures/) | 稿件位置 |
|---|---|
| fig2_roc_performance.* | **Figure 2** |
| fig3_confusion_matrices.* | **Figure 3** |
| fig4_pr_curves.* | **Figure 4** |
| fig5_calibration_curves.* | **Figure 5** |
| fig6_threshold_analysis.* | **Figure 6** |
| fig7_shap_importance.* | **Figure 7** |
| fig8_gain_vs_shap.* | **Figure 8** |
| fig9_shap_beeswarm.* | **Figure 9** |

（稿件 Figure 1 为 TikZ 流程图，直接由 LaTeX 编译生成，不在本包内。）

每张图输出三种格式：`.png`（300 dpi 预览）、`.eps`（矢量）、
`.tif`（600 dpi LZW，投稿用）。图 1（工作流）由 LaTeX 直接编译。

## 可复现性说明

- 所有随机性由 `SEED=42` 控制（`train_test_split`、交叉验证、自举、SHAP 子采样）。
- 测试集只在最终评估时使用一次；阈值在**训练集折外预测**上选优
  （`cross_val_predict`），不接触测试集。
- Table 3 的置信区间使用 **1,000 次**自举重采样（与稿件 2.5/3.1 节描述一致）。
- 完整重跑应复现稿件 Table 3–6 与图 2–9 的全部数值；因 XGBoost 的
  `tree_method="hist"` 在不同 CPU 指令集下可能有 <1e-3 的浮点抖动。
