#!/usr/bin/env bash
# Run the full pipeline in order. Set SMOKE=1 for a fast end-to-end smoke test.
set -euo pipefail
cd "$(dirname "$0")/src"
for step in 01_prepare_data 02_feature_selection 03_tune_models 04_evaluate_models \
            05_threshold_calibration 06_shap_analysis 07_figures_tables; do
    echo "=============================================================="
    echo "== ${step}"
    echo "=============================================================="
    python3 "${step}.py"
done
echo "Pipeline finished. Outputs: outputs/tables, outputs/figures, outputs/artifacts"
