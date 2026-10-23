#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="${1:-$HOME/argus-qwen}"
RUN_ID="${2:-run-001}"
PACKET="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="$TASK_ROOT/.venv-qwen8b/bin/python"
if [[ ! "$RUN_ID" =~ ^run-[0-9]{3}$ ]]; then
    echo 'Use a run ID such as run-001.' >&2
    exit 1
fi
export PYTHONNOUSERSITE=1
unset PYTHONPATH
export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true
export HF_HUB_DISABLE_TELEMETRY=1
RUN_ROOT="$TASK_ROOT/experiments/argus-qwen8b-v1/$RUN_ID"
if [[ -e "$RUN_ROOT" ]]; then
    echo "Run already exists; preserve it and choose a new run ID: $RUN_ROOT" >&2
    exit 1
fi
if [[ ! -f "$TASK_ROOT/.venv-qwen8b/argus-qwen8b-ready.json" ]]; then
    echo 'Run setup_qwen8b.sh first.' >&2
    exit 1
fi
"$PY" "$PACKET/scripts/run_qwen8b.py" verify --packet "$PACKET"
mkdir -p "$RUN_ROOT"
# pipefail stops on a failed smoke, training, or logging command.
"$PY" "$PACKET/scripts/run_qwen8b.py" smoke --packet "$PACKET" --output "$RUN_ROOT/smoke" --cache "$TASK_ROOT/weights/hf-qwen8b" 2>&1 | tee "$RUN_ROOT/smoke.log"
"$PY" "$PACKET/scripts/run_qwen8b.py" train --packet "$PACKET" --output "$RUN_ROOT/training" --smoke "$RUN_ROOT/smoke/run.json" --cache "$TASK_ROOT/weights/hf-qwen8b" 2>&1 | tee "$RUN_ROOT/training.log"
"$PY" "$PACKET/scripts/score_qwen8b.py" --data "$PACKET/data" --run "$RUN_ROOT/training" > "$RUN_ROOT/rescored-metrics.json"
echo "Completed. Results and adapters: $RUN_ROOT"

