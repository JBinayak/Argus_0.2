#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="${1:-$HOME/argus-qwen}"
RUN_ID="${2:-run-001}"
PACKET="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="$TASK_ROOT/.venv-qwen8b/bin/python"
if [[ ! "$RUN_ID" =~ ^run-[0-9]{3}$ ]]; then
    echo 'Use a run ID such as run-001.' >&2; exit 1
fi
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
export TOKENIZERS_PARALLELISM=false WANDB_DISABLED=true HF_HUB_DISABLE_TELEMETRY=1
RUN_ROOT="$TASK_ROOT/experiments/argus-qwen8b-v2/$RUN_ID"
if [[ -e "$RUN_ROOT" ]]; then
    echo "Run already exists; preserve it and choose a new run ID: $RUN_ROOT" >&2; exit 1
fi
"$PY" - "$PACKET" "$TASK_ROOT/.venv-qwen8b" <<'PY'
import hashlib,json,sys
from pathlib import Path
packet,env=map(Path,sys.argv[1:])
expected=hashlib.sha256((packet/'packet-manifest.json').read_bytes()).hexdigest()
ready=json.loads((env/'argus-qwen8b-v2-ready.json').read_text())
cpu=json.loads((env/'argus-qwen8b-v2-cpu-check.json').read_text())
if (ready['packet_manifest_sha256']!=expected or cpu['packet_manifest_sha256']!=expected
        or not cpu['passed'] or cpu['reviewed_input_hashes_matched']!=194):
    raise ValueError('Run setup_qwen8b_v2.sh for this exact packet first')
PY
"$PY" "$PACKET/scripts/run_qwen8b_v2.py" verify --packet "$PACKET"
mkdir -p "$RUN_ROOT"
"$PY" "$PACKET/scripts/run_qwen8b_v2.py" smoke --packet "$PACKET" --output "$RUN_ROOT/smoke" --cache "$TASK_ROOT/weights/hf-qwen8b" 2>&1 | tee "$RUN_ROOT/smoke.log"
"$PY" "$PACKET/scripts/run_qwen8b_v2.py" train --packet "$PACKET" --output "$RUN_ROOT/training" --smoke "$RUN_ROOT/smoke/run.json" --cache "$TASK_ROOT/weights/hf-qwen8b" 2>&1 | tee "$RUN_ROOT/training.log"
"$PY" "$PACKET/scripts/score_qwen8b_v2.py" --data "$PACKET/data" --run "$RUN_ROOT/training" > "$RUN_ROOT/rescored-metrics.json"
echo "Completed. Results and adapters: $RUN_ROOT"
