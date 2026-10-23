#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="${1:-$HOME/argus-qwen}"
PACKET="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="$TASK_ROOT/.venv-qwen8b/bin/python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
export TOKENIZERS_PARALLELISM=false WANDB_DISABLED=true HF_HUB_DISABLE_TELEMETRY=1
if [[ ! -x "$PY" || ! -f "$TASK_ROOT/.venv-qwen8b/argus-qwen8b-ready.json" ]]; then
    echo 'The completed v1 Qwen environment is required at .venv-qwen8b; stop and inspect before installing anything.' >&2
    exit 1
fi
"$PY" -m pip check
"$PY" "$PACKET/scripts/run_qwen8b_v2.py" verify --packet "$PACKET"
"$PY" "$PACKET/scripts/run_qwen8b_v2.py" cpu-check --packet "$PACKET" --processor "$PACKET/processor" --output "$TASK_ROOT/.venv-qwen8b/argus-qwen8b-v2-cpu-check.json"
"$PY" - "$PACKET" "$TASK_ROOT/.venv-qwen8b/argus-qwen8b-v2-ready.json" <<'PY'
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1])/'scripts'))
from run_qwen8b_v2 import preflight
from qwen8b_v2_common import write_json
_,runtime=preflight(Path(sys.argv[1]))
write_json(Path(sys.argv[2]),runtime)
print('V2 ready for GPU smoke:',runtime['gpu'])
PY
