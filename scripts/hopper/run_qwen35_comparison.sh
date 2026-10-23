#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="${1:-$HOME/argus-qwen}"
BUNDLE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
BASE_PY="$TASK_ROOT/.venv/bin/python"
NEW_PY="$TASK_ROOT/.venv-qwen35/bin/python"
RUNNER="$BUNDLE_ROOT/scripts/qwen_who_model_experiment.py"
if [[ ! -x "$NEW_PY" || ! -f "$TASK_ROOT/.venv-qwen35/argus-qwen35-ready.json" ]]; then
    echo 'Qwen3.5 setup is incomplete. Run setup_qwen35.sh successfully before the comparison.' >&2
    exit 1
fi
"$NEW_PY" - "$TASK_ROOT" "$BUNDLE_ROOT" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
root, bundle = map(Path, sys.argv[1:])
ready = json.loads((root / '.venv-qwen35/argus-qwen35-ready.json').read_text())
actual = hashlib.sha256((bundle / 'scripts/hopper/qwen35-requirements.txt').read_bytes()).hexdigest()
if ready.get('requirements_sha256') != actual:
    raise RuntimeError('Qwen3.5 requirements changed; rerun setup_qwen35.sh')
import pip
sys.path.insert(0, str(bundle / 'scripts'))
from qwen_who_model_experiment import validate_model_config
validate_model_config(root / 'models/Qwen3.5-27B', 'qwen35')
PY
mkdir -p "$TASK_ROOT/outputs"
PAIR_DIR="$(mktemp -d "$TASK_ROOT/outputs/who_model_compare_XXXXXXXX")"
echo "Comparison folder: $PAIR_DIR"
# Trap always produces a return archive, including setup/preprocess/OOM failures.
archive_result() {
    tar -czf "$PAIR_DIR.tar.gz" -C "$(dirname -- "$PAIR_DIR")" "$(basename -- "$PAIR_DIR")"
    echo "Return archive: $PAIR_DIR.tar.gz"
}
trap archive_result EXIT
"$BASE_PY" -m pip freeze > "$PAIR_DIR/baseline-packages.txt"
"$NEW_PY" -m pip freeze > "$PAIR_DIR/qwen35-packages.txt"
# Confirm every input window before loading either model. No resampling or resizing.
"$BASE_PY" -u "$RUNNER" --root "$TASK_ROOT" --condition baseline --preprocess-only 2>&1 | tee "$PAIR_DIR/baseline-preprocess.log"
"$NEW_PY" -u "$RUNNER" --root "$TASK_ROOT" --condition qwen35 --preprocess-only 2>&1 | tee "$PAIR_DIR/qwen35-preprocess.log"
"$BASE_PY" -u "$RUNNER" --root "$TASK_ROOT" --condition baseline --output-dir "$PAIR_DIR/baseline" 2>&1 | tee "$PAIR_DIR/baseline.log"
# Separate processes release all baseline GPU memory before the candidate loads.
"$NEW_PY" -u "$RUNNER" --root "$TASK_ROOT" --condition qwen35 --output-dir "$PAIR_DIR/qwen35" 2>&1 | tee "$PAIR_DIR/qwen35.log"
"$BASE_PY" "$BUNDLE_ROOT/scripts/compare_who_models.py" --run "$PAIR_DIR" 2>&1 | tee "$PAIR_DIR/comparison.log"
