#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="${1:-$HOME/argus-qwen}"
BUNDLE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
BASE_PY="$TASK_ROOT/.venv/bin/python"
NEW_ENV="$TASK_ROOT/.venv-qwen35"
# Invalidate prior readiness before attempting setup again.
if [[ -f "$NEW_ENV/argus-qwen35-ready.json" ]]; then
    "$BASE_PY" -c 'from pathlib import Path; import sys; Path(sys.argv[1]).unlink()' "$NEW_ENV/argus-qwen35-ready.json"
fi
"$BASE_PY" - <<'PY'
from importlib.metadata import version
if tuple(int(part) for part in version('pip').split('.')[:2]) < (22, 3):
    raise RuntimeError('Baseline pip 22.3 or newer is required for --python environment bootstrapping')
expected = {'torch': '2.11.0+cu128', 'torchvision': '0.26.0+cu128',
            'transformers': '4.57.6', 'bitsandbytes': '0.50.2',
            'qwen-vl-utils': '0.0.14', 'av': '18.1.0'}
for name, wanted in expected.items():
    actual = version(name)
    if actual != wanted:
        raise RuntimeError(f'Baseline {name} is {actual}, expected {wanted}; stop and review environment drift')
print('Existing baseline package versions match the reviewed run.')
PY
# Debian/Ubuntu may omit ensurepip. Existing pip can manage a pipless venv.
# Re-running venv without --clear repairs partial creation and retains packages.
"$BASE_PY" "$BUNDLE_ROOT/scripts/bootstrap_qwen35_env.py" "$NEW_ENV"
"$NEW_ENV/bin/python" -m pip install 'torch==2.11.0+cu128' 'torchvision==0.26.0+cu128' --index-url https://download.pytorch.org/whl/cu128
"$NEW_ENV/bin/python" -m pip install -r "$BUNDLE_ROOT/scripts/hopper/qwen35-requirements.txt"
"$NEW_ENV/bin/python" -m pip check
"$NEW_ENV/bin/python" - <<'PY'
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
if not torch.cuda.is_available():
    raise RuntimeError('CUDA is unavailable in the new environment')
print('Qwen3.5 model class imports; CUDA GPU:', torch.cuda.get_device_name(0))
PY
"$NEW_ENV/bin/python" "$BUNDLE_ROOT/scripts/download_qwen35.py" --root "$TASK_ROOT"
"$NEW_ENV/bin/python" -m pip freeze > "$NEW_ENV/argus-installed-packages.txt"
"$NEW_ENV/bin/python" - "$NEW_ENV" "$BUNDLE_ROOT" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
env, bundle = map(Path, sys.argv[1:])
record = {'requirements_sha256': hashlib.sha256((bundle / 'scripts/hopper/qwen35-requirements.txt').read_bytes()).hexdigest()}
(env / 'argus-qwen35-ready.json').write_text(json.dumps(record) + '\n')
PY
echo 'Setup complete. The existing .venv and baseline weights remain available.'
