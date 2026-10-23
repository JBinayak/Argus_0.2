#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="${1:-$HOME/argus-qwen}"
PACKET="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
BASE_PY="$TASK_ROOT/.venv/bin/python"
ADAPTER_ENV="$TASK_ROOT/.venv-qwen8b"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true

# Use a dedicated overlay, reading the reviewed Torch installation without changing it.
"$BASE_PY" - "$ADAPTER_ENV" <<'PY'
from importlib.metadata import version
from pathlib import Path
import subprocess, sys, sysconfig, venv
if version('torch') != '2.11.0+cu128' or version('torchvision') != '0.26.0+cu128':
    raise RuntimeError('Existing Hopper Torch/CUDA versions changed; review before setup')
if tuple(int(x) for x in version('pip').split('.')[:2]) < (22, 3):
    raise RuntimeError('Baseline pip >=22.3 required for environment bootstrap')
destination = Path(sys.argv[1])
venv.create(destination, with_pip=False)
python = destination/'bin/python'
site = Path(subprocess.check_output([str(python), '-c', 'import sysconfig; print(sysconfig.get_path("purelib"))'], text=True).strip())
(site/'argus-baseline-runtime.pth').write_text(sysconfig.get_path('purelib')+'\n')
ready = destination/'argus-qwen8b-ready.json'
if ready.exists(): ready.unlink()
PY

# Constraints prevent pip from replacing the shared Torch/CUDA wheels.
"$BASE_PY" - "$ADAPTER_ENV/torch-constraints.txt" <<'PY'
from pathlib import Path
import sys
Path(sys.argv[1]).write_text('torch==2.11.0+cu128\ntorchvision==0.26.0+cu128\n')
PY
"$BASE_PY" -m pip --python "$ADAPTER_ENV/bin/python" install -r "$PACKET/scripts/hopper/qwen8b-requirements.txt" -c "$ADAPTER_ENV/torch-constraints.txt"
"$ADAPTER_ENV/bin/python" -m pip check
"$ADAPTER_ENV/bin/python" -c 'import bitsandbytes, peft; from transformers import AutoProcessor, Qwen3VLForConditionalGeneration; print("CUDA training dependencies import successfully")'
"$ADAPTER_ENV/bin/python" "$PACKET/scripts/run_qwen8b.py" verify --packet "$PACKET"
"$ADAPTER_ENV/bin/python" "$PACKET/scripts/run_qwen8b.py" cpu-check --packet "$PACKET" --processor "$PACKET/processor" --output "$ADAPTER_ENV/argus-qwen8b-cpu-check.json"
"$ADAPTER_ENV/bin/python" - "$ADAPTER_ENV" "$PACKET" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, str(Path(sys.argv[2])/'scripts'))
from qwen8b_common import write_json
from run_qwen8b import preflight
_, runtime = preflight(Path(sys.argv[2]))
write_json(Path(sys.argv[1])/'argus-qwen8b-ready.json', runtime)
print('Ready for the GPU smoke test:', runtime['gpu'])
PY

