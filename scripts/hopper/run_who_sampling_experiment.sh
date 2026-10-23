#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
argus_root="${1:-$HOME/argus-qwen}"
python -u "$script_dir/qwen_who_sampling_experiment.py" --root "$argus_root" --preprocess-only
python -u "$script_dir/qwen_who_sampling_experiment.py" --root "$argus_root" --evaluate
