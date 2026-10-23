#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
argus_root="${1:-$HOME/argus-qwen}"
python -u "$script_dir/qwen_jhu_caption_visibility.py" --root "$argus_root" --preprocess-only
run_path_record="$(mktemp "$argus_root/outputs/jhu-caption-run-path-XXXXXXXX")"
python - "$run_path_record" <<'PY'
import pathlib,sys
pathlib.Path(sys.argv[1]).unlink()
PY
python -u "$script_dir/qwen_jhu_caption_visibility.py" --root "$argus_root" --evaluate --run-path-file "$run_path_record"
python - "$run_path_record" <<'PY'
import hashlib,pathlib,sys,tarfile
run=pathlib.Path(pathlib.Path(sys.argv[1]).read_text().strip())
archive=run.with_suffix('.tar.gz')
if archive.exists():raise RuntimeError('Archive exists')
with tarfile.open(archive,'w:gz') as t:t.add(run,arcname=run.name)
sha=hashlib.sha256(archive.read_bytes()).hexdigest()
archive.with_suffix('.gz.sha256').write_text(sha+'  '+archive.name+'\n')
print('RESULT_BUNDLE='+str(archive));print('RESULT_SHA256='+sha)
PY
