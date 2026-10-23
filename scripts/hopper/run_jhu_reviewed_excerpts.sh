#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
argus_root="${1:-$HOME/argus-qwen}"
python -u "$script_dir/qwen_jhu_reviewed_excerpts.py" --root "$argus_root" --preprocess-only
run_path_record="$(mktemp "$argus_root/outputs/jhu-run-path-XXXXXXXX")"
# Runner requires a new path so it cannot silently overwrite another run record.
python - "$run_path_record" <<'PY'
import pathlib,sys
p=pathlib.Path(sys.argv[1]);p.unlink()
PY
python -u "$script_dir/qwen_jhu_reviewed_excerpts.py" --root "$argus_root" --evaluate --run-path-file "$run_path_record"
python - "$run_path_record" <<'PY'
import hashlib,pathlib,sys,tarfile
record=pathlib.Path(sys.argv[1]);run=pathlib.Path(record.read_text().strip())
archive=run.with_suffix('.tar.gz')
if archive.exists():raise RuntimeError('Result archive already exists')
with tarfile.open(archive,'w:gz') as t:t.add(run,arcname=run.name)
hash=hashlib.sha256(archive.read_bytes()).hexdigest()
archive.with_suffix('.gz.sha256').write_text(hash+'  '+archive.name+'\n')
print('RESULT_BUNDLE='+str(archive));print('RESULT_SHA256='+hash)
PY
