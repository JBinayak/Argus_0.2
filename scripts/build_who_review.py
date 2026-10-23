#!/usr/bin/env python3
"""Build a self-contained local review page from the WHO annotation draft."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    draft = json.loads((ROOT / 'data/annotations/who-first-pass-draft.json').read_text())
    video = ROOT / draft['clip_path']
    if not video.is_file():
        raise SystemExit(f'Missing local video: {video}')
    if hashlib.sha256(video.read_bytes()).hexdigest() != draft['clip_sha256']:
        raise SystemExit('Video checksum differs from the reviewed WHO trim.')
    previous = 0
    for segment in draft['segments']:
        if segment['start_seconds'] != previous or segment['end_seconds'] <= previous:
            raise SystemExit(f'Invalid draft coverage: {segment["id"]}')
        previous = segment['end_seconds']
    if previous != draft['duration_seconds']:
        raise SystemExit('Draft does not cover the full clip.')
    template = (ROOT / 'scripts/templates/who_review.html').read_text()
    payload = json.dumps(draft, ensure_ascii=False).replace('<', '\\u003c')
    output = ROOT / 'videos/review/who-first-pass-review.html'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace('__DRAFT_JSON__', payload))
    print(f'Built {output} ({len(draft["segments"])} segments; human review pending).')

if __name__ == '__main__':
    main()
