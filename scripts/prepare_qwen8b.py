#!/usr/bin/env python3
"""Build a portable Qwen8B packet from the two pinned train/validation releases."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import platform
import shutil
import stat
import tempfile
import zipfile

from qwen8b_common import PLAN, child, sample_indices, sha256, validate_rows, verify_packet, write_json
from train_pilot_expanded import combine_datasets, TRAINVAL_SHA, EXPANSION_SHA


def extract(archive, destination, expected):
    if sha256(archive) != expected:
        raise ValueError('Source release checksum differs: ' + str(archive))
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or sum(x.file_size for x in z.infolist()) > 3_000_000_000:
            raise ValueError('Unexpected ZIP contents')
        for info in z.infolist():
            child(destination, info.filename)
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError('ZIP symlink')
        z.extractall(destination)
    return destination / archive.stem


def fit(image):
    from PIL import Image
    width, height = PLAN['width'], PLAN['height']
    scale = min(width / image.width, height / image.height)
    size = (round(image.width * scale), round(image.height * scale))
    result = Image.new('RGB', (width, height))
    result.paste(image.resize(size, Image.Resampling.BILINEAR), ((width-size[0])//2, (height-size[1])//2))
    return result


def build(repo, output):
    import av
    import PIL
    from verify_text_clean_bundle import verify as verify_base
    from verify_expansion_bundle import verify as verify_expansion
    if output.exists():
        raise ValueError('Output exists; preserve the previous preparation')
    output.parent.mkdir(parents=True, exist_ok=True)
    archives = repo / 'outputs/datasets'
    with tempfile.TemporaryDirectory(prefix='qwen8b-inputs-') as temp:
        temp = Path(temp)
        base = extract(archives / 'pilot-text-clean-v1-trainval.zip', temp / 'base', TRAINVAL_SHA)
        expansion = extract(archives / 'pilot-expansion-v1-trainval.zip', temp / 'expansion', EXPANSION_SHA)
        # Full source hash/provenance checks now; decode and compare EVERY native frame below.
        verify_base(base, decode=False); verify_expansion(expansion, decode=False)
        combined = combine_datasets(json.loads((base/'dataset.json').read_text()),
                                    json.loads((expansion/'dataset.json').read_text()))
        output.mkdir()
        rows = []; decoded = 0
        for source in combined:
            folder = base if source['bundle_key'] == 'base' else expansion
            audit = json.loads(child(folder, source['frame_audit_path']).read_text())
            indices = sample_indices(source['frame_count'])
            frames = []; count = 0
            rate = Fraction(source.get('fps', source.get('rate')))
            with av.open(str(child(folder, source['media_path']))) as media:
                stream = media.streams.video[0]
                if len(media.streams) != 1 or [stream.width, stream.height] != source['native_resolution'] or stream.average_rate != rate:
                    raise ValueError('Native streams/geometry/cadence changed')
                for i, frame in enumerate(media.decode(video=0)):
                    image = frame.to_image()
                    if (i >= len(audit) or frame.pts * frame.time_base != Fraction(i, rate)
                            or hashlib.sha256(image.tobytes()).hexdigest() != audit[i]['rgb_sha256']):
                        raise ValueError('Native RGB/timestamp differs: ' + source['id'])
                    if i in indices:
                        rel = f"frames/{source['split']}/{source['id']}/{i:05d}.png"
                        target = child(output, rel); target.parent.mkdir(parents=True, exist_ok=True)
                        prepared = fit(image); prepared.save(target)
                        frames.append({'path': rel, 'native_index': i, 'seconds': float(Fraction(i, rate)),
                                       'source_rgb_sha256': audit[i]['rgb_sha256'],
                                       'rgb_sha256': hashlib.sha256(prepared.tobytes()).hexdigest()})
                    count += 1
            if count != source['frame_count'] or len(audit) != count:
                raise ValueError('Incomplete native decoding')
            decoded += count
            rows.append({'id': source['id'], 'split': source['split'], 'action': source['action'],
                         'source_collection': source['source_collection'], 'performance_group': source['performance_group'],
                         'source_media_sha256': source.get('source_media_sha256', source.get('video_sha256')),
                         'approved_clip_sha256': source['media_sha256'], 'training_approved': source['training_approved'],
                         'native_frame_count': count, 'native_fps': float(rate), 'native_indices': indices, 'frames': frames})
            print('PREPARED', source['id'], count, flush=True)
        validate_rows(rows)
        data = {'experiment': PLAN['experiment'], 'kind': 'trainval_only', 'segments': rows,
                'source_archives_sha256': {'base': TRAINVAL_SHA, 'expansion': EXPANSION_SHA},
                'reserved_test_accessed': False, 'native_frames_verified': decoded,
                'counts': {s: dict(Counter(r['action'] for r in rows if r['split'] == s)) for s in PLAN['expected_counts']},
                'preparation_runtime': {'python': platform.python_version(), 'av': av.__version__, 'pillow': PIL.__version__}}
        write_json(output/'dataset.json', data); write_json(output/'plan.json', PLAN)
        (output/'ATTRIBUTION.md').write_bytes((expansion/'ATTRIBUTION.md').read_bytes())
        write_json(output/'manifest.json', {'files_sha256': {p.relative_to(output).as_posix(): sha256(p)
                                                            for p in sorted(output.rglob('*')) if p.is_file()}})
        verify_packet(output, pixels=True)
        return data


def package(repo, packet, archive):
    verify_packet(packet, pixels=True)
    if archive.exists() or archive.with_suffix('.zip.sha256').exists():
        raise ValueError('Archive exists; preserve previous packet')
    archive.parent.mkdir(parents=True, exist_ok=True)
    source_names = ['qwen8b_common.py', 'run_qwen8b.py', 'score_qwen8b.py', 'test_qwen8b.py']
    with tempfile.TemporaryDirectory(prefix='qwen8b-package-') as temp:
        root = Path(temp)/'argus-qwen8b-v1'; root.mkdir()
        # Include prepared pixels, never original/reserved media or weights.
        shutil.copytree(packet, root/'data')
        processor = repo/'outputs/models/qwen8b-processor'
        assets = ['config.json', 'chat_template.json', 'tokenizer.json', 'tokenizer_config.json',
                  'preprocessor_config.json', 'video_preprocessor_config.json']
        (root/'processor').mkdir()
        for name in assets:
            shutil.copy2(processor/name, root/'processor'/name)
        write_json(root/'processor/argus-provenance.json',
                   {'model_id': PLAN['model_id'], 'revision': PLAN['model_revision'], 'weights_included': False,
                    'files_sha256': {name: sha256(processor/name) for name in assets}})
        (root/'scripts/hopper').mkdir(parents=True)
        for name in source_names:
            shutil.copy2(repo/'scripts'/name, root/'scripts'/name)
        for name in ['setup_qwen8b.sh', 'run_qwen8b.sh', 'qwen8b-requirements.txt']:
            shutil.copy2(repo/'scripts/hopper'/name, root/'scripts/hopper'/name)
        shutil.copy2(repo/'docs/qwen8b-preparation.md', root/'README.md')
        write_json(root/'packet-manifest.json', {'files_sha256': {p.relative_to(root).as_posix(): sha256(p)
                                                               for p in sorted(root.rglob('*')) if p.is_file()}})
        with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as z:
            for path in sorted(root.rglob('*')):
                if path.is_file():
                    z.write(path, 'argus-qwen8b-v1/'+path.relative_to(root).as_posix())
            if z.testzip() is not None:
                raise ValueError('Packet ZIP failed integrity check')
    archive.with_suffix('.zip.sha256').write_text(sha256(archive)+'  '+archive.name+'\n')
    return {'archive': str(archive), 'sha256': sha256(archive), 'bytes': archive.stat().st_size}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['build', 'verify', 'package'])
    p.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--packet', type=Path, default=Path('outputs/datasets/qwen8b-lora-v1'))
    p.add_argument('--archive', type=Path, default=Path('outputs/hopper/argus-qwen8b-v1.zip'))
    a = p.parse_args()
    if a.command == 'build':
        d = build(a.repo.resolve(), a.packet.resolve()); print('READY', len(d['segments']), d['native_frames_verified'])
    elif a.command == 'verify':
        print('VERIFIED', len(verify_packet(a.packet, pixels=True)['segments']))
    else:
        print(json.dumps(package(a.repo.resolve(), a.packet.resolve(), a.archive.resolve()), indent=2))
