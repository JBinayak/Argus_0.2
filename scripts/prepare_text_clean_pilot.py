#!/usr/bin/env python3
"""Build native-cadence, lossless RGB clips and enforce performance-level splits."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import platform

from approve_pilot_training_labels import verify_approval
from pilot_adjudication import ROOT, digest

DATA = ROOT / 'data/training/pilot-text-clean-v1'
MEDIA = ROOT / 'data/processed/pilot-text-clean-v1'
REVIEW = ROOT / 'videos/review/text-clean-v1/prepared'
ROLES = {'train_development', 'validation_development', 'test_reserved'}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def contains_frame(timestamp, start, end):
    return Fraction(str(start)) <= timestamp < Fraction(str(end))


def mask_image(image, boxes):
    image = image.copy()
    for left, top, right, bottom in boxes:
        if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
            raise ValueError('Mask outside native image')
        image.paste((0, 0, 0), (left, top, right, bottom))
    return image


def profile_for(recipe, row):
    matches = [r['profile'] for r in recipe['camera_rules'][row['video_id']]
               if r['range_seconds'][0] <= row['start_seconds']
               and r['range_seconds'][1] >= row['end_seconds']]
    if len(matches) != 1:
        raise ValueError('Selected interval must fit exactly one reviewed camera profile')
    return matches[0]


def check_splits(rows, groups):
    by_id = {g['id']: g for g in groups}
    if len(by_id) != len(groups):
        raise ValueError('Duplicate performance group')
    for key in ('original_sha256', 'video_sha256'):
        hashes = [g[key] for g in groups]
        if len(hashes) != len(set(hashes)):
            raise ValueError('Source or derivative repeated across performance groups')
    ids = set()
    spans = defaultdict(list)
    for row in rows:
        group = by_id[row['performance_group']]
        if row['id'] in ids:
            raise ValueError('Duplicate interval ID')
        ids.add(row['id'])
        if (row['video_id'] != group['id'] or row['split'] != group['split']
                or row['split'] not in ROLES or row['video_path'] != group['video_path']
                or row['video_sha256'] != group['video_sha256']):
            raise ValueError('Performance or source crosses its assigned split')
        if row['training_approved'] != (row['split'] == 'train_development'):
            raise ValueError('Evaluation references cannot be training targets')
        if row['side_target'] is not None or row['side_loss_enabled'] is not False:
            raise ValueError('Side targets are not approved')
        a, b = row['start_seconds'], row['end_seconds']
        if not (math.isfinite(a) and math.isfinite(b) and 0 <= a < b and b-a >= .75-1e-8):
            raise ValueError('Invalid or too short interval')
        spans[group['id']].append((a, b))
    for intervals in spans.values():
        intervals.sort()
        if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
            raise ValueError('Overlapping selected clips')


def load_inputs(folder=DATA, check_sources=True):
    recipe = json.loads((folder / 'recipe.json').read_text())
    approved = verify_approval(ROOT / recipe['approved_training_dir'],
                               ROOT / recipe['frozen_training_reference_dir'])
    evaluation = ROOT / recipe['evaluation_reference_dir']
    if digest(evaluation / 'manifest.json') != recipe['evaluation_manifest_sha256']:
        raise ValueError('Evaluation reference freeze changed')
    manifest = json.loads((evaluation / 'manifest.json').read_text())
    if manifest['training_approved'] is not False or set(manifest['files_sha256']) != {'labels.json'}:
        raise ValueError('Wrong evaluation manifest')
    if digest(evaluation / 'labels.json') != manifest['files_sha256']['labels.json']:
        raise ValueError('Evaluation labels changed')
    eval_doc = json.loads((evaluation / 'labels.json').read_text())
    if eval_doc['training_approved'] is not False:
        raise ValueError('Evaluation references are reserved')
    rows = approved['segments'] + eval_doc['segments']
    check_splits(rows, recipe['groups'])
    for row in rows:
        profile_for(recipe, row)
    if check_sources:
        for group in recipe['groups']:
            for path, sha in [('video_path', 'video_sha256'), ('original_path', 'original_sha256')]:
                if digest(ROOT / group[path]) != group[sha]:
                    raise ValueError('Source video changed: ' + group[path])
    return recipe, rows


class ClipWriter:
    def __init__(self, row, profile, rate, source_size, output, review):
        import av
        self.row, self.profile, self.rate = row, profile, rate
        self.output, self.review = output, review
        if tuple(profile['resolution']) != source_size:
            raise ValueError('Native resolution changed')
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(output), 'w')
        self.stream = self.container.add_stream('libx264rgb', rate=rate)
        self.stream.width, self.stream.height = source_size
        self.stream.pix_fmt = 'rgb24'
        self.stream.options = {'crf': '0', 'preset': 'veryfast', 'bf': '0', 'threads': '4'}
        self.audit, self.samples = [], []
        self.first_time = None
        self.last_image = None
        self.next_sample = Fraction(0)
        self.sample_step = Fraction(1, 2) if row['split'] == 'train_development' else Fraction(1, 4)

    def add(self, source_frame, source_index):
        import av
        timestamp = source_frame.pts * source_frame.time_base
        if self.first_time is None:
            self.first_time = timestamp
        i = len(self.audit)
        if abs(timestamp-self.first_time-Fraction(i, self.rate)) > Fraction(1, 1000000):
            raise ValueError('Variable cadence or dropped source frame; do not silently resample')
        image = mask_image(source_frame.to_image(), self.profile['boxes'])
        rgb_sha = hashlib.sha256(image.tobytes()).hexdigest()
        self.audit.append({'source_index': source_index, 'source_pts': source_frame.pts,
                           'source_time_base': str(source_frame.time_base), 'rgb_sha256': rgb_sha})
        output_frame = av.VideoFrame.from_image(image)
        output_frame.pts, output_frame.time_base = i, 1 / self.rate
        for packet in self.stream.encode(output_frame):
            self.container.mux(packet)
        if Fraction(i, self.rate) >= self.next_sample:
            self.samples.append((i, float(timestamp), image.copy()))
            self.next_sample += self.sample_step
        self.last_image = image

    def close(self):
        if not self.audit:
            raise ValueError('Empty selected interval')
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()
        i = len(self.audit)-1
        if self.samples[-1][0] != i:
            last = self.audit[-1]
            self.samples.append((i, float(last['source_pts'] * Fraction(last['source_time_base'])), self.last_image))
        self.review.extend((self.row, i, t, im) for i, t, im in self.samples)
        frame_audit = self.output.with_suffix('.frames.json')
        write_json(frame_audit, self.audit)
        return dict(self.row, media_path=str(self.output.relative_to(ROOT)),
                    media_sha256=digest(self.output), size_bytes=self.output.stat().st_size,
                    frame_audit_path=str(frame_audit.relative_to(ROOT)), frame_audit_sha256=digest(frame_audit),
                    native_resolution=self.profile['resolution'], fps=str(self.rate), frame_count=len(self.audit),
                    duration_seconds=float(Fraction(len(self.audit), self.rate)),
                    first_source_time_seconds=float(self.first_time),
                    last_source_time_seconds=float(self.first_time + Fraction(i, self.rate)),
                    mask_profile=self.row['mask_profile'], audio=False, codec='libx264rgb', lossless_rgb=True)


def contact_sheets(samples, directory):
    from PIL import Image, ImageDraw, ImageOps
    sheets = []
    for split in sorted(ROLES):
        selected = [s for s in samples if s[0]['split'] == split]
        for start in range(0, len(selected), 12):
            canvas = Image.new('RGB', (1440, 1200), (28, 28, 28))
            draw = ImageDraw.Draw(canvas)
            for j, (row, index, timestamp, image) in enumerate(selected[start:start+12]):
                x, y = j % 3 * 480, j // 3 * 300
                tile = ImageOps.contain(image, (480, 270))
                canvas.paste(tile, (x + (480-tile.width)//2, y))
                draw.text((x+4, y+273), f"{row['id']} {row['action']} @ {timestamp:.3f}s f{index}", fill='white')
            path = directory / f'{split}-{start//12+1:02d}.jpg'
            path.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(path, quality=95)
            sheets.append({'path': str(path.relative_to(ROOT)), 'sha256': digest(path),
                           'frames': [{'id': r['id'], 'output_index': i, 'source_time_seconds': t}
                                      for r, i, t, _ in selected[start:start+12]]})
    return sheets


def build(folder=DATA, media=MEDIA, review=REVIEW):
    import av
    import PIL
    recipe, rows = load_inputs(folder)
    if media.exists() or (folder / 'dataset.json').exists():
        raise ValueError('Use fresh media and dataset outputs; source approvals are immutable')
    media.mkdir(parents=True)
    prepared, samples = [], []
    for group in recipe['groups']:
        selected = sorted((r for r in rows if r['video_id'] == group['id']), key=lambda r:r['start_seconds'])
        with av.open(str(ROOT / group['video_path'])) as source:
            stream = source.streams.video[0]
            stream.thread_type = 'AUTO'
            current, cursor = None, 0
            for index, frame in enumerate(source.decode(video=0)):
                timestamp = frame.pts * frame.time_base
                while cursor < len(selected) and timestamp >= Fraction(str(selected[cursor]['end_seconds'])):
                    if current is None:
                        raise ValueError('No frames in approved interval')
                    prepared.append(current.close())
                    current, cursor = None, cursor+1
                if cursor == len(selected):
                    break
                row = selected[cursor]
                if contains_frame(timestamp, row['start_seconds'], row['end_seconds']):
                    if current is None:
                        row = dict(row, mask_profile=profile_for(recipe, row))
                        current = ClipWriter(row, recipe['profiles'][row['mask_profile']], stream.average_rate,
                                             (stream.width,stream.height), media/'clips'/row['split']/(row['id']+'.mp4'), samples)
                    current.add(frame, index)
            if current is not None:
                prepared.append(current.close())
                cursor += 1
            if cursor != len(selected):
                raise ValueError('Source ended before approved intervals')
        print(f"Prepared {group['id']}: {len(selected)} clips", flush=True)
    prepared.sort(key=lambda r:r['id'])
    dataset = {'dataset_id':recipe['dataset_id'], 'schema_version':1,
               'status':'prepared_pending_visual_media_review', 'recipe_sha256':digest(folder/'recipe.json'),
               'groups':recipe['groups'], 'model_input_policy':recipe['transform']['model_input_policy'],
               'segments':prepared, 'review_sheets':contact_sheets(samples, review),
               'runtime':{'python':platform.python_version(),'pyav':av.__version__,'pillow':PIL.__version__,
                          'ffmpeg_libraries':{k:list(v) for k,v in av.library_versions.items()}},
               'created_utc':datetime.now(timezone.utc).isoformat()}
    write_json(folder/'dataset.json', dataset)
    for split in sorted(ROLES):
        (folder/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in prepared if r['split']==split))
    names = ['recipe.json','dataset.json'] + [s+'.jsonl' for s in sorted(ROLES)]
    write_json(folder/'manifest.json', {'dataset_id':recipe['dataset_id'], 'files_sha256':{n:digest(folder/n) for n in names},
               'approved_training_manifest_sha256':digest(ROOT/recipe['approved_training_dir']/'manifest.json'),
               'evaluation_manifest_sha256':recipe['evaluation_manifest_sha256'],
               'builder_sha256':digest(Path(__file__))})
    return verify(folder)


def verify(folder=DATA):
    import av
    recipe, inputs = load_inputs(folder)
    manifest = json.loads((folder/'manifest.json').read_text())
    for name, sha in manifest['files_sha256'].items():
        if digest(folder/name) != sha:
            raise ValueError('Dataset manifest file changed: '+name)
    if digest(ROOT/recipe['approved_training_dir']/'manifest.json') != manifest['approved_training_manifest_sha256']:
        raise ValueError('Training approval changed')
    dataset = json.loads((folder/'dataset.json').read_text())
    rows = dataset['segments']
    check_splits(rows, recipe['groups'])
    expected = {r['id']:r for r in inputs}
    if len(rows) != len(expected) or {r['id'] for r in rows} != set(expected):
        raise ValueError('Missing, extra or duplicate prepared intervals')
    total, summaries = 0, {}
    for row in rows:
        if any(row[k] != value for k,value in expected[row['id']].items()):
            raise ValueError('Prepared target differs from reviewed reference')
        for path, sha in [('media_path','media_sha256'),('frame_audit_path','frame_audit_sha256')]:
            if digest(ROOT/row[path]) != row[sha]:
                raise ValueError('Prepared media/audit changed: '+row['id'])
        audit = json.loads((ROOT/row['frame_audit_path']).read_text())
        rate = Fraction(row['fps'])
        if len(audit) != row['frame_count'] or row['mask_profile'] != profile_for(recipe,row):
            raise ValueError('Prepared frame count/profile differs')
        with av.open(str(ROOT/row['media_path'])) as media:
            if len(media.streams) != 1 or len(media.streams.video) != 1:
                raise ValueError('Only one video stream; no audio or metadata tracks')
            stream = media.streams.video[0]
            if ([stream.width,stream.height] != row['native_resolution'] or stream.average_rate != rate):
                raise ValueError('Resolution or native cadence changed')
            count = 0
            for index, frame in enumerate(media.decode(video=0)):
                if index >= len(audit):
                    raise ValueError('Extra encoded frame')
                item = audit[index]
                timestamp = item['source_pts'] * Fraction(item['source_time_base'])
                if not contains_frame(timestamp,row['start_seconds'],row['end_seconds']):
                    raise ValueError('Frame outside approved interior')
                if index and item['source_index'] != audit[index-1]['source_index']+1:
                    raise ValueError('Source frame dropped/duplicated')
                if frame.pts*frame.time_base != Fraction(index,rate):
                    raise ValueError('Output timing changed')
                image = frame.to_image()
                if hashlib.sha256(image.tobytes()).hexdigest() != item['rgb_sha256']:
                    raise ValueError('Lossless RGB verification failed')
                for box in recipe['profiles'][row['mask_profile']]['boxes']:
                    if image.crop(box).getbbox() is not None:
                        raise ValueError('Caption mask is not exactly black')
                count += 1
            if count != len(audit):
                raise ValueError('Incomplete decode')
        total += count
    for split in sorted(ROLES):
        subset = [r for r in rows if r['split']==split]
        actual = [json.loads(line) for line in (folder/(split+'.jsonl')).read_text().splitlines()]
        if actual != subset:
            raise ValueError('Split export differs from dataset')
        summaries[split] = {'clips':len(subset),'seconds':round(sum(r['duration_seconds'] for r in subset),6),
                            'frames':sum(r['frame_count'] for r in subset),
                            'class_counts':dict(sorted(Counter(r['action'] for r in subset).items()))}
    return {'dataset_id':recipe['dataset_id'], 'manifest_sha256':digest(folder/'manifest.json'),
            'verification':'passed','source_hashes':'all originals and trims match',
            'split_integrity':'one fixed split per complete performance; all targets and split exports match reviewed references',
            'decoded_frames':total,'lossless_rgb':'every output frame matches the masked source RGB digest recorded during encoding',
            'mask_pixels':'all masked pixels in every decoded frame are exactly black',
            'timing':'all selected source indices consecutive, inside approved interiors; all output timestamps exactly native cadence',
            'splits':summaries,'verified_utc':datetime.now(timezone.utc).isoformat()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['build','verify'])
    args = parser.parse_args()
    result = build() if args.operation == 'build' else verify()
    write_json(ROOT/'data/evaluations/pilot-text-clean-v1-verification.json', result)
    print(json.dumps(result, indent=2))
