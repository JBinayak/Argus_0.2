"""Frozen native-frame crop geometry and preparation; never loads action references."""
import hashlib
import importlib.metadata
import json
import math
import platform
from pathlib import Path

from qwen_who_sampling_experiment import ROOT, load_plan, sample_plan
from qwen_label_who_pilot import EXPECTED_SHA256
from qwen_who_resolution_experiment import sha256

EXPERIMENT = 'who_hand_crops_v1'
CROP_PLAN_PATH = ROOT/'data/experiments/who-hand-crops-v1.json'
CONDITIONS = ('full_frame_2fps', 'hand_focus_2fps')
NATIVE_SIZE = [1920, 1080]
OUTPUT_SIZE = [576, 320]


def load_crop_plan(path=CROP_PLAN_PATH):
    plan = json.loads(path.read_text())
    if (set(plan) != {'schema_version', 'experiment', 'clip_sha256', 'native_frame_size',
                     'output_frame_size', 'selection', 'crop_method', 'excerpts'}
            or plan['schema_version'] != 1 or plan['experiment'] != EXPERIMENT
            or plan['clip_sha256'] != EXPECTED_SHA256 or plan['native_frame_size'] != NATIVE_SIZE
            or plan['output_frame_size'] != OUTPUT_SIZE
            or plan['crop_method'] != 'native ROI, aspect-preserving bicubic fit, centered black padding'):
        raise ValueError('Wrong crop protocol or source')
    if [r['id'] for r in plan['excerpts']] != [r['id'] for r in load_plan()['excerpts']]:
        raise ValueError('Crop IDs must retain the fixed excerpt order')
    for row in plan['excerpts']:
        if set(row) != {'id', 'roi_xyxy'}:
            raise ValueError('Unexpected crop fields; action labels do not belong in this plan')
        roi = row['roi_xyxy']
        if roi is not None:
            if (not isinstance(roi, list) or len(roi) != 4 or any(type(x) is not int for x in roi)
                    or not 0 <= roi[0] < roi[2] <= NATIVE_SIZE[0]
                    or not 0 <= roi[1] < roi[3] <= NATIVE_SIZE[1]
                    or (roi[2]-roi[0])*(roi[3]-roi[1]) == NATIVE_SIZE[0]*NATIVE_SIZE[1]):
                raise ValueError('ROI must be a proper, in-bounds native pixel rectangle')
    return plan


def transform_for(name, roi):
    if name not in CONDITIONS:
        raise ValueError('Unknown crop condition')
    if name == 'full_frame_2fps' or roi is None:
        return {'operation': 'full_frame_resize', 'roi_xyxy': [0, 0, *NATIVE_SIZE],
                'source_frame_size': NATIVE_SIZE, 'resize_size': OUTPUT_SIZE,
                'padding_ltrb': [0, 0, 0, 0], 'output_frame_size': OUTPUT_SIZE,
                'resampling': 'Pillow RGB default bicubic; original baseline behavior'}
    width, height = roi[2]-roi[0], roi[3]-roi[1]
    scale = min(OUTPUT_SIZE[0]/width, OUTPUT_SIZE[1]/height)
    resized = [max(1, round(width*scale)), max(1, round(height*scale))]
    left, top = (OUTPUT_SIZE[0]-resized[0])//2, (OUTPUT_SIZE[1]-resized[1])//2
    return {'operation': 'roi_fit_black_pad', 'roi_xyxy': roi,
            'source_frame_size': NATIVE_SIZE, 'resize_size': resized,
            'padding_ltrb': [left, top, OUTPUT_SIZE[0]-resized[0]-left, OUTPUT_SIZE[1]-resized[1]-top],
            'output_frame_size': OUTPUT_SIZE, 'resampling': 'Pillow bicubic', 'padding_rgb': [0,0,0]}


def apply_transform(image, transform):
    from PIL import Image
    if list(image.size) != NATIVE_SIZE or image.mode != 'RGB':
        raise ValueError('Expected a native RGB frame')
    if transform['operation'] == 'full_frame_resize':
        return image.resize(tuple(OUTPUT_SIZE))
    content = image.crop(tuple(transform['roi_xyxy'])).resize(tuple(transform['resize_size']), Image.Resampling.BICUBIC)
    output = Image.new('RGB', tuple(OUTPUT_SIZE), tuple(transform['padding_rgb']))
    output.paste(content, tuple(transform['padding_ltrb'][:2]))
    return output


def rgb_hash(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def prepare_crops(video, plan=None, crop_plan=None):
    import av
    plan = load_plan() if plan is None else plan
    crop_plan = load_crop_plan() if crop_plan is None else crop_plan
    if sha256(video) != EXPECTED_SHA256:
        raise ValueError('Expected the verified WHO trim')
    windows = sample_plan(plan,2)
    required = {i for row in windows for i in row['native_frame_indices']}
    last = max(required)
    native = {}
    with av.open(str(video)) as container:
        if not container.streams.video:
            raise ValueError('Missing video stream')
        stream = container.streams.video[0]
        if float(stream.average_rate or 0) != 25 or [stream.width,stream.height] != NATIVE_SIZE:
            raise ValueError('Expected the verified 1920 x 1080, 25 fps source')
        codec = stream.codec_context.name
        origin = None
        for index, frame in enumerate(container.decode(stream)):
            if frame.time is None:
                raise ValueError('Missing native timestamp')
            if origin is None:
                origin = frame.time
            if not math.isclose(frame.time-origin,index/25,abs_tol=0.001):
                raise ValueError('Source does not retain expected CFR timestamps')
            if index in required:
                native[index] = frame.to_image()
            if index >= last:
                break
    if set(native) != required:
        raise ValueError('Missing requested native frames')
    rois = {row['id']:row['roi_xyxy'] for row in crop_plan['excerpts']}
    caches, paired = {}, {}
    for name in CONDITIONS:
        cache, rows = {}, []
        for window in windows:
            transform = transform_for(name,rois[window['id']])
            for index in window['native_frame_indices']:
                cache[index] = apply_transform(native[index],transform)
            rows.append({**window,'input_transform':transform,
                         'native_rgb_sha256':[rgb_hash(native[i]) for i in window['native_frame_indices']],
                         'frame_rgb_sha256':[rgb_hash(cache[i]) for i in window['native_frame_indices']]})
        caches[name], paired[name] = cache, rows
    provenance = {'python_version':platform.python_version(),'platform':platform.system(),
        'machine':platform.machine(),'av_version':importlib.metadata.version('av'),
        'pillow_version':importlib.metadata.version('pillow'),
        'av_library_versions':{k:list(v) for k,v in av.library_versions.items()},
        'video_codec':codec,'native_frame_size':NATIVE_SIZE}
    return caches, paired, provenance, native


def capture_inputs(destination, caches, windows, native):
    """Lossless input images plus one native probe for cross-machine inspection."""
    for name in CONDITIONS:
        directory = destination/'inputs'/name
        directory.mkdir(parents=True)
        for row in windows[name]:
            row['input_images'] = []
            for ordinal,index in enumerate(row['native_frame_indices']):
                path = directory/f'{row["id"]}_{ordinal:02d}.png'
                caches[name][index].save(path)
                row['input_images'].append({'path':str(path.relative_to(destination)),
                    'file_sha256':sha256(path),'rgb_sha256':row['frame_rgb_sha256'][ordinal]})
    probe_index = windows[CONDITIONS[0]][0]['native_frame_indices'][0]
    probe = destination/'inputs/native_probe.png'
    native[probe_index].save(probe)
    return {'path':str(probe.relative_to(destination)),'native_frame_index':probe_index,
            'file_sha256':sha256(probe),'rgb_sha256':rgb_hash(native[probe_index])}
