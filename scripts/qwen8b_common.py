#!/usr/bin/env python3
"""Shared, CPU-only controls for the first Argus Qwen8B adapter experiment."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

CLASSES = ['dry_hands', 'insufficient_visibility', 'rub_dorsum', 'rub_finger_backs',
           'rub_fingertips', 'rub_interlaced_palms', 'rub_palms', 'rub_thumb', 'water_contact']
PROMPT = """Classify the visible action in this short handwashing video. Use hand contact and motion, not captions, background, or the expected procedure order. Return exactly one label from the definitions below, with no explanation.
rub_palms: palms contacting and rubbing each other, without interlaced fingers.
rub_dorsum: one palm rubs the back of the opposite hand, possibly with interlaced fingers.
rub_interlaced_palms: palms together with fingers interlaced and rubbing.
rub_finger_backs: backs of bent fingers rub against the opposite palm, with fingers interlocked.
rub_thumb: one hand encloses and rotationally rubs the opposite thumb.
rub_fingertips: fingertips rub rotationally or back and forth in the opposite palm.
water_contact: hands visibly contact the water stream; nearby water alone is insufficient.
dry_hands: visible towel-mediated drying motion on hands.
insufficient_visibility: relevant hands/contact are hidden or evidence is insufficient to identify an action.
Do not infer an action during hidden intervals. Distinguish water contact from rubbing beside running water."""
PLAN = {
    'experiment': 'qwen8b-lora-v1', 'model_id': 'Qwen/Qwen3-VL-8B-Instruct',
    'model_revision': '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b',
    'seed': 17, 'classes': CLASSES, 'prompt': PROMPT,
    'frames': 16, 'width': 576, 'height': 320,
    'sampling': 'Distinct uniform native indices, endpoints included; clip-relative native timestamps.',
    'spatial': 'Pillow bilinear aspect-preserving fit, centered black padding; processor resize disabled.',
    'quantization': '4-bit NF4, double quantization, BF16 compute; base weights frozen',
    'lora_rank': 8, 'lora_alpha': 16, 'lora_dropout': 0.05,
    'target_modules': r'.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))',
    'vision_encoder': 'frozen; language attention/MLP adapters only',
    'epochs': 3, 'micro_batch': 1, 'gradient_accumulation': 8,
    'learning_rate': 0.00002, 'weight_decay': 0.01, 'max_grad_norm': 1.0,
    'optimizer': 'torch AdamW on adapters only, constant learning rate',
    'loss': 'assistant answer and end token only; mean per-clip cross entropy; no class weighting',
    'max_sequence_tokens': 4096, 'max_new_tokens': 32,
    'selection': 'lowest mean validation answer-token loss, including untouched base epoch 0; ties keep earlier epoch',
    'expected_counts': {'train_development': 62, 'validation_development': 19},
    'validation_support': {'rub_palms': 5, 'rub_dorsum': 4, 'rub_interlaced_palms': 1,
                           'rub_finger_backs': 4, 'rub_thumb': 5},
    'gate': 'Selected adapter must beat same-input base and training-majority in correct count and represented-class macro F1; at least one correct in every supported validation class.',
    'reserved_test_access': False, 'hyperparameter_search': False,
    'input_confounds': 'Expansion retains source clocks/branding and scene cues. Base instructional text is masked. Performer independence is unverified.',
    'scope': 'Action-only supervised feasibility experiment; no independent visibility, side, quality, duration or compliance targets. No deployment claim.',
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def child(root, name):
    p = PurePosixPath(name)
    if not name or p.is_absolute() or '..' in p.parts or '\\' in name:
        raise ValueError('Unsafe relative path: ' + name)
    path = Path(root) / name
    if path.is_symlink() or not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('Unsafe file: ' + name)
    return path


def sample_indices(count):
    if count < PLAN['frames']:
        raise ValueError('Too few native frames')
    return [i * (count - 1) // (PLAN['frames'] - 1) for i in range(PLAN['frames'])]


def response_labels(full_ids, prefix_ids):
    """Fail closed on tokenization changes; never train on user/video tokens."""
    n = len(prefix_ids)
    if not n or full_ids[:n] != prefix_ids or len(full_ids) <= n:
        raise ValueError('Assistant prefix is not a strict token prefix')
    return [-100] * n + full_ids[n:]


def parse_prediction(text):
    value = text.strip()
    return value if value in CLASSES else 'invalid'


def metrics(targets, predictions):
    if not targets or len(targets) != len(predictions) or any(x not in CLASSES for x in targets):
        raise ValueError('Invalid evaluation rows')
    labels = CLASSES + ['invalid']
    matrix = [[0] * len(labels) for _ in labels]
    for target, prediction in zip(targets, predictions):
        matrix[labels.index(target)][labels.index(prediction)] += 1
    per = {}
    for i, label in enumerate(CLASSES):
        support = sum(matrix[i]); tp = matrix[i][i]
        fp = sum(row[i] for row in matrix) - tp
        denom = 2 * tp + fp + support - tp
        per[label] = {'support': support, 'correct': tp,
                      'f1': (2 * tp / denom if denom else 0.0) if support else None}
    supported = [v['f1'] for v in per.values() if v['support']]
    correct = sum(a == b for a, b in zip(targets, predictions))
    return {'correct': correct, 'total': len(targets), 'accuracy': correct / len(targets),
            'macro_f1': sum(supported) / len(supported), 'invalid_outputs': predictions.count('invalid'),
            'per_class': per, 'confusion_labels': labels, 'confusion': matrix}


def acceptance(candidate, baseline, majority, selected_epoch):
    checks = {'adapter_selected': selected_epoch > 0,
              'beats_base_correct': candidate['correct'] > baseline['correct'],
              'beats_majority_correct': candidate['correct'] > majority['correct'],
              'beats_base_macro_f1': candidate['macro_f1'] > baseline['macro_f1'],
              'beats_majority_macro_f1': candidate['macro_f1'] > majority['macro_f1'],
              'every_supported_class_correct': all(v['correct'] > 0 for v in candidate['per_class'].values() if v['support'])}
    return {'passed': all(checks.values()), 'checks': checks,
            'scope': 'Development signal only; missing validation classes are untested.'}


def validate_rows(rows):
    ids = set(); groups = {}; counts = Counter(); sources = {}
    roles = {'who': 'train_development', 'jhu': 'train_development', 'metc': 'train_development',
             'safe_hands': 'validation_development', 'pskus': 'validation_development'}
    for row in rows:
        split = row['split']
        if (row['id'] in ids or split not in PLAN['expected_counts'] or row['action'] not in CLASSES
                or row['source_collection'] not in roles or roles[row['source_collection']] != split
                or row['training_approved'] != (split == 'train_development')):
            raise ValueError('Duplicate, unapproved, changed role or reserved input')
        ids.add(row['id']); counts[split] += 1
        if groups.setdefault(row['performance_group'], split) != split:
            raise ValueError('Performance crosses splits')
        if sources.setdefault(row['source_media_sha256'], split) != split:
            raise ValueError('Source media crosses splits')
        if row['native_indices'] != sample_indices(row['native_frame_count']):
            raise ValueError('Sampling changed')
        if len(row['frames']) != PLAN['frames']:
            raise ValueError('Frame count changed')
        if not math.isfinite(row['native_fps']) or row['native_fps'] <= 0:
            raise ValueError('Invalid native FPS')
        for index, frame in zip(row['native_indices'], row['frames']):
            expected_path = f"frames/{split}/{row['id']}/{index:05d}.png"
            if (frame['path'] != expected_path or frame['native_index'] != index
                    or not math.isclose(frame['seconds'], index/row['native_fps'], abs_tol=1e-8)):
                raise ValueError('Frame identity/timing changed')
    if dict(counts) != PLAN['expected_counts']:
        raise ValueError('Dataset counts changed')
    if dict(Counter(r['action'] for r in rows if r['split'] == 'validation_development')) != PLAN['validation_support']:
        raise ValueError('Validation coverage changed')


def verify_packet(root, pixels=False):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p.name != 'manifest.json'}
    if actual != set(manifest['files_sha256']):
        raise ValueError('Packet files differ from manifest')
    for name, expected in manifest['files_sha256'].items():
        if sha256(child(root, name)) != expected:
            raise ValueError('Packet file changed: ' + name)
    if json.loads((root / 'plan.json').read_text()) != PLAN:
        raise ValueError('Experiment plan changed')
    data = json.loads((root / 'dataset.json').read_text())
    if data['kind'] != 'trainval_only' or data['reserved_test_accessed'] is not False:
        raise ValueError('Only prepared train/validation data are allowed')
    rows = data['segments']; validate_rows(rows)
    for row in rows:
        for frame in row['frames']:
            path = child(root, frame['path'])
            if pixels:
                from PIL import Image
                with Image.open(path) as img:
                    if img.mode != 'RGB' or img.size != (PLAN['width'], PLAN['height']):
                        raise ValueError('Prepared frame geometry changed')
                    if hashlib.sha256(img.tobytes()).hexdigest() != frame['rgb_sha256']:
                        raise ValueError('Prepared frame pixels changed')
    return data
