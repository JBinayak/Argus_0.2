"""Frozen controls for the reviewed-data Qwen8B v2 comparison."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

from qwen8b_common import (PLAN as V1_PLAN, CLASSES, PROMPT, child, sha256,
                           write_json, response_labels, metrics, parse_prediction)
from qwen8b_common import acceptance as original_acceptance
from verify_reviewed_expansion import verify, check_rows

DATA_MANIFEST_SHA = '401e08246faa6078afd5694f3e1d591bf9a03f73a07981e0991865bc0cdb9eb6'
PLAN = deepcopy(V1_PLAN)
PLAN.update(
    experiment='qwen8b-lora-v2',
    expected_counts={'train_development':137,'validation_development':57},
    validation_support={'rub_palms':10,'rub_dorsum':11,'rub_interlaced_palms':6,
                        'rub_finger_backs':8,'rub_thumb':11,'rub_fingertips':6,
                        'water_contact':1,'dry_hands':1,'insufficient_visibility':3},
    dataset_manifest_sha256=DATA_MANIFEST_SHA,
    initialization='Pristine pinned base and fresh adapters; never resume the v1 adapter or smoke update.',
    sampling='16 distinct uniform native ordinals; exact frame.seconds supplied to the pinned Qwen processor using fps=1 and second-valued indices, with sampling disabled.',
    comparison='Fresh base and training-majority on all 57 validation inputs; also report the original 19 and added 38 separately.',
    input_confounds='Scene cues, branding and repeated people remain. Participant independence is unverified; empty-sink negatives and one water/drying validation clip each are limited controls.',
    scope='Action-only development comparison on reviewed dataset v2. No deployment, side, duration, quality or compliance claim.',
)


def validate_rows(rows):
    counts = check_rows(rows)
    if {s:sum(c.values()) for s,c in counts.items()} != PLAN['expected_counts']:
        raise ValueError('V2 dataset counts changed')
    if counts['validation_development'] != PLAN['validation_support']:
        raise ValueError('V2 validation coverage changed')


def verify_packet(root, pixels=False):
    root = Path(root)
    if sha256(root/'manifest.json') != DATA_MANIFEST_SHA:
        raise ValueError('Dataset is not the frozen reviewed v2 release')
    verify(root, pixels=pixels)
    data = json.loads((root/'dataset.json').read_text())
    validate_rows(data['segments'])
    return data


def acceptance(candidate, baseline, majority, selected_epoch):
    result = original_acceptance(candidate, baseline, majority, selected_epoch)
    result['scope'] = 'Development signal on all nine classes; single-example water/drying and empty-sink controls do not establish deployment reliability.'
    return result
