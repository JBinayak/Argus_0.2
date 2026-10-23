#!/usr/bin/env python3
"""Verify lossless inputs and score the paired WHO hand-focus experiment."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from compare_who_sampling import nonnegative, score_condition
from evaluate_who_technique_excerpts import validate_reference
from qwen_who_crop_experiment import (ROOT, PLAN_PATH, load_plan, SOURCES, ANALYSIS_SOURCES,
    schedule, MODEL_CONFIG_SHA256, BASELINE_VERSIONS)
from who_crop_inputs import (EXPERIMENT, CONDITIONS, CROP_PLAN_PATH, load_crop_plan,
    transform_for, rgb_hash, NATIVE_SIZE, OUTPUT_SIZE)
from qwen_label_who_pilot import EXPECTED_SHA256
from qwen_who_resolution_experiment import sha256


def check_png(path, file_digest, pixel_digest, size):
    from PIL import Image
    if sha256(path) != file_digest:
        raise ValueError('Saved input PNG file hash differs')
    with Image.open(path) as image:
        image.load()
        if image.format != 'PNG' or image.mode != 'RGB' or list(image.size) != size or rgb_hash(image) != pixel_digest:
            raise ValueError('Saved input PNG pixels, mode or size differ')
        return image.copy()


def check_padding(image, transform):
    left, top, right, bottom = transform['padding_ltrb']
    width,height = image.size
    boxes = [(0,0,left,height),(0,0,width,top),(width-right,0,width,height),(0,height-bottom,width,height)]
    for box in boxes:
        if box[2] > box[0] and box[3] > box[1] and image.crop(box).getextrema() != ((0,0),(0,0),(0,0)):
            raise ValueError('Input letterbox padding is not black')


def verify_inputs(run, folder, crop_plan):
    rois = {r['id']:r['roi_xyxy'] for r in crop_plan['excerpts']}
    for name in CONDITIONS:
        for row in run['conditions'][name]['excerpts']:
            expected = transform_for(name,rois[row['id']])
            if row['input_transform'] != expected:
                raise ValueError('Recorded crop transform differs from frozen plan')
            native = row['native_rgb_sha256']
            if len(native) != len(row['indices']) or any(not isinstance(h,str) or len(h) != 64 or
                    any(c not in '0123456789abcdef' for c in h) for h in native):
                raise ValueError('Invalid native RGB hashes')
            images = row['input_images']
            if len(images) != len(row['indices']):
                raise ValueError('Missing saved model-input images')
            for ordinal,item in enumerate(images):
                path = f'inputs/{name}/{row["id"]}_{ordinal:02d}.png'
                if (set(item) != {'path','file_sha256','rgb_sha256'} or item['path'] != path
                        or item['rgb_sha256'] != row['frame_rgb_sha256'][ordinal]):
                    raise ValueError('Wrong input image path or recorded RGB hash')
                image = check_png(folder/path,item['file_sha256'],item['rgb_sha256'],OUTPUT_SIZE)
                check_padding(image,expected)
    full,focus = (run['conditions'][name]['excerpts'] for name in CONDITIONS)
    for a,b in zip(full,focus):
        if a['native_rgb_sha256'] != b['native_rgb_sha256'] or a['input_tokens'] != b['input_tokens']:
            raise ValueError('Paired conditions use different source pixels or token budgets')
        if rois[a['id']] is None and a['frame_rgb_sha256'] != b['frame_rgb_sha256']:
            raise ValueError('Pass-through control pixels differ')
    probe = run['native_probe']
    first = full[0]
    if (probe['path'] != 'inputs/native_probe.png'
            or probe['native_frame_index'] != first['native_frame_indices'][0]
            or probe['rgb_sha256'] != first['native_rgb_sha256'][0]):
        raise ValueError('Native probe provenance differs')
    check_png(folder/probe['path'],probe['file_sha256'],probe['rgb_sha256'],NATIVE_SIZE)


def compare(run,folder,reference):
    plan,crop_plan = load_plan(),load_crop_plan()
    if (run.get('experiment') != EXPERIMENT or run.get('video_sha256') != EXPECTED_SHA256
            or run.get('training_approved') is not False
            or run.get('status') not in ('completed_unreviewed','completed_with_structure_errors')):
        raise ValueError('Run is incomplete or belongs to another experiment')
    if (run['plan'] != plan or run['plan_sha256'] != sha256(PLAN_PATH)
            or run['crop_plan'] != crop_plan or run['crop_plan_sha256'] != sha256(CROP_PLAN_PATH)
            or run['model_config_sha256'] != MODEL_CONFIG_SHA256 or run['versions'] != BASELINE_VERSIONS
            or run['source_files_sha256'] != {n:sha256(ROOT/'scripts'/n) for n in SOURCES}
            or run['analysis_files_sha256'] != {n:sha256(ROOT/'scripts'/n) for n in ANALYSIS_SOURCES}
            or run['execution_schedule'] != schedule(plan) or set(run['conditions']) != set(CONDITIONS)):
        raise ValueError('Frozen plan, controls, sources or execution schedule changed')
    if any(not nonnegative(run[k]) for k in ('model_load_seconds','decode_seconds','input_capture_seconds')):
        raise ValueError('Invalid shared resource measurements')
    provenance = run['decoder_provenance']
    if (provenance['av_version'] != BASELINE_VERSIONS['av'] or provenance['native_frame_size'] != NATIVE_SIZE
            or any(not isinstance(provenance[k],str) or not provenance[k] for k in
                ('python_version','platform','machine','pillow_version','video_codec'))
            or not isinstance(provenance['av_library_versions'],dict) or not provenance['av_library_versions']):
        raise ValueError('Incomplete decoder/resizer provenance')
    results = {name:score_condition(run['conditions'][name],folder/name,reference,plan,2) for name in CONDITIONS}
    verify_inputs(run,folder,crop_plan)
    any_errors = any(not row['valid'] for c in results.values() for row in c['rows'])
    if run['status'] != ('completed_with_structure_errors' if any_errors else 'completed_unreviewed'):
        raise ValueError('Run status contradicts response flags')
    full,focus = (results[name] for name in CONDITIONS)
    a,b = full['summary'],focus['summary']
    checks = {'all_responses_valid':a['valid_responses'] == b['valid_responses'] == 9,
        'remaining_three_improve':b['remaining_three_correct'] > a['remaining_three_correct'],
        'no_correct_excerpt_regresses':all(not x['correct'] or y['correct'] for x,y in zip(full['rows'],focus['rows'])),
        'both_hidden_controls_abstain':b['hidden_correct_abstentions'] == 2,
        'no_hidden_action_credit':b['hidden_action_credit_excerpts'] == 0}
    resources = {}
    for key in full['resources']:
        x,y = full['resources'][key],focus['resources'][key]
        resources[key] = {'full_frame':x,'hand_focus':y,'difference':y-x,
                          'percent_change':(y/x-1)*100 if x else None}
    return {'schema_version':1,'experiment':EXPERIMENT,'status':'development_diagnostic_scored',
        'training_approved':False,'generated_utc':datetime.now(timezone.utc).isoformat(),
        'conditions':results,'candidate_gate':{'checks':checks,'passes':all(checks.values()),
            'meaning':'Passing supports another reviewed performance with this representation; it does not approve annotation or training.'},
        'resource_comparison':resources,'decoder_provenance':provenance,
        'shared_resources':{k:run[k] for k in ('model_load_seconds','decode_seconds','input_capture_seconds','gpu_name')},
        'input_checks':{'saved_png_files_and_rgb_hashes_verified':True,'native_probe_verified':True,
            'paired_native_pixels_equal':True,'pass_through_control_pixels_equal':True,'identical_token_budgets':True},
        'limitations':'Manual spatial localization on one previously inspected development performance with approximate reference bounds. Cropping, background removal, relative hand scale and padding change together; some close-up examples gain little or no vertical scale. No trained detector, held-out accuracy, full-video localization or bilateral coverage is established. Input PNGs are preprocessor-source images, not saved processor tensors. Single paired runs do not establish repeatable speed.'}


def render(result):
    def cell(value): return str(value).replace('|','\\|').replace('\n',' ')
    full,focus = (result['conditions'][name] for name in CONDITIONS)
    lines = ['# WHO hand-focused input comparison at 2 fps','',
        '| ID | Expected | Full frame | Hand focus | Full-frame evidence/error | Hand-focus evidence/error |',
        '| --- | --- | --- | --- | --- | --- |']
    for a,b in zip(full['rows'],focus['rows']):
        values = [a['id'],a['action']]+[r['prediction']['action'] if r['valid'] else 'INVALID' for r in (a,b)]
        values += [r['prediction']['evidence'] if r['valid'] else r['error'] for r in (a,b)]
        lines.append('| '+' | '.join(cell(v) for v in values)+' |')
    lines += ['','| Measure | Full frame | Hand focus |','| --- | ---: | ---: |']
    for key in full['summary']:
        lines.append(f'| {key} | {full["summary"][key]} | {focus["summary"][key]} |')
    for key,value in result['resource_comparison'].items():
        lines.append(f'| {key} | {value["full_frame"]:.3f} | {value["hand_focus"]:.3f} |')
    gate = result['candidate_gate']
    lines += ['',f'Candidate gate: {"PASS" if gate["passes"] else "FAIL"}. {gate["meaning"]}','']
    lines += [f'- {k}: {"pass" if v else "fail"}' for k,v in gate['checks'].items()]
    lines += ['',result['limitations'],'',
        'Generation excludes shared model loading, frame preparation, PNG capture and CPU preprocessing. Inspect input PNGs, raw responses and uncertainty. Training approval stays false.','']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path)
    args = parser.parse_args()
    folder = args.run.expanduser().resolve()
    if folder.is_file(): folder = folder.parent
    refpath = ROOT/'data/annotations/who-technique-excerpts-reference.json'
    sourcepath = ROOT/'data/annotations/who-reviewer-return.json'
    reference = json.loads(refpath.read_text())
    validate_reference(load_plan(),reference,json.loads(sourcepath.read_text()),sourcepath)
    result = compare(json.loads((folder/'run.json').read_text()),folder,reference)
    result['input_sha256'] = {'run':sha256(folder/'run.json'),'plan':sha256(PLAN_PATH),
        'crop_plan':sha256(CROP_PLAN_PATH),'reference':sha256(refpath),'source_reference':sha256(sourcepath)}
    destination = args.output_dir.expanduser().resolve() if args.output_dir else folder/'comparison'
    destination.mkdir(parents=True,exist_ok=True)
    (destination/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    (destination/'report.md').write_text(render(result))
    print(json.dumps({name:r['summary'] for name,r in result['conditions'].items()},indent=2))
    print(f'Candidate gate: {result["candidate_gate"]["passes"]}; report: {destination/"report.md"}')


if __name__ == '__main__': main()
