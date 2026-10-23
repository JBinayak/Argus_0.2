"""Fixed second-performance protocol; expected labels stay outside inference."""
import math
import json
from pathlib import Path
from pilot_adjudication import ROOT, digest, timeline, number
from qwen_who_technique_excerpts import controls as baseline_controls

EXPERIMENT='jhu_reviewed_excerpts_v1'
PLAN_PATH=ROOT/'data/experiments/jhu-reviewed-excerpts-v1.json'
VIDEO_SHA256='0f73fb87ce6b58c9803dded4056892eb638ba2803754a29275c121c90ccb2368'
NATIVE_FPS=30000/1001
SOURCES=('qwen_jhu_reviewed_excerpts.py','jhu_reviewed_excerpts.py','pilot_adjudication.py',
         'qwen_who_technique_excerpts.py','qwen_who_resolution_experiment.py',
         'qwen_label_who_pilot.py','qwen_video_smoke_test.py')


def controls():
    return {**baseline_controls(),'original_seconds_offset':9.6}


def make_plan(reference):
    if (reference.get('status')!='adjudicated_development_reference'
            or reference.get('training_approved') is not False or reference.get('video_sha256')!=VIDEO_SHA256
            or reference.get('original_seconds_offset')!=9.6 or reference.get('duration_seconds')!=60.2):
        raise ValueError('Wrong or unconfirmed second-video reference')
    spans=timeline({'scope_seconds':[0,60.2],'segments':reference['segments']})
    excerpts=[]; expected=[]; excluded=[]
    # Keep every eligible single-label interval, in chronological order, rather
    # than selecting model successes. Exclude multi-label spans from this
    # unchanged single-action task and state exactly what remains unscored.
    for span in spans:
        rows=span['rows']; a,b=span['start_seconds'],span['end_seconds']
        if len(rows)!=1:
            excluded.append({'start':a,'end':b,'reason':'multi-label overlap' if rows else 'gap'});continue
        row=rows[0]
        margin=0 if row['action']=='insufficient_visibility' else 0.5
        start=math.ceil(2*(a+margin)-1e-9)/2;limit=math.floor(2*(b-margin)+1e-9)/2
        if limit-start<1:
            excluded.append({'start':a,'end':b,'reason':f'too short for half-second-aligned excerpt with {margin:g} s margins'});continue
        # Whole-second duration gives even 2-fps frame counts, avoiding implicit
        # temporal padding in the unchanged Qwen processor.
        end=start+min(3,math.floor(limit-start+1e-9))
        eid=f'J{len(excerpts)+1:02d}'
        excerpts.append({'id':eid,'start':start,'end':end})
        action='water_contact' if row['action'] in ('wet_hands','rinse_hands') else row['action']
        expected.append({'id':eid,'action':action,'reference_segment':row['id'],
            'group':'rubbing' if action.startswith('rub_') else 'hidden' if action=='insufficient_visibility' else 'other'})
    if not excerpts: raise ValueError('No eligible reviewed excerpts')
    return {'schema_version':1,'experiment':EXPERIMENT,'video_sha256':VIDEO_SHA256,
        'native_fps':NATIVE_FPS,'native_frame_size':[1920,1080],'duration_seconds':60.2,
        'original_seconds_offset':9.6,'controls':controls(),'excerpts':excerpts},expected,excluded


def load_plan(path=PLAN_PATH):
    plan=json.loads(Path(path).read_text())
    if (set(plan)!={'schema_version','experiment','video_sha256','native_fps','native_frame_size',
                   'duration_seconds','original_seconds_offset','controls','excerpts'}
            or plan['schema_version']!=1 or plan['experiment']!=EXPERIMENT or plan['video_sha256']!=VIDEO_SHA256
            or plan['native_fps']!=NATIVE_FPS or plan['native_frame_size']!=[1920,1080]
            or plan['duration_seconds']!=60.2 or plan['original_seconds_offset']!=9.6 or plan['controls']!=controls()):
        raise ValueError('Second-video inference plan changed')
    ids=set(); previous=0
    for row in plan['excerpts']:
        if (set(row)!={'id','start','end'} or not isinstance(row['id'],str) or row['id'] in ids
                or not number(row['start']) or not number(row['end'])
                or any(t*2!=int(t*2) for t in (row['start'],row['end']))
                or not previous<=row['start']<row['end']<=60 or not 1<=row['end']-row['start']<=3
                or row['end']-row['start']!=int(row['end']-row['start'])):
            raise ValueError('Invalid excerpt plan')
        ids.add(row['id']);previous=row['end']
    if not ids: raise ValueError('Empty excerpt plan')
    return plan


def sample_windows(plan):
    rows=[]
    for r in plan['excerpts']:
        start,end=r['start'],r['end']; indices=[math.ceil((start+j/2)*NATIVE_FPS-1e-9) for j in range(int(2*(end-start)))]
        base=math.ceil(start*NATIVE_FPS-1e-9)
        rows.append({**r,'indices':indices,'native_frame_indices':indices,
            'sampled_clip_seconds':[i/NATIVE_FPS for i in indices],
            'metadata':{'fps':NATIVE_FPS,'frames_indices':[i-base for i in indices],
                'total_num_frames':math.ceil(end*NATIVE_FPS-1e-9)-base,'video_backend':'pyav'}})
    return rows


def prepare_video(video,plan):
    import av
    if digest(video)!=VIDEO_SHA256: raise ValueError('Second-video trim checksum differs')
    rows=sample_windows(plan);required={i for r in rows for i in r['indices']};frames={};native_hashes={}
    with av.open(str(video)) as c:
        s=c.streams.video[0]
        if not math.isclose(float(s.average_rate),NATIVE_FPS,abs_tol=1e-9) or [s.width,s.height]!=[1920,1080]:
            raise ValueError('Second-video dimensions or frame rate differ')
        origin=None
        for i,f in enumerate(c.decode(s)):
            if f.time is None: raise ValueError('Missing native frame timestamp')
            if origin is None: origin=f.time
            if not math.isclose(f.time-origin,i/NATIVE_FPS,abs_tol=0.001): raise ValueError('Expected CFR timestamps')
            if i in required:
                native=f.to_image();native_hashes[i]=__import__('hashlib').sha256(native.tobytes()).hexdigest()
                frames[i]=native.resize((576,320))
            if i>=max(required): break
    if set(frames)!=required: raise ValueError('Missing native samples')
    for r in rows:
        r['native_rgb_sha256']=[native_hashes[i] for i in r['indices']]
        r['frame_rgb_sha256']=[__import__('hashlib').sha256(frames[i].tobytes()).hexdigest() for i in r['indices']]
    return frames,rows


def verify_packet(folder=ROOT):
    folder=Path(folder).resolve()
    manifest_path=folder/'manifest.json'
    manifest=json.loads(manifest_path.read_text())
    if manifest.get('training_approved') is not False or not manifest.get('files_sha256'):
        raise ValueError('Wrong evaluation packet manifest')
    for name,expected in manifest['files_sha256'].items():
        path=folder/name
        if path.resolve().is_relative_to(folder) is False or digest(path)!=expected:
            raise ValueError('Evaluation packet changed: '+name)
    return digest(manifest_path)
