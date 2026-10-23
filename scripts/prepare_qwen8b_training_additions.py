#!/usr/bin/env python3
"""Select training-only fresh METC recordings; export a review draft on Hopper."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path,PurePosixPath
import stat
import urllib.request
import zipfile


def sha(path,algorithm='sha256'):
    value=hashlib.new(algorithm)
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1048576),b''):value.update(block)
    return value.hexdigest()


def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def select(repo,output):
    from prepare_edi_handwash import agreed_codes,interiors
    data=json.loads((repo/'outputs/datasets/qwen8b-reviewed-v2/dataset.json').read_text())
    inventory=json.loads((repo/'data/training/pilot-expansion-v2/inventory.json').read_text())
    reviewed=json.loads((repo/'data/training/pilot-expansion-v2/review-draft.json').read_text())
    excluded={r['performance_group'] for r in data['segments']}|{r['performance_group'] for r in reviewed['selected']}
    excluded_media={r['source_media_sha256'] for r in data['segments'] if r.get('source_media_sha256')}
    targets=['rub_finger_backs','rub_fingertips','rub_interlaced_palms'];pool=[];seen=set()
    for row in inventory:
        if row['collection']!='metc' or row['split']!='train_development':continue
        if row['performance_group'] in excluded|seen or row['media_sha256'] in excluded_media:continue
        seen.add(row['performance_group'])
        annotations=[]
        for item in row['annotations']:
            if sha(item['path'])!=item['sha256']:raise ValueError('Annotation changed')
            annotations.append(json.loads(Path(item['path']).read_text()))
        codes=agreed_codes(annotations,'train_development')
        if len(codes)!=row['reported_frames']:raise ValueError('Annotation length differs')
        runs=interiors(codes,Fraction(row['rate']))
        if not set(targets)<={r['action'] for r in runs}:continue
        chosen=[max((r for r in runs if r['action']==action),key=lambda r:(r['end_frame']-r['start_frame'],-r['start_frame'])) for action in targets]
        pool.append((row,chosen))
    pool.sort(key=lambda pair:hashlib.sha256(('argus-train-v3|'+pair[0]['performance_group']).encode()).hexdigest())
    selected=[]
    for source,runs in pool[:12]:
        for run in runs:
            selected.append(dict(run,id=f't3-{len(selected)+1:03d}',source_id=source['id'],
                performance_group=source['performance_group'],source_media_sha256=source['media_sha256'],
                media_member='Interface_number_1/Videos/'+Path(source['media_path']).name,
                annotations=[{'member':str(PurePosixPath('Interface_number_1/Annotations')/Path(a['path']).parent.name/Path(a['path']).name),
                    'sha256':a['sha256']} for a in source['annotations']],
                native_fps=float(Fraction(source['rate'])),reported_frames=source['reported_frames'],
                split='train_development',source_collection='metc',human_confirmed=False,training_approved=False))
    if len(selected)!=36:raise ValueError('Need twelve fresh recordings')
    acquisition=json.loads((repo/'data/training/pilot-expansion-v2/acquisition.json').read_text())
    source=next(r for r in acquisition['sources'] if r['id']=='metc')
    record={'dataset_id':'qwen8b-train-additions-v3','selection':'Twelve fresh recording clocks, fixed sha256(argus-train-v3|group) ranking, three named actions per recording; longest central consensus interiors with 0.5 second margins.',
        'parent_manifest_sha256':sha(repo/'outputs/datasets/qwen8b-reviewed-v2/manifest.json'),
        'eligible_recordings':len(pool),'selected':selected,'excluded_performance_groups':sorted(excluded),
        'source':{k:source[k] for k in ['archive','bytes','md5','archive_sha256','license','record']},
        'reserved_test_accessed':False,'validation_changes':False,'status':'unapproved_review_candidates'}
    if output.exists():raise ValueError('Preserve prior selection')
    output.parent.mkdir(parents=True,exist_ok=True);write(output,record)
    print('SELECTED',len(selected),'from',len(pool),'fresh recordings')


def prepare(selection_path,output,selected_source_dir=None):
    import av
    from PIL import Image,ImageDraw,ImageOps
    selection=json.loads(selection_path.read_text());source=selection['source']
    if output.exists():raise ValueError('Preserve existing draft')
    output.mkdir(parents=True);sources=output.parent/'qwen8b-train-v3-sources';sources.mkdir(exist_ok=True)
    archive=sources/source['archive']
    if not archive.exists() and selected_source_dir is None:
        partial=archive.with_suffix('.zip.part')
        if partial.exists():raise ValueError('Inspect incomplete source transfer')
        url='https://zenodo.org/records/'+source['record']+'/files/'+source['archive']+'?download=1'
        print('DOWNLOADING_PINNED_SOURCE',url,flush=True);size=0
        with urllib.request.urlopen(url,timeout=120) as response,partial.open('xb') as handle:
            for block in iter(lambda:response.read(1048576),b''):
                handle.write(block);size+=len(block)
                if size>source['bytes']:raise ValueError('Source exceeds expected size')
        if size!=source['bytes'] or sha(partial)!=source['archive_sha256'] or sha(partial,'md5')!=source['md5']:
            raise ValueError('Publisher archive checksum differs')
        partial.rename(archive)
    native=selected_source_dir if selected_source_dir is not None else sources/'selected';native.mkdir(exist_ok=True)
    if selected_source_dir is None:
      if archive.stat().st_size!=source['bytes'] or sha(archive)!=source['archive_sha256']:raise ValueError('Cached archive changed')
      with zipfile.ZipFile(archive) as bundle:
        if len(bundle.namelist())!=len(set(bundle.namelist())):raise ValueError('Duplicate archive entries')
        wanted={r['media_member'] for r in selection['selected']}|{a['member'] for r in selection['selected'] for a in r['annotations']}
        for member in wanted:
            path=PurePosixPath(member);info=bundle.getinfo(member)
            if path.is_absolute() or '..' in path.parts or stat.S_ISLNK(info.external_attr>>16):raise ValueError('Unsafe archive member')
            target=native/member
            if not target.exists():
                target.parent.mkdir(parents=True,exist_ok=True)
                with bundle.open(info) as incoming,target.open('xb') as outgoing:
                    for block in iter(lambda:incoming.read(1048576),b''):outgoing.write(block)
    proof=json.loads((native/'member-proof.json').read_text()) if selected_source_dir is not None else None
    rows=[];strips=[];cached=None;cache={}
    for candidate in selection['selected']:
        media=native/candidate['media_member']
        if cached!=media:
            if sha(media)!=candidate['source_media_sha256']:raise ValueError('Selected media changed')
            for annotation in candidate['annotations']:
                if sha(native/annotation['member'])!=annotation['sha256']:raise ValueError('Annotation changed')
            related=[r for r in selection['selected'] if r['media_member']==candidate['media_member']]
            wanted={i for r in related for i in range(r['start_frame'],r['end_frame'])};cache={}
            with av.open(media) as video:
                for index,frame in enumerate(video.decode(video=0)):
                    if index in wanted:cache[index]=(frame.to_image(),float(frame.pts*frame.time_base))
            if index+1!=candidate['reported_frames'] or set(cache)!=wanted:raise ValueError('Native decoding count changed')
            cached=media
        start,end=candidate['start_frame'],candidate['end_frame'];count=end-start
        indices=[i*(count-1)//15 for i in range(16)]
        if len(set(indices))!=16:raise ValueError('Too few distinct frames')
        frames=[]
        for index in indices:
            image,seconds=cache[start+index]
            scale=min(576/image.width,320/image.height)
            fitted=image.resize((round(image.width*scale),round(image.height*scale)),Image.Resampling.BILINEAR)
            prepared=Image.new('RGB',(576,320),'black');prepared.paste(fitted,((576-fitted.width)//2,(320-fitted.height)//2))
            name=f"frames/train_development/{candidate['id']}/{index:05d}.png";path=output/name;path.parent.mkdir(parents=True,exist_ok=True);prepared.save(path)
            frames.append({'path':name,'native_index':index,'source_frame_index':start+index,'seconds':seconds-cache[start][1],
                'source_rgb_sha256':hashlib.sha256(image.tobytes()).hexdigest(),'rgb_sha256':hashlib.sha256(prepared.tobytes()).hexdigest()})
        review_indices=[start+i*(count-1)//4 for i in range(5)]
        strip=Image.new('RGB',(1600,288),'#111827');draw=ImageDraw.Draw(strip)
        draw.text((6,4),candidate['id']+' proposed '+candidate['action']+' | TRAINING ONLY',fill='white')
        draw.text((6,20),candidate['source_id']+f' | native [{start},{end})',fill='white')
        for j,index in enumerate(review_indices):
            image=cache[index][0];view=ImageOps.contain(image,(320,240),Image.Resampling.BILINEAR)
            strip.paste(view,(320*j+(320-view.width)//2,44+(240-view.height)//2))
        strips.append(strip);(output/'review').mkdir(exist_ok=True);strip.save(output/'review'/(candidate['id']+'.jpg'),quality=96)
        row=dict(candidate,frames=frames,native_indices=indices,native_frame_count=count,source_start_frame=start,source_end_frame=end,
            review_frame_indices=review_indices,native_frame_audit=[{'source_frame_index':i,'source_pts_seconds':cache[i][1],
            'rgb_sha256':hashlib.sha256(cache[i][0].tobytes()).hexdigest()} for i in range(start,end)],
            target_provenance='Publisher action/washing consensus candidate; direct visual review pending.',license='CC-BY-4.0')
        rows.append(row);print('PREPARED_REVIEW',row['id'],flush=True)
    for first in range(0,len(strips),3):
        sheet=Image.new('RGB',(1600,864),'#111827')
        for j,strip in enumerate(strips[first:first+3]):sheet.paste(strip,(0,j*288))
        sheet.save(output/'review'/f'page-{first//3+1:02d}.jpg',quality=96)
    write(output/'dataset.json',dict(selection,selected=rows,selection_sha256=sha(selection_path),builder_sha256=sha(Path(__file__)),
        decoder={'av':av.__version__},source_member_proof=proof,status='prepared_visual_review_pending'))
    write(output/'manifest.json',{'files_sha256':{p.relative_to(output).as_posix():sha(p) for p in sorted(output.rglob('*')) if p.is_file()}})
    archive=output.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(output.rglob('*')):
            if path.is_file():bundle.write(path,output.name+'/'+path.relative_to(output).as_posix())
        if bundle.testzip() is not None:raise ValueError('Review ZIP CRC failed')
    ready={'archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size,'manifest_sha256':sha(output/'manifest.json')}
    write(output.parent/'qwen8b-train-v3-review-ready.json',ready)
    print('TRAIN_V3_REVIEW_READY',json.dumps(ready),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['select','prepare'])
    parser.add_argument('--repo',type=Path);parser.add_argument('--selection',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--selected-source-dir',type=Path);args=parser.parse_args()
    if args.command=='select':select(args.repo,args.output)
    else:prepare(args.selection,args.output,args.selected_source_dir)
