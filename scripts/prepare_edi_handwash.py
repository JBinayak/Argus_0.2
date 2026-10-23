#!/usr/bin/env python3
"""Prepare a bounded, unapproved visual-review draft from licensed EDI/RSU data."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import zipfile

from acquire_edi_handwash import SOURCES, digest, write

CODE_MAP={1:'rub_palms',2:'rub_dorsum',3:'rub_interlaced_palms',
          4:'rub_finger_backs',5:'rub_thumb',6:'rub_fingertips'}
CAPS={'train_development':12,'validation_development':4}


def agreed_codes(annotations, split):
    if split not in CAPS: raise ValueError('Unexpected role')
    if not annotations or (split=='validation_development' and len(annotations)<2):
        raise ValueError('Validation requires at least two annotators')
    lengths={len(a['labels']) for a in annotations}
    if len(lengths)!=1: raise ValueError('Annotation lengths disagree')
    result=[]
    for labels in zip(*(a['labels'] for a in annotations)):
        codes=[r['code'] for r in labels]
        washing=[r['is_washing'] for r in labels]
        valid=all(type(c) is int and c in CODE_MAP for c in codes)
        result.append(codes[0] if valid and len(set(codes))==1 and all(w is True or type(w) is int and w==1 for w in washing) else None)
    return result


def interiors(codes, rate):
    """Use native frame indices, trimming half a second from each consensus run."""
    margin=math.ceil(rate/2); minimum=max(16,math.ceil(rate)); maximum=math.ceil(2*rate)
    rows=[]; start=0
    for end in range(1,len(codes)+1):
        if end<len(codes) and codes[end]==codes[start]: continue
        code=codes[start]; left=start+margin; right=end-margin
        if code is not None and right-left>=minimum:
            size=min(maximum,right-left); first=left+(right-left-size)//2
            rows.append(dict(code=code,action=CODE_MAP[code],start_frame=first,
                             end_frame=first+size,consensus_run=[start,end],boundary_margin_frames=margin))
        start=end
    return rows


def draft(root):
    rows=json.loads((root/'inventory.json').read_text())
    roles=json.loads((root/'collection-roles.json').read_text())
    assert roles['collection_roles_locked'] and not roles['training_approved']
    if roles['sources']!=SOURCES: raise ValueError('Frozen source collection roles changed')
    source_roles={s['id']:s['split'] for s in roles['sources']}
    candidates=[]; rejected=[]; seen_media=set(); seen_groups=set()
    # The first canonical filename for a recording clock is retained; alternate
    # edits/views inherit the group and cannot inflate independent episode counts.
    for row in sorted(rows,key=lambda r:r['id']):
        if row['split']!=source_roles[row['collection']]: raise ValueError('Role changed')
        if row['media_sha256'] in seen_media or row['performance_group'] in seen_groups:
            rejected.append(dict(id=row['id'],reason='duplicate media or recording clock')); continue
        seen_media.add(row['media_sha256']); seen_groups.add(row['performance_group'])
        try:
            annotations=[json.loads(Path(a['path']).read_text()) for a in row['annotations']]
            codes=agreed_codes(annotations,row['split'])
            if len(codes)!=row['reported_frames']: raise ValueError('Labels differ from reported video frame count')
            runs=interiors(codes,Fraction(row['rate']))
            for code in CODE_MAP:
                eligible=[r for r in runs if r['code']==code]
                if eligible:
                    run=max(eligible,key=lambda r:(r['end_frame']-r['start_frame'],-r['start_frame']))
                    candidates.append(dict(row,**run,annotator_count=len(annotations)))
        except (ValueError,KeyError,TypeError) as e:
            rejected.append(dict(id=row['id'],reason=str(e)))
    selected=[]
    for split,cap in CAPS.items():
        for action in CODE_MAP.values():
            pool=[r for r in candidates if r['split']==split and r['action']==action]
            pool.sort(key=lambda r:hashlib.sha256(('edi-expansion-v1|'+r['id']+'|'+action).encode()).hexdigest())
            selected.extend(pool[:cap])
    for index,row in enumerate(selected,1): row['clip_id']='edi-'+str(index).zfill(3)
    report={'dataset_id':'edi-handwash-expansion-v1','status':'draft_visual_review_required',
            'training_approved':False,'reserved_test_accessed':False,'label_mapping':CODE_MAP,
            'selection':'Unanimous code 1–6 and washing status; half-second margins; central 1–2 seconds; one clip/action/recording; fixed hash-ranked class caps.',
            'caps_per_class':CAPS,'source_roles':source_roles,'participant_identity_verified':False,
            'unmapped_codes':[0,7],'candidates':len(candidates),'selected':selected,'rejected':rejected}
    return report


def prepare(root, output):
    import av
    from PIL import Image, ImageDraw, ImageOps
    if output.exists(): raise ValueError('Use a fresh draft output directory')
    output.mkdir(parents=True)
    report=draft(root); write(output/'draft.json',report)
    report['selected'].sort(key=lambda r:(r['collection'],r['id'],r['code']))
    tiles=[]; frames_checked=0; cached_path=None; cache={}
    for row in report['selected']:
        if cached_path!=row['media_path']:
            cached_path=row['media_path']; cache={}
            wanted=set()
            for r in report['selected']:
                if r['media_path']==cached_path: wanted.update(range(r['start_frame'],r['end_frame']))
            actual_frames=0
            with av.open(cached_path) as source:
                for i,frame in enumerate(source.decode(video=0)):
                    actual_frames+=1
                    if i in wanted:
                        if frame.pts is None: raise ValueError('Source presentation timestamp missing')
                        cache[i]=(frame.to_image(),frame.pts,frame.time_base)
            if actual_frames!=row['reported_frames'] or set(cache)!=wanted:
                raise ValueError('Decoded source frame count differs from source labels')
        folder=output/'clips'/row['split']; folder.mkdir(parents=True,exist_ok=True)
        path=folder/(row['clip_id']+'.mp4')
        start,end=row['start_frame'],row['end_frame']; count=end-start
        review_indices=sorted({start+i*(count-1)//4 for i in range(5)})
        native=[]; previews=[]; pts=[]
        with av.open(str(path),'w') as target:
            rate=Fraction(row['rate'])
            out=target.add_stream('libx264rgb',rate=rate); out.width=row['resolution'][0]; out.height=row['resolution'][1]
            out.pix_fmt='rgb24'; out.options={'crf':'0','preset':'veryfast'}
            first_pts=cache[start][1]
            for i in range(start,end):
                image,source_pts,time_base=cache[i]
                rgb=image.tobytes(); native.append(digest_bytes(rgb))
                pts.append(float(source_pts*time_base))
                encoded=av.VideoFrame.from_image(image)
                encoded.pts=source_pts-first_pts; encoded.time_base=time_base
                for packet in out.encode(encoded): target.mux(packet)
                if i in review_indices:
                    tile=ImageOps.contain(image,(256,192),Image.Resampling.BILINEAR)
                    canvas=Image.new('RGB',(256,192),(0,0,0));canvas.paste(tile,((256-tile.width)//2,(192-tile.height)//2))
                    previews.append(canvas)
            for packet in out.encode(): target.mux(packet)
        if len(native)!=count:
            raise ValueError('Decoded frame count differs from source labels')
        decoded=[]
        with av.open(str(path)) as prepared:
            for frame in prepared.decode(video=0): decoded.append(digest_bytes(frame.to_image().tobytes()))
        assert decoded==native,'Lossless draft decode differs'
        frames_checked+=count
        row['prepared_path']=str(path.relative_to(output)); row['prepared_sha256']=digest(path)
        row['frame_count']=count; row['native_rgb_sha256']=native
        row['source_pts_seconds']=pts; row['review_frame_indices']=review_indices
        row['review_page']=len(tiles)//4+1; row['review_row']=len(tiles)%4+1
        row['training_approved']=False
        strip=Image.new('RGB',(1280,224),'#111827'); draw=ImageDraw.Draw(strip)
        draw.text((8,4),row['clip_id']+' | '+row['split']+' | '+row['action']+' | '+str(row['annotator_count'])+' annotators',fill='white')
        draw.text((8,18),row['id']+' | frames '+str(start)+'-'+str(end),fill='white')
        for j,tile in enumerate(previews): strip.paste(tile,(256*j,32))
        tiles.append(strip)
        print('PREPARED',row['clip_id'],row['action'],row['split'],flush=True)
    review=output/'review'; review.mkdir()
    for i in range(0,len(tiles),4):
        page=Image.new('RGB',(1280,896),'#111827')
        for j,tile in enumerate(tiles[i:i+4]): page.paste(tile,(0,224*j))
        page.save(review/('page-'+str(i//4+1).zfill(2)+'.jpg'),quality=94)
    # Unlabeled context frames let the reviewer screen non-rubbing actions without
    # converting publisher code 0 into an Argus action or visibility target.
    context=output/'context'; context.mkdir()
    context_rows=[]
    source_rows=json.loads((root/'inventory.json').read_text())
    for row in [r for r in source_rows if r['collection']=='pskus'][:6]:
        total=row['reported_frames']; wanted=[i*(total-1)//11 for i in range(12)]; pictures=[]
        with av.open(row['media_path']) as source:
            for i,f in enumerate(source.decode(video=0)):
                if i not in wanted: continue
                tile=ImageOps.contain(f.to_image(),(320,240),Image.Resampling.BILINEAR)
                canvas=Image.new('RGB',(320,262),'black');canvas.paste(tile,(0,22));ImageDraw.Draw(canvas).text((4,3),'frame '+str(i),fill='white');pictures.append(canvas)
        page=Image.new('RGB',(1280,786),'#111827')
        for i,tile in enumerate(pictures): page.paste(tile,((i%4)*320,(i//4)*262))
        name='context-'+str(len(context_rows)+1).zfill(2)+'.jpg'; page.save(context/name,quality=94)
        context_rows.append(dict(source_id=row['id'],page=name,frame_indices=wanted,training_approved=False))
    report['decoded_prepared_frames']=frames_checked
    report['counts']={s:dict(Counter(r['action'] for r in report['selected'] if r['split']==s)) for s in CAPS}
    report['performance_counts']={s:len({r['performance_group'] for r in report['selected'] if r['split']==s}) for s in CAPS}
    write(output/'draft.json',report); write(output/'context-index.json',context_rows)
    bundle=root.parent.parent/'outputs/edi-handwash-v1-review.zip'
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(output.rglob('*')):
            if p.is_file() and p.suffix!='.mp4': z.write(p,'edi-handwash-v1-review/'+str(p.relative_to(output)))
    bundle.with_suffix('.zip.sha256').write_text(digest(bundle)+'  '+bundle.name+'\n')
    print('REVIEW_READY',bundle,digest(bundle),report['counts'],report['performance_counts'],flush=True)


def digest_bytes(data): return hashlib.sha256(data).hexdigest()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); prepare(args.root.resolve(),args.output.resolve())
