#!/usr/bin/env python3
"""Acquire/inventory and prepare unapproved candidates for expansion-v2 review."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from acquire_edi_handwash import digest, inventory, safe_members, write
from prepare_edi_handwash import agreed_codes, interiors
from qwen8b_common import child


ROOT = Path(__file__).resolve().parents[1]
META = ROOT/'data/training/pilot-expansion-v2'
RAW = ROOT/'data/raw/edi-handwash-v2'
REVIEW = ROOT/'outputs/experiments/expansion-v2-review'


def inventory_archives():
    plan = json.loads((META/'plan.json').read_text())
    rows = []; acquisitions = []
    for source in plan['sources']:
        folder = RAW/source['id']; archive = folder/source['archive']
        if archive.stat().st_size != source['bytes'] or digest(archive, 'md5') != source['md5']:
            raise ValueError('Source archive differs: '+str(archive))
        with zipfile.ZipFile(archive) as z:
            safe_members(z)
            if z.testzip() is not None: raise ValueError('Corrupt source ZIP')
            (folder/'raw').mkdir(exist_ok=True)
            # Never overwrite an already-extracted source file.
            for info in z.infolist():
                target = child(folder/'raw', info.filename)
                if not target.exists(): z.extract(info, folder/'raw')
        rows.extend(inventory(source, folder))
        acquisitions.append(dict(source, archive_sha256=digest(archive),
                                 metadata_sha256=digest(ROOT/'data/sources/edi-handwash-v2'/(source['record']+'-record.json'))))
        print('INVENTORIED', source['id'], len([r for r in rows if r['collection']==source['id']]), flush=True)
    write(META/'inventory.json', rows)
    write(META/'acquisition.json', {'sources': acquisitions, 'videos': len(rows), 'reserved_test_accessed': False})


def candidates():
    rows = json.loads((META/'inventory.json').read_text())
    plan = json.loads((META/'plan.json').read_text())
    old = json.loads((ROOT/'data/training/pilot-expansion-v1/inventory.json').read_text())
    old_groups = {r['performance_group'] for r in old}
    old_media = {r['media_sha256'] for r in old}
    seen_groups = set(); seen_media = set(); pool = []; excluded = []
    for row in sorted(rows, key=lambda r:r['id']):
        if (row['performance_group'] in old_groups or row['media_sha256'] in old_media
                or row['performance_group'] in seen_groups or row['media_sha256'] in seen_media):
            excluded.append({'id': row['id'], 'reason': 'Existing or duplicate recording/media'}); continue
        seen_groups.add(row['performance_group']); seen_media.add(row['media_sha256'])
        try:
            annotations = [json.loads(Path(a['path']).read_text()) for a in row['annotations']]
            codes = agreed_codes(annotations, row['split'])
            if len(codes)!=row['reported_frames']: raise ValueError('Annotation/frame mismatch')
            runs = interiors(codes, Fraction(row['rate']))
            for action in sorted({r['action'] for r in runs}):
                run = max((r for r in runs if r['action']==action), key=lambda r:(r['end_frame']-r['start_frame'], -r['start_frame']))
                pool.append(dict(row, **run, annotator_count=len(annotations)))
        except (ValueError, KeyError, TypeError) as exc:
            excluded.append({'id': row['id'], 'reason': str(exc)})
    selected = []
    for split, cap in [('train_development',16), ('validation_development',8)]:
        for action in sorted({r['action'] for r in pool}):
            eligible = [r for r in pool if r['split']==split and r['action']==action]
            eligible.sort(key=lambda r: hashlib.sha256(('expansion-v2|'+r['id']+'|'+action).encode()).hexdigest())
            selected.extend(eligible[:cap])
    for i, row in enumerate(selected, 1):
        row['clip_id'] = f'x2-{i:03d}'
        row['training_approved'] = False
    report = {'dataset_id': plan['dataset_id'], 'status': 'unapproved_candidates',
              'plan_sha256': digest(META/'plan.json'), 'selected': selected,
              'excluded_sources': excluded, 'reserved_test_accessed': False,
              'candidate_pool_counts': {s:dict(Counter(r['action'] for r in pool if r['split']==s)) for s in ['train_development','validation_development']}}
    write(META/'candidates.json', report)
    print('CANDIDATES', len(selected), report['candidate_pool_counts'], flush=True)
    return report


def previews():
    import av
    from PIL import Image, ImageDraw, ImageOps
    report = json.loads((META/'candidates.json').read_text())
    target = REVIEW/'rubbing'; target.mkdir(parents=True, exist_ok=True)
    pages = []; cached_path = None; cache = {}
    report['selected'].sort(key=lambda r:(r['collection'],r['id'],r['code']))
    for row in report['selected']:
        start, end = row['start_frame'], row['end_frame']
        wanted = [start+i*(end-start-1)//4 for i in range(5)]
        if row['media_path'] != cached_path:
            cached_path = row['media_path']; cache = {}
            related = [r for r in report['selected'] if r['media_path']==cached_path]
            all_wanted = {i for r in related for i in range(r['start_frame'],r['end_frame'])}
            preview_wanted = {r['start_frame']+i*(r['end_frame']-r['start_frame']-1)//4 for r in related for i in range(5)}
            with av.open(cached_path) as video:
                count = 0
                for i, frame in enumerate(video.decode(video=0)):
                    count += 1
                    if i in all_wanted:
                        im=frame.to_image()
                        cache[i]=(hashlib.sha256(im.tobytes()).hexdigest(),float(frame.pts*frame.time_base),im if i in preview_wanted else None)
            if count != row['reported_frames'] or set(cache)!=all_wanted: raise ValueError('Native decode mismatch')
        images = {i:cache[i][2] for i in wanted}
        native = [cache[i][0] for i in range(start,end)]
        pts = [cache[i][1] for i in range(start,end)]
        row['native_rgb_sha256'] = native; row['source_pts_seconds'] = pts
        row['review_frame_indices'] = wanted
        strip = Image.new('RGB',(1600,288),'#111827'); draw = ImageDraw.Draw(strip)
        draw.text((6,4),f"{row['clip_id']} | {row['split']} | proposed {row['action']} | {row['annotator_count']} annotators",fill='white')
        draw.text((6,19),row['id']+f' | native [{start},{end})',fill='white')
        for j, index in enumerate(wanted):
            im = ImageOps.contain(images[index],(320,240),Image.Resampling.BILINEAR)
            strip.paste(im,(320*j+(320-im.width)//2,44+(240-im.height)//2))
        strip.save(target/(row['clip_id']+'.jpg'),quality=96)
        row['review_page'] = len(pages)//4+1; row['review_row'] = len(pages)%4+1
        pages.append(strip)
        print('PREVIEW', row['clip_id'], row['action'], flush=True)
    for first in range(0,len(pages),4):
        sheet=Image.new('RGB',(1600,1152),'#111827')
        for i,im in enumerate(pages[first:first+4]): sheet.paste(im,(0,288*i))
        sheet.save(target/f'page-{first//4+1:02d}.jpg',quality=96)
    write(META/'review-draft.json',report)
    print('REVIEW_READY',len(pages),flush=True)


def manual_draft():
    import av
    from PIL import Image, ImageDraw, ImageOps
    rows = json.loads((META/'pskus-inventory.json').read_text())
    selected = []
    # Explicitly reviewed empty-sink tails, NOT an automatic mapping of source code 0.
    for i, row in enumerate(rows[:3], 1):
        selected.append(dict(row, clip_id=f'x2-hidden-{i:03d}', action='insufficient_visibility',
                             start_frame=row['reported_frames']-75, end_frame=row['reported_frames']-30,
                             target_provenance='direct_assistant_visual_reference; no publisher-code mapping',
                             reason='Empty basin; relevant hands have left the image.'))
    cdc = ROOT/'data/raw/cdc-fight-germs-v1/Handwashing-English.mp4'
    with av.open(str(cdc)) as v:
        s=v.streams.video[0]; rate=Fraction(s.average_rate)
        common={'id':'cdc-fight-germs-2016','collection':'cdc_fight_germs',
                'split':'validation_development','performance_group':'cdc-fight-germs-2016-all-scenes',
                'media_path':str(cdc),'media_sha256':digest(cdc),'rate':str(rate),
                'resolution':[s.width,s.height],'reported_frames':s.frames,'annotator_count':0,
                'annotations':[],'license':'CDC agency-materials reuse policy; selected government demonstration',
                'target_provenance':'direct_assistant_visual_reference; not WHO-compliance annotation'}
    for key,action,start,end,reason in [
        ('water','water_contact',104.05,105.15,'Hands visibly contact the running water during rinsing; no wet/rinse distinction is claimed.'),
        ('dry','dry_hands',106.85,108.10,'A paper towel visibly moves over and between both hands during drying.')]:
        selected.append(dict(common,clip_id=f'x2-cdc-{key}-001',action=action,
                             requested_start_seconds=start,requested_end_seconds=end,reason=reason))
    target=REVIEW/'manual';target.mkdir(parents=True,exist_ok=True)
    strips=[]; cached_path=None; cache={}
    for row in selected:
        if cached_path!=row['media_path']:
            cached_path=row['media_path'];cache={}
            related=[r for r in selected if r['media_path']==cached_path]
            with av.open(cached_path) as video:
                count=0
                for index,f in enumerate(video.decode(video=0)):
                    count+=1;t=float(f.pts*f.time_base)
                    use=any((r['requested_start_seconds']<=t<r['requested_end_seconds']) if 'requested_start_seconds' in r
                            else r['start_frame']<=index<r['end_frame'] for r in related)
                    if use:
                        image=f.to_image();cache[index]=(hashlib.sha256(image.tobytes()).hexdigest(),t,image)
            if count!=row['reported_frames']:raise ValueError('Full manual source count differs')
            for r in related:
                if 'requested_start_seconds' in r:
                    chosen=[i for i,(h,t,im) in cache.items() if r['requested_start_seconds']<=t<r['requested_end_seconds']]
                    r['start_frame'],r['end_frame']=min(chosen),max(chosen)+1
        start,end=row['start_frame'],row['end_frame'];wanted=[start+i*(end-start-1)//4 for i in range(5)]
        hashes=[cache[i][0] for i in range(start,end)];times=[cache[i][1] for i in range(start,end)]
        images={i:cache[i][2] for i in wanted}
        if len(hashes)!=end-start or len(images)!=5:raise ValueError('Manual native frame grid differs')
        row.update(native_rgb_sha256=hashes,source_pts_seconds=times,review_frame_indices=wanted,training_approved=False)
        strip=Image.new('RGB',(1600,288),'#111827');draw=ImageDraw.Draw(strip)
        draw.text((5,4),row['clip_id']+' | proposed '+row['action']+' | evaluation only',fill='white')
        draw.text((5,19),row['id']+f' | native [{start},{end})',fill='white')
        for j,i in enumerate(wanted):
            im=ImageOps.contain(images[i],(320,240),Image.Resampling.BILINEAR)
            strip.paste(im,(320*j+(320-im.width)//2,44+(240-im.height)//2))
        strip.save(target/(row['clip_id']+'.jpg'),quality=96);strips.append(strip)
    for first in range(0,len(strips),3):
        sheet=Image.new('RGB',(1600,864),'#111827')
        for i,im in enumerate(strips[first:first+3]):sheet.paste(im,(0,288*i))
        sheet.save(target/f'page-{first//3+1:02d}.jpg',quality=96)
    write(META/'manual-draft.json',{'status':'unapproved_direct_visual_candidates','selected':selected,
                                  'reserved_test_accessed':False})
    print('MANUAL_REVIEW_READY',len(selected),flush=True)


def math_ceil(value):
    import math
    return math.ceil(value)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('command',choices=['inventory','candidates','previews','manual-draft'])
    a=p.parse_args()
    {'inventory': inventory_archives, 'candidates': candidates, 'previews': previews, 'manual-draft':manual_draft}[a.command]()
