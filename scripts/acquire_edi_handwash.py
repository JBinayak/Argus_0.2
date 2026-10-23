#!/usr/bin/env python3
"""Acquire two bounded, checksum-pinned public EDI/RSU data archives on Hopper."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import urllib.request
import zipfile

SOURCES = [
    dict(id='metc', record='5808789', archive='Interface_number_3.zip',
         bytes=461137453, md5='0932ff5e68d527a43a1bb925d3cf56ed',
         license='cc-by-4.0', split='train_development'),
    dict(id='pskus', record='4537209', archive='DataSet4.zip',
         bytes=112424959, md5='e6fd9a7890ba0ab59d47eab64ee0f151',
         license='cc-by-sa-4.0', split='validation_development'),
]


def digest(path, algorithm='sha256'):
    h=hashlib.new(algorithm)
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def safe_members(z):
    names=z.namelist()
    if len(names)!=len(set(names)): raise ValueError('Duplicate ZIP names')
    for info in z.infolist():
        p=PurePosixPath(info.filename)
        if p.is_absolute() or '..' in p.parts or '\\' in info.filename:
            raise ValueError('Unsafe archive path')
        if stat.S_ISLNK(info.external_attr >> 16): raise ValueError('Symlink in archive')
    if sum(i.file_size for i in z.infolist()) > 4_000_000_000:
        raise ValueError('Unexpected expanded size')
    return names


def download(source, folder):
    metadata_url='https://zenodo.org/api/records/'+source['record']
    with urllib.request.urlopen(metadata_url,timeout=60) as r: metadata=json.load(r)
    assert metadata['metadata']['license']['id']==source['license']
    file=next(f for f in metadata['files'] if f['key']==source['archive'])
    assert (file['size'],file['checksum'])==(source['bytes'],'md5:'+source['md5'])
    write(folder/'record.json',metadata)
    target=folder/source['archive']
    if not target.exists():
        url='https://zenodo.org/records/'+source['record']+'/files/'+source['archive']+'?download=1'
        partial=target.with_suffix('.zip.part')
        count=0
        with urllib.request.urlopen(url,timeout=120) as response, partial.open('wb') as f:
            while block:=response.read(1048576):
                f.write(block); count+=len(block)
                if count>source['bytes']: raise ValueError('Unexpected download size')
        assert count==source['bytes'] and digest(partial,'md5')==source['md5']
        partial.rename(target)
    assert target.stat().st_size==source['bytes'] and digest(target,'md5')==source['md5']
    extracted=folder/'raw'
    if not extracted.exists():
        with zipfile.ZipFile(target) as z:
            safe_members(z)
            assert z.testzip() is None
            z.extractall(extracted)
    return dict(source,archive_sha256=digest(target),metadata_sha256=digest(folder/'record.json'),
                archive_path=str(target),raw_path=str(extracted))


def inventory(source, folder):
    import av
    root=folder/'raw'
    annotations={}
    for p in sorted(root.rglob('*.json')):
        if '__MACOSX' not in p.parts: annotations.setdefault(p.stem,[]).append(p)
    rows=[]
    for p in sorted(root.rglob('*.mp4')):
        if '__MACOSX' in p.parts: continue
        with av.open(str(p)) as c:
            stream=c.streams.video[0]
            media=dict(resolution=[stream.width,stream.height],reported_frames=stream.frames,
                       rate=str(stream.average_rate),duration_seconds=float(stream.duration*stream.time_base) if stream.duration else None)
        anns=annotations.get(p.stem,[])
        annotation_rows=[]
        for a in anns:
            d=json.loads(a.read_text())
            labels=d.get('labels',[])
            annotation_rows.append(dict(path=str(a),sha256=digest(a),keys=list(d),
                                        frames=len(labels),first_labels=labels[:2]))
        match=re.match(r'\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}',p.stem)
        rows.append(dict(id=source['id']+'-'+p.stem,collection=source['id'],split=source['split'],
                         performance_group=source['id']+'-'+(match.group() if match else p.stem),
                         media_path=str(p),media_sha256=digest(p),media_bytes=p.stat().st_size,
                         annotations=annotation_rows,**media))
    return rows


def main(root):
    root.mkdir(parents=True,exist_ok=True)
    assert shutil.disk_usage(root).free>4_000_000_000,'Use Hopper, not the nearly full Mac disk'
    plan=root/'collection-roles.json'
    expected={'sources':SOURCES,'collection_roles_locked':True,'participant_identity_available':False,
              'policy':'Entire METC collection training-only, entire PSKUS collection development-validation-only; future archives inherit these roles. No participant-disjoint claim.',
              'existing_roles':{'who':'train_development','jhu':'train_development','safe_hands':'validation_development','paho':'test_reserved'},
              'source_code_0':'Unmapped; includes other/incorrect movements, not an Argus negative class.',
              'source_code_7':'Unmapped; faucet closure is outside the nine-class probe.',
              'training_approved':False,'reserved_test_accessed':False}
    if plan.exists(): assert json.loads(plan.read_text())==expected
    else: write(plan,expected)
    acquisitions=[]; rows=[]
    for source in SOURCES:
        folder=root/source['id']; folder.mkdir(exist_ok=True)
        acquisitions.append(download(source,folder))
        rows.extend(inventory(source,folder))
        print('ACQUIRED',source['id'],len([r for r in rows if r['collection']==source['id']]),flush=True)
    write(root/'acquisition.json',dict(acquired_utc=datetime.now(timezone.utc).isoformat(),sources=acquisitions,
                                     videos=len(rows),reserved_test_accessed=False,training_approved=False))
    write(root/'inventory.json',rows)
    preview=root.parent.parent/'outputs/edi-handwash-v1-inventory.zip'
    with zipfile.ZipFile(preview,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in ['acquisition.json','inventory.json','collection-roles.json']:
            z.write(root/name,'edi-handwash-v1-inventory/'+name)
        for source in SOURCES:
            z.write(root/source['id']/'record.json','edi-handwash-v1-inventory/'+source['id']+'-record.json')
            for p in sorted((root/source['id']/'raw').rglob('*.json')):
                if '__MACOSX' not in p.parts:
                    z.write(p,'edi-handwash-v1-inventory/annotations/'+source['id']+'/'+str(p.relative_to(root/source['id']/'raw')))
    preview.with_suffix('.zip.sha256').write_text(digest(preview)+'  '+preview.name+'\n')
    print('INVENTORY_READY',preview,digest(preview),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    main(parser.parse_args().root.resolve())
