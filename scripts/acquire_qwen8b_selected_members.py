#!/usr/bin/env python3
"""Retrieve selected ZIP members with SHA-256 validation, reusing a verified prefix when available."""
import argparse
import hashlib
import json
from pathlib import Path,PurePosixPath
import struct
import urllib.request
import zipfile
import zlib


def digest(data):return hashlib.sha256(data).hexdigest()


def plan(archive,selection_path,output):
    selection=json.loads(selection_path.read_text());source=selection['source']
    if digest(archive.read_bytes())!=source['archive_sha256']:raise ValueError('Local pinned archive differs')
    expected={r['media_member']:r['source_media_sha256'] for r in selection['selected']}
    expected.update({a['member']:a['sha256'] for r in selection['selected'] for a in r['annotations']})
    entries=[]
    with zipfile.ZipFile(archive) as bundle,archive.open('rb') as handle:
        for name,sha in expected.items():
            info=bundle.getinfo(name);handle.seek(info.header_offset);header=handle.read(30)
            if header[:4]!=b'PK\x03\x04':raise ValueError('Invalid local ZIP header')
            name_size,extra_size=struct.unpack_from('<HH',header,26)
            offset=info.header_offset+30+name_size+extra_size;handle.seek(offset);compressed=handle.read(info.compress_size)
            raw=bundle.read(name)
            if digest(raw)!=sha:raise ValueError('Source member differs from prior inventory')
            entries.append({'member':name,'offset':offset,'compressed_bytes':info.compress_size,'uncompressed_bytes':info.file_size,
                'compression':info.compress_type,'compressed_sha256':digest(compressed),'sha256':sha,'crc32':info.CRC})
    record={'source':source,'selection_sha256':digest(selection_path.read_bytes()),'members':sorted(entries,key=lambda r:r['offset'])}
    if output.exists():raise ValueError('Preserve existing range plan')
    output.write_text(json.dumps(record,indent=2)+'\n');print('RANGE_PLAN',len(entries),sum(r['compressed_bytes'] for r in entries))


def acquire(plan_path,output,prefix):
    record=json.loads(plan_path.read_text());source=record['source'];output.mkdir(exist_ok=True)
    proof=[]
    for item in record['members']:
        name=PurePosixPath(item['member']);target=output/name
        if name.is_absolute() or '..' in name.parts:raise ValueError('Unsafe member path')
        offset=item['offset'];size=item['compressed_bytes'];method='http_range'
        if target.exists():
            raw=target.read_bytes();method='existing_member'
        else:
            if prefix and prefix.exists() and prefix.stat().st_size>=offset+size:
                with prefix.open('rb') as handle:handle.seek(offset);compressed=handle.read(size)
                method='preserved_download_prefix'
            else:
                url='https://zenodo.org/records/'+source['record']+'/files/'+source['archive']+'?download=1'
                request=urllib.request.Request(url,headers={'Range':f'bytes={offset}-{offset+size-1}'})
                with urllib.request.urlopen(request,timeout=120) as response:
                    if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {offset}-{offset+size-1}/{source["bytes"]}':
                        raise ValueError('Server did not honor exact byte range')
                    compressed=response.read(size+1)
            if len(compressed)!=size or digest(compressed)!=item['compressed_sha256']:raise ValueError('Compressed bytes differ')
            raw=zlib.decompress(compressed,-15) if item['compression']==8 else compressed
            if item['compression'] not in [0,8]:raise ValueError('Unexpected ZIP compression')
            if digest(raw)!=item['sha256']:raise ValueError('Selected member checksum differs')
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as handle:handle.write(raw)
        if digest(raw)!=item['sha256'] or len(raw)!=item['uncompressed_bytes'] or zlib.crc32(raw)!=item['crc32']:
            raise ValueError('Selected member integrity failed')
        proof.append(dict(item,method=method));print('MEMBER_VERIFIED',item['member'],method,flush=True)
    (output/'member-proof.json').write_text(json.dumps({'range_plan_sha256':digest(plan_path.read_bytes()),'source':source,
        'selection_sha256':record['selection_sha256'],'members':proof,'full_remote_archive_downloaded':False},indent=2)+'\n')
    print('ALL_SELECTED_MEMBERS_VERIFIED',len(proof),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['plan','acquire']);p.add_argument('--archive',type=Path)
    p.add_argument('--selection',type=Path);p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--prefix',type=Path)
    a=p.parse_args()
    if a.command=='plan':plan(a.archive,a.selection,a.output)
    else:acquire(a.plan,a.output,a.prefix)
