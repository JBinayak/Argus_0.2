#!/usr/bin/env python3
"""Verify a prepared data bundle without originals, model weights or network access."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def verify(folder, decode=True):
    manifest = json.loads((folder/'bundle-manifest.json').read_text())
    for name, sha in manifest['files_sha256'].items():
        path = (folder/name).resolve()
        if not path.is_relative_to(folder.resolve()) or sha256(path) != sha:
            raise ValueError('Bundle file missing or changed: '+name)
    dataset = json.loads((folder/'dataset.json').read_text())
    expected_splits = {'train_development','validation_development'} if manifest['kind']=='trainval' else {'test_reserved'}
    groups = {g['id']:g['split'] for g in dataset['groups']}
    total = 0
    for row in dataset['segments']:
        if (row['split'] not in expected_splits or groups[row['performance_group']] != row['split']
                or row['training_approved'] != (row['split']=='train_development')):
            raise ValueError('Incorrect split or training flag')
        if row['side_loss_enabled'] or row['side_target'] is not None:
            raise ValueError('Side targets are not approved')
        if not decode:
            continue
        import av
        audit = json.loads((folder/row['frame_audit_path']).read_text())
        rate = Fraction(row['fps'])
        with av.open(str(folder/row['media_path'])) as media:
            if len(media.streams) != 1 or len(media.streams.video) != 1:
                raise ValueError('Unexpected stream')
            s = media.streams.video[0]
            if [s.width,s.height] != row['native_resolution'] or s.average_rate != rate:
                raise ValueError('Native size/cadence differs')
            count = 0
            for i, frame in enumerate(media.decode(video=0)):
                if i >= len(audit) or frame.pts*frame.time_base != Fraction(i,rate):
                    raise ValueError('Frame count/timing differs')
                if hashlib.sha256(frame.to_image().tobytes()).hexdigest() != audit[i]['rgb_sha256']:
                    raise ValueError('Decoded RGB differs: '+row['id'])
                count += 1
            if count != len(audit) or count != row['frame_count']:
                raise ValueError('Incomplete video')
            total += count
    return {'verified':True,'kind':manifest['kind'],'clips':len(dataset['segments']),
            'decoded_frames':total if decode else None,'decode_skipped':not decode}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',nargs='?',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--hashes-only',action='store_true')
    args = parser.parse_args()
    print(json.dumps(verify(args.folder,not args.hashes_only),indent=2))
