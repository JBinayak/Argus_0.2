#!/usr/bin/env python3
"""Build the local/portable two-video review player without changing submissions."""
import argparse
import json
from pathlib import Path
import shutil
import zipfile
from pilot_adjudication import ROOT, SEED_PATH, digest, seed_document


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package',action='store_true')
    args=parser.parse_args()
    seed=seed_document()
    if SEED_PATH.exists() and json.loads(SEED_PATH.read_text()) != seed:
        raise ValueError('Seed inputs changed. Version the review rather than replacing its identity.')
    SEED_PATH.write_text(json.dumps(seed,indent=2)+'\n')
    destination=ROOT/'videos/review/pilot-adjudication-v1'
    destination.mkdir(parents=True,exist_ok=True)
    media=destination/'media';media.mkdir(exist_ok=True)
    for v in seed['videos']:
        path=destination/v['video_url']
        if not path.exists(): shutil.copyfile(ROOT/v['review_video_path'],path)
        if digest(path)!=v['review_video_sha256']: raise ValueError('Review copy differs')
    template=(ROOT/'scripts/templates/pilot_adjudication.html').read_text()
    (destination/'REVIEW.html').write_text(template.replace('__SEED_JSON__',json.dumps(seed,ensure_ascii=False).replace('<','\\u003c')))
    (destination/'START_HERE.txt').write_text('Open REVIEW.html in your browser. Keep media/ beside it.\n'
        'WHO uses its trim clock; Johns Hopkins uses its original-video clock.\n'
        'Review each in-scope interval, refine or split boundaries as needed, set visibility and receiving side, and confirm.\n'
        'Unknown side is allowed. Use Needs help when uncertain. Preserve the confirmed Johns Hopkins 28–29 s overlap.\n'
        'Resolve the ambiguous wetting-time question with a note. Download pilot-adjudication-review.json and return it in chat.\n'
        'Changes stay in browser storage; download a copy before closing. No data is sent remotely.\n'
        'This is development annotation review; training approval remains false.\n')
    if args.package:
        out=ROOT/'outputs/review/pilot-adjudication-v1.zip';out.parent.mkdir(parents=True,exist_ok=True)
        files={str(p.relative_to(destination)):digest(p) for p in sorted(destination.rglob('*')) if p.is_file() and p.name!='manifest.json'}
        (destination/'manifest.json').write_text(json.dumps({'files_sha256':files,'training_approved':False},indent=2)+'\n')
        with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(destination.rglob('*')):
                if p.is_file(): z.write(p,'pilot-adjudication-v1/'+str(p.relative_to(destination)))
        with zipfile.ZipFile(out) as z:
            if z.testzip(): raise ValueError('Review ZIP failed integrity check')
        out.with_suffix('.zip.sha256').write_text(digest(out)+'  '+out.name+'\n')
        print('Packaged '+str(out))
    print('Review page: '+str(destination/'REVIEW.html'))


if __name__=='__main__': main()
