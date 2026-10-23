#!/usr/bin/env python3
"""Package approved training/validation separately from reserved test inputs."""
import json
from pathlib import Path
import shutil
import zipfile
from pilot_adjudication import ROOT, digest
from prepare_text_clean_pilot import DATA, write_json
from verify_text_clean_bundle import verify as verify_bundle


def main():
    release = json.loads((DATA/'release.json').read_text())
    if not release['training_media_ready']:
        raise ValueError('Media release not approved')
    for name, sha in release['files_sha256'].items():
        if digest(DATA/name) != sha:
            raise ValueError('Release file changed')
    manifest = json.loads((DATA/'manifest.json').read_text())
    for name, sha in manifest['files_sha256'].items():
        if digest(DATA/name) != sha:
            raise ValueError('Dataset file changed after verification')
    dataset = json.loads((DATA/'dataset.json').read_text())
    review = json.loads((DATA/'media-approval.json').read_text())
    manifest_sha = digest(DATA/'manifest.json')
    if (not review['media_approved'] or review['dataset_manifest_sha256'] != manifest_sha
            or set(review['approved_clip_ids']) != {r['id'] for r in dataset['segments']}):
        raise ValueError('Visual approval does not cover these prepared clips')
    verification = json.loads((ROOT/'data/evaluations/pilot-text-clean-v1-verification.json').read_text())
    if (verification['verification'] != 'passed' or verification['manifest_sha256'] != manifest_sha
            or digest(ROOT/'data/evaluations/pilot-text-clean-v1-verification.json') != release['verification_sha256']):
        raise ValueError('Full media verification missing or stale')
    output = ROOT/'outputs/datasets'
    output.mkdir(parents=True,exist_ok=True)
    bundles = []
    for kind, splits in [('trainval',{'train_development','validation_development'}),('reserved-test',{'test_reserved'})]:
        name = 'pilot-text-clean-v1-'+kind
        folder = output/name
        archive = output/(name+'.zip')
        if folder.exists() or archive.exists():
            raise ValueError('Use a fresh bundle output')
        folder.mkdir()
        selected = []
        hashes = {}
        for row in dataset['segments']:
            if row['split'] not in splits:
                continue
            row = dict(row)
            for key, sha_key in [('media_path','media_sha256'),('frame_audit_path','frame_audit_sha256')]:
                source = ROOT/row[key]
                if digest(source) != row[sha_key]:
                    raise ValueError('Media/audit changed before packaging')
                target = folder/'media'/row['split']/source.name
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(source,target)
                row[key] = str(target.relative_to(folder))
                hashes[row[key]] = digest(target)
            selected.append(row)
        bundled = {'dataset_id':dataset['dataset_id'],'kind':kind,'model_input_policy':dataset['model_input_policy'],
                   'status':'media_reviewed_for_internal_supervised_development' if kind=='trainval' else 'reserved_evaluation_only',
                   'source_release_sha256':digest(DATA/'release.json'),
                   'groups':[g for g in dataset['groups'] if g['split'] in splits],
                   'segments':selected}
        write_json(folder/'dataset.json',bundled)
        for split in sorted(splits):
            (folder/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in selected if r['split']==split))
        shutil.copyfile(ROOT/'scripts/verify_text_clean_bundle.py',folder/'verify_text_clean_bundle.py')
        (folder/'README.txt').write_text(
            'Native-resolution/native-cadence lossless RGB clips, no audio. Python 3.9+ and PyAV are needed for full verification.\n'
            'Run: python3 verify_text_clean_bundle.py\n'
            'Checksums only (no PyAV required): python3 verify_text_clean_bundle.py --hashes-only\n'
            'Use only decoded pixels as inputs. Audit text, IDs, source times and procedure order are not features.\n'
            'Fit only train_development. validation_development is for development evaluation. Never fit or tune on test_reserved.\n'
            'Two training performances, one validation performance, one reserved test performance. Evaluation class coverage is incomplete.\n'
            'Assistant reviewed selected interiors; not human-confirmed boundaries, side/compliance supervision or deployment validation.\n')
        for path in folder.iterdir():
            if path.is_file():
                hashes[path.name] = digest(path)
        write_json(folder/'bundle-manifest.json',{'kind':kind,'files_sha256':hashes})
        sums = dict(hashes, **{'bundle-manifest.json':digest(folder/'bundle-manifest.json')})
        (folder/'SHA256SUMS').write_text(''.join(f'{sha}  {path}\n' for path,sha in sorted(sums.items())))
        result = verify_bundle(folder,decode=False)
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED) as package:
            for path in sorted(folder.rglob('*')):
                if path.is_file():
                    package.write(path,name+'/'+str(path.relative_to(folder)))
        with zipfile.ZipFile(archive) as package:
            if package.testzip() is not None:
                raise ValueError('ZIP integrity check failed')
            expected_files = {name+'/'+str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file()}
            if set(package.namelist()) != expected_files:
                raise ValueError('ZIP contents differ')
        archive_sha = digest(archive)
        archive.with_suffix('.zip.sha256').write_text(archive_sha+'  '+archive.name+'\n')
        bundles.append({'kind':kind,'path':str(archive.relative_to(ROOT)),'sha256':archive_sha,
                        'bytes':archive.stat().st_size,'clips':len(selected),
                        'frame_count':sum(r['frame_count'] for r in selected),'zip_integrity':'passed',
                        'bundle_hashes':result})
        # Only remove this run's staging copy, after checking the complete archive.
        shutil.rmtree(folder)
        print(f"Packaged {kind}: {len(selected)} clips",flush=True)
    write_json(DATA/'bundles.json',{'source_release_sha256':digest(DATA/'release.json'),'bundles':bundles})
    print(json.dumps(bundles,indent=2))


if __name__ == '__main__':
    main()
