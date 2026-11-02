#!/usr/bin/env python3
"""Verify and restore the private-release handoff bundle into a checkout."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def destination(root, name):
    relative = PurePosixPath(name)
    if (relative.is_absolute() or '..' in relative.parts or '\\' in name
            or not relative.parts or relative.parts[0] != 'outputs'
            or relative.as_posix() != name):
        raise ValueError('Invalid handoff path: ' + name)
    target = root.joinpath(*relative.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError('Handoff path escapes checkout: ' + name)
    return target


def restore(archive, manifest, root, check_only=False):
    if archive.stat().st_size != manifest['archive_bytes'] or digest(archive) != manifest['archive_sha256']:
        raise ValueError('Archive size or SHA-256 differs from the committed manifest')
    expected = {row['path']: row for row in manifest['files']}
    if len(expected) != len(manifest['files']):
        raise ValueError('Duplicate manifest paths')
    existing = 0
    with zipfile.ZipFile(archive) as bundle:
        entries = bundle.infolist()
        if len(entries) != len(expected) or {entry.filename for entry in entries} != set(expected):
            raise ValueError('Archive inventory differs from the committed manifest')
        # Check every archive member and existing destination before writing anything.
        for entry in entries:
            row = expected[entry.filename]
            target = destination(root, entry.filename)
            if stat.S_ISLNK(entry.external_attr >> 16) or entry.is_dir():
                raise ValueError('Unexpected archive entry: ' + entry.filename)
            with bundle.open(entry) as source:
                checksum = hashlib.sha256()
                for block in iter(lambda: source.read(1024 * 1024), b''):
                    checksum.update(block)
            if entry.file_size != row['bytes'] or checksum.hexdigest() != row['sha256']:
                raise ValueError('Member checksum differs: ' + entry.filename)
            if target.exists():
                if not target.is_file() or target.stat().st_size != row['bytes'] or digest(target) != row['sha256']:
                    raise ValueError('Preserve conflicting local file: ' + str(target))
                existing += 1
        if not check_only:
            for entry in entries:
                target = destination(root, entry.filename)
                if target.exists():
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(entry) as source, target.open('xb') as output:
                    shutil.copyfileobj(source, output)
    return {'verified_files': len(expected), 'existing_matching_files': existing,
            'restored_files': 0 if check_only else len(expected) - existing,
            'check_only': check_only}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/handoff/current-assets.json')
    parser.add_argument('--root', type=Path, default=ROOT, help='Destination checkout; defaults to this script\'s checkout')
    parser.add_argument('--check-only', action='store_true', help='Verify without creating any files')
    args = parser.parse_args()
    try:
        result = restore(args.archive, json.loads(args.manifest.read_text()), args.root, args.check_only)
    except (ValueError, OSError, zipfile.BadZipFile) as error:
        parser.exit(1, str(error) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
