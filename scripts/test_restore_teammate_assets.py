"""Handoff restoration checks without downloaded assets or third-party packages."""
import hashlib
from pathlib import Path
import tempfile
import unittest
import zipfile

from restore_teammate_assets import destination, digest, restore


class RestoreTests(unittest.TestCase):
    def bundle(self, folder):
        archive = folder / 'bundle.zip'
        content = {'outputs/example/data.json': b'{"example": true}\n',
                   'outputs/example/model.bin': b'example model bytes'}
        with zipfile.ZipFile(archive, 'x') as bundle:
            for name, data in content.items():
                bundle.writestr(name, data)
        manifest = {'archive_bytes': archive.stat().st_size, 'archive_sha256': digest(archive),
                    'files': [{'path': name, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
                              for name, data in content.items()]}
        return archive, manifest

    def test_clean_restore_and_matching_second_restore(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            archive, manifest = self.bundle(folder)
            root = folder / 'checkout'
            self.assertEqual(restore(archive, manifest, root)['restored_files'], 2)
            result = restore(archive, manifest, root)
            self.assertEqual(result['existing_matching_files'], 2)
            self.assertEqual(result['restored_files'], 0)

    def test_check_only_does_not_write(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            archive, manifest = self.bundle(folder)
            root = folder / 'checkout'
            self.assertEqual(restore(archive, manifest, root, check_only=True)['verified_files'], 2)
            self.assertFalse(root.exists())

    def test_conflict_prevents_all_writes(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            archive, manifest = self.bundle(folder)
            root = folder / 'checkout'
            conflict = root / 'outputs/example/model.bin'
            conflict.parent.mkdir(parents=True)
            conflict.write_bytes(b'local work')
            with self.assertRaisesRegex(ValueError, 'Preserve conflicting'):
                restore(archive, manifest, root)
            self.assertEqual(conflict.read_bytes(), b'local work')
            self.assertFalse((root / 'outputs/example/data.json').exists())

    def test_corrupt_archive_and_wrong_member_hash_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            archive, manifest = self.bundle(folder)
            manifest['files'][0]['sha256'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'Member checksum'):
                restore(archive, manifest, folder / 'checkout')
            archive.write_bytes(archive.read_bytes() + b'corruption')
            with self.assertRaisesRegex(ValueError, 'Archive size or SHA-256'):
                restore(archive, manifest, folder / 'checkout')

    def test_paths_cannot_escape_outputs_or_follow_escaping_symlink(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'checkout'
            root.mkdir()
            for name in ['../outside', '/outputs/file', 'docs/file', 'outputs/../outside',
                         'outputs//file', 'outputs\\file']:
                with self.assertRaises(ValueError):
                    destination(root, name)
            (root / 'outputs').symlink_to(Path(temp), target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'escapes checkout'):
                destination(root, 'outputs/file')


if __name__ == '__main__':
    unittest.main()
