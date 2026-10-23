"""Reject transfer corruption and unexpected files before examining a result."""
from pathlib import Path
import tempfile
import unittest
from qwen8b_common import sha256, write_json
from verify_qwen8b_result import verify_manifest


class ResultManifestTests(unittest.TestCase):
    def test_valid_then_corrupt_or_extra_file(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp); item = folder/'selection.json'; item.write_text('{}\n')
            write_json(folder/'result-manifest.json', {'files_sha256': {'selection.json': sha256(item)}})
            self.assertEqual(verify_manifest(folder)['files_verified'], 1)
            item.write_text('{"changed": true}\n')
            with self.assertRaises(ValueError): verify_manifest(folder)
            item.write_text('{}\n'); (folder/'unexpected').write_text('extra')
            with self.assertRaises(ValueError): verify_manifest(folder)

    def test_rejects_missing_and_unsafe_files(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in ['missing', '../outside']:
                write_json(folder/'result-manifest.json', {'files_sha256': {name: '0'*64}})
                with self.assertRaises(ValueError): verify_manifest(folder)


if __name__ == '__main__':
    unittest.main()
