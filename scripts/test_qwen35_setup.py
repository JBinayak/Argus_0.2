"""Regression checks for the partial venv failure reported on Hopper."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class SetupRegressionTests(unittest.TestCase):
    def test_comparison_refuses_partial_environment_before_creating_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / '.venv-qwen35/bin/python'
            binary.parent.mkdir(parents=True)
            binary.symlink_to(sys.executable)
            result = subprocess.run(['bash', str(ROOT / 'scripts/hopper/run_qwen35_comparison.sh'), str(root)],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('setup is incomplete', result.stderr)
            self.assertFalse((root / 'outputs').exists())

    def test_actual_bootstrap_repairs_pipless_environment_offline(self):
        wheel_dir = os.environ.get('ARGUS_PIP_WHEEL_DIR')
        if not wheel_dir:
            self.skipTest('Optional offline pip wheel directory not provided')
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'partial-env'
            subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(target)], check=True)
            before = subprocess.run([str(target / 'bin/python'), '-m', 'pip', '--version'], capture_output=True)
            self.assertNotEqual(before.returncode, 0)
            env = dict(os.environ, PIP_NO_INDEX='1', PIP_FIND_LINKS=wheel_dir, PIP_DISABLE_PIP_VERSION_CHECK='1')
            # The failure leaves Python present but no pip; this is the real repair entry point.
            subprocess.run([sys.executable, str(ROOT / 'scripts/bootstrap_qwen35_env.py'), str(target)],
                           env=env, check=True, capture_output=True)
            after = subprocess.run([str(target / 'bin/python'), '-m', 'pip', '--version'],
                                   check=True, capture_output=True, text=True)
            self.assertIn(str(target), after.stdout)
            # Repeated repair succeeds without replacing/removing already installed packages.
            marker = target / 'preserve-existing-file.txt'
            marker.write_text('preserved')
            subprocess.run([sys.executable, str(ROOT / 'scripts/bootstrap_qwen35_env.py'), str(target)],
                           env=env, check=True, capture_output=True)
            self.assertEqual(marker.read_text(), 'preserved')


if __name__ == '__main__':
    unittest.main()
