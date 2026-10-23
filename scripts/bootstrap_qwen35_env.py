#!/usr/bin/env python3
"""Create or repair a pipless environment using the caller's existing pip."""
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys


def bootstrap(path):
    if tuple(int(part) for part in version('pip').split('.')[:2]) < (22, 3):
        raise RuntimeError('Existing pip 22.3 or newer is required for --python')
    path = Path(path).expanduser().resolve()
    if path == Path(sys.prefix).resolve():
        raise ValueError('Candidate environment must differ from the baseline environment')
    # No --clear: repair partial creation without discarding existing packages.
    subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(path)], check=True)
    subprocess.run([sys.executable, '-m', 'pip', '--python', str(path),
                    'install', 'pip>=22.3'], check=True)
    subprocess.run([str(path / 'bin/python'), '-m', 'pip', '--version'], check=True)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: bootstrap_qwen35_env.py ENVIRONMENT_DIRECTORY')
    bootstrap(sys.argv[1])
