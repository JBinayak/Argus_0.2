#!/usr/bin/env python3
"""Finish selective source acquisition, then export the training-only review draft."""
from pathlib import Path
import subprocess
import sys

root=Path(__file__).parent
sources=root.parent/'qwen8b-train-v3-sources'
subprocess.run([sys.executable,'-u',str(root/'acquire_members.py'),'acquire',
    '--plan',str(root/'range-plan.json'),'--output',str(sources/'selected-range'),
    '--prefix',str(sources/'Interface_number_1.zip.part')],check=True)
subprocess.run([sys.executable,'-u',str(root/'prepare_additions_ranges.py'),'prepare',
    '--selection',str(root/'selection.json'),'--selected-source-dir',str(sources/'selected-range'),
    '--output',str(root.parent/'qwen8b-train-v3-review')],check=True)
