# Joining Argus 0.2

Handoff prepared November 2, 2026. The latest verified training result is from October 22; this document does not claim a fresh check of Hopper's running processes.

## What we are working on

The earlier Argus prototype detects hands and relevant objects and guides a timed handwashing workflow. Argus 0.2 is the separate research implementation for learning to distinguish the actions actually visible in video. The live application code from 0.1 was not copied into this repository.

We collected demonstrations, reviewed action intervals, removed instructional text from model inputs, and prepared separate training and development-validation collections. General video models confused similar rubbing techniques. We are now refining Qwen3-VL-8B with a fixed nine-action classification task.

The best verified candidate is **v4 vision: 28/57 development clips correct (49.1%)**, versus 27/57 for its paired language-only control. It fits 127/137 training clips, so transfer remains the main problem. Finger backs are only 1/8 correct on development validation. This is a development candidate, not a deployed system.

The latest trial, **v5**, adds 32 reviewed training-only examples and compares that with further training on the original examples using equal update budgets. It was launched on Hopper on October 22. Completion, downloaded artifacts and the improvement gate still need checking; do that before launching another run. Keep v4 as the selected candidate meanwhile.

## 1. Clone and run the lightweight checks

The repository is private. Use a GitHub account with collaborator access; each person uses their own GitHub credentials.

```bash
git clone https://github.com/JBinayak/Argus_0.2.git
cd Argus_0.2
python3 --version
PYTHONPATH=scripts python3 -m unittest \
  scripts/test_restore_teammate_assets.py \
  scripts/test_qwen8b_data.py \
  scripts/test_verify_qwen8b_choices.py \
  scripts/test_evaluate_who_qwen.py \
  scripts/test_reviewed_expansion.py
```

Use Python 3.10 or newer. These checks use the standard library and synthetic inputs: no downloads, GPU, original videos or trained weights are required. They exercise restoration, the matched training schedule, ZIP integrity, scoring and split guards. Passing them does not establish model accuracy.

For CPU data-review work, create a local environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

Those dependencies cover image/video handling and adapter-file inspection. Tests involving Torch, Transformers, PEFT or real media need their respective runtime and assets. Do not expect every historical test to run from the lightweight checkout alone. Windows users can activate with `.venv\Scripts\Activate.ps1` and set `PYTHONPATH` to `scripts` before running the same unittest modules.

## 2. Get the current data and selected models

Download **argus-current-workspace-2026-11-02.zip** from the private [teammate handoff release](https://github.com/JBinayak/Argus_0.2/releases/tag/teammate-handoff-2026-11-02) while signed into GitHub. Save it outside the checkout or in the ignored `outputs/` directory. From the repository root:

```bash
python3 scripts/restore_teammate_assets.py \
  --archive /path/to/argus-current-workspace-2026-11-02.zip
```

Replace `/path/to/` with the actual download location. The script verifies the archive and every member against the committed [asset manifest](../data/handoff/current-assets.json), then restores the original relative paths. It preserves conflicting local files and accepts an already matching restore. Add `--check-only` to verify without writing anything. The script uses the standard library and starts no training.

The bundle provides:

| Restored location | Purpose |
| --- | --- |
| `outputs/hopper/argus-qwen8b-v2/` | Released 194-example training packet: 137 training clips, 57 development-validation clips, prepared frames, native timestamps, reviewed hashes, processor and frozen packet code |
| `outputs/experiments/qwen8b-train-v3-review/` | All 36 addition candidates and review images; only the separate approval's 32 accepted IDs may enter training |
| `outputs/experiments/qwen8b-refinement-v3/` | Frozen v3 driver, CPU proof, recorded results and selected v3 adapter required by the continuation code |
| `outputs/experiments/qwen8b-vision-v4/` | Frozen v4 driver, both arms' recorded results and selected vision adapter used as the v5 starting point |
| `outputs/models/qwen8b-processor/` | The saved processor/tokenizer used by local preparation checks |

The ZIP excludes base-model weights, original source videos, PAHO reserved-test media and historical non-selected adapter weights. Historical full-snapshot manifests remain evidence of the original runs; their exhaustive verifiers need the excluded epoch/smoke adapters as well. Use the full original snapshots when repeating that historical audit. The handoff manifest verifies the actual contents of this smaller continuation bundle.

The unchanged v2 packet contains the scripts frozen for that run. Make new work in the root `scripts/` directory and version it explicitly; do not edit packet files to silence checksum checks.

## 3. Know where things live

| Tracked path | Contents |
| --- | --- |
| `docs/` | Human-readable reports, reviews and experiment explanations |
| `scripts/` | Preparation, training, evaluation, verification and tests |
| `data/sources/` | Source URLs, attribution, inventories and recorded source checksums |
| `data/annotations/` | Reviewed intervals, submissions and adjudication provenance |
| `data/training/` | Dataset definitions, approvals, collection roles and frame-review records |
| `data/experiments/` | Frozen plans, recorded launch status and the selected candidate pointer |
| `data/evaluations/` | Saved metrics and verification reports |
| `data/handoff/run-records/` | Portable copies of v3/v4 predictions, logits, histories, settings and logs, plus the v5 local input proof; the manifest records each original path and checksum |
| `data/handoff/current-assets.json` | Exact private-release archive and per-file checksums |

Large media, model weights, environments and generated output remain ignored by Git. The private release provides the current working assets; local files are not fetched by `git pull`. The 8B base model must be downloaded separately on the GPU machine using the immutable revision below.

Read these first:

1. [Verified v4 result and remaining failures](qwen8b-vision-v4-pair-001-review.md).
2. [Current v5 comparison](qwen8b-data-v5.md) and [reviewed additions](pilot-training-additions-v3.md).
3. [Dataset v2 and split definitions](pilot-dataset-expansion-v2.md).
4. [Selected model and exact inference protocol](../data/experiments/qwen8b-development-candidate.json).
5. [Longer-term rebuild design](handwashing-rebuild.md). Its initial status paragraph is historical; use the README and verified run reports for current progress.

The README also links to the earlier resolution, sampling, crop, caption and model-comparison reports. These document why the current approach was chosen.

## 4. Training and shared GPU access

Hopper's RTX 5090 is the reviewed training machine. Access is through each person's authorized SSH/VS Code setup; credentials are not stored in this handoff. Coordinate who is using the GPU and check the existing v5 logs before launching or stopping a process.

The frozen GPU runtime is Torch `2.11.0+cu128`, Torchvision `0.26.0+cu128`, Transformers `4.57.6`, PEFT `0.17.1`, bitsandbytes `0.50.2`, Accelerate `1.11.0`, NumPy `2.2.6`, Pillow `11.3.0`. [Additional pinned GPU dependencies](../scripts/hopper/qwen8b-requirements.txt) are separate from `requirements-dev.txt`. The original local preparation environment uses Python 3.13 and CPU Torch `2.9.1`/Torchvision `0.24.1`; it is not a replacement for the GPU runtime.

The existing setup scripts expect the reviewed Hopper environment and ready markers. They do not bootstrap an arbitrary new machine. The [historical v2 launch guide](qwen8b-v2-launch.md) records those assumptions and hardware checks; its absolute Mac paths and `run-001` examples describe the completed run, not a fresh run to start.

Base model: `Qwen/Qwen3-VL-8B-Instruct`, pinned revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`. The existing training preflight checks CUDA/BF16, at least 20 GiB free GPU memory and 22 GB free disk before loading. Preserve the existing cache and run directories. The [v5 serial orchestrator](../scripts/hopper/run_qwen8b_data_pair.py) uses Hopper paths under `~/argus-qwen`; its installed overlay has frozen names and hashes. Review the [installed-file record](../data/experiments/qwen8b-data-v5/installed-files.json) rather than copying it into an arbitrary directory and launching it.

## 5. Collaborating without losing experiment history

Use a separate branch for each change:

```bash
git switch main
git pull --ff-only
git switch -c codex/describe-your-change
# Edit and run the checks relevant to the change.
git add <specific-files>
git commit -m "Describe the change"
git push -u origin codex/describe-your-change
```

Open a pull request so the other person can review the change. Record new experiment plans, inputs, approval scope and results with new version/run names. Preserve frozen scripts, manifests, previous adapters and failed runs.

The current task has nine action labels. It does not yet measure bilateral coverage, duration, technique quality or full procedural compliance. Keep training, development validation and reserved test roles separate; METC additions are training-only and PAHO remains reserved. Sampled assistant review is recorded as such, not as human confirmation. Continue live-camera work with metadata-only logging and no saved camera footage or personal identifiers.

A useful first task together is to check and retrieve v5, verify its saved artifacts using the frozen verifier, and compare it with both the v4 candidate and the matched old-data control. Do not promote it from a training log alone. Student distillation and Jetson integration come after reliable recognition and separate evaluation.
