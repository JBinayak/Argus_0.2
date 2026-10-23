# WHO hand-focused input diagnostic

Prepared October 8, 2026. **Hopper run `who_hand_crops_9iemx9ki` is verified: hand-focused input scores 0/5 rubbing examples versus the full-frame control's 2/5 and fails the candidate gate.** The [verified archive review](who-hand-crops-review.md) checks all 18 raw responses and 97 PNGs and reproduces the complete comparison. Both hidden controls abstain correctly in both conditions. The native probe narrows the unresolved Mac/Hopper pixel difference to a stage before cropping/resizing. Training approval stays false. The preparation and execution protocol below is retained for provenance.

The [verified sampling experiment](who-sampling-review.md) found no rubbing improvement at 8 fps and a hidden-control regression. This experiment compares a fresh full-frame control with manually localized hand input at 2 fps on the same nine excerpts. It tests an input representation, not a trained hand detector or held-out accuracy.

## Fixed inputs and crop selection

Use Hopper's original `~/argus-qwen/.venv`, `models/Qwen3-VL-32B-Instruct` and verified `pilot/01_who_handwash.mp4`. Retain the frozen baseline package versions/model config, NF4/BF16 quantization, SDPA, greedy generation, 1,536 output-token limit and 6,000 input-token ceiling. Both conditions use 576 × 320 images, the same native 2 fps samples, timestamps, classification prompt and action definitions. There are 48 frames per condition and 18 classifications, with one shared model load and alternating condition order per excerpt.

The label-free [excerpt plan](../data/experiments/who-technique-excerpts-v1.json) stays unchanged. The separate [crop plan](../data/experiments/who-hand-crops-v1.json) contains native pixel rectangles without expected action labels. The inference runner does not read the scoring reference. Expected labels and reviewer provenance are loaded only by the separate comparator after inference.

Crop rectangles were chosen manually from visible hand locations across the sampled frames, with room for motion. They are fixed within each excerpt; there is no tracking or induced camera panning. The footage and its labels have already informed development, so this is not blind selection. No stable hand region is available in E02/E06/E08; those retain the full frame in both conditions. These pass-through inputs retain both hidden-hand controls and the approach/reach example without inventing hand coordinates.

Crop directly from the native 1920 × 1080 RGB image, then fit the rectangle into a 576 × 320 canvas with bicubic interpolation and centered black padding. Preserve crop aspect ratio to the nearest output pixel. The full-frame control uses the original helper's direct full-frame resize, including its small original aspect-ratio adjustment. Cropped views retain visible finger geometry in the inspected samples; original frame-edge truncation and motion blur persist.

| ID | Clip seconds | Native crop `[left, top, right, bottom]` | Content size | Vertical scale versus control |
| --- | --- | --- | --- | ---: |
| E01 | 49–52 | `[420, 100, 1840, 1080]` | 464 × 320 | 1.10× |
| E02 | 30–32 | Full-frame pass-through | 576 × 320 | 1.00× |
| E03 | 16–19 | `[820, 100, 1920, 1050]` | 371 × 320 | 1.14× |
| E04 | 6–9 | `[320, 250, 1680, 1080]` | 524 × 320 | 1.30× |
| E05 | 42–45 | `[380, 0, 1760, 1080]` | 409 × 320 | 1.00× |
| E06 | 0–3 | Full-frame pass-through | 576 × 320 | 1.00× |
| E07 | 35–38 | `[480, 0, 1640, 820]` | 453 × 320 | 1.32× |
| E08 | 14–15 | Full-frame pass-through | 576 × 320 | 1.00× |
| E09 | 22–25 | `[400, 0, 1920, 1080]` | 450 × 320 | 1.00× |

The rubbing source already contains close-ups, so gains are modest. E05/E09 retain the full native height and receive background removal without a vertical detail gain. This is not a uniform magnification or a pure resolution experiment: framing, padding, background and relative hand scale change together.

## Preparation and checks

The [preparation record](../data/evaluations/who-hand-crops-preparation.json) records actual local decoding, crop geometry, source hashes, decoder/resizer versions and sampled-view review. All 48 full-frame inputs match the earlier local baseline. Both conditions share the same native RGB hashes; all three pass-through excerpts are pixel-identical across conditions. All 96 input PNGs and a native probe round-trip losslessly. Paired previews are in the ignored local `videos/review/who-hand-crops-v1/` directory. This is assistant review of sampled frames, not human annotation adjudication.

CPU tests use synthetic responses and images to verify native-coordinate crops, aspect ratio, original baseline pixels, padding, input-file integrity, crop-plan drift, changed controls, source pixels, token budgets, hidden-action errors, truncation and relocated run scoring. Synthetic tests do not measure model accuracy.

The Hopper wrapper checks actual processing for all 18 inputs before loading model weights. Shapes must remain `[6, 3, 320, 576]` for three-second excerpts, `[4, 3, 320, 576]` for E02 and `[2, 3, 320, 576]` for E08, with grids `[3, 20, 36]`, `[2, 20, 36]` and `[1, 20, 36]`. It rejects resampling/resizing and unexpected input sizes. The comparator also requires identical input-token counts for each pair. There is no fallback to another model, prompt, crop or frame rate.

The previous Mac/Hopper RGB mismatch is not assumed resolved. This run captures lossless preprocessor-source input PNGs for both conditions and one native E01 probe, along with Python/platform, Pillow, PyAV and native codec-library versions. It records PNG byte and decoded RGB hashes, exact crop coordinates, content dimensions and padding. These are inspection artifacts from the existing public diagnostic video, not live camera recording. They are not saved processor tensors. The whole output directory must be retained for scoring and transfer.

## Run through VS Code on Hopper

The local bundle is `outputs/hopper/who-hand-crops-experiment.zip`, with its `.zip.sha256` companion. Upload both through VS Code to `~/argus-qwen/`. The bundle excludes footage, weights and earlier outputs and extracts into a new `experiments/who-hand-crops-v1` directory.

Paste into the VS Code terminal connected to Hopper:

```bash
bash <<'SH'
set -euo pipefail
cd ~/argus-qwen
sha256sum -c who-hand-crops-experiment.zip.sha256
test ! -e experiments/who-hand-crops-v1
unzip -n who-hand-crops-experiment.zip -d experiments
source .venv/bin/activate
python -m unittest discover -s experiments/who-hand-crops-v1/scripts -p 'test_who_crop_experiment.py' -v
bash experiments/who-hand-crops-v1/scripts/hopper/run_who_crop_experiment.sh
SH
```

Use a fresh extraction for revised bundles; the guard stops if this directory already exists. The wrapper runs processor preflight, paired inference, then the comparator in a separate process. Output is printed as `~/argus-qwen/outputs/who_hand_crops_*`.

Outputs include atomic `run.json` checkpoints, nine raw responses in each condition directory, 96 PNGs under `inputs/full_frame_2fps/` and `inputs/hand_focus_2fps/`, `inputs/native_probe.png`, and `comparison/comparison.json` plus `comparison/report.md`. Completed responses and captured inputs are retained if a later step fails. Incomplete runs are not scoreable as completed experiments.

To rescore without inference:

```bash
python experiments/who-hand-crops-v1/scripts/compare_who_crops.py --run RUN_DIRECTORY
```

To return a complete run as one file through VS Code, substitute its printed folder name for `RUN_NAME`:

```bash
cd ~/argus-qwen/outputs
tar -czf RUN_NAME.tar.gz RUN_NAME
```

Download the archive through VS Code Explorer. Include the `inputs/` directory; the comparator verifies those files before scoring.

## Predeclared decision and limits

Hand-focused input passes the diagnostic candidate gate only when all 18 responses are valid and untruncated, correct classifications increase among thumb/finger-back/fingertip examples, no previously correct excerpt regresses, both hidden controls explicitly abstain, and there is no claimed procedure action on hidden controls. Parseable action claims on truncated hidden responses remain recorded as hidden-action credit. Invalid outputs never count as abstention.

Compare against the fresh full-frame run, not just the prior 2/5 score. Report all five rubbing examples, the four previously missed examples, the remaining three examples, hidden controls and other controls separately. Inspect saved input views and raw evidence/uncertainty. Record generation, CPU preprocessing and GPU memory separately from shared loading, frame preparation and PNG capture. A single paired run is not a repeatable speed benchmark.

Passing motivates a separately reviewed performance; it does not authorize automatic labels or training. There is one example per supported rubbing class with approximate reference boundaries pending adjudication. A working hand detector, interlaced-palms recall, bilateral coverage, wetting/rinsing phase and full-video localization remain unestablished. Training approval stays false under every outcome.

Local reproduction requires a Python environment with PyAV and Pillow:

```bash
python3 scripts/qwen_who_crop_experiment.py --prepare-only \
  --video videos/trimmed/pilot/01_who_handwash.mp4
python3 -m unittest discover -s scripts -p 'test_who_crop_experiment.py' -v
python3 scripts/package_who_crops.py
```
