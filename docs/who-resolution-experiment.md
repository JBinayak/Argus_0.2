# WHO higher-resolution experiment

Prepared 2026-10-05. The paired runner is [qwen_who_resolution_experiment.py](../scripts/qwen_who_resolution_experiment.py); the result comparator is [compare_who_resolution.py](../scripts/compare_who_resolution.py). This tests whether additional full-frame spatial detail improves technique recognition. GPU inference has not been run from this Mac.

**Update, 2026-10-07:** the completed Hopper run `who_resolution_0q6ydghn` and its full raw outputs have been received. The [reviewed result](who-resolution-review.md) validates recorded controls and all 18 responses and reproduces the full comparison locally. Both conditions completed, but higher resolution recovers none of the four missed techniques, increases runtime/memory and introduces gaps. Keep the baseline for development.

## Controlled comparison

| Setting | Fresh baseline | Higher resolution |
| --- | --- | --- |
| Frame width × height | 576 × 320 | 1152 × 640 |
| Maximum pixels per frame | 192 × 32² | 768 × 32² |
| Minimum pixels per frame | 128 × 32² | 128 × 32² |
| Frame sample rate | 2 fps | 2 fps |
| Windows | Nine: 0–10, 8–18, 16–26, 24–34, 32–42, 40–50, 48–58, 56–66, 64–71 s | Same |
| Prompt | Existing WHO observation prompt | Identical |
| Model | Existing local Qwen3-VL-32B-Instruct; NF4 double quantization, BF16 compute, SDPA | Same loaded model instance |
| Generation | Greedy; at most 1,536 new tokens | Same |

The higher condition doubles both dimensions, retains the baseline aspect ratio and full scene, and increases the pixel budget fourfold. Both conditions resize directly from native decoded frames, so the higher input contains additional source detail rather than an enlarged baseline image. No hand crop, prompt examples, denser sampling, window changes or reviewer timestamps are introduced into inference.

The runner decodes each condition separately and requires identical native sample indices, timestamps and window metadata. It records actual preprocessed video shapes and model patch grids, and fails if preprocessing changes the requested dimensions or frame count. The baseline 6,000-token guard is retained; the higher condition's guard is 24,000 input tokens to accommodate increased spatial tokens. This guard is not a generation setting or a claim about GPU capacity. There is no automatic resolution fallback on out-of-memory.

Pixel handling follows the official [Qwen3-VL preprocessing guidance](https://github.com/QwenLM/Qwen3-VL#new-qwen-vl-utils-usage) and [vision utility implementation](https://github.com/QwenLM/Qwen3-VL/blob/main/qwen-vl-utils/src/qwen_vl_utils/vision_process.py). We retain the working local decoding and processor flow and record Hopper's actual package versions rather than upgrading dependencies for this experiment.

## Transfer and run on Hopper

The local bundle is `outputs/hopper/who-resolution-experiment.zip`. It includes an isolated `who-resolution-v1/` folder with the scripts, reviewer reference, historical predictions, tests and this guide. It includes no video or model weights; Hopper uses the files already present in `~/argus-qwen`.

Transfer the ZIP to Hopper as `~/argus-qwen/who-resolution-experiment.zip`. In Hopper's terminal, extract it into the existing project:

```bash
cd ~/argus-qwen
mkdir -p experiments
unzip -n who-resolution-experiment.zip -d experiments
source .venv/bin/activate
```

The extracted folder is `~/argus-qwen/experiments/who-resolution-v1`. It keeps the existing pilot runner and historical outputs intact. `unzip -n` refuses to overwrite files from an earlier extraction; use a fresh experiment folder if a later bundle is supplied.

First verify actual processed dimensions and input sizes without loading model weights:

```bash
python -u experiments/who-resolution-v1/scripts/qwen_who_resolution_experiment.py --preprocess-only
```

This uses the existing local processor on CPU. Baseline shapes should be `[20, 3, 320, 576]`; higher shapes `[20, 3, 640, 1152]`. The final seven-second window has 14 frames. Actual grids must be `[10, 20, 36]` and `[10, 40, 72]` respectively, with temporal grid size 7 in the final window. The command stops on a mismatch; do not treat a downscaled higher condition as a successful experiment.

Then run the paired experiment:

```bash
python -u experiments/who-resolution-v1/scripts/qwen_who_resolution_experiment.py
```

Both commands default to `~/argus-qwen`; use `--root /path/to/argus-qwen` only if the existing project is elsewhere. A decode-only check is also available with `--prepare-only` and needs only PyAV/Pillow.

The runner loads weights once, runs all nine baseline windows followed by all nine higher-resolution windows, and prints a new output directory under `~/argus-qwen/outputs/who_resolution_*`. Generation inputs contain no reference labels. A fresh control makes the main comparison use the same package environment and model instance; the historical baseline remains a separate reproducibility check. Recorded execution order and GPU timings are diagnostic, not repeated latency benchmarks.

## Compare the completed run

Replace `RUN_DIRECTORY` with the exact directory printed by the runner:

```bash
python experiments/who-resolution-v1/scripts/compare_who_resolution.py --run RUN_DIRECTORY
```

The comparator writes `comparison/report.md` and `comparison/comparison.json` inside that run directory. It checks both conditions' prompts, sampling, spatial shapes, model settings and nine completed windows before scoring. Failed, malformed, truncated or incomplete runs are rejected. Valid response gaps remain unlabelled and are reported; they are never filled with idle or another action.

The report compares:

- Correct seconds for each rubbing technique, with unanimous agreement and any-window matching kept separate.
- Correct coverage away from boundaries, excluding 0.5 seconds at either end of the four previously missed technique segments.
- Rubbing/drying or another procedure action credited during hidden intervals, and explicit abstention there.
- Event timing, missed tap closure, label confusions, window conflicts and uncovered time.
- Generation duration, condition wall time, shared model-load duration, input tokens, and peak allocated/reserved GPU memory.

Each clip second is counted once. Conflicting windows are preserved. Wetting/rinsing reference labels map only to the model's broader `water_contact` vocabulary; phase recognition and receiving-hand side coverage remain unscored.

The declared candidate-improvement rule requires more unanimous correct coverage of the four missed techniques, no increase in hidden action credit, full clip coverage and no per-window gaps in either condition. Even if that rule is met, inspect event boundaries, conflicts and resource costs before choosing settings. There is no automatic training approval or dataset expansion.

## Outputs and failure handling

`run.json` records the experiment controls, package versions, GPU, model config checksum, inference script checksums, shared model-load duration, actual per-window preprocessing, prompts, timings, memory peaks and raw responses. Each condition also has `proposals.json` and nine raw response text files. JSON checkpoints are written by atomic replacement after every stage. If inference fails or is interrupted, the failure state and completed work remain in the output directory.

Return the completed run's `run.json` and `comparison/report.md` (or the entire run directory) for review. A pasted summary can be useful, but keep full raw responses and provenance so subsequent analysis does not depend on terminal transcription. The received October 7 run demonstrates that both conditions fit this recorded GPU configuration; it does not demonstrate improved technique recognition.

## Local verification

CPU-only protocol/comparison checks run without Torch, Transformers or model weights:

```bash
python3 -m unittest discover -s scripts -p 'test_who_resolution_experiment.py'
python3 -m unittest discover -s scripts -p 'test_evaluate_who_qwen.py'
python3 -m unittest discover -s scripts -p 'test_qwen_label_who_pilot.py'
```

Tests use explicitly synthetic outputs to check scoring direction, protocol drift rejection, frame drift, preprocessing assertions, truncation and gap accounting. They do not demonstrate inference accuracy or validate the installed Hopper processor. Actual decoding/preprocessing and CUDA inference are checked on Hopper with the commands above.
