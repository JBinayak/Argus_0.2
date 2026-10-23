# WHO paired sampling-rate experiment

Prepared October 8, 2026. **The complete Hopper archive is now verified.** The [verified review](who-sampling-review.md) checks all 18 raw responses and recorded controls and reproduces the comparison: both cadences recognize 2/5 rubbing examples, while 8 fps loses one hidden-control abstention, takes 36.65% longer for generation and fails the candidate gate. The protocol and original run commands below are preserved for reference; inference does not need to be repeated for verification.

The [verified short-excerpt diagnostic](who-technique-excerpts-review.md) recognized 2/5 rubbing examples, with thumb, finger-back and fingertip errors and correct abstention on both hidden controls. This experiment tests sensitivity to additional motion evidence using a fresh 2 fps control and 8 fps input on the same nine excerpts. It does not assume sparse sampling caused the errors.

## Frozen protocol

Use Hopper's original `~/argus-qwen/.venv`, local `models/Qwen3-VL-32B-Instruct` and verified `pilot/01_who_handwash.mp4`. The runner rejects changes to the six baseline package versions or model config checksum. No installation, model download or remote service is required.

Keep the original 576 × 320 full frame, action definitions, one-action classification task, excerpt bounds/order, NF4 double quantization with BF16 compute, SDPA, greedy generation, 1,536 output-token limit and 6,000 input-token ceiling. The only prompt change is `2 fps` to `8 fps`. The video message's sampling-rate field and native-frame metadata reflect the actual input. There are no expected labels, excerpt IDs, absolute clip times, demonstrations or preceding answers in the prompt. Native timestamps are relative to each excerpt.

The inference runner reads the existing label-free [excerpt plan](../data/experiments/who-technique-excerpts-v1.json). The separate comparator reads expected labels only after inference finishes, validates their reviewer provenance and scores both conditions.

| ID | Clip seconds | 2 fps frames | 8 fps frames |
| --- | --- | ---: | ---: |
| E01 | 49–52 | 6 | 24 |
| E02 | 30–32 | 4 | 16 |
| E03 | 16–19 | 6 | 24 |
| E04 | 6–9 | 6 | 24 |
| E05 | 42–45 | 6 | 24 |
| E06 | 0–3 | 6 | 24 |
| E07 | 35–38 | 6 | 24 |
| E08 | 14–15 | 2 | 8 |
| E09 | 22–25 | 6 | 24 |
| Total | | 48 | 192 |

For a 25 fps native source, select the first native frame at or after each requested sample time: native index `ceil(sample_index × 25 / sampling_fps)`. Actual intervals are quantized to 0.04 seconds, so nominal 8 fps is not perfectly uniform. For example, E01 starts at 49.00, 49.16, 49.28, 49.40 and 49.52 seconds. Every fourth dense sample is exactly the corresponding 2 fps sample. Both conditions use a shared cache resized directly from the native image. The runner stores pixel hashes; the comparator rejects mismatched shared frames.

Load the model once. Run both cadences on E01, then both on E02, and continue in fixed excerpt order. Alternate which cadence is first per excerpt to reduce a systematic order bias. No outputs are fed into subsequent prompts. CPU preprocessing is timed separately. Clear unused CUDA cache and reset peak statistics before each generation, then aggregate the per-excerpt maximum for each cadence. Generation excludes shared loading, decoding and CPU preprocessing. This is one paired diagnostic, not a repeatable latency benchmark.

## Local verification

The [preparation record](../data/evaluations/who-sampling-preparation.json) records real local decoding and all 18 sample plans. The fresh 2 fps plan matches the previously verified Hopper archive, and resized RGB pixels match the original helper. All 48 control frames are pixel-identical members of the 192 dense frames.

CPU tests use explicitly synthetic responses to verify comparison scoring, technique regression, hidden-action credit, truncation, protocol drift, raw integrity, resource sums and processor shape guards. Synthetic outputs are not model results. The full received archive now passes local integrity and comparison checks, including recorded preprocessing and completed CUDA inference. Expected shapes are `[24, 3, 320, 576]`, `[16, 3, 320, 576]` and `[8, 3, 320, 576]` for dense 3-, 2- and 1-second excerpts, with grids `[12, 20, 36]`, `[8, 20, 36]` and `[4, 20, 36]`. It stops if the processor pads, resamples or resizes either condition. There is no fallback to another cadence, resolution or model.

Reproduce CPU preparation and checks:

```bash
python3 -m unittest discover -s scripts -p 'test_who_sampling_experiment.py' -v
# Preparation also requires PyAV and Pillow in the selected local Python environment:
python3 scripts/qwen_who_sampling_experiment.py --prepare-only \
  --video videos/trimmed/pilot/01_who_handwash.mp4
python3 scripts/package_who_sampling.py
```

## Transfer from the Mac

The bundle is `outputs/hopper/who-sampling-experiment.zip`, with a SHA-256 companion and an internal file manifest. It excludes footage, model weights and previous inference outputs. Its new `who-sampling-v1` directory keeps the completed excerpt experiment unchanged.

```bash
scp /Users/binayakgurubacharya/git/Argus_0.2/outputs/hopper/who-sampling-experiment.zip /Users/binayakgurubacharya/git/Argus_0.2/outputs/hopper/who-sampling-experiment.zip.sha256 sandb@143.226.27.44:~/argus-qwen/
```

## Run on Hopper

```bash
cd ~/argus-qwen
sha256sum -c who-sampling-experiment.zip.sha256
test ! -e experiments/who-sampling-v1
unzip -n who-sampling-experiment.zip -d experiments
source .venv/bin/activate
python -m unittest discover -s experiments/who-sampling-v1/scripts -p 'test_who_sampling_experiment.py' -v
bash experiments/who-sampling-v1/scripts/hopper/run_who_sampling_experiment.sh
```

Use a fresh extraction for revised bundles; the `test` guard prevents silently merging a revised experiment with an existing extraction. The wrapper first checks actual preprocessing for all 18 inputs without loading model weights, then runs the paired inference and launches the comparator as a separate process. The final output directory is printed as `~/argus-qwen/outputs/who_sampling_*`.

Outputs include atomic `run.json` checkpoints, nine raw files in each of `baseline_2fps/` and `denser_8fps/`, and `comparison/comparison.json` plus `comparison/report.md`. The comparison records each label, evidence, uncertainty, invalid/truncated output, correctness and hidden-action claim. Failed runs keep completed responses but cannot be scored as complete.

To rescore saved files without inference:

```bash
python experiments/who-sampling-v1/scripts/compare_who_sampling.py --run RUN_DIRECTORY
```

Download the whole printed run folder from the Mac, substituting `RUN_NAME`:

```bash
scp -r sandb@143.226.27.44:~/argus-qwen/outputs/RUN_NAME /Users/binayakgurubacharya/git/Argus_0.2/outputs/hopper/
```

## Predeclared decision

The 8 fps condition passes the diagnostic candidate gate only if:

- All 18 responses are valid and untruncated.
- Correct classifications increase among thumb, finger-back and fingertip excerpts compared with the fresh 2 fps control.
- No excerpt correctly classified by the fresh control becomes incorrect.
- Both dense hidden controls explicitly abstain, with zero claimed procedure actions there.

A parseable procedure-action claim on a truncated hidden-control response is recorded as hidden-action credit; truncation cannot disguise it as successful abstention. Malformed responses also fail the all-valid requirement.

Report five rubbing examples, four previously missed examples, the remaining three examples, hidden controls and other controls separately. Show resource changes alongside accuracy; no deployment-speed threshold is inferred from these offline teacher diagnostics. Compare against the fresh paired control, not just the prior 2/5 result. Inspect explanations and empty uncertainty fields rather than treating prose as validation of a predicted label.

Passing motivates another reviewed performance; it does not authorize automatic annotation or training. This is a previously inspected development clip with approximate boundaries pending adjudication and only one example per supported rubbing class. Interlaced-palms recall, bilateral coverage, wetting/rinsing phase recognition and full-video localization remain unscored. Training approval stays false under every outcome.
