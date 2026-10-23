# WHO short-excerpt technique diagnostic

Prepared October 7, 2026, after the [resolution review](who-resolution-review.md). The goal is to test whether the original Qwen3-VL baseline distinguishes visible rubbing techniques when it does not have to discover their boundaries.

**October 8 update:** the complete Hopper run `who_technique_excerpts_rci526ug` has been received. The [verified review](who-technique-excerpts-review.md) checks all nine raw responses and recorded controls and reproduces the full evaluation: 2/5 rubbing examples correct, including 1/4 previously missed techniques, with 2/2 correct hidden-control abstentions. Generation took 14.03 seconds. The commands below document the completed protocol; no inference rerun is needed to verify these artifacts.

The [runner](../scripts/qwen_who_technique_excerpts.py) classifies one action per excerpt. The [evaluator](../scripts/evaluate_who_technique_excerpts.py) scores saved responses against a separate [development reference](../data/annotations/who-technique-excerpts-reference.json). Expected labels are never loaded by inference or included in its prompt. The evaluator runs in a separate process after inference completes.

## Fixed inputs

Use Hopper's original `~/argus-qwen/.venv` and `models/Qwen3-VL-32B-Instruct`, the 576 × 320 baseline, 2 fps sampling, NF4 double quantization with BF16 compute, SDPA, and greedy generation with the existing 1,536-token limit. Package versions and model config checksum must match the verified baseline run; the runner stops on drift. This diagnostic does not use the separate Qwen3.5 environment.

The verified 71-second WHO trim is decoded with the existing pilot helper. The selected images are the same native frames that the full-video baseline used, resized directly to 576 × 320. There is no spatial crop, denser sampling, caption removal, few-shot demonstration or source-video re-encoding. The complete existing action vocabulary and label definitions are preserved, including interlaced-palms rubbing and insufficient visibility. The output schema asks for one action, visibility, evidence and uncertainty, with no timestamps or receiving-hand side.

Two things change together: the temporal context becomes shorter and the prompt asks for classification rather than segmentation. This is a task diagnostic, not a controlled attribution of improvement to either change.

## Selected excerpts

These are trimmed-clip seconds; add 10 for original-video seconds. Order differs from procedure order. Excerpt IDs and absolute times are not included in the model prompt. Rubbing excerpts stay at least 0.5 seconds inside the submitted reference boundaries.

| ID | Clip interval | Expected action | Sampled frames |
| --- | --- | --- | ---: |
| E01 | 49–52 | Fingertip rubbing | 6 |
| E02 | 30–32 | Insufficient visibility | 4 |
| E03 | 16–19 | Palm rubbing | 6 |
| E04 | 6–9 | Water contact | 6 |
| E05 | 42–45 | Thumb rubbing | 6 |
| E06 | 0–3 | Other action: approach/reach | 6 |
| E07 | 35–38 | Finger-back rubbing | 6 |
| E08 | 14–15 | Insufficient visibility | 2 |
| E09 | 22–25 | Dorsum rubbing | 6 |

Local decoding verified all 48 samples against the baseline native cadence: whole-second frames and the next native frame at approximately +0.52 seconds. Assistant inspection of all sampled images supports the selected reference classes and confirms that E02/E08 do not show usable hand evidence. The contact sheet is `videos/review/who-technique-excerpts-v1.jpg`; [preparation provenance](../data/evaluations/who-technique-excerpts-preparation.json) records hashes and checks. This is sampled-frame inspection, not new human adjudication or continuous playback review.

Only one excerpt represents each rubbing class. Interlaced-palms remains an allowed answer but has no supported reference example in this submission, so its recall is unscored. The water control does not assess wetting versus rinsing. Excerpts do not establish bilateral coverage or full-procedure completion.

## Transfer from the Mac

The bundle is `outputs/hopper/who-technique-excerpts.zip`, accompanied by its SHA-256 file. It contains isolated scripts, the excerpt plan, scoring reference, tests and this guide. It excludes videos, model weights and previous run outputs.

```bash
scp /Users/binayakgurubacharya/git/Argus_0.2/outputs/hopper/who-technique-excerpts.zip /Users/binayakgurubacharya/git/Argus_0.2/outputs/hopper/who-technique-excerpts.zip.sha256 sandb@143.226.27.44:~/argus-qwen/
```

## Run on Hopper

```bash
cd ~/argus-qwen
sha256sum -c who-technique-excerpts.zip.sha256
unzip -n who-technique-excerpts.zip -d experiments
source .venv/bin/activate
bash experiments/who-technique-excerpts-v1/scripts/hopper/run_who_technique_excerpts.sh
```

The wrapper checks actual processor shapes, patch grids and input sizes for all nine excerpts before loading weights. Expected input shapes are `[6, 3, 320, 576]` for the three-second excerpts, `[4, 3, 320, 576]` for E02 and `[2, 3, 320, 576]` for E08. Expected grids are `[3, 20, 36]`, `[2, 20, 36]` and `[1, 20, 36]`. It stops if the processor resamples, pads or changes spatial dimensions. Then it loads the model once, runs the nine classifications and scores the saved outputs automatically.

`unzip -n` preserves any existing extraction; this is a new `who-technique-excerpts-v1` directory. If a later bundle revises the experiment, use a fresh extraction rather than merging stale files.

The final output path is printed as `~/argus-qwen/outputs/who_technique_excerpts_*`. It contains `run.json`, nine raw response files, and `evaluation/report.md` plus `evaluation/evaluation.json`. Atomic run checkpoints preserve completed responses if a later excerpt fails. Failures do not trigger a different model or lower resolution.

To rerun scoring without GPU inference:

```bash
python experiments/who-technique-excerpts-v1/scripts/evaluate_who_technique_excerpts.py --run RUN_DIRECTORY
```

Copy the full printed run folder back from the Mac, replacing `RUN_NAME`:

```bash
scp -r sandb@143.226.27.44:~/argus-qwen/outputs/RUN_NAME /Users/binayakgurubacharya/git/Argus_0.2/outputs/hopper/
```

## Scoring and interpretation

The report lists every expected/predicted action and its evidence. It separates five rubbing examples, the four previously missed technique examples, two hidden controls, and two other controls. Invalid, malformed, contradictory-visibility or token-limited responses are unsuccessful classifications and remain explicitly marked invalid. They cannot count as correct abstention. The evaluator verifies prompts, controls, native sampling, shapes, raw file hashes and reparsed predictions before scoring; it supports moving the run directory between hosts.

If the four target techniques still fail here, simplified context and the classification task have not resolved recognition for these examples. If they succeed, the evidence supports a narrower capability on selected excerpts and motivates testing localization separately. Hidden-control failures remain a distinct problem even if visible classification improves. Inspect raw explanations rather than treating a matching class alone as validated evidence.

The timestamps came from the approximate reviewer submission and have already informed development. This is not held-out accuracy or training-ready annotation. Neither successful classification nor JSON validity grants training approval. A separately reviewed performance remains necessary before adopting an annotation configuration.

## Local checks

```bash
python3 -m unittest discover -s scripts -p 'test_who_technique_excerpts.py' -v
python3 scripts/package_who_technique_excerpts.py
```

The CPU tests use explicitly synthetic predictions to check scoring, wrong-technique versus hidden-action errors, invalid/truncated responses, protocol drift, raw-file integrity and frame selection. Real local decoding and sampled-frame inspection are complete. The full Hopper artifacts have now passed local integrity and evaluation checks; the recorded preprocessing and CUDA run completed successfully.
