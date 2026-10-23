# WHO hand-focused input: verified archive review

Reviewed October 8, 2026. Run: `who_hand_crops_9iemx9ki`, received as `outputs/hopper/who_hand_crops_9iemx9ki.tar.gz`.

**Retain the full-frame 2 fps development baseline. The tested hand-focused configuration reduces correct rubbing examples from 2/5 to 0/5 and fails the predeclared candidate gate.** The complete archive confirms the earlier terminal decision. Automatic annotation and training remain unapproved.

The [verification record](../data/evaluations/who-hand-crops-9iemx9ki-verified-review.json) preserves archive and received-file hashes, completed checks, resource measurements, decoder provenance and sampled-view inspection. All 118 received files remain byte-identical to the archive. Local scoring and inspection artifacts are stored separately from received files inside the run folder. The [terminal review](who-hand-crops-terminal-review.md) preserves the earlier findings.

## Confirmed results

These are counts on selected development excerpts, not a general accuracy estimate.

| Measure | Fresh full-frame 2 fps | Hand-focused 2 fps |
| --- | ---: | ---: |
| Valid, untruncated responses | 9/9 | 9/9 |
| Correct rubbing examples | 2/5 | 0/5 |
| Correct previously missed examples | 1/4 | 0/4 |
| Correct thumb/finger-back/fingertip examples | 0/3 | 0/3 |
| Correct hidden-control abstentions | 2/2 | 2/2 |
| Hidden controls with claimed procedure action | 0 | 0 |
| Correct other controls | 2/2 | 2/2 |
| Generation across nine excerpts | 13.74 s | 13.98 s |
| CPU preprocessing across nine excerpts | 0.18 s | 0.31 s |
| Peak allocated GPU memory | 18.94644 GiB | 18.94605 GiB |
| Peak reserved GPU memory | 19.30078 GiB | 19.30078 GiB |

All nine full-frame prediction objects match the earlier verified short-excerpt baseline, and all 48 full-frame RGB hashes match the previous Hopper sampling control. The crops lose both correct rubbing examples: palms E03 becomes dorsum, and dorsum E09 becomes finger backs. Fingertips E01 becomes finger backs; thumb E05 becomes fingertips; finger backs E07 remains palms. Predicting a class at the wrong time does not recover it. The [terminal table](who-hand-crops-terminal-review.md#printed-comparison) lists every excerpt's labels.

Both hidden controls still abstain, water contact remains correct, and the other-action pass-through remains correct. All 18 uncertainty fields are empty, including the five incorrect cropped rubbing responses. The gate fails the remaining-three improvement and no-regression checks; its validity and hidden-control checks pass.

The recorded RTX 5090 run shares 42.76 seconds of model loading, 4.08 seconds of native decoding/input preparation and 1.42 seconds of PNG capture. Cropped generation is 0.24210 seconds longer, or 1.76%, while peak GPU allocation differs by less than 0.001 GiB. Generation excludes shared costs and CPU preprocessing. One alternating paired run does not establish repeatable speed differences.

## Artifact verification

- All 18 raw response files match their recorded text and hashes. Reparsing reproduces predictions, evidence, uncertainty, structure errors and truncation flags. Outputs use 35–51 tokens against the unchanged 1,536-token limit.
- Both conditions pass the frozen protocol: Qwen3-VL-32B-Instruct, original package versions and model config checksum, NF4/BF16, SDPA, greedy generation, identical 2 fps prompt and 576 × 320 input dimensions. Source hashes, crop/excerpt plans and separate scoring reference match local files and the original transfer bundle. The bundle manifest verifies independently.
- All 96 input PNGs and the native probe pass file-hash, decoded RGB-hash, mode and size checks. Crop rectangles, content dimensions and black padding match the fixed plan. Paired native hashes and input-token counts agree. E02/E06/E08 pass-through pixels are identical between conditions.
- Fresh local decoding reproduces native frame indices, timestamps, metadata and transforms for every excerpt. All 18 printed preflight records, predictions and summaries match received artifacts. The complete comparison reproduces except its calculation timestamp; the Markdown report reproduces byte-for-byte.
- Shared resource measurements are finite, per-condition generation/preprocessing totals match their excerpt sums, and memory peaks match excerpt maxima.

These checks validate received artifacts and recorded execution. Remote weights/config contents and processor tensors were not transferred for independent inspection, and CUDA inference was not repeated locally. Saved PNGs are images supplied to preprocessing, not processor tensors. Execution scheduling and resource measurements are recorded telemetry.

## Saved input inspection and pixel mismatch

All nine paired contact sheets, covering all 96 sampled inputs, were visually inspected. They are preserved under `outputs/hopper/who_hand_crops_9iemx9ki/local-input-review/`. No obvious added digit clipping from the six fixed crops was observed. Existing source-edge truncation, hand overlap, foam and motion blur remain; this inspection does not adjudicate the action labels. Scale gains are modest, with no vertical gain for E05/E09, as documented in the [fixed geometry](who-hand-crops-experiment.md#fixed-inputs-and-crop-selection).

Exact cross-machine RGB reproduction still fails: all 48 native hashes and all 48 prepared-input hashes per condition differ between Mac and Hopper. Native sample selection matches exactly. Both hosts record PyAV 18.1.0, Pillow 12.3.0 and the same native FFmpeg library version numbers, but use different operating systems and architectures.

The transferred E01 native probe localizes the difference before cropping or resizing. Its absolute channel differences against local decoding are at most 1 red, 2 green and 1 blue levels on the 0–255 scale; mean absolute differences are 0.73, 0.93 and 0.81 respectively. Applying the local transforms to that same transferred probe reproduces both corresponding Hopper input RGB hashes exactly. This supports a difference in the native decoding/RGB conversion stage for this probe, rather than its crop/resize operation. The exact underlying cause remains unresolved; the probe's bound does not establish a bound for all frames or rule out model sensitivity.

The paired Hopper comparison remains internally consistent: both representations use identical native RGB hashes, all pass-through inputs match, and the full-frame inputs reproduce the prior Hopper control. The cross-machine difference does not invalidate the recorded within-Hopper pairing.

## Decision and next step

Reject this crop configuration for adoption. The experiment changes framing, aspect fitting, padding, background and relative scale together, so it does not establish that cropping generally harms recognition or identify the cause of the wrong technique labels.

The next project step is human adjudication of the reference boundaries and labels, followed by evaluation on a separately reviewed performance. Retain full-frame 2 fps as the comparison baseline. Training approval stays false; this run supplies no reliable automatic fine-grained training labels. Interlaced-palms recall, bilateral coverage, water phase and full-video localization remain unscored.

To reproduce the saved-artifact checks without GPU inference:

```bash
python3 scripts/compare_who_crops.py \
  --run outputs/hopper/who_hand_crops_9iemx9ki \
  --output-dir outputs/hopper/who_hand_crops_9iemx9ki/local-comparison
```

The local environment requires Pillow. No Hopper rerun is needed for this review.
