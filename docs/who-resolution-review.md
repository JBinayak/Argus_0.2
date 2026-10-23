# WHO resolution experiment: reviewed result

Reviewed 2026-10-07. Run: `who_resolution_0q6ydghn`, received from Hopper in `outputs/hopper/who_resolution_0q6ydghn/`.

**Keep 576 × 320 as the development baseline. Increasing full-frame input to 1152 × 640 did not recover any of the four missed rubbing techniques at their reference times, increased generation time by 28.65%, and introduced proposal gaps.** This run does not support adopting higher resolution for automatic technique annotation.

The [complete comparison](../data/evaluations/who-resolution-0q6ydghn-comparison.json) is archived unchanged from Hopper. The [verification record](../data/evaluations/who-resolution-0q6ydghn-verified-review.json) records local integrity checks and reproduced scores. The original downloaded run, proposal exports, 18 raw responses and generated report remain unchanged in the ignored output directory. The earlier [terminal review](who-resolution-terminal-review.md) remains a record of the evidence available before transfer.

## Validation

Both conditions completed nine windows in the same recorded model process. All recorded controls passed the comparator: unchanged prompts, 2 fps sampling, matching native frame indices and timestamps, matching window plans, requested dimensions and patch grids, NF4 double quantization with BF16 compute, SDPA, and greedy generation with a 1,536-token limit. None of the responses were truncated or structurally invalid.

The local video, reference and historical-proposal hashes match the recorded inputs. All three recorded inference-script hashes match local source files. All 18 response text files match `run.json`; parsing them again reproduces the saved segments, including evidence and uncertainty. Both proposal exports match those segments. Every comparison field other than the new calculation timestamp reproduces locally, and the downloaded Markdown matches its JSON. Recorded condition generation totals match the sums of per-window times.

These checks validate the received artifacts and recorded protocol. They do not rerun CUDA inference or independently verify remote model weights. The run records Qwen3-VL-32B-Instruct on an RTX 5090, with Torch 2.11.0+cu128, Transformers 4.57.6, bitsandbytes 0.50.2 and qwen-vl-utils 0.0.14. See `run.json` and the verification record for checksums and remaining versions.

## Results against reviewer timestamps

Times refer to the 71-second trimmed clip. Each second is counted once; disagreement between active windows remains a conflict. Wetting and rinsing map to the broader model label `water_contact` for comparison only. This does not award phase recognition. Gaps remain unlabelled.

| Measure | Fresh baseline | Higher resolution |
| --- | ---: | ---: |
| Unanimous correct-label seconds | 27.4 | 27.9 |
| Correct seconds for dorsum, finger-back, thumb and fingertip rubbing, allowing any matching window | 0.0 / 28.1 | 0.0 / 28.1 |
| Correct seconds for those techniques after excluding 0.5 s at each boundary | 0.0 / 24.1 | 0.0 / 24.1 |
| Hidden/unclear time with any claimed procedure action | 4.8 / 7.7 | 4.0 / 7.7 |
| Hidden/unclear time with explicit insufficient-visibility prediction | 0.0 | 0.0 |
| Conflicting window seconds | 2.0 | 4.0 |
| Clip seconds uncovered by every window | 0.0 | 0.6 |
| Missing proposal seconds summed over windows | 0.0 | 0.8 |
| Generation time | 56.71 s | 72.95 s |
| Condition wall time | 57.36 s | 74.54 s |
| Peak allocated GPU memory | 19.52 GiB | 22.00 GiB |
| Peak reserved GPU memory | 19.76 GiB | 23.09 GiB |

The 0.5-second gain in unanimous agreement is small and does not recover the target techniques. Higher resolution adds 2.0 seconds of conflicts and 0.6 seconds of uncovered clip time. Its 0.8-second reduction in hidden action credit partly comes from an unlabelled interval, while explicit abstention remains absent.

The shared model load took 41.03 seconds and is excluded from both condition timings. Ordinary window inputs increased from 2,427 to 7,827 tokens; the final window increased from 1,861 to 5,641. Generation took 28.65% longer and peak allocated memory increased by 2.49 GiB. Conditions ran baseline first, then higher resolution; these single-run costs are diagnostic measurements rather than repeated latency estimates.

## Response review

- The fresh baseline reproduces the historical intervals, labels, sides and visibility. Historical raw responses were not received, so this does not establish equality of historical evidence prose.
- Higher resolution still labels dorsum, finger-back and thumb reference intervals predominantly as palm rubbing. It predicts `rub_finger_backs` at 48–53.8, where the reference identifies fingertip rubbing at 47.8–53.1. The response's evidence describes rubbing the other hand's back with interlaced fingers; that prose does not substantiate its selected label. This is a misclassification, not recovery of the finger-back step at 33.3–40.5.
- At 30–33, higher-resolution evidence acknowledges that hands are not visible and the action cannot be confirmed, but assigns `transition` rather than `insufficient_visibility`. Hidden hands also receive rubbing or drying credit elsewhere. Visibility handling remains unresolved.
- Tap closure is partially recovered: the higher condition predicts 69–71 against reference 68.8–69.7. It correctly overlaps 0.7 seconds, starts 0.2 seconds late, and extends 1.3 seconds into finishing/withdrawal. Drying still starts at 62, 4.2 seconds before the reference drying interval.
- Higher-resolution gaps are 9.8–10 in window 1, plus 10.8–11, 13.2–13.4 and 14–14.2 in window 2. Window 2 covers the first gap, leaving 0.6 seconds uncovered across the clip. Valid JSON does not guarantee complete temporal coverage.
- Higher-resolution conflicts occur at 32–33 (`transition`/`idle`), 48–50 (`rub_palms`/`rub_finger_backs`) and 65–66 (`dry_hands`/`transition`).

## Decision and next experiment

The declared candidate-improvement rule is not met. Retain the baseline for further development and use these results to reject higher full-frame resolution as a demonstrated fix on this clip.

The next useful diagnostic is technique classification on short, visibly clear excerpts from the reviewed rubbing intervals, with explicit label definitions and an insufficient-visibility option. Keep resolution, frame sampling and model fixed. This would test whether Qwen can distinguish the techniques when locating their boundaries is removed from the task. It is a new diagnostic task; because it changes the prompt and temporal context, an improvement would not isolate either change or establish full-video accuracy. Compare crop or sampling changes separately afterward if needed.

The reviewer timestamps remain approximate and pending adjudication, receiving-hand sides remain unknown, and this performance has already been inspected during development. No recall estimate is made for interlaced-palms rubbing because that label has no visible reference interval in this submission. Neither run is approved for training. Any successful diagnostic still needs evaluation on a separately reviewed performance before dataset expansion.
