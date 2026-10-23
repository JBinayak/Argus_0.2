# WHO resolution experiment: preliminary result

**Later update, 2026-10-07:** the complete run has now been transferred and checked. See the [reviewed result](who-resolution-review.md) for full control validation, raw-response integrity and locally reproduced scores. The text below preserves the earlier terminal-only review and its then-outstanding retrieval steps.

Reviewed 2026-10-07 from the user's pasted Hopper terminal output. Run directory: `/home/sandb/argus-qwen/outputs/who_resolution_0q6ydghn`. The printed data and interval calculations are preserved in [the terminal review JSON](../data/evaluations/who-resolution-0q6ydghn-terminal-review.json). The unchanged pasted log is archived locally at `outputs/hopper/who_resolution_0q6ydghn-terminal.txt`.

**Decision from the available evidence: keep the baseline for now. Higher full-frame resolution did not solve the four missed rubbing techniques and increased cost.** The formal comparison and experimental-control validation still need the original `run.json`; this review does not reconstruct its missing fields.

## What completed

Both preprocessing conditions passed all nine windows. Actual dimensions were 576 × 320 and 1152 × 640, with 20 frames per ten-second window and 14 in the final seven-second window. Prompt hashes match between conditions and match the local unchanged WHO prompt. Ordinary input sizes rose from 2,427 to 7,827 tokens; final-window sizes rose from 1,861 to 5,641.

The log reports all 18 inference windows completed with zero structure errors. The fresh baseline's printed intervals, labels, sides and visibility match the historical run exactly. This establishes repeatability of those printed fields, not equality of raw responses or full remote metadata. The sampling-option warning did not prevent completion.

## Comparison against reviewer timestamps

All times are trimmed-clip seconds. Every second is counted once; conflicting windows remain separate. Reviewer wetting and rinsing are compared with the model's broader `water_contact` label, without awarding phase recognition. Gaps remain unlabelled.

| Measure | Fresh baseline | Higher resolution |
| --- | ---: | ---: |
| Correct-label seconds with unanimous active-window agreement | 27.4 | 27.9 |
| Correct seconds for dorsum, finger-back, thumb and fingertip rubbing, even allowing any matching window | 0.0 / 28.1 | 0.0 / 28.1 |
| Correct seconds for those four techniques after excluding 0.5 s at each segment boundary | 0.0 / 24.1 | 0.0 / 24.1 |
| Hidden/unclear time with at least one claimed procedure action | 4.8 / 7.7 | 4.0 / 7.7 |
| Hidden/unclear time with any explicit `insufficient_visibility` prediction | 0.0 | 0.0 |
| Conflicting model-window seconds | 2.0 | 4.0 |
| Unique clip time with no proposal from any window | 0.0 | 0.6 |
| Missing proposal time summed over windows | 0.0 | 0.8 |
| Generation duration, as printed | 56.7 s | 73.0 s |
| Peak allocated GPU memory, as printed | 19.5 GiB | 22.0 GiB |

Unanimous disagreement is 41.6 seconds for the baseline and 38.5 for higher resolution. Higher resolution also has 4.0 conflicting seconds and 0.6 uncovered seconds, so the 3.1-second reduction in unanimous disagreement is not equivalent to that much additional correct recognition. These are provisional agreement durations on a development clip, not general accuracy estimates.

Reported generation duration increased by approximately 29%; peak allocated memory increased by 2.5 GiB. Both values use rounded terminal summaries. Reserved memory, condition wall times, per-window timings and exact load duration are not available in this log.

## Important label changes

- **Rubbing techniques still fail.** Dorsum, finger-back and thumb intervals remain predominantly palm rubbing. Higher resolution predicts `rub_finger_backs` at 48.0–53.8, but the reviewer identifies fingertip rubbing at 47.8–53.1, followed by transition and rinsing. This is a misclassification, not recovery of the finger-back step at 33.3–40.5. During 48–50, it also conflicts with the other window's palm-rubbing prediction.
- **Tap closure is partly localized.** Higher resolution predicts `close_tap_with_towel` at 69–71 versus reference 68.8–69.7. It correctly overlaps 0.7 seconds of closure, but misses the first 0.2 seconds and extends 1.3 seconds into withdrawal/finish. This is a useful class-specific change with an oversized interval.
- **Wetting timing improves locally.** Window 1 predicts contact at 5.8–9.8 rather than 5–9. The overlapping window still extends contact to 10.8, including the reviewer transition at 9.8–10.8. Better timing in one window does not remove overextension in another.
- **Visibility remains unresolved.** Neither condition predicts `insufficient_visibility`. The 0.8-second reduction in unsupported action credit partly reflects the newly unlabelled 14–14.2 interval; it must not be interpreted as equivalent improvement in correct abstention.
- **Gaps are real despite zero structure errors.** Higher resolution leaves window 1's 9.8–10 unlabelled, although window 2 covers it. Window 2 additionally leaves 10.8–11, 13.2–13.4 and 14–14.2 unlabelled, producing 0.6 unique uncovered seconds. The structure validator permits such non-overlapping gaps.
- **Conflicts increase.** Higher-resolution windows disagree at 32–33 (`transition` versus `idle`), 48–50 (`rub_palms` versus `rub_finger_backs`) and 65–66 (`dry_hands` versus `transition`).

The declared candidate-improvement rule is not met: correct coverage of the four missed techniques remains zero and higher-resolution predictions contain gaps. No additional resolution increase or automatic use of these labels for training is justified by this run. This does not isolate whether the remaining cause is temporal sampling, prompting, visual context or model capability.

## Finish the review without rerunning inference

On Hopper, use the completed run's original JSON:

```bash
cd ~/argus-qwen
source .venv/bin/activate
python experiments/who-resolution-v1/scripts/compare_who_resolution.py --run outputs/who_resolution_0q6ydghn
```

This writes the formal `comparison/report.md` and `comparison/comparison.json` after validating full recorded controls and prompts. It preserves response gaps.

On the Mac, copy the completed run back to the existing ignored output directory:

```bash
scp -r sandb@143.226.27.44:~/argus-qwen/outputs/who_resolution_0q6ydghn /Users/binayakgurubacharya/git/Argus_0.2/outputs/hopper/
```

The directory contains the original `run.json`, both conditions' proposal JSON/raw responses, and the formal comparison once generated. That allows full provenance and evidence review without another Qwen run. Reference boundaries and unknown receiving-hand sides remain provisional.
