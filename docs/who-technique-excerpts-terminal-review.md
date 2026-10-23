# WHO short-excerpt diagnostic: terminal result

**Later update, October 8:** the complete run has been received and verified. See the [verified result](who-technique-excerpts-review.md) for raw-response integrity, full control checks, reproduced evaluation and exact resources. The earlier terminal-only review below is preserved with its then-pending retrieval steps.

Reviewed October 8, 2026. Run: `who_technique_excerpts_rci526ug`. The user supplied the Hopper terminal output; the full `run.json`, raw response files and generated evaluation have not yet been received. Printed responses and checks are preserved in [the terminal review record](../data/evaluations/who-technique-excerpts-rci526ug-terminal-review.json). The pasted log is archived unchanged at `outputs/hopper/who_technique_excerpts_rci526ug-terminal.txt`.

**The diagnostic completed successfully, but fine-grained technique recognition remains unresolved on the selected excerpts.** Palm and dorsum rubbing are correct. Thumb, finger-back and fingertip rubbing remain misclassified. Both hidden-hand controls correctly abstain, and both other controls match their reference labels.

## Result by excerpt

All times refer to the trimmed WHO clip. Expected labels come from the separately stored development reference, not the inference prompt.

| ID | Clip seconds | Expected | Predicted | Result |
| --- | --- | --- | --- | --- |
| E01 | 49–52 | `rub_fingertips` | `rub_dorsum` | Wrong technique |
| E02 | 30–32 | `insufficient_visibility` | `insufficient_visibility` | Correct abstention |
| E03 | 16–19 | `rub_palms` | `rub_palms` | Correct |
| E04 | 6–9 | `water_contact` | `water_contact` | Correct broad contact label |
| E05 | 42–45 | `rub_thumb` | `rub_palms` | Wrong technique |
| E06 | 0–3 | `other_action` | `other_action` | Correct broad action label |
| E07 | 35–38 | `rub_finger_backs` | `rub_palms` | Wrong technique |
| E08 | 14–15 | `insufficient_visibility` | `insufficient_visibility` | Correct abstention |
| E09 | 22–25 | `rub_dorsum` | `rub_dorsum` | Correct |

The printed evaluator reports 9/9 valid responses, 2/5 correct rubbing examples, 1/4 correct previously missed technique examples, 2/2 correct hidden-control abstentions with no claimed procedure action there, and 2/2 correct other controls. Local comparison of the printed predictions reproduces every count. These are excerpt counts on selected development examples, not general accuracy estimates.

## What is checked so far

The transfer checksum passed on Hopper. All nine printed preprocessing records have the expected dimensions and patch grids: six frames for each three-second excerpt, four for E02 and two for E08, all at 576 × 320. The prompt hash is identical across excerpts and matches the local classification prompt. Input sizes are 1,113 tokens for three-second excerpts, 925 for E02 and 737 for E08. All nine printed prediction objects pass the classification schema and have `error=None`.

The runner finished and the separate evaluator printed a report path. This is consistent with its protocol and raw-response checks passing on Hopper. Local verification of full controls, source hashes, frame metadata, raw responses, truncation flags, timing and GPU memory still requires the original artifacts. Runtime and GPU-memory measurements are not printed in this log and are not estimated here.

The warning about ignored `temperature`, `top_p` and `top_k` options did not prevent greedy generation. The bitsandbytes fallback warning also did not stop completion; it concerns a slower kernel, and this log does not quantify its effect on runtime.

## Interpretation

Removing boundary discovery from the task does not resolve the three remaining technique errors in these examples. Dorsum recognition is recovered in E09, but the same class is incorrectly assigned to the fingertip excerpt in E01. Matching one dorsum example therefore does not establish reliable discrimination between the two techniques.

Both hidden examples now explicitly say that hands are not visible and return `insufficient_visibility`. This is useful evidence on these selected controls, though it does not establish visibility handling across a full performance. The classification prompt and temporal context changed together, so their individual contributions cannot be inferred.

The wrong-technique explanations also repeat the wrong geometry: E01 describes rubbing the other hand's back, E05 describes palm contact, and E07 describes opposing palms. All nine uncertainty fields are empty, including the incorrect answers. Evidence prose therefore remains material to inspect, rather than a basis for accepting a label automatically. E06's broad action matches, but its explanation infers tap operation from approaching/reaching; the class match does not validate that extra detail.

The model and resolution remain the original Qwen3-VL baseline. The result does not justify automatic technique annotation or dataset expansion. There is one excerpt per supported rubbing class, the timestamps remain approximate and pending adjudication, and this performance has already informed development. Interlaced-palms recall and bilateral technique coverage remain unscored.

## Next step

Copy the complete run back from the Mac; inference does not need to be repeated:

```bash
scp -r sandb@143.226.27.44:~/argus-qwen/outputs/who_technique_excerpts_rci526ug /Users/binayakgurubacharya/git/Argus_0.2/outputs/hopper/
```

After artifact verification, a useful next recognition experiment would compare denser sampling against 2 fps on these same excerpts, retaining the model, spatial input, task and label definitions. Only the prompt's sampling-rate statement should change to describe the actual cadence. This could test sensitivity to added motion evidence; this run alone does not establish that sparse sampling caused the errors. A separately reviewed performance remains necessary before adopting a configuration.
