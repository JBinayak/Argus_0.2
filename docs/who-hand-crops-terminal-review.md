# WHO hand-focused input: terminal result

**Later update, October 8:** the complete archive has been received and verified. See the [verified archive review](who-hand-crops-review.md) for raw-response and PNG integrity, reproduced comparison, exact resources and native-probe pixel checks. The earlier terminal findings and then-pending transfer instructions below are preserved.

Reviewed October 8, 2026. Run: `who_hand_crops_9iemx9ki`. The user supplied the completed Hopper terminal output, archived unchanged at `outputs/hopper/who_hand_crops_9iemx9ki-terminal.txt`. Printed observations and independently checked counts are preserved in [the review record](../data/evaluations/who-hand-crops-9iemx9ki-terminal-review.json). The complete run folder has not yet been received locally.

**Retain the full-frame 2 fps development baseline. This hand-focused configuration drops rubbing recognition from 2/5 to 0/5 and fails the predeclared candidate gate.** Automatic annotation and training remain unapproved.

## Printed comparison

| Measure | Fresh full-frame 2 fps | Hand-focused 2 fps |
| --- | ---: | ---: |
| Valid responses reported by comparator | 9/9 | 9/9 |
| Correct rubbing examples | 2/5 | 0/5 |
| Correct previously missed examples | 1/4 | 0/4 |
| Correct thumb/finger-back/fingertip examples | 0/3 | 0/3 |
| Correct hidden-control abstentions | 2/2 | 2/2 |
| Hidden controls with claimed procedure action | 0 | 0 |
| Correct other controls | 2/2 | 2/2 |

| ID | Clip seconds | Expected | Full-frame | Hand-focused |
| --- | --- | --- | --- | --- |
| E01 | 49–52 | `rub_fingertips` | `rub_dorsum` | `rub_finger_backs` |
| E02 | 30–32 | `insufficient_visibility` | `insufficient_visibility` | `insufficient_visibility` |
| E03 | 16–19 | `rub_palms` | `rub_palms` | `rub_dorsum` |
| E04 | 6–9 | `water_contact` | `water_contact` | `water_contact` |
| E05 | 42–45 | `rub_thumb` | `rub_palms` | `rub_fingertips` |
| E06 | 0–3 | `other_action` | `other_action` | `other_action` |
| E07 | 35–38 | `rub_finger_backs` | `rub_palms` | `rub_palms` |
| E08 | 14–15 | `insufficient_visibility` | `insufficient_visibility` | `insufficient_visibility` |
| E09 | 22–25 | `rub_dorsum` | `rub_dorsum` | `rub_finger_backs` |

All nine fresh full-frame prediction objects, including evidence and uncertainty, match the earlier verified short-excerpt baseline. Hand-focused input loses the two correct rubbing examples: E03 palms becomes dorsum, and E09 dorsum becomes finger backs. Thumb, finger backs and fingertips remain wrong. Producing fingertip or finger-back labels in other excerpts does not recover those techniques at their correct times.

Both hidden controls and the other-action pass-through retain identical predictions in both conditions. Water contact also remains correct. All 18 uncertainty fields are empty, including all five incorrect cropped rubbing responses; their explanations describe the predicted wrong geometry and do not validate it.

## Checks and limits

The terminal reports a successful bundle checksum, fresh extraction, preflight for all 18 inputs, completed inference and a separate comparator result of `Candidate gate: False`. Local checks validate the printed schema, shape, grid, prompt hash and token ceiling and reproduce every printed summary count against the development reference.

Both conditions have identical printed input-token counts per excerpt. Three-second excerpts use six frames, `[6, 3, 320, 576]`, grid `[3, 20, 36]` and 1,113 tokens. E02 uses four frames, grid `[2, 20, 36]` and 925 tokens; E08 uses two frames, grid `[1, 20, 36]` and 737 tokens. All 18 prompt hashes match the prepared 2 fps prompt.

The reported validity and hidden-control checks pass. The remaining-three improvement and no-regression checks fail. The completed comparator is consistent with its on-Hopper artifact checks succeeding, but local verification still requires original `run.json`, all raw responses, saved PNGs, native probe, package/model provenance, source hashes, execution controls and truncation flags. Printed Python dictionaries are not original raw model responses.

Exact generation, preprocessing and GPU memory measurements are absent from the paste. Checkpoint-load progress is not used as an exact timing measurement. Ignored sampling flags and the bitsandbytes slower-kernel fallback did not stop completion; their runtime impact remains unmeasured here.

This tests the six fixed crop rectangles and their aspect fitting, padding, background removal and relative scale together. It does not establish that cropping generally harms recognition. The [protocol](who-hand-crops-experiment.md) documents modest scale gains and no vertical gain for E05/E09. The saved Hopper input views still need inspection, including the previous unresolved Mac/Hopper RGB difference. These PNGs capture images supplied to preprocessing, not processor tensors.

These are selected excerpts from one previously inspected development performance, with approximate reference boundaries pending adjudication. Interlaced-palms recall, bilateral coverage, water phase and full-video localization remain unscored. No held-out accuracy estimate follows from this result.

## Return the complete artifacts through VS Code

Run in the VS Code terminal connected to Hopper:

```bash
cd ~/argus-qwen/outputs
tar -czf who_hand_crops_9iemx9ki.tar.gz who_hand_crops_9iemx9ki
```

Download the archive through VS Code Explorer and provide it for local verification. Keep the entire `inputs/` directory: the comparator requires all 96 input PNGs and the native probe. The complete folder also contains the raw responses and comparison artifacts. Inference does not need to be repeated.
