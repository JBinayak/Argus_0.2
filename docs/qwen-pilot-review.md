# Qwen video pilot review

Updated: 2026-10-08. Video inference is working; annotation quality is not approved.

The [verified hand-focused result](who-hand-crops-review.md) covers `who_hand_crops_9iemx9ki`: all 18 raw responses and 97 input PNGs pass integrity checks, and the complete comparison reproduces locally. The fresh full-frame baseline matches the earlier verified predictions, while hand-focused input drops rubbing recognition from 2/5 to 0/5 by losing correct palm and dorsum classifications. Both hidden controls still abstain correctly. The candidate gate fails; retain full-frame 2 fps for development. Saved views show no obvious added digit loss. The native probe narrows the unresolved Mac/Hopper RGB mismatch to a stage before cropping/resizing. Human reference adjudication and evaluation on a separately reviewed performance remain necessary. Training approval remains false.

The [verified paired sampling result](who-sampling-review.md) covers `who_sampling_5fqp7itc`: all 18 raw responses and recorded controls pass local checks, and the complete comparison reproduces locally. Both 2 fps and 8 fps recognize 2/5 rubbing examples, and denser sampling loses one correct hidden-control abstention by labeling hidden hands `idle`. Generation takes 36.65% longer with 0.74 GiB more peak allocated GPU memory. The candidate gate fails; retain 2 fps for development. Training approval remains false.

The [paired resolution run's reviewed result](who-resolution-review.md) covers `who_resolution_0q6ydghn`: downloaded metadata and all 18 raw responses pass local integrity checks, and the full comparison reproduces locally. Additional full-frame detail did not recover the four missed techniques at their correct times, increased generation cost and introduced gaps. Retain 576 × 320 for development; automatic annotation remains unapproved.

The [verified short-excerpt review](who-technique-excerpts-review.md) checks the complete `who_technique_excerpts_rci526ug` diagnostic. All nine raw responses and recorded controls pass, and the evaluation reproduces locally. Palm and dorsum examples match, while thumb, finger-back and fingertip examples remain misclassified even without boundary discovery. Both hidden controls correctly abstain. Generation took 14.03 seconds, with 18.95 GiB peak allocation.

## First successful run

User supplied the Hopper terminal results for `who_video_smoke_hno1n8j_`:

- RTX 5090; Qwen3-VL-32B-Instruct, NF4 with BF16 compute.
- WHO trimmed clip, seconds 0–16 (original video seconds 10–26).
- 32 sampled frames, model input 576 × 320, 3,274 input tokens.
- Model loading approximately 47 seconds; generation 12.4 seconds.
- Peak allocated GPU memory 19.9 GiB; peak reserved memory 20.3 GiB.
- Model returned a valid JSON array. The original validator expected an object containing `segments` and rejected its outer shape.
- Raw response remains in `/home/sandb/argus-qwen/outputs/who_video_smoke_hno1n8j_/response.txt` on Hopper.

These measurements cover this short input only, not full-video capacity or labeling accuracy. The sampling-settings warning did not prevent generation.

## Visual spot-check

Inspected the same 32 native frames selected by the runner. The local contact sheet is `videos/review/01_smoke_review.jpg`. Times below are observed sample times relative to the trimmed clip, not reviewed frame-exact annotation boundaries.

| Observed samples | Visible evidence | Concern with model output |
| --- | --- | --- |
| 0–2.52 s | Approach to sink and reaching toward tap | No hand-wetting evidence yet |
| 3.52–5.52 s | Tap operation and water flow; hands not yet under stream | Model begins `wet_hands` at 2.8 s and `rinse_hands` at 3.8 s, prematurely crediting water contact |
| 6–9.52 s | Hands contacting water before the observed soap application | This is initial wetting context; model calls it `rinse_hands` |
| 10–10.52 s | Hands withdraw and transition from water | Transition should not automatically receive wetting/rinsing credit |
| 11–13 s | Dispenser interaction with a receiving hand | Application proposal is broadly consistent; anatomical side and exact boundaries need review |
| 13.52–15 s | Hands outside the camera frame | Model calls this `idle` and infers departure; action is unobservable |
| 15.52 s | Hands reenter the frame | One sampled frame does not establish rubbing motion |

The full-procedure training dataset must not use these model labels as ground truth.

## Second run: action definitions

The runner now accepts either the canonical object or a top-level array, applies the same segment checks to both, and preserves raw output. `--validate-only RESPONSE` checks a saved response without loading CUDA or Qwen; it does not correct its labels or approve them.

Prompt version `2_action_definitions` distinguishes tap operation, actual water contact, initial wetting versus rinsing, and hidden hands versus observed inactivity. The revised prompt does not contain this clip's timestamps or expected segment list.

User supplied results for `who_video_smoke_mt0ywzj5`, using the same clip, sampling and pixel budget:

- 3,462 input tokens, approximately 45 seconds loading, 13.9 seconds generation.
- Peak allocated 20.0 GiB; reserved 20.5 GiB.
- JSON object and structure validation passed.
- Tap operation at 2.8–3.8 s is now `other_action`; the hidden-hands interval is now `insufficient_visibility`.
- Incorrect water-contact timing persists: `wet_hands` at 3.8–5 s contradicts inspected frames showing tap interaction and no hands under the stream.
- Incorrect phase label persists: `rinse_hands` at 5–10.8 s includes the initial wetting phase before observed soap application.
- The new `right` side assignment for soap receipt has not been validated; format validity does not establish anatomical sidedness.

The change improved some labels but did not establish reliable automatic annotation. Do not compute dataset accuracy from these two prompts on one short excerpt.

## Water-contact diagnostic

`scripts/qwen_water_contact_check.py` queries seven still frames independently, asking only whether visible hands actually contact running water. It uses the same 4-bit model, once per run, with two image pixel budgets: 192 and 512 spatial tokens before processor overhead (the lower budget yields the prior 576 × 320 frame size). It saves actual processed sizes, prompts, responses, frame images, timestamps and model/package details. No expected answers or preceding responses are supplied to the model.

Reviewed comparison anchors, in trimmed-video seconds:

| Frame times | Reference observation |
| --- | --- |
| 3.52, 4.52, 5.52 | Tap interaction / reaching, without visible hand–water contact |
| 6.52, 8.52 | Visible hand–water contact |
| 11.52 | Soap-dispenser interaction, no visible hand–water contact |
| 13.52 | Hands out of view; contact cannot be judged |

User supplied completed results for `who_water_contact_7vt8t7kb`. Both resolution conditions matched all seven reviewed categorical contact decisions (`no, no, no, yes, yes, no, unclear`). Peak allocated GPU memory was 18.8 GiB. There was no difference in these categorical answers between resolutions. Some explanatory prose still infers unsupported details, such as apparent dryness or movement from a still image; agreement of the contact field does not validate every statement in the evidence text.

This is a small diagnostic, not a held-out benchmark. Comparing the two still-image conditions can indicate sensitivity to resolution. Comparing still-image answers with earlier video answers also changes the prompt and temporal context, so it cannot isolate a single cause. It cannot assess rubbing motion or establish whether contact is wetting or rinsing. Those phase labels still require reviewed procedure context. The ignored sampling-option warning and the reported slower bitsandbytes kernel fallback did not stop this run.

## Full WHO pilot proposals

The runner, `scripts/qwen_label_who_pilot.py`, uses the verified 71-second WHO trim at the current 2fps / 576 × 320 input setting. It loads Qwen once and processes nine 10-second windows with 2-second overlap; the last window is 64–71 seconds. Overlapping predictions remain separate, with original/window-relative timestamps and raw responses preserved. They must not be concatenated into training labels or summed as credited duration.

The observation vocabulary temporarily replaces `wet_hands` and `rinse_hands` with `water_contact`. This is a proposal-stage evidence label, not a change to the final Argus action taxonomy. A reviewer must use the wider visible sequence to assign the phase; chronology alone does not prove it. Other techniques remain temporal observations, with explicit abstention for inadequate visibility. This change is a candidate workflow, not a demonstrated fix for temporal localization.

Outputs include `run.json`, raw per-window response files and `review_proposals.json`. Every proposal is marked pending review and not approved for training; format failures and generation limits are recorded.

### Completed full-clip run and decision

The user supplied the terminal summaries for `who_full_pilot_odaga2ci` (the same output was pasted twice; this is one run). All nine windows completed, with zero structure errors and 19.5 GiB peak allocated memory. Model loading took approximately 46 seconds. The full remote JSON and per-segment evidence text have not been retrieved; this review uses the supplied summaries and local footage.

The runner labels essentially all visible rubbing as `rub_palms`. It predicts none of `rub_dorsum`, `rub_interlaced_palms`, `rub_finger_backs`, `rub_thumb`, or `rub_fingertips`. Direct frame checks establish that at least some of these distinctions are visibly present and missed:

| Sampled clip times | Visual observation | Model proposal |
| --- | --- | --- |
| 14, 14.52, 15 s | Hands outside the image; insufficient evidence to credit rubbing | Window 2 credits `rub_palms` from 14 s |
| 21, 22, 23 s | Palm rubbing the back of the opposite hand (`rub_dorsum`) | Window 3 labels the entire 16–26 s as `rub_palms` |
| 48, 49, 50 s | Fingertips contacting and moving against the opposite palm (`rub_fingertips`) | Window 7 labels 48–53 s as `rub_palms` |

Overlap conflicts also remain: 9–10 s is `other_action` in window 1 and `water_contact` in window 2; 32–33 s is `rub_palms` in window 4 and `idle` in window 5. The phase-neutral vocabulary does not by itself fix timing, visibility or technique recognition.

Selected reference observations and provenance are saved in `data/annotations/who-pilot-review-anchors.json`. These are assistant-reviewed spot checks with human review pending, not a complete ground-truth annotation or frame-exact boundaries. Supporting contact sheets are in `videos/review/01_technique_errors.jpg` and `videos/review/01_technique_details.jpg`.

**Decision:** the pipeline works operationally, but this Qwen configuration is not validated for automatic fine-grained technique labeling. Do not scale it to all videos as a source of training labels. Build a corrected reference annotation for the WHO clip, including unknown/occluded intervals, independent of Qwen's proposed sequence. Then evaluate any proposed improvement (such as hand-focused input, more temporal detail or example-guided classification) against reviewed clips from another performance before relying on it. The earlier successful water-contact still-image check does not establish adequate resolution or temporal detail for finger-level technique recognition.

## Prepared reference draft

The [2026-10-05 Qwen error report](who-qwen-error-report.md) quantifies the saved WHO run against the received reviewer submission: four distinct rubbing labels are absent, hidden intervals receive unsupported rubbing/drying credit, and overlapping windows conflict over two unique seconds. Its exact method and timing comparisons are reproducible from the preserved inputs; this remains a provisional development diagnostic.

On 2026-10-05, the user supplied [video 1's reviewer timestamps](who-reviewer-return.md): 24 consecutive intervals covering the complete 71-second trim, including distinct rubbing techniques and hidden-hands intervals. The raw return is preserved in `data/annotations/who-reviewer-return.json`; final adjudication and training approval remain pending. It must not be treated as a blind independent annotation or a held-out benchmark.

The [WHO first-pass review guide](who-first-pass-review.md) now covers the entire 71-second trim. Its 26 segments distinguish visible rubbing techniques and preserve camera-cut intervals as unobservable. `data/annotations/who-first-pass-draft.json` records evidence and uncertainty, with all human reviews pending and training approval false. The local review page supports segment playback, edits, confirmation, unresolved notes and JSON export. Boundary and side-specific review remains necessary.
