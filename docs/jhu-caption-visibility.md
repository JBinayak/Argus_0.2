# Caption and visibility diagnostic

This experiment isolates two questions raised by the Johns Hopkins baseline: dependence on instructional captions, and the failed hidden-hands abstention. Its [frozen specification](../data/experiments/jhu-caption-visibility-v1.json) defines a 2 × 2 comparison on the same 13 excerpts. No training or weight updates occur.

| Condition | Input | Prompt |
| --- | --- | --- |
| full_original | Verified original Hopper frames | Original classifier prompt |
| masked_original | Black footer mask | Original classifier prompt |
| full_visibility | Verified original Hopper frames | Original prompt plus explicit absent-hands instruction |
| masked_visibility | Black footer mask | Original prompt plus explicit absent-hands instruction |

All four conditions reuse the 44 PNG images captured by the verified `jhu_reviewed_excerpts_7fkt36ng` run. Their native sampling, dimensions, source-video identity and original-time mapping are unchanged. Prior `run.json`, PNG file hashes and decoded RGB hashes must match before inference. This avoids the unresolved Mac/Hopper decoding difference. The model loads once, and condition order rotates across excerpts according to the frozen 52-case schedule.

The mask replaces rows 268–319 of the 576 × 320 RGB input with black. No resizing or cropping occurs. Every pixel above row 268 remains identical. The footer contains the visible technique instructions. Masking also removes scene/hand pixels in that footer; therefore a performance change is evidence about that region, not definitive proof of text-only causation. Text elsewhere in the scene, including the wall poster, remains. The inspected hand-contact regions lie above the footer, though wrists/forearms can extend into it.

The added prompt explicitly requires `insufficient_visibility` when relevant hands are absent, and limits `idle` to visibly present hands at rest. All action definitions, output fields, sampling, model/environment, generation parameters and input sizes remain unchanged. The original-prompt and modified-prompt results are scored separately. There is no rule that rewrites a model response using the expected annotation.

The runner saves 176 condition input PNGs, 52 raw responses, per-case preprocessing and generation measurements, and control/source hashes. The separate scorer reads expected labels only after inference, verifies each captured image against the exact specified transformation of the prior Hopper input, reparses every raw response, and records gains/losses for each factor. Invalid and truncated responses count as failures, including on hidden controls.

## Reproduction

Use the original Hopper environment and keep the verified prior output directory available:

```bash
cd ~/argus-qwen
source .venv/bin/activate
bash experiments/jhu-caption-visibility-v1/scripts/hopper/run_jhu_caption_visibility.sh "$PWD"
```

The packet is `outputs/hopper/jhu-caption-visibility-v1.zip`, with archive SHA-256 `b9dc54d9207c4b7776f64b13f418d34ff1c07b0a58ecef7caa77dff9f91125e0`. It is frozen independently of the previous baseline packet and references. Four automated tests cover approved-label scope, rejection of partial visibility, exact mask boundaries, invalid hidden-output scoring and mismatched condition pixels.

## October 9 verified results

The run completed on Hopper as `jhu_caption_visibility_8ii7o7wx`. Its fresh full-frame original-prompt control matches all 13 prior action labels. All 52 responses are structurally valid. The [scored evaluation](../data/evaluations/jhu-caption-visibility-8ii7o7wx.json) and [archive verification](../data/evaluations/jhu-caption-visibility-8ii7o7wx-verified-review.json) preserve every case and its provenance.

| Condition | Correct | Rubbing | Fingertips | Hidden abstention | Other controls |
| --- | --- | --- | --- | --- | --- |
| full_original | 10/13 | 7/9 | 0/2 | 0/1 | 3/3 |
| masked_original | 4/13 | 0/9 | 0/2 | 1/1 | 3/3 |
| full_visibility | 10/13 | 7/9 | 0/2 | 0/1 | 3/3 |
| masked_visibility | 4/13 | 0/9 | 0/2 | 1/1 | 3/3 |

Removing the footer loses all seven previously correct rubbing labels under both prompts. Masked J02, J03, J04, J08 and J10 become `water_contact`; masked J06, J07 and J09 become `rub_palms`; masked J05 becomes `rub_finger_backs`. Many explanations assert water contact even though hands rub beside the stream. Both fingertip examples remain wrong in every condition.

Masking also changes the empty-sink J13 from `idle`/`clear` to `insufficient_visibility`/`insufficient`, under both prompts. The additional visibility instruction changes **no action label** at either mask setting and fails to correct the unmasked hidden case. It is not a demonstrated fix. One negative example is insufficient to establish general visibility reliability.

This large, reproducible footer effect is consistent with caption dependence. It does not isolate text from every other pixel in the masked band, nor establish that every originally correct response came from reading captions. All 44 distinct masked inputs were visually inspected: the technique contact regions remain above the mask, while some wrist/forearm or scene pixels are removed. Other scene text remains visible. The original 7/9 result cannot be treated as demonstrated recognition from hand motion alone.

Generation across the 52 cases took 76.43 seconds, model loading 41.78 seconds, and recorded per-case preprocessing 1.30 seconds total. Peak allocated/reserved GPU memory was 18.98/19.38 GiB.

The downloaded 24,684,080-byte archive has SHA-256 `40ed13e83955becee3ffab7845a0b99a7143dca586326d8fee892b6e938eb99a`. All 231 files were preserved: 176 input PNGs, 52 raw responses, `run.json`, and two evaluation files. Every condition PNG was verified pixel-for-pixel against its exact transformation of the previous Hopper input. Local scoring reproduces the complete Hopper evaluation except its timestamp, and the report is identical. The run log records all 52 successful preprocessing checks. Nine relevant automated tests pass.

## Decision and next work

The [27 curated reviewed intervals](pilot-training-label-approval.md) remain approved for supervised development. Automatic Qwen predictions, explanations and side labels remain unapproved. Keep the original baseline as a recorded development comparator; neither this footer mask nor the additional prompt establishes a reliable automatic labeling pipeline.

Move to preparing text-clean supervised training clips from the approved intervals and expanding reviewed independent performances, including negative visibility examples. Keep both current source performances and all their derivatives in the training development groups once used for fitting. Reserve separate performances for evaluation; 27 intervals from two demonstrations are a small pilot, not evidence of generalization. This step approved labels and completed inference diagnostics; it did not start a training job.
