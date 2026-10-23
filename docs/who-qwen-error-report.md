# Video 1: Qwen error report

Generated 2026-10-05. Provisional comparison against the user-supplied reviewer timestamps.

Qwen collapses dorsum, finger-back, thumb and fingertip rubbing into palm rubbing. It produces none of those four technique labels, never abstains for insufficient visibility, and misses towel-mediated tap closure. Water contact and soap application fare better, but their timing is imperfect.

## Sources and scope

- Reference: [24 reviewer intervals](../data/annotations/who-reviewer-return.json), covering the complete 71-second WHO trim.
- Predictions: [nine saved Qwen windows](../data/annotations/who-qwen-terminal-proposals.json), run `who_full_pilot_odaga2ci`. These are terminal transcriptions; the remote raw JSON, explanations and confidence scores are unavailable.
- Machine-readable results: [interval comparisons and totals](../data/evaluations/who-qwen-error-report.json).
- All times are trimmed-clip seconds. Add 10 seconds for the original source. Reference/model clip identity, duration and offset agree.

The reviewer had access to existing proposals, timestamps remain approximate, and this footage already informed debugging. These results describe this run on this clip; they are not an independent accuracy benchmark. Anatomical side coverage, phase recognition, technique quality and clinical correctness are not scored.

## How overlap and labels are handled

The nine windows span 87 window-seconds, but the clip has only 71 seconds. Integration uses every reference/prediction boundary with half-open intervals. Each second is counted once. When windows agree, their label is compared with the reference; when they disagree, the interval remains a conflict without selecting a winner.

For action comparison only, reference `wet_hands` and `rinse_hands` map to `water_contact`, the broader observation label Qwen was asked to emit. This credits visible contact agreement and cannot establish that Qwen distinguished wetting from rinsing. All other action names are compared directly. `transition`, `idle` and `insufficient_visibility` remain distinct.

| Unique clip time | Seconds |
| --- | ---: |
| Windows unanimously match the comparison label | 27.4 |
| Windows unanimously disagree with the comparison label | 41.6 |
| Windows conflict; at least one matches | 0.8 |
| Windows conflict; none matches | 1.2 |
| Uncovered | 0.0 |
| Total | 71.0 |

16.0 unique seconds have two active windows. Conflict durations total 2.0 seconds. These agreement totals are a descriptive diagnostic under the stated label mapping, not general model accuracy.

## Technique errors

| Reviewer technique | Clip interval | Reference seconds | Any correct prediction | Duration-weighted Qwen labels |
| --- | --- | ---: | ---: | --- |
| `rub_palms` | 15.4–20.2 | 4.8 | 4.8 s | `rub_palms` 4.8 s |
| `rub_dorsum` | 20.2–29.5 | 9.3 | 0.0 s | `rub_palms` 9.3 s |
| `rub_finger_backs` | 33.3–40.5 | 7.2 | 0.0 s | `rub_palms` 7.2 s |
| `rub_thumb` | 41.0–47.3 | 6.3 | 0.0 s | `rub_palms` 6.3 s |
| `rub_fingertips` | 47.8–53.1 | 5.3 | 0.0 s | `rub_palms` 5.2 s; `water_contact` 0.1 s |

The four missed techniques occupy 28.1 seconds: 28.0 seconds are labeled palm rubbing, and the final 0.1 second of fingertip rubbing is labeled water contact. Their correct-label coverage is zero even if any overlapping window could earn a match. Excluding the first and last 0.5 second of each of these four segments leaves 24.1 seconds, still with zero correct-label coverage. Thus, this failure persists away from approximate boundaries.

Qwen emits palm rubbing across union intervals 14.0–29.8 and 32.0–53.0: 36.8 unique seconds, of which only 4.8 coincide with reviewer palm rubbing. The remaining 32.0 seconds include other techniques, hidden hands and transitions. Union support includes a disputed palm/idle prediction at 32–33 seconds.

Neither the reference nor Qwen contains `rub_interlaced_palms`. That class has no reference support here, so its recall is undefined. Dorsum rubbing with interlaced fingers does not establish interlaced palm-to-palm rubbing; a camera cut does not establish an omitted step.

## Hidden-hands errors

| Reviewer unclear/hidden interval | Qwen output within interval | Seconds with any claimed procedure action |
| --- | --- | ---: |
| 13.3–15.4 | 13.3–14.0: transition; 14.0–15.4: rub_palms | 1.4 |
| 29.5–32.8 | 29.5–29.8: rub_palms; 29.8–32.0: transition; 32.0–32.8: idle / rub_palms | 1.1 |
| 62.3–63.0 | 62.3–63.0: dry_hands | 0.7 |
| 64.6–66.2 | 64.6–66.0: dry_hands; 66.0–66.2: dry_hands | 1.6 |

No window predicts `insufficient_visibility` anywhere in the 7.7 seconds marked unclear/hidden. At least one window claims rubbing or drying during 4.8 of those seconds. The remaining hidden time is labeled transition; the palm/idle conflict at 32.0–32.8 remains part of the 4.8 seconds with a claimed action. No positive coverage is established by those predictions. Clear/partial visibility outside these reference intervals is not scored because the reviewer supplied no such ratings.

## Timing and missed events

The following compares each reference event with the overlapping component of the model label’s union support. A negative delta means early; positive means late. This union is a diagnostic envelope across windows, including conflicting support; it is not a merged final prediction. Pure water-contact envelopes do not identify the wetting/rinsing phase.

| Reference event | Reference interval | Model envelope | Start delta | End delta |
| --- | --- | --- | ---: | ---: |
| `wet_hands` | 5.6–9.8 | 5.0–10.0 | -0.6 s | +0.2 s |
| `apply_soap` | 10.8–13.3 | 11.0–13.0 | +0.2 s | -0.3 s |
| `rub_palms` | 15.4–20.2 | 14.0–29.8 | -1.4 s | +9.6 s |
| `rinse_hands` | 53.5–61.8 | 53.0–62.0 | -0.5 s | +0.2 s |
| `dry_hands` | 66.2–68.8 | 62.0–69.0 | -4.2 s | +0.2 s |
| `close_tap_with_towel` | 68.8–69.7 | Not predicted | — | — |

- Water-contact onset is 0.6 seconds early for initial wetting and 0.5 seconds early for rinsing. Initial contact continues through a window conflict near withdrawal; the apparent union end at 10.0 is not a unanimous prediction.
- Soap is predicted at 11.0–13.0 versus reference 10.8–13.3, shortening the interval by 0.5 seconds.
- Palm rubbing starts 1.4 seconds before reviewer-visible palm rubbing, covers later dorsum rubbing, and is emitted again from 32.0–53.0. The large end difference reflects label collapse, not just boundary jitter.
- Drying begins 4.2 seconds early, absorbing withdrawal, hidden-hands time and towel retrieval. It ends 0.2 seconds late.
- Towel-mediated closure at 68.8–69.7 is never predicted: 68.8–69.0 is labeled drying and 69.0–69.7 other action. No closure-specific timing error can be estimated without a closure detection.

## Conflicts between windows

| Clip interval | Reference | Active predictions | Any matching label? |
| --- | --- | --- | --- |
| 9.0–9.8 | `wet_hands` | window 1: `other_action`; window 2: `water_contact` | Yes |
| 9.8–10.0 | `transition` | window 1: `other_action`; window 2: `water_contact` | No |
| 32.0–32.8 | `insufficient_visibility` | window 4: `rub_palms`; window 5: `idle` | No |
| 32.8–33.0 | `transition` | window 4: `rub_palms`; window 5: `idle` | No |

## Complete duration-weighted label comparison

For the table below only, each unique second is divided equally among active windows. When all active windows agree, their repeated label contributes one second in total; conflicting predictions split the second among windows. Each row sums to its reviewer duration. This exposes all label confusions without arbitrarily resolving conflicts.

| Reviewer action | Reference seconds | Qwen label contributions |
| --- | ---: | --- |
| `other_action` | 8.5 | `other_action` 6.3 s; `water_contact` 0.6 s; `dry_hands` 1.6 s |
| `wet_hands` | 4.2 | `water_contact` 3.8 s; `other_action` 0.4 s |
| `transition` | 3.4 | `other_action` 0.9 s; `water_contact` 0.7 s; `rub_palms` 1.4 s; `idle` 0.1 s; `dry_hands` 0.3 s |
| `apply_soap` | 2.5 | `other_action` 0.2 s; `apply_soap` 2.0 s; `transition` 0.3 s |
| `insufficient_visibility` | 7.7 | `transition` 2.9 s; `rub_palms` 2.1 s; `idle` 0.4 s; `dry_hands` 2.3 s |
| `rub_palms` | 4.8 | `rub_palms` 4.8 s |
| `rub_dorsum` | 9.3 | `rub_palms` 9.3 s |
| `rub_finger_backs` | 7.2 | `rub_palms` 7.2 s |
| `rub_thumb` | 6.3 | `rub_palms` 6.3 s |
| `rub_fingertips` | 5.3 | `rub_palms` 5.2 s; `water_contact` 0.1 s |
| `rinse_hands` | 8.3 | `water_contact` 8.3 s |
| `dry_hands` | 2.6 | `dry_hands` 2.6 s |
| `close_tap_with_towel` | 0.9 | `dry_hands` 0.2 s; `other_action` 0.7 s |

## Decision and next experiment

This configuration remains unsuitable for automatic fine-grained training labels. Prioritize distinguishing the four missed techniques and abstaining when hands are unobservable. The report does not establish whether the cause is image detail, temporal sampling, the prompt, or the model.

Keep this report as the baseline. First finalize the small boundary questions and receiving-hand metadata. Then choose a single change to test on the WHO clip, retaining the full frame alongside any hand crop and preserving hidden intervals. Freeze that setup before evaluating another performance. Video 2 can support the next development comparison, but its annotations have already been inspected and it must not be presented as an untouched final test set. Reserve an unexamined performance for that purpose.

Compare technique-specific coverage, unsupported action credit during hidden intervals, event timing and window conflicts. Side coverage stays unscored until the reference identifies receiving hands. Preserve raw per-window output for the next run.

## Reproduction

From the repository root:

```bash
python3 scripts/evaluate_who_qwen.py
python3 -m unittest discover -s scripts -p "test_evaluate_who_qwen.py"
```

The generator uses only the Python standard library, checks source/clip metadata agreement and complete per-window/reference coverage, verifies the local clip checksum when present, and writes this report plus the machine-readable results. The narrative is specific to this saved baseline, so the generator requires the recorded input file hashes and rejects changed annotations/predictions until the narrative is updated. It does not run Qwen or alter annotations.
