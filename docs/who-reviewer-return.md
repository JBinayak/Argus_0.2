# Video 1 reviewer timestamps

**October 9 update:** [Assistant adjudication is complete](pilot-adjudication-review.md), with frozen development references and explicit provenance. The original human submission and historical intake notes below are preserved. Training approval remains false.

Received 2026-10-05. The [reviewer-return JSON](../data/annotations/who-reviewer-return.json) preserves all 24 intervals, raw timestamp tokens, the extracted source text and the three Important Notes from `Time Stamps 2.pdf`. The unchanged PDF is archived locally at `videos/review/01-reviewer-return/time-stamps-2.pdf`.

## Clock and coverage

These timestamps describe the 71-second WHO pilot trim, video 1. Clip 0–71 seconds maps to original source 10–81 seconds. Source and clip checksums were verified. The timeline is consecutive, with no gaps or overlaps; explicitly unclear/hidden intervals total 7.7 seconds.

## Reviewer timeline

| Clip seconds | Mapped action | Submitted description |
| --- | --- | --- |
| 0.0–3.8 | `other_action` | Approach sink/reach toward faucet |
| 3.8–5.6 | `other_action` | Operate faucet and position hands |
| 5.6–9.8 | `wet_hands` | Wet hands with water |
| 9.8–10.8 | `transition` | Move toward soap dispenser |
| 10.8–13.3 | `apply_soap` | Apply soap |
| 13.3–15.4 | `insufficient_visibility` | Hands unclear |
| 15.4–20.2 | `rub_palms` | Palms rubbed together (palm to palm) |
| 20.2–29.5 | `rub_dorsum` | Backs/dorsum of hands rubbed with opposite palm and interlaced fingers |
| 29.5–32.8 | `insufficient_visibility` | Hands not shown |
| 32.8–33.3 | `transition` | Reposition hands |
| 33.3–40.5 | `rub_finger_backs` | Backs of fingers rubbed against opposing palms with fingers interlocked/bent |
| 40.5–41.0 | `transition` | Reposition into thumb grip |
| 41.0–47.3 | `rub_thumb` | Rotational rubbing of thumbs |
| 47.3–47.8 | `transition` | Reposition hands |
| 47.8–53.1 | `rub_fingertips` | Rotational rubbing of fingertips in opposite palm |
| 53.1–53.5 | `transition` | Move hands toward water |
| 53.5–61.8 | `rinse_hands` | Rinse hands with water |
| 61.8–62.3 | `transition` | Withdraw hands from water |
| 62.3–63.0 | `insufficient_visibility` | Hands not shown |
| 63.0–64.6 | `other_action` | Take paper towel |
| 64.6–66.2 | `insufficient_visibility` | Hands not shown |
| 66.2–68.8 | `dry_hands` | Dry hands with paper towel |
| 68.8–69.7 | `close_tap_with_towel` | Close faucet using paper towel |
| 69.7–71.0 | `other_action` | Withdraw from sink/finish |

## Important Notes

- Qwen’s predictions from approximately 0:20–0:53 should not all be treated as palm rubbing; several distinct WHO hand-rubbing techniques are visible.
- Approximately 0:20.2–0:29.5 shows backs/dorsum of hands rubbed with the opposite palm and interlaced fingers.
- Approximately 0:33.3–0:40.5 shows backs of fingers rubbed against opposing palms.

## Comparison with existing proposals

The reviewer identifies dorsum, finger-back, thumb and fingertip rubbing in footage Qwen broadly calls palm rubbing. The 29.5–32.8-second hidden-hands interval is consistent with the WHO draft, with revised boundaries. No interlaced-palms interval is supplied; interlaced fingers during dorsum rubbing are not a separate palm-to-palm technique.

The assistant draft has 26 intervals; the reviewer has 24. The reviewer splits approach from faucet operation and absorbs several short draft transitions into rubbing. Notable changes include wetting starting at 5.6 rather than 6.0 seconds, palm rubbing at 15.4 rather than 15.6, dorsum rubbing at 20.2 rather than 20.5, and towel-mediated closure at 68.8 rather than 69.0. All label-difference intervals are recorded in the JSON. The original draft and saved Qwen predictions are preserved.

## Remaining work

The [Qwen error report](who-qwen-error-report.md) now compares this submission with the saved nine-window run, without resolving conflicting windows or double-counting time. It preserves the reference's pending status and does not score hand sides.

The human submission has been received; final adjudication and training approval remain pending. Receiving-hand sides, hand switches and clear/partial visibility ratings are unspecified. Boundaries are approximate, not frame-exact. The submission was checked against the earlier timeline structurally; no new continuous-playback review was performed.

Both pilot videos now have reviewer submissions. Next, reconcile boundary questions and missing metadata, prepare consistent reference exports that preserve video 2’s intentional overlap, and compare the saved WHO Qwen predictions against the reference using an explicit treatment of overlapping model windows. No aggregate model score is computed here. This WHO clip already informed debugging and is not an independent benchmark.
