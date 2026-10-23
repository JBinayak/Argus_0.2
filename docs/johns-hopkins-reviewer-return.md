# Video 2 reviewer timestamps

**October 9 update:** [Assistant adjudication is complete](pilot-adjudication-review.md), with frozen development references and explicit provenance. The original human submission and historical intake notes below are preserved. Training approval remains false.

Received 2026-10-02 from the user's friend. The submission is preserved in `videos/review/02-reviewer-return/time-stamps.pdf` (ignored local footage/review directory), with extracted text, source checksum, raw time tokens and proposed label mappings in [the reviewer-return JSON](../data/annotations/johns-hopkins-reviewer-return.json). This is a human submission pending adjudication; training approval remains false.

## Video and clock mismatch

The return describes the full Johns Hopkins video, number 2. Its opening titles and closing summary establish that its timestamps use the original-video clock. The original MP4 container measures 85.682 seconds, approximately 1:26. The PDF's parenthetical 75.6 seconds contradicts that duration.

The local `who-review-handoff-2` folder pairs this Johns Hopkins original with `Please Do Areeya ty.pdf`, which describes video 1's 71-second WHO trim and its Qwen predictions. Consequently, the friend's observation that hands are visible at 29.7–32.9 seconds applies to Johns Hopkins footage and does not overturn the hidden-hands interval in the WHO draft. The supplied Qwen predictions likewise belong to video 1, so this return cannot be used to calculate their accuracy on video 2.

Video 2's pilot trim starts at original second 9.6 and ends at 69.8; its measured container duration is 60.227 seconds. Conversion is `clip_seconds = original_seconds - 9.6`. For example, submitted thumb rubbing at original 40–45 seconds maps to clip 30.4–35.4 seconds. JSON navigation candidates are intersected with the requested trim before conversion. They retain the reviewer's approximate boundaries and are not finalized labels.

## User clarifications

The user confirmed that the 28–29-second interval intentionally contains overlapping actions. Preserve both dorsum rubbing at 21–29 seconds and interlaced-palms rubbing at 28–33 seconds, including both labels during the overlap (trimmed clip 18.4–19.4 seconds). This is not an annotation conflict requiring a single technique-change boundary.

The user also confirmed that the footage after original second 75 contains only references and messages. The 75–85.682-second tail is excluded from model action annotation and is not missing action coverage. It is already outside the pilot trim.

## Items to resolve

- `0:95` likely means 9.5 seconds, and `14:00` likely means 14 seconds. These values are preserved as raw tokens, with separate unconfirmed interpretations and null numeric boundaries.
- Original intervals 20–21 and 52–53 seconds have no submitted label. Inspect them before assigning transitions or another action.
- Receiving-hand sides, hand switches and visibility ratings are absent. Do not infer completion of both asymmetric sides.
- Inspect precise water-contact, soap, drying and tap-closure boundaries. Towel retrieval does not by itself establish drying, and tap contact does not by itself establish cessation of flow.

The PDF and existing video 2 contact sheets were inspected, and original/trim container durations were read from their MP4 metadata. Continuous playback and frame-exact adjudication remain pending. Existing video 1 annotations and Qwen results are unchanged.
