# WHO video annotation handoff

Please review the included 71-second WHO clip and return your own corrected timestamps. Two unconfirmed proposals are supplied: Qwen's window predictions and the assistant's visual draft. Use the footage to decide; neither proposal is ground truth.

## Open and compare

Unzip this entire folder. Open `COMPARE.html` in Chrome, Edge or Safari; it includes the local video and both proposals. Keep `01_who_handwash.mp4` next to it. Clicking a proposed interval seeks to its start; the video continues so you can inspect the boundary. If the video does not play in the page, open the MP4 in your usual video player and read the tables alongside it.

`qwen-proposals.json` was transcribed from the user's terminal log for run `who_full_pilot_odaga2ci`. It preserves all nine overlapping windows. The original raw model JSON and its explanatory text were not available. `assistant-draft.json` is a separate draft based on 142 sampled frames plus 36 boundary frames, with estimated boundaries. Neither has human confirmation or training approval.

## Exactly what to timestamp

Use seconds measured from the START OF THE INCLUDED CLIP: 0.00 to 71.00. Do not add the 10-second original-video offset to your returned annotations. Record one row for each continuous visible action, with a START and END time. End an interval when the action changes or becomes unobservable. Treat each interval as [start, end); adjacent boundaries should meet.

Timestamp these actions wherever they are actually visible:

| Label | What to locate in the footage |
| --- | --- |
| wet_hands | First visible contact of hands with running water before soap; end when contact stops. Tap operation alone does not count. |
| apply_soap | Visible dispenser operation/application to the receiving hand; do not infer application from foam alone. |
| rub_palms | Rubbing one palm against the other. |
| rub_dorsum | Rubbing a palm over the BACK of the opposite hand. |
| rub_interlaced_palms | Rubbing palms together WITH fingers interlaced. |
| rub_finger_backs | Rubbing the backs of bent fingers against the opposite palm, with fingers interlocked. |
| rub_thumb | A hand clasps and rubs/rotates around the opposite thumb. |
| rub_fingertips | Grouped fingertips rub/rotate in the opposite palm. |
| rinse_hands | Visible hand–water contact after soap/rubbing; end when the hands leave the stream. |
| dry_hands | The towel visibly contacts and moves around the hands to dry them. Taking a towel alone does not count. |
| close_tap_with_towel | Towel-mediated contact with the tap handle to close it; verify that flow stops. If closure cannot be established, use other_action and explain. |
| transition | Visible movement between action configurations, without a supported technique label. |
| other_action | Another visible action, such as approaching the sink, operating the tap, retrieving a towel or leaving. Describe it in the note. |
| idle | Visible inactivity. Do not use when hands are hidden. |
| insufficient_visibility | Hands are off-screen or too obscured to determine the action. Timestamp every such interval, including camera cuts. |

Also timestamp each change of receiving hand within back-of-hand, finger-back, thumb and fingertip rubbing when identifiable. Split at the hand switch; if there is a distinct repositioning interval, label that transition. Side means the anatomical hand RECEIVING the technique, not the hand doing the rubbing and not screen-left/screen-right. Use `unknown` if you cannot establish it. Do not assume both sides were completed merely because both hands are in the image.

For every row return: start_seconds, end_seconds, action, side (left/right/both/unknown/not_applicable), visibility (clear/partial/insufficient), and a short note if uncertain. If visibility changes enough to change what can be judged, split the interval. Use the player's timing as closely as practical; mark uncertain boundaries rather than inventing precise times. Approximate visual boundaries are acceptable for review and can be refined later.

Do not force an expected step into a camera cut. If an action is not seen, say `not visibly established`; an edited demonstration cannot prove that the performer omitted it. In particular, interlaced-palms rubbing is NOT confidently established in the current assistant draft. Do not infer it from the standard sequence. This task asks for visible action timing, not a clinical correctness score or compliance decision.

## Areas that need special attention

- Around 5–6 s: tap operation versus the first actual water contact.
- Around 10.8–15.6 s: soap application, disappearance of hands and return to visible rubbing.
- 20.5–29.7 s: back-of-hand rubbing versus Qwen's palm-rubbing label; identify any hand switch.
- 29.7–33.4 s: camera cut, return of the hands and any brief visible action before bent-finger rubbing. Do not fill the hidden interval.
- 33.4–40.5 s: confirm bent-finger-back rubbing and identify the hand switch.
- 41–47.3 s: thumb rubbing, including any change of receiving thumb.
- 47.9–53 s: fingertip rubbing, including any hand switch, and the first renewed water contact.
- 62–69 s: towel retrieval versus visible drying, with hidden hands kept separate.
- 69–71 s: towel-mediated tap closure, cessation of flow and withdrawal.

These ranges are navigation aids from the proposals, not boundaries to copy. Review the whole clip once, then refine each action and uncertainty.

## Return

Fill `REVIEW_RETURN.txt`, or send the same columns in a document of your choice. One line per interval is enough. Add separate notes for unresolved actions, sides or boundaries. You do not need to run Qwen, install Python, access Hopper or change either proposal file. Return the annotation text and notes; the video does not need to be sent back.
