# WHO first-pass annotation review

**Update, 2026-10-05:** a [human reviewer submission](who-reviewer-return.md) has been received, with 24 consecutive intervals covering the 71-second trim. It is preserved separately from the original draft below. Final adjudication and training approval remain pending; the workflow below remains available for further refinement.

The complete 71-second trim has a draft annotation covering 26 consecutive segments. It is based on assistant inspection of 142 frames sampled at 2 fps and 36 targeted boundary frames. All labels are proposals, with human review pending; training approval is false.

## Your next step

1. Open the [local review page](http://127.0.0.1:8788/review/who-first-pass-review.html). It has the video, proposed actions, timestamps and review notes.
2. Play each segment. Choose **Confirm segment** if it matches; otherwise change the action or leave a note and choose **Needs help**. Use **Play with context** or **0.5×** for brief transitions.
3. Give the eight amber **Closer look** items extra attention. Anatomical side can stay **unknown**. Do not infer an action when the hands are hidden.
4. Choose **Download review** and attach `who-reviewed-annotations.json` in our chat. Partial reviews and unresolved notes are okay.

No new Hopper command or Qwen run is needed. Browser changes are saved locally, but downloading is the way to hand back the review. The original draft remains unchanged.

If the page is unavailable after a restart, run these commands on this Mac (not Hopper), keep that terminal open, then reopen the link:

```bash
cd /Users/binayakgurubacharya/git/Argus_0.2
python3 scripts/build_who_review.py
python3 scripts/serve_who_review.py
```

Alternatively, open `videos/review/who-first-pass-review.html` directly in a browser while keeping its relative video folder in place. Browser storage may differ between file and server URLs.

## What needs the closest look

| Clip seconds | Draft proposal | Check |
| --- | --- | --- |
| 10.80–13.30 | Use soap dispenser | Confirm application from the interaction; a liquid droplet is not resolved in every sampled frame. Receiving hand side is unverified. |
| 20.50–29.70 | Rub backs of hands | Verify this technique throughout, including changes of hand and camera angle. Anatomical side coverage is not yet established. |
| 32.90–33.40 | Brief hand repositioning — check | Could contain a brief rubbing action before the finger-back configuration. Watch slowly; note any action requiring a separate segment. |
| 33.40–40.50 | Rub backs of bent fingers | Confirm finger backs against the opposing palm, rather than another rubbing configuration. Side coverage remains unverified. |
| 41.00–47.30 | Rub thumbs | Verify the rotational action and the hand switch around 44 s. Do not assign left/right from screen position. |
| 47.90–53.00 | Rub fingertips in opposite palm | Verify both portions of the sequence in motion. Anatomical side coverage and the switch boundary need review. |
| 66.30–69.00 | Dry hands with towel | Check the brief partial view at the start and the transition to tap closure. Visibility improves during the interval. |
| 69.00–69.90 | Close tap using towel | Confirm towel-mediated handle contact AND cessation of flow in playback; if closure is not established, change to other_action and explain. |

## Full draft timeline

Times are relative to the trimmed clip; add 10 seconds for the original video. Boundaries are estimates between sampled frames, not frame-exact measurements.

| ID | Clip seconds | Proposed action | Hand visibility |
| --- | --- | --- | --- |
| WHO-01 | 0.00–5.60 | `other_action` | clear |
| WHO-02 | 5.60–6.00 | `transition` | partial |
| WHO-03 | 6.00–9.80 | `wet_hands` | clear |
| WHO-04 | 9.80–10.80 | `transition` | clear |
| WHO-05 | 10.80–13.30 | `apply_soap` | clear |
| WHO-06 | 13.30–15.40 | `insufficient_visibility` | insufficient |
| WHO-07 | 15.40–15.60 | `transition` | partial |
| WHO-08 | 15.60–20.00 | `rub_palms` | clear |
| WHO-09 | 20.00–20.50 | `transition` | clear |
| WHO-10 | 20.50–29.70 | `rub_dorsum` | clear |
| WHO-11 | 29.70–32.90 | `insufficient_visibility` | insufficient |
| WHO-12 | 32.90–33.40 | `transition` | partial |
| WHO-13 | 33.40–40.50 | `rub_finger_backs` | clear |
| WHO-14 | 40.50–41.00 | `transition` | clear |
| WHO-15 | 41.00–47.30 | `rub_thumb` | clear |
| WHO-16 | 47.30–47.90 | `transition` | clear |
| WHO-17 | 47.90–53.00 | `rub_fingertips` | clear |
| WHO-18 | 53.00–53.50 | `transition` | partial |
| WHO-19 | 53.50–61.90 | `rinse_hands` | clear |
| WHO-20 | 61.90–62.30 | `transition` | clear |
| WHO-21 | 62.30–63.00 | `insufficient_visibility` | insufficient |
| WHO-22 | 63.00–64.70 | `other_action` | clear |
| WHO-23 | 64.70–66.30 | `insufficient_visibility` | insufficient |
| WHO-24 | 66.30–69.00 | `dry_hands` | partial |
| WHO-25 | 69.00–69.90 | `close_tap_with_towel` | clear |
| WHO-26 | 69.90–71.00 | `other_action` | clear |

The camera cuts away during 29.7–32.9 seconds. No interlaced-palms segment is confidently established from visible evidence; that does not establish that the performer omitted it. Other hidden intervals remain explicitly unobservable.

## After you return the review

We will resolve flagged actions, adjust boundaries, and split by receiving hand where the footage supports it. Then we can save a reviewed WHO reference and use it to assess the next labeling approach. Further evaluation must include another performance: this clip has already informed debugging and is not an independent accuracy benchmark. Clinical correctness, real procedure duration and full side coverage are not approved by confirming these draft action labels.

## Files and reproduction

- Draft: `data/annotations/who-first-pass-draft.json` (source hash, time mapping, evidence, uncertainty and pending status).
- Review builder: `scripts/build_who_review.py`; template: `scripts/templates/who_review.html`.
- Local server: `scripts/serve_who_review.py`, bound only to 127.0.0.1, with byte-range support for seeking.
- Contact sheets: `videos/review/who-draft-page-1.jpg` through `who-draft-page-6.jpg`, plus `who-boundaries-1.jpg` through `who-boundaries-3.jpg`.
- Generated review page and source videos stay in the ignored local `videos/` folder.
