# Pilot reference adjudication

Completed October 9, 2026 under the user’s authorization to resolve gaps and uncertain parts from the available material. The friend’s original submissions remain unchanged. These exports record **assistant visual adjudication**, not a new human review, and `training_approved` remains false.


**October 9 approval update:** [27 curated interior intervals are approved for supervised development training](pilot-training-label-approval.md). The frozen reference files below retain their original flags and remain the source of the separate approved export. Automatic model outputs remain unapproved.

## Evidence and provenance

The review inspected decoded chronological contact sheets: 16 overview sheets at 0.5-second sampling, 34 dense boundary sheets at 0.1-second sampling, and eight additional boundary sheets. This was sampled visual inspection, not continuous playback. Boundaries remain approximate, with typical uncertainty around 0.2 seconds. The [visual evidence manifest](../data/evaluations/pilot-adjudication-visual-evidence-v1.json) pins every inspected sheet and source checksum.

The [completed review return](../data/annotations/pilot-adjudicated-v1/review-return.json), [WHO reference](../data/annotations/pilot-adjudicated-v1/who-reference.json), [Johns Hopkins reference](../data/annotations/pilot-adjudicated-v1/jhu-reference.json), and [freeze manifest](../data/annotations/pilot-adjudicated-v1/manifest.json) are linked by SHA-256. Each interval records its source annotation identity, visible action, side, visibility, approximate boundaries, and the reason for the decision. Normalized rows have `assistant_reviewed: true` and `human_confirmed: false`.

## Decisions

- WHO now has 38 in-scope intervals over its 71-second trim. Visible switches split the asymmetric techniques into separate hand intervals. Anatomical sides remain unknown because tracking does not establish them reliably; distinct switches do not establish named-side or bilateral completion. Hidden hands at 29.76–32.88 seconds receive no inferred interlaced-palms label.
- Johns Hopkins now has 35 in-scope rows over clip 0–60.2 seconds, corresponding to original 9.6–69.8. Original 20–21 seconds continues palm rubbing; original 52–53 seconds is predominantly the reach toward water. The revised fingertip-to-reach boundary is approximately 51.9 seconds, and rinsing begins around 52.95.
- The malformed `0:95` token is interpreted as a navigation hint near 9.5 seconds, not proof of water contact. Visible wetting is original 11.3–14.9 seconds; `14:00` refers to seconds in this context.
- The user-confirmed dorsum plus interlaced-palms overlap at original 28–29 seconds is preserved as two rows, normalized to clip 18.4–19.4 seconds. It is excluded from the single-action diagnostic.
- Johns Hopkins sides use wrist-bracelet tracking plus palm/thumb orientation. They are assistant assessments. For fingertip rubbing, the side denotes the fingertip hand. Hidden sink-only footage near the end is insufficient visibility; towel retrieval is separate from drying.

## Normalized timelines

Times below use each pilot trim’s clock. WHO original time = clip + 10; Johns Hopkins original time = clip + 9.6. The Johns Hopkins container has an additional approximately 0.027-second tail outside the requested analysis interval.

### WHO

| Clip seconds | Action | Side | Visibility |
| --- | --- | --- | --- |
| 0–3.5 | `other_action` | unknown | partial |
| 3.5–5.52 | `other_action` | not_applicable | clear |
| 5.52–5.92 | `transition` | unknown | partial |
| 5.92–9.5 | `wet_hands` | both | clear |
| 9.5–11 | `transition` | unknown | partial |
| 11–13.36 | `apply_soap` | unknown | partial |
| 13.36–15.4 | `insufficient_visibility` | unknown | insufficient |
| 15.4–15.52 | `transition` | unknown | partial |
| 15.52–15.6 | `rub_palms` | both | partial |
| 15.6–19.92 | `rub_palms` | both | clear |
| 19.92–20.24 | `transition` | unknown | clear |
| 20.24–23.4 | `rub_dorsum` | unknown | clear |
| 23.4–23.6 | `transition` | unknown | clear |
| 23.6–29.76 | `rub_dorsum` | unknown | clear |
| 29.76–32.88 | `insufficient_visibility` | unknown | insufficient |
| 32.88–33.32 | `transition` | unknown | clear |
| 33.32–36.6 | `rub_finger_backs` | unknown | clear |
| 36.6–36.92 | `transition` | unknown | partial |
| 36.92–40.52 | `rub_finger_backs` | unknown | clear |
| 40.52–40.96 | `transition` | unknown | partial |
| 40.96–43.92 | `rub_thumb` | unknown | clear |
| 43.92–44.4 | `transition` | unknown | partial |
| 44.4–47.36 | `rub_thumb` | unknown | clear |
| 47.36–47.72 | `transition` | unknown | clear |
| 47.72–50.16 | `rub_fingertips` | unknown | clear |
| 50.16–50.32 | `transition` | unknown | partial |
| 50.32–53.28 | `rub_fingertips` | unknown | clear |
| 53.28–53.6 | `transition` | unknown | partial |
| 53.6–61.4 | `rinse_hands` | both | clear |
| 61.4–62.36 | `transition` | unknown | clear |
| 62.36–63 | `insufficient_visibility` | unknown | insufficient |
| 63–64.64 | `other_action` | unknown | partial |
| 64.64–66.32 | `insufficient_visibility` | unknown | insufficient |
| 66.32–66.8 | `dry_hands` | unknown | partial |
| 66.8–68.72 | `dry_hands` | both | clear |
| 68.72–69.32 | `transition` | unknown | clear |
| 69.32–69.68 | `close_tap_with_towel` | not_applicable | clear |
| 69.68–71 | `other_action` | unknown | partial |

### Johns Hopkins

| Clip seconds | Action | Side | Visibility |
| --- | --- | --- | --- |
| 0–0.5 | `insufficient_visibility` | unknown | insufficient |
| 0.5–1.3 | `other_action` | not_applicable | partial |
| 1.3–1.7 | `transition` | unknown | partial |
| 1.7–5.3 | `wet_hands` | both | partial |
| 5.3–6.1 | `transition` | unknown | clear |
| 6.1–7.55 | `apply_soap` | unknown | partial |
| 7.55–7.72 | `transition` | unknown | partial |
| 7.72–11.45 | `rub_palms` | both | clear |
| 11.45–11.65 | `transition` | unknown | clear |
| 11.65–15.5 | `rub_dorsum` | left | clear |
| 15.5–15.72 | `transition` | unknown | partial |
| 15.72–18.4 | `rub_dorsum` | right | clear |
| 18.4–19.4 | `rub_dorsum` | unknown | partial |
| 18.4–19.4 | `rub_interlaced_palms` | both | partial |
| 19.4–23 | `rub_interlaced_palms` | both | clear |
| 23–23.3 | `transition` | unknown | clear |
| 23.3–26.75 | `rub_finger_backs` | right | clear |
| 26.75–27.05 | `transition` | unknown | partial |
| 27.05–30.3 | `rub_finger_backs` | left | clear |
| 30.3–30.55 | `transition` | unknown | clear |
| 30.55–33.2 | `rub_thumb` | left | clear |
| 33.2–33.6 | `transition` | unknown | partial |
| 33.6–35.8 | `rub_thumb` | right | clear |
| 35.8–36 | `transition` | unknown | clear |
| 36–38.9 | `rub_fingertips` | right | clear |
| 38.9–39.1 | `transition` | unknown | partial |
| 39.1–42.3 | `rub_fingertips` | left | clear |
| 42.3–43.35 | `transition` | unknown | partial |
| 43.35–48.5 | `rinse_hands` | both | clear |
| 48.5–50.15 | `other_action` | unknown | partial |
| 50.15–56.25 | `dry_hands` | both | partial |
| 56.25–56.6 | `transition` | unknown | clear |
| 56.6–57.7 | `close_tap_with_towel` | not_applicable | clear |
| 57.7–58.75 | `other_action` | unknown | partial |
| 58.75–60.2 | `insufficient_visibility` | unknown | insufficient |

## Verification and use

`pilot_adjudication.verify_frozen` rebuilds both references from the completed return and original seed, checks their exact contents and pinned hashes, and rejects incomplete scope or unsupported overlaps. Five automated tests cover assistant provenance, coverage, overlap preservation, native 29.97-fps sampling, raw-output integrity, pixel integrity, and invalid hidden-output scoring.

These are development references. They do not establish procedure compliance or suitability for training. The [Johns Hopkins diagnostic](jhu-reviewed-excerpts.md) tests the unchanged baseline on a separately reviewed performance; neither video is a held-out benchmark.
