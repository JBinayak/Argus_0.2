# Gemini multi-agent app diagnostic

Run October 22, 2026 using the installed Gemini app's **3.1 Pro** model selection and **High** thinking. Three independent observer chats received identical prompts; a fourth chat received the videos and observer answers for adjudication. These were sequential app submissions, not concurrent API agents. The server model revision remains unverified.

**This pilot shows no recognition improvement from repeated observers, majority voting, or adjudication.** On the follow-up with one video per chat, every observer and the adjudicator get the same 1/2 correct: all mistake finger-back rubbing for thumb rubbing, and all correctly abstain on the hidden-hands control. Two selected development clips cannot establish general accuracy or rule out other multi-agent designs.

Keep the development baseline and existing training approvals unchanged. Automatic Gemini labels remain unapproved.

## Single-video follow-up

This follow-up was frozen after the first batch exposed suspected clip-to-filename association errors. It uses E07 (historically difficult finger-back rubbing) and E02 (hidden-hands control). Selection was deliberate, not random or held out. Each of eight fresh chats received exactly one verified attachment. Three observers used the same original classification definitions. Each adjudicator received that single video and the three corresponding predictions, without expected labels, feedback, or scores.

| Clip | Frozen reference | Observer 1 | Observer 2 | Observer 3 | Majority | Adjudicator |
| --- | --- | --- | --- | --- | --- | --- |
| E07 | Finger-back rubbing | Thumb rubbing | Thumb rubbing | Thumb rubbing | Thumb rubbing | Thumb rubbing |
| E02 | Insufficient visibility | Insufficient visibility | Insufficient visibility | Insufficient visibility | Insufficient visibility | Insufficient visibility |

Every condition scores 1/2 overall, 0/1 rubbing recognition and 1/1 hidden-hand abstention. The first observer is the paired single-call comparison. The three-observer vote adds two calls without changing either result; the adjudicator adds another call without correcting the shared error. All eight uncertainty fields are empty, including the four incorrect classifications.

## Initial nine-video batch

The [frozen initial plan](../data/experiments/who-gemini-multi-agent-v1.json) reused the nine neutral E01–E09 MP4s from the [October 8 diagnostic](who-gemini-app-review.md), with unchanged file hashes. Each observer received all nine videos at once and returned a filename-keyed JSON array. The adjudicator received the same nine attachments and all observer outputs. Expected labels were excluded from every prompt.

The original app task used one video per chat; batching changes that task. Several returned descriptions appear attached to the wrong IDs: for example, observers describe entering the room or washing under flowing water for the hidden E02/E08 controls. These are observed output errors; a filename-association problem is an inference, and the app does not expose the underlying video-to-model mapping. No predictions were relabeled or remapped after inspection.

| Condition | Overall correct | Rubbing correct | Hidden abstentions |
| --- | ---: | ---: | ---: |
| Observer 1 | 1/9 | 1/5 | 0/2 |
| Observer 2 | 2/9 | 2/5 | 0/2 |
| Observer 3 | 1/9 | 0/5 | 0/2 |
| Majority with abstention on ties | 2/9 | 1/5 | 1/2 |
| Adjudicator | 0/9 | 0/5 | 0/2 |

The majority's correct E02 abstention comes from the no-majority fallback; no observer correctly abstained there. Voting matches the best individual overall while reducing its rubbing score. Treat the batch as a failed workflow diagnostic, not an isolated measure of technique recognition or evidence that multi-agent inference generally underperforms. The historical 6/9 Gemini result is contextual, not a paired control for this changed input arrangement.

## Saved evidence and verification

The [machine-readable comparison](../data/evaluations/who-gemini-multi-agent-2026-10-22-comparison.json) includes predictions, evidence strings, capture provenance, hashes, group scores and the follow-up. Local assets are preserved in `outputs/gemini/who-multi-agent-2026-10-22/`, including the initial plan, nine videos, all four batch responses, both batch prompts, and `single-clip-followup/` with its frozen plan, eight responses and three prompts.

Each completed response was copied using the app's Copy response button, pasted into the unsent composer to expose its complete accessibility value, then cleared without submission. Saved text was checked against the captured text's length and FNV-1a fingerprint; SHA-256 hashes preserve each saved artifact. All twelve responses and five prompts pass these transcription checks. One setup chat received only a directory path before file selection and was abandoned; none of its output enters either experiment.

The [local evaluator](../scripts/evaluate_gemini_multi_agent.py) verifies input hashes against the original export, prompt fingerprints, capture hashes, schemas, ID coverage and reference provenance. It computes votes without reference labels and scores against the unchanged nine-excerpt development reference. That original reference records its historical pending-adjudication status; later assistant-adjudicated source references exist separately. No new reference labels were created here. Focused checks cover majority selection, three-way ties, missing votes, duplicate IDs and inconsistent visibility fields.

Reproduce both comparisons without contacting Gemini:

```bash
python3 scripts/evaluate_gemini_multi_agent.py \
  --run outputs/gemini/who-multi-agent-2026-10-22 \
  --output outputs/gemini/who-multi-agent-2026-10-22/reproduced-comparison.json
```

App sampling, decoding, backend revision, personalization and inference settings are opaque. No comparable cost or inference latency is available. Same-model errors can be correlated, and fresh chats do not establish backend independence. There is no equal-compute single-agent comparison. This experiment does not evaluate full-video boundaries, bilateral coverage, omitted steps, or deployment readiness.
