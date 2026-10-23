# WHO paired sampling experiment: terminal result

**Later update, October 8:** the complete archive has been received and verified. See the [verified archive review](who-sampling-review.md) for raw-response integrity, reproduced comparison and exact resources. The earlier terminal-only findings and then-pending retrieval instructions below are preserved.

Reviewed October 8, 2026. Run: `who_sampling_5fqp7itc`. The user supplied the completed Hopper terminal output. The original `run.json`, 18 raw response files and comparison artifacts have not yet been received locally. The pasted log is archived unchanged at `outputs/hopper/who_sampling_5fqp7itc-terminal.txt`; printed observations and local checks are preserved in [the review record](../data/evaluations/who-sampling-5fqp7itc-terminal-review.json).

**Retain 2 fps as the development baseline. The 8 fps condition recovers none of the three remaining technique errors and loses one correct hidden-control abstention, so it fails the predeclared candidate gate.** Both configurations remain unapproved for automatic annotation or training.

## Printed results

| Measure | Fresh 2 fps | 8 fps |
| --- | ---: | ---: |
| Valid responses reported by comparator | 9/9 | 9/9 |
| Correct rubbing examples | 2/5 | 2/5 |
| Correct previously missed examples | 1/4 | 1/4 |
| Correct thumb/finger-back/fingertip examples | 0/3 | 0/3 |
| Correct hidden-control abstentions | 2/2 | 1/2 |
| Hidden controls with claimed procedure action | 0 | 0 |
| Correct other controls | 2/2 | 2/2 |

| ID | Clip seconds | Expected | Fresh 2 fps | 8 fps |
| --- | --- | --- | --- | --- |
| E01 | 49–52 | `rub_fingertips` | `rub_dorsum` | `rub_dorsum` |
| E02 | 30–32 | `insufficient_visibility` | `insufficient_visibility` | `idle` |
| E03 | 16–19 | `rub_palms` | `rub_palms` | `rub_palms` |
| E04 | 6–9 | `water_contact` | `water_contact` | `water_contact` |
| E05 | 42–45 | `rub_thumb` | `rub_palms` | `rub_palms` |
| E06 | 0–3 | `other_action` | `other_action` | `other_action` |
| E07 | 35–38 | `rub_finger_backs` | `rub_palms` | `rub_palms` |
| E08 | 14–15 | `insufficient_visibility` | `insufficient_visibility` | `insufficient_visibility` |
| E09 | 22–25 | `rub_dorsum` | `rub_dorsum` | `rub_dorsum` |

All nine fresh baseline prediction objects, including evidence and uncertainty, match the earlier verified short-excerpt run. The two cadence conditions differ in one predicted class: dense E02 becomes `idle` with `visibility: clear`. Its explanation says there is no visible hand movement while the woman looks down. Hidden hands do not establish inactivity. `idle` is excluded from procedure-action credit, so zero hidden-action credit remains accurate even though visibility handling regresses.

Both conditions still confuse fingertip rubbing with dorsum rubbing and thumb/finger-back rubbing with palm rubbing. The wrong-class explanations describe the same wrong geometry. All 18 uncertainty fields are empty. Additional frames therefore do not establish reliable fine-grained recognition in these examples, and explanatory prose does not validate the labels. This does not establish that frame rate is irrelevant to other clips, models or tasks.

## Checks and limits

The terminal reports a successful ZIP checksum and processor preflight for all 18 inputs. Local checks confirm the printed shapes, grids and prompt hashes against the prepared protocol. Three-second excerpts use six versus 24 frames and 1,113 versus 2,805 input tokens; E02 uses four versus 16 frames and 925 versus 2,053 tokens; E08 uses two versus eight frames and 737 versus 1,301 tokens. All remain at 576 × 320 and below the unchanged 6,000-token ceiling.

All printed prediction objects pass the classification schema with `error=None`. Recomputing the summaries from those predictions reproduces every printed comparator count. The runner finishes and the separate comparator reports `Candidate gate: False`, consistent with its on-Hopper checks passing. Local validation of original raw text, hashes, frame metadata, truncation flags, package/model provenance, execution schedule and resource measurements still requires the full run folder.

Exact generation times and GPU memory are absent from the paste. Checkpoint-load progress is not used as an exact load measurement. The ignored sampling-flag warning and bitsandbytes slower-kernel warning did not stop completion; their runtime impact is unmeasured here.

The candidate gate fails because the remaining three examples do not improve, one previously correct excerpt regresses, and only one dense hidden control abstains. Reported validity and zero hidden procedure-action credit pass their individual checks. Passing any subset of these checks does not overturn the decision.

These are selected excerpts from one previously inspected development performance with approximate reference boundaries pending adjudication. Interlaced-palms recall, bilateral coverage, wetting/rinsing phase and full-video localization remain unscored. No general accuracy estimate or training approval follows from this run.

## Next step through VS Code

Use VS Code Explorer on Hopper to download the complete folder:

`/home/sandb/argus-qwen/outputs/who_sampling_5fqp7itc`

Place it in this project's local `outputs/hopper/` directory for independent artifact verification. Inference does not need to be repeated. If a single transfer file is easier, create an archive from the VS Code terminal connected to Hopper:

```bash
cd ~/argus-qwen/outputs
tar -czf who_sampling_5fqp7itc.tar.gz who_sampling_5fqp7itc
```

After artifact verification, inspect the discriminating hand detail in the three failed excerpts before preparing a hand-focused input diagnostic. Retain the original full-frame control and specify crop selection independently of expected technique labels. This would test another input representation; the current experiment does not identify the cause of the recognition failures. A separately reviewed performance remains necessary before adopting an annotation configuration.
