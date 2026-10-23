# Reviewed Qwen8B dataset expansion v2

The reviewed release contains **137 training and 57 development-validation clips**, up from 62 and 19. It adds 75 training and 38 validation clips while preserving every original label, split, input record and PNG byte. This is a dataset release for another development experiment; no new model has been trained or evaluated on it. PAHO remains reserved and unopened.

## Coverage

| Action | Previous train | Added train | New train | Previous validation | Added validation | New validation |
|---|---:|---:|---:|---:|---:|---:|
| Palm rubbing | 9 | 13 | 22 | 5 | 5 | 10 |
| Dorsum rubbing | 13 | 15 | 28 | 4 | 7 | 11 |
| Interlaced palms | 2 | 8 | 10 | 1 | 5 | 6 |
| Finger backs | 9 | 13 | 22 | 4 | 4 | 8 |
| Thumb rubbing | 12 | 13 | 25 | 5 | 6 | 11 |
| Fingertips | 9 | 13 | 22 | 0 | 6 | 6 |
| Water contact | 3 | 0 | 3 | 0 | 1 | 1 |
| Drying | 1 | 0 | 1 | 0 | 1 | 1 |
| Insufficient visibility | 4 | 0 | 4 | 0 | 3 | 3 |
| **Total** | **62** | **75** | **137** | **19** | **38** | **57** |

All nine actions now appear in development validation. Drying and water contact still have only one validation example each and very little training data. The three new visibility examples show an empty sink from the same camera; they do not establish generalization to partially hidden or occluded hands. This remains a small, imbalanced development dataset with repeated people and backgrounds, not a deployment benchmark.

## Sources and split controls

- Training additions: METC [EDI HandWash v2 record 5808789](https://zenodo.org/records/5808789), `Interface_number_1.zip`, CC BY 4.0. All METC recordings remain training-only.
- Validation rubbing/visibility additions: PSKUS [EDI HandWash record 4537209](https://zenodo.org/records/4537209), `DataSet1.zip`, CC BY-SA 4.0. All PSKUS recordings remain validation-only.
- Validation water/drying additions: CDC [Fight Germs. Wash Your Hands!](https://archive.cdc.gov/www_cdc_gov/digital-social-media-tools/cdctv/fight-germs-wash-hands/fight-germs-wash-hands.html), selected demonstration intervals at approximately 104–105 and 107–108 seconds. The entire film and every derivative belong to validation, grouped as one performance. The [agency reuse policy](https://www.cdc.gov/other/agencymaterials.html), its exceptions, source attribution and non-endorsement statement are recorded with the release. This provenance record is not a claim of blanket clearance for unrelated CDC footage.

Downloaded EDI archives were checked against publisher sizes and MD5 values, tested as ZIPs and inventoried. Candidate selection excluded recording groups already used in v1 and exact media duplicates. The verifier prevents a collection, performance group, source-media hash or identical prepared frame from crossing train/validation. Collection separation does not verify that people are independent across collections. Existing WHO/JHU training and Safe Hands validation roles stay fixed. No new Safe Hands footage was accepted because instructional captions overlap relevant contact regions. No volunteer footage was collected.

## Label review

The deterministic candidate policy selects interior 1–2 second rubbing intervals, trims half a second from annotation boundaries, uses one interval per action per recording and ranks candidates by a fixed SHA-256 key. Validation rubbing candidates require at least two available annotators, with unanimous publisher action/washing-status labels. Publisher codes are candidate evidence, not automatic approval.

The assistant directly inspected five native frames spanning each of 144 rubbing candidates, accepted 108 and excluded 36 for ambiguous contact, transitions, cropping or occlusion. It separately inspected five native frames for each of five manually selected controls: three empty-sink tails, one visible water-contact interval and one towel-drying interval. The latter five labels come from direct assistant review, not a conversion of publisher code 0 into a negative class. These additions have explicit assistant provenance and `human_confirmed: false`; this is sampled review, not a new full-video human annotation campaign.

After fitting, the assistant inspected the prepared midpoint of all 113 additions on 19 contact sheets. Contact-sheet labels are review aids only and are never burned into model inputs. The immutable review decisions, source frame ranges, native RGB hashes and presentation times accompany the release. Approval covers action classification only; side, duration, wash quality and compliance targets are not approved.

## Model inputs and timing

Every clip has 16 distinct frames selected uniformly by native frame ordinal, fitted to RGB 576 × 320 with aspect-preserving resize and black padding. The release contains **3,104 PNGs**. All **4,557 native frames** within the added intervals were decoded and checked against the reviewed audit during export. Mechanical hash verification is separate from the sampled semantic review.

The CDC file has irregular presentation timestamps despite a nominal 59.94 FPS. Native ordinals were obtained by sequential decoding, not by multiplying time by nominal FPS. Each sample retains its exact clip-relative presentation time. In the pinned Transformers 4.57.6 Qwen processor, the included processor checker supplies `VideoMetadata(fps=1.0, frames_indices=frame_seconds, ...)` with sampling and resizing disabled. Qwen's timestamp calculation then preserves the sampled native times. This adapter relies on that pinned processor behavior and must be preserved or explicitly revalidated in a new trainer.

The CPU processor check encodes every prompt and supervised answer without loading the 8B model. It checks target/EOS boundaries, sequence limits, the video grid and exact equivalence of all 81 original prompt/pixel tensors against the original metadata path. Labels, publisher codes, source names, recording order and review captions remain outside model inputs. The prompt is inherited from the frozen v1 plan.

## Artifacts and reproduction

- Dataset directory: `outputs/datasets/qwen8b-reviewed-v2/`.
- Transfer ZIP and checksum: `outputs/datasets/qwen8b-reviewed-v2.zip` and `.zip.sha256`.
- Coverage, review, approval and release metadata: `data/training/pilot-expansion-v2/`.
- Processor report: `data/evaluations/qwen8b-reviewed-v2-processor-check.json`.
- Release verification: `data/evaluations/qwen8b-reviewed-v2-verification.json`.
- Review contact sheets: `outputs/experiments/expansion-v2-review/` (local review aids).

Verify the released directory with the preparation environment:

```bash
.venv-qwen8b-prep/bin/python \
  outputs/datasets/qwen8b-reviewed-v2/verify_reviewed_expansion.py \
  outputs/datasets/qwen8b-reviewed-v2
```

The verifier is portable and needs only Python and Pillow. It checks the exact file inventory, every SHA-256, every decoded PNG, split controls, native timestamp mappings, accepted addition IDs and preservation of the original 81 inputs. Packaging also extracts the ZIP into a fresh temporary directory and repeats verification.

Preparation code is in `scripts/expand_qwen8b_dataset.py`, `scripts/release_reviewed_expansion.py`, `scripts/verify_reviewed_expansion.py` and `scripts/check_reviewed_expansion_processor.py`. Acquisition/review metadata and original media must be present to rebuild native exports; the transfer ZIP already contains prepared inputs and provenance, not the full source videos. Rebuilding uses a fresh output directory and refuses overwrites. A release requires a prepared-pixel approval bound to that draft's manifest.

**Do not pass this release to the frozen v1 training script unchanged.** That experiment fixes the original 62/19 inputs and counts. The next GPU run needs a separately frozen experiment plan and trainer integration for the new manifest and exact timestamp policy. The first run's 8/19 score remains historical; it is not directly comparable with a score on these 57 validation clips. Future evaluation should report both the original 19-clip subset and the expanded validation set, including per-class and per-source results.
