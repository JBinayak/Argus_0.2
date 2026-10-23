# Text-clean supervised pilot dataset

Prepared October 9, 2026 under the user's request to approve the reviewed training labels and continue dataset preparation. **27 approved training clips are ready**, with three development-validation clips and seven separately packaged reserved-test clips from two additional performances. The subsequent [verified first supervised experiment](pilot-supervised-experiment.md) completed 250 epochs on Hopper; its selected checkpoint scores 16/27 training clips and 0/3 validation clips. PAHO remains reserved.

The authoritative interval approval remains [pilot-curated-v1](../data/training/pilot-curated-v1/approval.json). Original videos, friend submissions and frozen WHO/Johns Hopkins references are preserved. This preparation does not approve automatic Qwen/Gemini predictions.

## Contents and split policy

| Role | Complete performance groups | Clips | Encoded seconds | Native frames | Classes represented |
| --- | --- | ---: | ---: | ---: | ---: |
| Training development | WHO and Johns Hopkins | 27 | 73.891 | 2,001 | 9 |
| Development validation | Safe Hands Challenge | 3 | 5.714 | 137 | 3 |
| Reserved test | PAHO water-conservation demonstration | 7 | 14.400 | 432 | 4 |

Each complete performance and every derivative belongs to one role. Never split a training performance's other clips or frames into evaluation. Fit only `train_development`; select experiments using `validation_development`; keep `test_reserved` out of fitting and tuning. Earlier WHO/Johns Hopkins results remain development diagnostics.

The new [evaluation references](../data/annotations/pilot-evaluation-v1/labels.json) use assistant visual review of selected interiors, with explicit evidence and exclusions. Whole-performance overviews were sampled every 0.5 seconds and selected detail every 0.25 seconds; this was not continuous playback. Scenes show different people, clothing, fixtures and filming setups across the four performances. That provenance screen does not establish population independence. No model predictions or scores from the two new performances informed their selection.

Validation covers palm rubbing, interlaced-palm rubbing and thumb rubbing. Reserved test covers water contact, dorsum rubbing, thumb rubbing and fingertip rubbing. Neither is a complete nine-class benchmark. Unselected footage is unannotated, not a negative or idle target. These demonstrations do not substitute for Logitech C270 camera evaluation.

## Media preparation and review

The [recipe](../data/training/pilot-text-clean-v1/recipe.json) pins original/trim checksums, whole-performance roles, camera profiles and native-pixel masks. Every frame whose source presentation time is within an approved half-open interval is retained. Clips preserve native dimensions and cadence, rebase their first frame to zero, omit audio and encode lossless RGB with `libx264rgb`. No spatial crop, resize or speed change is applied. Encoded duration can differ slightly from the nominal interval because selection follows the native frame grid.

WHO selected interiors contain no instructional overlay. Johns Hopkins uses a uniform footer mask from native y=904, plus masks over the visible instruction poster. Safe Hands masks its banner and campaign lettering; PAHO masks its countdown and corner text. Mask geometry stays fixed within a camera profile. Only decoded pixels are model inputs. Clip identifiers, evidence descriptions, source timestamps and procedure order are audit metadata and must not become features.

The prepared-output review samples each training clip every 0.5 seconds and each evaluation clip every 0.25 seconds, including each last frame. Sampled action evidence remains visible and instructional captions are covered. A narrower Johns Hopkins draft mask was rejected because it exposed the first line of a two-line caption. One Safe Hands thumb candidate was excluded because its header mask obscured the discriminating grip; the retained thumb interval was moved to 24.7–25.5 seconds to avoid a grip change. The 27 approved training intervals did not change. These decisions are recorded in [preparation review](../data/training/pilot-text-clean-v1/initial-preparation-review.json) and [media approval](../data/training/pilot-text-clean-v1/media-approval.json).

Full decoding verified **all 2,570 frames**: exact RGB agreement with masked-source digests captured during encoding, native resolution and cadence, consecutive source indices inside the approved interiors, exact black masks, and no audio. Original and trim hashes, approved targets, performance roles and split exports also match. This is exhaustive pixel/timing verification plus sampled visual review; it is not an exhaustive semantic inspection of every frame. Four focused preparation tests cover interval edges, unaffected-pixel preservation, split isolation and lossless fractional-cadence encoding.

The [dataset manifest](../data/training/pilot-text-clean-v1/manifest.json), [verification report](../data/evaluations/pilot-text-clean-v1-verification.json) and [release record](../data/training/pilot-text-clean-v1/release.json) bind the released inputs to this approval. Approval is an assistant decision under user authorization, not new human confirmation. Side targets and side loss remain disabled. Bounding boxes, segmentation, precise boundaries, bilateral completion, duration and compliance targets are not provided.

## Transfer bundles

- [Training and development validation ZIP](../outputs/datasets/pilot-text-clean-v1-trainval.zip), [SHA-256](../outputs/datasets/pilot-text-clean-v1-trainval.zip.sha256): 30 clips, including the 27 training targets and three validation references.
- [Reserved test ZIP](../outputs/datasets/pilot-text-clean-v1-reserved-test.zip), [SHA-256](../outputs/datasets/pilot-text-clean-v1-reserved-test.zip.sha256): seven evaluation-only clips. Keep this separate from training experiments.
- [Bundle inventory and checksums](../data/training/pilot-text-clean-v1/bundles.json).

Each ZIP contains portable relative media paths, per-frame audits, split JSONL files, checksums and a standalone verifier. ZIP integrity and every bundled file checksum are checked before release. Both final archives were then extracted into fresh temporary folders and their shipped standalone verifiers decoded all 2,570 frames successfully, without original sources or project imports; see the [portable bundle verification](../data/training/pilot-text-clean-v1/bundle-verification.json). The lossless RGB videos are intended for decoding with PyAV; some desktop video players do not support their H.264 RGB profile.

From the extracted bundle directory, with Python 3.9+ and PyAV installed:

```bash
python3 verify_text_clean_bundle.py
```

For file checksums without PyAV:

```bash
python3 verify_text_clean_bundle.py --hashes-only
```

From the project checkout with original media, PyAV and Pillow installed:

```bash
python3 scripts/prepare_text_clean_pilot.py verify
PYTHONPATH=scripts python3 -m unittest scripts/test_text_clean_pilot.py
python3 scripts/package_text_clean_pilot.py
```

The packaging command requires the release/approval records and fresh bundle output paths; existing archives are preserved. Building fresh media from the final recipe uses `python3 scripts/prepare_text_clean_pilot.py build` in a checkout without the generated media or dataset. Newly built outputs require their own verification and visual approval before packaging; do not overwrite the release.

The [first supervised technique-classification experiment](pilot-supervised-experiment.md) uses this training/validation bundle with a frozen experiment and checkpoint-selection rule. The reserved-test archive remains separate. The small, imbalanced training set and incomplete evaluation coverage support a feasibility experiment, not a generalization or deployment claim.
