# Reviewed development dataset expansion

The first expansion release adds **35 approved training clips and 16 development-validation clips**, containing 1,847 native frames and 92.80 seconds of video. Combined with the existing text-clean pilot, there are **62 training clips and 19 validation clips**. Acquisition, preparation and release ran on Hopper on October 12, 2026; independent local decoding passed on October 13. The [fixed follow-up probe](pilot-supervised-expanded-experiment.md) subsequently completed and failed its development gate; PAHO remains reserved and unscored.

The [release record](../data/training/pilot-expansion-v1/release.json), [approved dataset](../data/training/pilot-expansion-v1/dataset.json), [approval](../data/training/pilot-expansion-v1/approval.json) and [verification](../data/evaluations/pilot-expansion-v1-local-verification.json) preserve the inputs and actual outcome. This release supplements the [original pilot](pilot-text-clean-dataset.md); its references, approvals and first supervised result are unchanged.

## Sources and roles

Two bounded archives from the EDI/Riga Stradins University handwashing datasets were acquired. Publisher archive sizes and MD5 checksums were verified before extraction, with additional SHA-256 hashes recorded in [sources.json](../data/training/pilot-expansion-v1/sources.json). Official Zenodo metadata snapshots are saved under `data/sources/edi-handwash-v1/`.

| Collection and archive | Inventoried videos | Fixed role | Publisher license |
| --- | ---: | --- | --- |
| [METC](https://zenodo.org/records/5808789), `Interface_number_3.zip` | 71 | Training development | CC BY 4.0 |
| [PSKUS hospital](https://zenodo.org/records/4537209), `DataSet4.zip` | 41 | Development validation | CC BY-SA 4.0 |

The entire METC collection, including future interfaces and derivatives, stays in training. The entire PSKUS collection stays in development validation. Repeated views/edits sharing the same recording clock are grouped; exact-media duplicates and duplicate recording clocks cannot inflate the selected episode count. Existing WHO/Johns Hopkins training and Safe Hands validation roles remain fixed. See the [collection-role lock](../data/training/pilot-expansion-v1/collection-roles.json).

The accepted clips represent **23 METC recording episodes and 12 PSKUS recording episodes**. These are episode counts, not participant counts. Participant identities and participant independence across the collections are not verified; collection/site separation is the available guard against leakage. The hospital camera differs substantially from the METC view, so source/camera transfer remains part of the development challenge.

Source credit: METC by Atis Elsts, Maksims Ivanovs, Martins Lulla, Aleksejs Rutkovskis, Aija Vilde, Agita Melbārde-Kelmere, Olga Zemlanuhina, Andreta Slavinska and Olegs Sabelnikovs. PSKUS by Atis Elsts, Maksims Ivanovs, Martins Lulla, Aleksejs Rutkovskis, Andreta Slavinska, Aija Vilde and Anastasija Gromova. The adapted PSKUS clips retain CC BY-SA 4.0; individual source licenses continue to apply. The bundle includes [attribution and license links](../data/training/pilot-expansion-v1/ATTRIBUTION.md).

## Selection and approval

Publisher frame labels map codes 1–6 to palm rubbing, dorsum rubbing, interlaced palm rubbing, finger-back rubbing, thumb rubbing and fingertip rubbing. Code 0 mixes other/incorrect actions and is excluded; code 7 describes towel-assisted faucet closure and is excluded. Neither supplies automatic drying, water-contact or visibility targets. The publisher's [label-processing scripts](https://github.com/edi-riga/handwash) support this mapping.

Candidates require unanimous available source codes and washing status; validation requires at least two annotators. METC can have one real-time annotator. Annotation lengths must match the video frame count. Each consensus run loses at least half a second at both boundaries; a central interior of approximately one to two seconds must contain at least 16 frames. The longest eligible interior per action/recording is ranked by a fixed SHA-256 rule, capped at 12 training and four validation candidates per class. Fractional native rates use conservative frame margins.

This produced **88 candidates: 72 training and 16 validation**. Assistant inspection under the user's authorization reviewed five frames per candidate: endpoints and quarter points. **37 training candidates were excluded**, mainly for changing contact, uncertain fine hand contact, occlusion or hands leaving the image. All 16 validation candidates were retained with the two-annotator requirement and their limited wide-view detail explicitly recorded. The [complete decisions](../data/training/pilot-expansion-v1/visual-review.json) include a reason and review-sheet location for every candidate; the [candidate draft](../data/training/pilot-expansion-v1/candidate-draft.json) preserves the exact source intervals and frame hashes.

Approval is assistant review of a curated subset, not a new human annotation or a full-video semantic review. Every output frame has an integrity check, but only the five samples per candidate were visually reviewed. Residual annotation/timing noise remains possible. Accepted validation targets remain prohibited from fitting. Side, precise timing, bilateral completion, sequence order and compliance targets are not approved.

## Actual coverage

| Action | Added train | Added validation | Combined train | Combined validation |
| --- | ---: | ---: | ---: | ---: |
| Palm rubbing | 7 | 4 | 9 | 5 |
| Dorsum rubbing | 9 | 4 | 13 | 4 |
| Interlaced palm rubbing | 1 | 0 | 2 | 1 |
| Finger-back rubbing | 5 | 4 | 9 | 4 |
| Thumb rubbing | 8 | 4 | 12 | 5 |
| Fingertip rubbing | 5 | 0 | 9 | 0 |
| Drying hands | 0 | 0 | 1 | 0 |
| Water contact | 0 | 0 | 3 | 0 |
| Insufficient visibility | 0 | 0 | 4 | 0 |
| **Total** | **35** | **16** | **62** | **19** |

The [coverage record](../data/training/pilot-expansion-v1/coverage-after.json) reproduces the original training/validation class counts and adds only the accepted expansion. No eligible unanimous hospital interiors qualified for interlaced palms or fingertips. Visual filtering left just one new interlaced-palm training example. Fingertips, drying, water contact and visibility still have no development-validation support. A nine-class validation claim would therefore be unsupported.

## Media and verification

Prepared clips retain native dimensions, cadence, frame order and RGB pixels in lossless silent MP4s. This expansion adds no spatial crop, resize, masks or speed changes. METC uses a close sink view; PSKUS uses a wider, lower-resolution view with smaller hands. No metadata columns are appended as model features. Native images can still contain source clocks, branding, clothing and environmental cues; those pixels remain potential source confounds. Interpret the bundle's “pixels only” input policy as excluding external metadata features, not as a claim that all visible overlays were removed.

Hopper decoded the prepared clips and compared all 1,847 RGB hashes with source-derived audits. The shipped verifier also passed after archive extraction into a fresh folder on Hopper. The downloaded ZIP passed its checksum, ZIP integrity and unique/safe-member checks. Independent Mac decoding with PyAV 19.0.1 reproduced every native RGB hash, all dimensions and frame counts, with no audio streams. The verifier also checks approvals, accepted IDs, class/code mapping, split locks, annotation requirements, side-target exclusion, licenses and cross-role source/group duplication. Five focused preparation tests passed for ambiguous labels, consensus, boundaries, fractional rates and unsafe archives.

The [expansion ZIP](../outputs/datasets/pilot-expansion-v1-trainval.zip) and [checksum](../outputs/datasets/pilot-expansion-v1-trainval.zip.sha256) are saved locally; the same archive is in Hopper's `~/argus-qwen/outputs/`. It is 368,303,064 bytes, SHA-256 `bccccb2d82e9ed1d5dc03a5ca8c649824bb2402e5fa3783981ca7d46333beb03`. The manifest SHA-256 is `e9ef4605108a9a41e634872a200929f76eeb66e2d17918e7d7cecc6823b265ea`. It contains only expansion media and metadata, not original pilot media or reserved-test clips.

Raw acquired archives and source media stay on Hopper under `~/argus-qwen/experiments/argus-dataset-expansion-v1/`; the approved directory is `release-001/`. Preparation review sheets and annotation inventory archives are retained locally under `outputs/experiments/`. Source acquisition, draft preparation and release scripts are in `scripts/`. An initial inline preparation launcher failed before preparation; its log is retained, and the successful file-based preparation is recorded separately.

For a local checksum and metadata verification:

```bash
cd /Users/binayakgurubacharya/git/Argus_0.2
python3 scripts/verify_expansion_bundle.py outputs/datasets/pilot-expansion-v1-trainval
```

Add `--decode` in a Python environment with PyAV and Pillow to check every native frame. Reproduction of the preparation additionally needs the acquired source archives and the publisher annotations on Hopper; use fresh draft/release directories to preserve the reviewed artifacts.

## Follow-up and remaining work

The [follow-up trainer](../scripts/train_pilot_expanded.py) verifies both releases and combines their approved training clips while retaining all validation roles. Its controls, input hashes, checkpoint-selection rule and success criteria were frozen before fitting. The [completed experiment](pilot-supervised-expanded-experiment.md) selects epoch 1 and scores 0/19 validation, below both paired baselines at 4/19. Results retain class/source/episode counts and explicit unsupported classes. The head remains a diagnostic artifact; source-dependent features and the validation-loss increase after the first update need investigation before another frozen fitting experiment. The already-inspected development validation can guide development but cannot serve as an untouched final test.

Further data work should prioritize directly reviewed drying/water/visibility examples, more interlaced-palm training examples and held-out fingertip examples. C270 evaluation remains separate and uses live buffers with metadata-only logs; a new volunteer-recording retention policy has not been authorized. PAHO remains reserved until a final evaluation plan is frozen.
