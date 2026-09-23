# Argus 0.2

A new implementation of Argus focused on recognizing and guiding the WHO soap-and-water handwashing sequence. This repository starts independently of the earlier Argus prototype.

## Current status

Project setup and training preparation. No new application or trained model exists yet.

- Scope: identify each handwashing technique, assess visible coverage of both hands and duration, flag omissions or visible mistakes, and guide the next action.
- Reported camera: Logitech C270 HD 720p.
- Working deployment target: Jetson Orin Nano Super; exact device and software still need verification.
- Training compute: to be selected separately.
- Live operation: metadata-only test logs; no saved camera footage, audio, or personal identifiers.

## Start here

- [Rebuild specification and checklist](docs/handwashing-rebuild.md)
- [Candidate training video sources](data/sources/handwashing-videos.json)

## Development sequence

1. Review and acquire suitable source videos; define labels and independent evaluation splits.
2. Train object and visibility models for hands, soap-related evidence, fixtures, water, and towels.
3. Implement geometry and temporal interaction logic. Box overlap is supporting evidence, not proof of an action outcome.
4. Train and evaluate a larger temporal technique-recognition teacher.
5. Train and distill a compact student for deployment.
6. Integrate coaching, privacy-preserving logs, and on-device evaluation.

The planning documents were carried over from Argus 0.1. The old application code and Git history were not copied. Source videos, model weights, and runtime recordings do not belong in Git. The source inventory currently contains candidate links, not an approved or downloaded training dataset.
