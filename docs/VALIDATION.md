# Validation scope

The release has independent levels of verification:

1. Source syntax, internal imports and source hashes (`tools/validate_release.py`).
2. Distribution behavior: arbitrary checkout paths, metadata relocation, original-byte preservation, conflicting edits, missing LFS inputs, symlink boundaries, subprocess arguments and exit codes (`tests/`).
3. Installer and team-memory behavior (`tools/test_portable_release.py`), plus exact LFS chunk restoration (`tools/test_manage_artifacts.py`).
4. Original task contract/coordinator/runtime unit tests under `scripts/tools/test/` and `scripts/tools/test_*.py` in the appropriate model environment.
5. Stored data/model hashes: all 13,663 archived artifact files were independently read and SHA-256 checked against their source stream during collection. `manage_artifacts.py verify --hash` repeats that check.

A runtime installation check (`mavla doctor --runtime`) verifies the new checkout, installed entrypoints, hydrated artifact sizes, prepared metadata coverage and simulator Python package availability. It does not start a simulator or policy server.

## Isolated installation result

The distribution overlay was installed without conflicts into a fresh extraction of the pinned IsaacLab commit, separate from the original research checkout. All 13,663 selected artifact files were available. The preparation tool generated 444 metadata views, rewrote 2,100 path fields and found no missing image inputs. Three unmapped paths remain as historical source/repair provenance, rather than executable image/base-model paths. Original archived metadata is preserved.

The lightweight wheel was built and installed offline in a new Python venv. A separate source-only checkout passed the CLI/layout check, source integrity validation and CPU distribution/installer tests without simulator/model dependencies in that venv. The test set comprises 13 distribution cases, 4 installer/memory cases, 1 exact LFS transport case, and 81 existing method/instrumentation cases. GitHub Actions is configured to run source checks; no remote workflow run is claimed.

GPU scene execution, trained-model inference, full task success, numerical paper reproduction, and optimizer-continuous resume are separate tests; none is implied by passing installation or file-integrity checks. GPU jobs were already using all five server GPUs during repository preparation, so this work did not launch additional GPU workloads or interrupt them.
