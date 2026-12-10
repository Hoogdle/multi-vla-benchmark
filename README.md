# Multi-Agent VLA: Physical Collaboration Benchmark

Code, datasets, and retained checkpoints for **Never Reached, or Reached and Lost? Diagnosing Physical Dependencies in Multi-Agent VLA Manipulation**.

The benchmark separates semantic coordination, shared team memory, independent arm-level VLA policies, and physical runtime verification. It distinguishes a dependency that never formed, one that formed and was lost, one held while downstream work remained incomplete, and one maintained through completion.

| Task | Arms | Physical dependency |
| --- | --- | --- |
| FlipBoxes | 2 | Bilateral support during reorientation |
| CoverObjects | 4 | Stable transfer between two robot teams |
| EasyDesk | 3 | Retained insertions and cleared access |
| ChairAssembly | 3 | Sequential access and retained assembled parts |
| TakingBalls | 2 | Exclusive access to a shared workspace |

## Start with the source

Clone this repository for the benchmark source, configs, and tooling. Large datasets (~17 GiB) and checkpoints (~353 GiB) are hosted on Hugging Face rather than in Git:

- **Datasets**: [Hoogdle/multi-vla-benchmark-datasets](https://huggingface.co/datasets/Hoogdle/multi-vla-benchmark-datasets)
- **Checkpoints**: [Hoogdle/multi-vla-benchmark-checkpoints](https://huggingface.co/Hoogdle/multi-vla-benchmark-checkpoints)
- **Shared VLM weights**: [Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) and [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)

From the repository root:

```bash
python -m pip install --no-deps -e .
python -m mavla doctor
python -m mavla list
python -m unittest discover -s tests -v
```

These commands need Python 3.11+ and no GPU, simulator, model weights, or previous server directories. GitHub Actions runs source checks without downloading the large artifacts.

## Install and run

The existing server also has a private execution bundle inside `.support/`, including independent Python environments, upstream source, model caches, and the original migration archive. Use `./standalone doctor --runtime` there. **Keep `.support/` when backing up or cleaning this server:** it is permanent local storage and is excluded from GitHub. See [Local bundle](docs/LOCAL_BUNDLE.md) for commands and cleanup scope.

The server keeps immutable duplicate payloads as read-only hardlinks and releases zero-filled disk extents without changing file bytes. Save resumed training to a fresh output directory. To save space, Git LFS transport chunks are generated only when preparing publication: run `bash scripts/prepare_github_artifacts.sh` **before staging and pushing the full data/model release**. After publication, `python tools/manage_artifacts.py compact-lfs --apply` verifies the retained originals and removes their reproducible transport copies.

Isaac Sim / Isaac Lab, GR00T, OpenPI, and Qwen are external dependencies, with source revisions pinned in `upstream.lock.json`. Keep their Python environments separate. The benchmark is an additive overlay for a clean IsaacLab checkout.

```bash
export ISAACLAB_ROOT=/path/to/clean/IsaacLab
export MAVLA_ISAAC_PYTHON=/path/to/isaaclab-env/bin/python

python -m mavla install                       # inspect the plan
python -m mavla install --apply
python -m pip install -U huggingface_hub
python tools/download_artifacts.py            # download datasets, checkpoints, and shared VLMs from Hugging Face
python -m mavla prepare                      # inspect the metadata-view plan
python -m mavla prepare --apply
python -m mavla doctor --runtime
python -m mavla run --task EasyDesk --dry-run -- --mode inspect --headless
python -m mavla run --task EasyDesk -- --mode inspect --headless
```

`mavla run` forwards arguments to the actual task entrypoint. It does not start policy servers or replace learned actions with expert actions. Select `--entry learned` and supply the task's policy/VLM endpoints and arguments. Forward `--help` to inspect the original task options.

See [Installation](docs/INSTALLATION.md) and [Data and models](docs/DATA_AND_MODELS.md) for environment setup, checkpoint selection, resume limitations and Git LFS restoration.

## Metadata relocation

Archived data and checkpoint files remain byte-identical and are checked by `artifact_manifest.json`. `prepare --apply` creates an ignored `.runtime/artifacts/` view: JSON/JSONL paths are rewritten for this checkout, and binary files link to the release's own artifacts. LoRA base-model paths resolve to the included shared VLM weights. Historical relative artifact locations are exposed only inside the new IsaacLab installation.

The tool never opens or creates archived server locations. Unknown provenance-only paths remain in its report; unresolved image inputs fail preparation. User-edited runtime metadata and conflicting target paths are preserved and reported.

## Layout

```text
mavla/                       # Lightweight CLI, diagnostics and relocation
configs/                     # Task registry and archived-layout compatibility data
source/isaaclab_tasks/        # Method, scenes, policies, data/training code and task assets
scripts/                     # Collection, physical rollout and evaluation
datasets/<Task>/             # Motor/VLM training data and observation videos
checkpoints/<Task>/          # Paper and latest retained checkpoints
checkpoints/_shared/         # Shared VLM foundation weights
artifact_parts/              # <=1 GiB LFS chunks for oversized originals
tools/                       # Installation, integrity and exact chunk restoration
tests/                       # GPU-independent distribution tests
docs/                        # Setup, artifacts and validation scope
```

The artifact catalog records model roles and resume limitations. Papers, proposals, rendered presentation videos, conversation logs, caches, and unrelated experimental outputs are excluded.

## Verification and licensing

```bash
python tools/validate_release.py
python tools/test_portable_release.py
python tools/test_manage_artifacts.py
python tools/manage_artifacts.py verify --hash
```

The last command reads all artifact bytes. See [Validation](docs/VALIDATION.md) for the exact test scope. Passing distribution checks does not assert successful model inference, training, or numerical reproduction of the paper.

Task-specific assets were created by the project owner; see [Asset provenance](ASSET_PROVENANCE.md). Original benchmark code, task assets, datasets, and checkpoints are released under the **Creative Commons Attribution 4.0 International License (`CC-BY-4.0`)** — see [LICENSE](LICENSE). Existing third-party notices and licenses are retained in [Third-party notices](THIRD_PARTY_NOTICES.md) and `licenses/`, and third-party source/models are not relicensed.
