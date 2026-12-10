# Installation and task entrypoints

## Source-only setup

Use Python 3.11+. Clone with `GIT_LFS_SKIP_SMUDGE=1` to defer large downloads. Install the lightweight CLI with `python -m pip install --no-deps -e .`, then run `python -m mavla doctor` and `python -m mavla list`. These commands and distribution tests require no simulator.

## Simulator and model environments

Install Isaac Sim 5.1 and the IsaacLab revision recorded in `upstream.lock.json` using upstream instructions. Use a clean checkout. Install the pinned GR00T N1.5, OpenPI or Qwen environment when needed; keep their Torch/JAX constraints separate. Lightweight extras are in `requirements/runtime.txt`. Standard Franka/Isaac Sim assets remain upstream dependencies.

Copy `.env.example` to a local, Git-ignored `.env` and set this machine's paths. At minimum:

```bash
export ISAACLAB_ROOT=/path/to/clean/IsaacLab
export MAVLA_ISAAC_PYTHON=/path/to/isaaclab-env/bin/python
python -m mavla install
python -m mavla install --apply
```

The installer copies only the benchmark overlay. Differing files and existing links are refused; `--backup-existing` explicitly preserves differing files before replacement. No framework installation, network download or existing research checkout mutation happens implicitly.

## Hydrate and prepare data

Download datasets, checkpoints, and shared Qwen2.5-VL weights from Hugging Face Hub:

```bash
python -m pip install -U huggingface_hub
python tools/download_artifacts.py --verify
python -m mavla prepare
python -m mavla prepare --apply
python -m mavla doctor --runtime
```

Use `--task FlipBoxes` to prepare a task first, after obtaining its complete artifacts and required shared weights. `.runtime/` holds the regenerable metadata view and report. Set `MAVLA_STATE_ROOT` to relocate this generated state. Regenerate the view after moving the release or changing the simulator checkout. Original archived metadata and checksums remain unchanged.

## Launch

```bash
python -m mavla run --task EasyDesk --dry-run -- --mode inspect --headless
python -m mavla run --task EasyDesk -- --mode inspect --headless
python -m mavla run --task ChairAssembly -- --mode inspect --headless
```

The launcher selects `MAVLA_ISAAC_PYTHON`, prefers the new installation's import paths, and runs from `ISAACLAB_ROOT`. `--` separates task arguments. Paths with spaces are passed as individual arguments.

| Task | Expert/collection entrypoint | Learned entrypoint |
| --- | --- | --- |
| FlipBoxes | `scripts/environments/state_machine/flip_boxes_ik.py` | Same script with VLA endpoints/policy options |
| CoverObjects | `scripts/environments/state_machine/cover_objects_teacher.py` | `scripts/environments/state_machine/cover_objects_hybrid_rollout.py` |
| EasyDesk | `scripts/tools/desk_assembly_groot_eval.py` | Same script, `--mode learned-eval` |
| ChairAssembly | `scripts/environments/state_machine/chair_assembly_ee_teacher.py` | Same script, `--mode learned-eval` |
| TakingBalls | `scripts/environments/state_machine/taking_balls_paper_runtime.py` | Same script, `--controller groot` with the selected backend's policy servers |

Use `--entry learned` for the learned column. Forward `--help` for actual options; some legacy parsers initialize simulator imports before help. Start policy servers in the appropriate model environments, using checkpoints from `mavla catalog --task <Task> --kind checkpoints`. VLM endpoints must match task contracts. The launcher never substitutes oracle results or bypasses physical/provenance checks.

## Training and evaluation

Converters, trainers, data configurations and policy servers remain under `source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/`. Source `scripts/env.sh` for equivalent import paths when invoking them directly. Use runtime-view datasets/checkpoints and put new outputs in a separate run directory. Read each catalog entry's exact-resume/warm-start classification.

Path relocation changes metadata hashes. Generate new local evaluation contracts; do not claim that copied historical approvals verify a new execution. Numerical reproduction of the paper requires actually running the policies and evaluation, beyond distribution checks.
