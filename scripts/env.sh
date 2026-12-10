#!/usr/bin/env bash
# Source this file after exporting the variables from .env.example.
: "${ISAACLAB_ROOT:?Export ISAACLAB_ROOT to the external IsaacLab checkout first}"
MAVLA_CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export MAVLA_CODE_ROOT ISAACLAB_ROOT
export MAVLA_RELEASE_ROOT="$MAVLA_CODE_ROOT"
export MAVLA_STATE_ROOT="${MAVLA_STATE_ROOT:-$MAVLA_CODE_ROOT/.runtime}"
export MAVLA_ARTIFACT_ROOT="${MAVLA_ARTIFACT_ROOT:-$MAVLA_STATE_ROOT/artifacts}"
export MAVLA_GROOT_TASK_ROOT="$ISAACLAB_ROOT/source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/groot"
export MAVLA_PI_TASK_ROOT="$ISAACLAB_ROOT/source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/pi/pi05"
export PYTHONPATH="$MAVLA_CODE_ROOT:$ISAACLAB_ROOT/source/isaaclab:$ISAACLAB_ROOT/source/isaaclab_assets:$ISAACLAB_ROOT/source/isaaclab_tasks:$ISAACLAB_ROOT/source/isaaclab_mimic:$ISAACLAB_ROOT/source/isaaclab_rl:$MAVLA_GROOT_TASK_ROOT:$MAVLA_PI_TASK_ROOT:$ISAACLAB_ROOT/scripts/tools:$ISAACLAB_ROOT/scripts/environments/state_machine${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
