#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Two-Franka barcode-up cube reorientation prototype with relative differential IK.

The runner keeps all conveyor/rail collisions enabled and limits runtime
configuration overrides to the two robot base Y positions, conveyor Z offset,
keyboard-reset event, and periodic cube-spawn event.  It owns the conveyor gate,
box selection, bimanual state machine, and target-pose to IK-action conversion.

The task spawns only the scaled ``Middle`` asset as a cube.  In pad mode its
position and yaw are sampled continuously inside the bimanual task workspace;
the selected box edges remain world-z parallel and the local-X clamp axis stays
predominantly across the conveyor.  Its barcode is on the local +Y face.  The default grasp is the pad-style
bimanual side-face clamp: both stock finger pads press opposing flat faces
instead of trying to bite a convex corner.  The older diagonal-edge layouts
remain available explicitly for diagnostics.
Arbitrary roll/pitch can be enabled explicitly with
``--full_3d_spawn`` for diagnostics.

Keys:
    O: start one flip cycle when --wait_for_start is used
    R: reset the environment and controller
    M: print the active box pose and barcode-up score
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Reorient a randomly rotated cube barcode-side-up with two Franka arms.")
parser.add_argument("--task", type=str, default="Flip-Boxes-Hybrid-Factory-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--seed", type=int, default=None, help="Optional reproducible box/contact random seed.")
parser.add_argument(
    "--contact_tool",
    choices=("grasp", "pad", "pusher", "finger"),
    default="grasp",
    help="Contact mode: bimanual clamp, stem-mounted yellow pads, PushT pusher, or stock fingers.",
)
parser.add_argument("--station_x", type=float, default=-1.70, help="Conveyor x coordinate at which the box is gated.")
parser.add_argument(
    "--belt_entry_distance_m",
    type=float,
    default=0.20,
    help=(
        "Distance travelled on the conveyor before reaching the flip station "
        "(default: 0.20 m). Ignored with --spawn_at_station."
    ),
)
parser.add_argument(
    "--belt_exit_distance_m",
    type=float,
    default=0.20,
    help=(
        "Deprecated compatibility option. The revised task ends after the south robot "
        "physically presses the completion button instead of moving the box outbound."
    ),
)
parser.add_argument(
    "--belt_speed_m_s",
    type=float,
    default=0.20,
    help="Magnitude of the conveyor speed during entry and exit (default: 0.20 m/s).",
)
parser.add_argument("--auto_start", action="store_true", help="Start without waiting for the O key.")
parser.add_argument(
    "--wait_for_start",
    action="store_true",
    help="Wait for the O key instead of starting automatically (GUI only).",
)
parser.add_argument("--monitor_only", action="store_true", help="Only report barcode orientation; do not move robots.")
parser.add_argument(
    "--spawn_at_station",
    action="store_true",
    help="Place the first randomized box at the gate after reset (useful for IK tuning/smoke tests).",
)
parser.add_argument(
    "--full_3d_spawn",
    action="store_true",
    help=(
        "Allow arbitrary roll/pitch/yaw at spawn. By default only yaw is randomized so "
        "the selected diagonal box edges remain parallel to world z."
    ),
)
parser.add_argument(
    "--spawn_barcode_mode",
    choices=("side", "down", "up", "mixed"),
    default="side",
    help=(
        "Spawn the box on a stable physical face with the barcode side-visible, "
        "hidden underneath, already upward, or uniformly mixed. This is preferred "
        "over arbitrary --full_3d_spawn for reasoning demonstrations."
    ),
)
parser.add_argument(
    "--unrestricted_yaw_spawn",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "Sample support-face yaw over the full circle while excluding ambiguous diagonal "
        "boundaries. This is enabled by default; --no-unrestricted_yaw_spawn restores "
        "the legacy narrow verified band."
    ),
)
parser.add_argument(
    "--spawn_yaw_exclusion_deg",
    type=float,
    default=7.5,
    help=(
        "Half-width excluded around 45/135/225/315 degree yaw boundaries when full-circle "
        "sampling is enabled (default: 7.5 degrees)."
    ),
)
parser.add_argument("--spawn_yaw_deg", type=float, default=None,
                    help="Fix support-face yaw while retaining barcode mode and X/Y randomization.")
parser.add_argument(
    "--direct_l_face_clamp",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "Approach the two oracle-assigned physical L faces directly at their current "
        "spawn yaw. This removes the top-pad yaw pre-alignment and the subsequent "
        "retreat/re-approach cycle. Enabled by default; --no-direct_l_face_clamp "
        "retains the former top-pad pre-alignment path for regression tests."
    ),
)
parser.add_argument(
    "--spawn_yaw_jitter_deg",
    type=float,
    default=6.0,
    help="Half-width of the verified pad yaw band around -141.4 degrees (default: 6).",
)
parser.add_argument(
    "--spawn_x_jitter_m",
    type=float,
    default=0.040,
    help=(
        "Per-episode flip-station X randomization (default: +/-0.040 m). The "
        "upstream entry pose and conveyor stop gate receive the same sampled offset."
    ),
)
parser.add_argument(
    "--spawn_y_jitter_m",
    type=float,
    default=0.050,
    help=(
        "Symmetric conveyor-Y spawn randomization (default: +/-0.050 m). This retains "
        "natural unequal approach lengths while keeping both assigned L faces inside "
        "the mirrored Franka clamp workspaces."
    ),
)
parser.add_argument(
    "--robot_speed_scale",
    "--speed_scale",
    dest="robot_speed_scale",
    type=float,
    default=3.0,
    help=(
        "Global robot motion speed scale (default: 3.0, maximum: 6.0). "
        "--speed_scale remains as a backward-compatible alias."
    ),
)
parser.add_argument(
    "--phase_blend_steps",
    type=int,
    default=30,
    help=(
        "Smoothly blend Cartesian position/orientation for this many control "
        "steps after every state transition (default: 30, or 0 to disable)."
    ),
)
parser.add_argument(
    "--pad_approach_steps",
    type=int,
    default=160,
    help=(
        "Steps for the pad's combined XYZ approach and face-alignment "
        "rotation after crossing the rail (default: 160, minimum: 80)."
    ),
)
parser.add_argument(
    "--grasp_gap_m",
    type=float,
    default=0.035,
    help=(
        "Finger joint target used while holding the bimanual clamp/grasp. "
        "The stock fingers stay in the close action, with this small compliant "
        "jaw opening so both pads can remain in contact."
    ),
)
parser.add_argument(
    "--grasp_layout",
    choices=("clamp", "diagonal", "barcode_face", "same_face"),
    default="clamp",
    help=(
        "Layout for grasp mode: opposing side-face clamp (default), nearest opposite "
        "diagonal edges, barcode-face adjacent edges, or best same-face adjacent edges."
    ),
)
parser.add_argument(
    "--contact_driven_clamp",
    action="store_true",
    help=(
        "Use pure contact dynamics for the clamp grasp. By default the clamp "
        "runner guides the box pose along the planned lift/flip/release arc so "
        "the script can generate clean IL/RL demonstrations."
    ),
)
parser.add_argument("--inspect_conveyor", action="store_true", help=argparse.SUPPRESS)
parser.add_argument("--debug_box_y", type=float, default=0.0, help=argparse.SUPPRESS)
parser.add_argument("--kinematics_report", type=Path, default=None, help=argparse.SUPPRESS)
parser.add_argument("--debug_contact_tangent_m", type=float, default=None, help=argparse.SUPPRESS)
parser.add_argument("--debug_precontact_gap_m", type=float, default=None, help=argparse.SUPPRESS)
parser.add_argument("--bounded_ik", action="store_true", help="Use joint-limit-aware relative Cartesian IK for both arms.")
parser.add_argument("--free_pad_approach_twist", action="store_true",
                    help="Constrain the pad normal, leaving axial wrist twist free before contact.")
parser.add_argument("--contact_align_before_flip", action="store_true",
                    help="Center and yaw-align after bilateral pad contact, then flip.")
parser.add_argument("--physical_contact_align", action="store_true",
                    help="Use measured contact-force control through lift, yaw, flip and landing, without box-motion assistance.")
parser.add_argument("--physical_force_target_n", type=float, default=8.)
parser.add_argument("--physical_continuous_attitude_feedback", action="store_true",
                    help="Apply bounded measured box-attitude feedback throughout loaded carry motion.")
parser.add_argument("--physical_separate_normal_action", action="store_true",
                    help="Limit clamp-normal preload separately from tangential carry motion.")
parser.add_argument("--physical_contact_height_m", type=float, default=None)
parser.add_argument("--physical_landing_contact_height_m", type=float, default=None)
parser.add_argument("--pad_static_friction", type=float, default=12.,
                    help="Pad material coefficient; a simulation assumption, not a measured material property.")
parser.add_argument("--pad_dynamic_friction", type=float, default=10.)
parser.add_argument("--completion_vlm_endpoint", default=None,
                    help="Require fresh visual completion approval before the expert south-button phase.")
parser.add_argument("--diagnostic_skip_completion_vlm", action="store_true", help=argparse.SUPPRESS)
parser.add_argument(
    "--debug_button_only",
    action="store_true",
    help=argparse.SUPPRESS,
)
parser.add_argument(
    "--debug_clamp_roll_deg",
    type=float,
    nargs=2,
    metavar=("NORTH_DEG", "SOUTH_DEG"),
    default=None,
    help=argparse.SUPPRESS,
)
parser.add_argument(
    "--debug_box_rpy",
    type=float,
    nargs=3,
    metavar=("ROLL_DEG", "PITCH_DEG", "YAW_DEG"),
    default=None,
    help=argparse.SUPPRESS,
)
parser.add_argument(
    "--conveyor_z_offset",
    type=float,
    default=-0.20,
    help="Vertical conveyor offset used to make a collision-free over-rail approach reachable.",
)
parser.add_argument(
    "--robot_y",
    type=float,
    default=0.70,
    help="Absolute y position of both robot bases; 0.70 keeps the current IK reach to the conveyor opening.",
)
parser.add_argument(
    "--north_robot_x",
    type=float,
    default=None,
    help="Optional world-X override for the north Franka base (diagnostic/task-layout tuning).",
)
parser.add_argument(
    "--south_robot_x",
    type=float,
    default=None,
    help="Optional world-X override for the south Franka base (diagnostic/task-layout tuning).",
)
parser.add_argument("--max_steps", type=int, default=None, help="Optional step limit for headless smoke tests.")
parser.add_argument(
    "--capture_dir",
    type=Path,
    default=None,
    help="Save active viewport PNG frames while running (GUI rendering).",
)
parser.add_argument(
    "--capture_every",
    type=int,
    default=10,
    help="Capture one viewport frame every N simulation steps when --capture_dir is set.",
)
parser.add_argument(
    "--policy_video_dir",
    type=Path,
    default=None,
    help=(
        "Record the four RGB camera streams during learned-policy inference. "
        "This writes MP4 only and never creates or modifies demonstration data."
    ),
)
parser.add_argument(
    "--policy_video_every",
    type=int,
    default=1,
    help="Record one inference-video frame every N environment steps (default: 1).",
)
parser.add_argument(
    "--policy_video_fps",
    type=int,
    default=50,
    help="Playback FPS stored in learned-policy inference MP4 files (default: 50).",
)
parser.add_argument(
    "--policy_video_codec",
    type=str,
    default="mp4v",
    help="OpenCV fourcc used for learned-policy inference videos (default: mp4v).",
)
parser.add_argument(
    "--camera_width",
    type=int,
    default=640,
    help="Width of each data-collection camera image (used with --enable_cameras).",
)
parser.add_argument(
    "--camera_height",
    type=int,
    default=480,
    help="Height of each data-collection camera image (used with --enable_cameras).",
)
parser.add_argument(
    "--demo_output_dir",
    type=Path,
    default=None,
    help="Enable expert-demo collection and write flip_demo_*.pt plus four MP4 streams here.",
)
parser.add_argument("--num_demos", type=int, default=1, help="Number of expert episodes to collect.")
parser.add_argument(
    "--demo_success_only",
    action="store_true",
    help=(
        "Count and retain only officially successful teacher episodes. Failed/timeout "
        "attempts are discarded instead of becoming dataset files."
    ),
)
parser.add_argument(
    "--demo_dry_run",
    action="store_true",
    help=(
        "Scout successful teacher seeds without cameras or dataset files. Requires "
        "--demo_output_dir and --demo_success_only; the directory remains empty."
    ),
)
parser.add_argument(
    "--demo_max_attempts",
    type=int,
    default=200,
    help="Safety limit on total attempts when --demo_success_only is used (default: 200).",
)
parser.add_argument(
    "--demo_id_start",
    type=int,
    default=None,
    help=(
        "Optional minimum numeric demo ID. Use disjoint ranges only when multiple "
        "success-only collectors write to the same output directory."
    ),
)
parser.add_argument("--demo_seed", type=int, default=42, help="Base seed used for collected episodes.")
parser.add_argument(
    "--demo_record_every",
    type=int,
    default=1,
    help="Record one dataset frame every N control steps (control rate is 50 Hz).",
)
parser.add_argument(
    "--demo_max_steps_per_episode",
    type=int,
    default=5000,
    help="Reset and save a failed episode after this many environment steps.",
)
parser.add_argument("--demo_video_fps", type=int, default=50, help="FPS written into each raw MP4 stream.")
parser.add_argument(
    "--demo_video_codec",
    type=str,
    default="mp4v",
    help="OpenCV fourcc used for raw demo videos (default: mp4v).",
)
parser.add_argument("--policy_path", type=Path, default=None, help="Run a trained LeRobot policy instead of the expert.")
parser.add_argument("--dataset_root", type=Path, default=None, help="LeRobot dataset root used by --policy_path.")
parser.add_argument("--policy_device", type=str, default="cuda:0", help="Device used for LeRobot inference.")
parser.add_argument(
    "--replay_demo_path",
    type=Path,
    default=None,
    help=(
        "Replay the saved 12D arm actions in one raw flip_demo_*.pt file. "
        "This validates the recorder/action/environment contract without a learned policy."
    ),
)
parser.add_argument(
    "--dual_vla_backend",
    choices=("groot", "pi05"),
    default=None,
    help=(
        "Run two independent north/south VLA servers instead of the expert or a local policy. "
        "Both policies observe the same frame before one shared env.step()."
    ),
)
parser.add_argument(
    "--ready_communication",
    action="store_true",
    help=(
        "Use the GR00T 11D-state/7D-action READY communication contract. "
        "This requires checkpoints trained with communication_data_config.py."
    ),
)
parser.add_argument(
    "--face_assignment_mode",
    choices=("fixed", "oracle", "external_vlm"),
    default="fixed",
    help=(
        "fixed keeps the legacy task sentence; oracle derives face instructions from "
        "simulator pose; external_vlm asks a separate image VLM once for the approach "
        "semantics. After READY memory=(1,1), flip language is compiled deterministically."
    ),
)
parser.add_argument(
    "--face_vlm_endpoint",
    default=None,
    help="HTTP endpoint used only by --face_assignment_mode external_vlm.",
)
parser.add_argument(
    "--face_vlm_timeout_s",
    type=float,
    default=120.0,
    help="Timeout for each external image-VLM planning request.",
)
parser.add_argument(
    "--face_vlm_token_env",
    default="FLIPBOXES_FACE_VLM_TOKEN",
    help="Environment-variable name containing the optional VLM bearer token.",
)
parser.add_argument(
    "--audit_external_face_plan",
    action="store_true",
    help=(
        "Evaluation-only diagnostic: compare the external VLM face labels/targets with "
        "the simulator oracle after inference. Oracle data is never included in the VLM "
        "request and never changes the policy instruction or action."
    ),
)
parser.add_argument("--north_vla_host", default="127.0.0.1")
parser.add_argument("--north_vla_port", type=int, default=None)
parser.add_argument("--south_vla_host", default="127.0.0.1")
parser.add_argument("--south_vla_port", type=int, default=None)
parser.add_argument(
    "--vla_action_horizon",
    type=int,
    default=8,
    help="Number of synchronized steps consumed from both 16-step chunks before replanning.",
)
parser.add_argument(
    "--groot_action_execution_mode",
    choices=("open_loop", "temporal_ensemble"),
    default="temporal_ensemble",
    help=(
        "GR00T chunk execution: official-style open_loop executes one chunk directly; "
        "temporal_ensemble averages overlapping old/new chunks."
    ),
)
parser.add_argument("--vla_policy_seed", type=int, default=42)
parser.add_argument(
    "--ready_threshold",
    type=float,
    default=0.5,
    help=(
        "READY binary head probability threshold. This only calibrates the learned "
        "communication token; it does not inspect geometry, contact, or gate arm actions."
    ),
)
parser.add_argument(
    "--ready_confirmation_replans",
    type=int,
    default=3,
    help=(
        "Number of consecutive GR00T replans above --ready_threshold required before "
        "latching an agent READY token."
    ),
)
parser.add_argument(
    "--vla_warmup_steps",
    type=int,
    default=61,
    help=(
        "Hold both VLA arm commands at zero before the first inference. The default 61 "
        "matches every recorded successful demonstration: wait_box 1 step + settle 60 steps."
    ),
)
parser.add_argument("--action_clamp", type=float, default=None, help="Optional absolute clamp for policy actions.")
parser.add_argument(
    "--log_action_stats",
    action="store_true",
    help=(
        "Print aggregate policy statistics periodically and, for dual-VLA runs, "
        "agent-specific command/robot tracking diagnostics every environment step."
    ),
)
parser.add_argument(
    "--replan_every_step",
    action="store_true",
    help="Clear the diffusion action queue every environment step for fully closed-loop inference.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if not 0.0 < args_cli.ready_threshold < 1.0:
    parser.error("--ready_threshold must be strictly between 0 and 1")
if args_cli.ready_confirmation_replans <= 0:
    parser.error("--ready_confirmation_replans must be positive")

active_modes = sum(
    value is not None
    for value in (
        args_cli.demo_output_dir,
        args_cli.policy_path,
        args_cli.replay_demo_path,
        args_cli.dual_vla_backend,
    )
)
if active_modes > 1:
    parser.error(
        "--demo_output_dir, --policy_path, --replay_demo_path, and "
        "--dual_vla_backend are mutually exclusive."
    )
if active_modes and not (args_cli.demo_output_dir is not None and args_cli.demo_dry_run):
    args_cli.enable_cameras = True
if active_modes:
    args_cli.auto_start = True
# Legacy replay and the currently trained policies were recorded with the parcel
# already at the work station. New teacher collection intentionally keeps the
# short conveyor entry; learned-policy deployment is migrated only after the new
# conveyor-aware dataset has been trained.
if args_cli.policy_path is not None or args_cli.replay_demo_path is not None or args_cli.dual_vla_backend is not None:
    args_cli.spawn_at_station = True
if args_cli.demo_output_dir is not None:
    if args_cli.num_demos <= 0:
        parser.error("--num_demos must be greater than zero.")
    if args_cli.num_demos > 50:
        parser.error("--num_demos cannot exceed the user-specified limit of 50.")
    if args_cli.demo_record_every <= 0:
        parser.error("--demo_record_every must be greater than zero.")
    if args_cli.demo_max_steps_per_episode <= 0:
        parser.error("--demo_max_steps_per_episode must be greater than zero.")
    if args_cli.demo_max_attempts <= 0:
        parser.error("--demo_max_attempts must be greater than zero.")
    if args_cli.demo_success_only and args_cli.demo_max_attempts < args_cli.num_demos:
        parser.error("--demo_max_attempts cannot be smaller than --num_demos in success-only mode.")
    if args_cli.demo_dry_run and not args_cli.demo_success_only:
        parser.error("--demo_dry_run requires --demo_success_only.")
    if args_cli.demo_id_start is not None and args_cli.demo_id_start < 0:
        parser.error("--demo_id_start must be non-negative.")
if args_cli.policy_path is not None and args_cli.dataset_root is None:
    parser.error("--dataset_root is required with --policy_path.")
if args_cli.policy_video_dir is not None:
    if args_cli.dual_vla_backend is None and args_cli.policy_path is None:
        parser.error("--policy_video_dir requires --dual_vla_backend or --policy_path.")
    if args_cli.policy_video_every <= 0:
        parser.error("--policy_video_every must be greater than zero.")
    if args_cli.policy_video_fps <= 0:
        parser.error("--policy_video_fps must be greater than zero.")
if args_cli.dual_vla_backend is not None:
    default_ports = (5555, 5556) if args_cli.dual_vla_backend == "groot" else (8000, 8001)
    if args_cli.north_vla_port is None:
        args_cli.north_vla_port = default_ports[0]
    if args_cli.south_vla_port is None:
        args_cli.south_vla_port = default_ports[1]
    if not 1 <= args_cli.vla_action_horizon <= 16:
        parser.error("--vla_action_horizon must be in [1, 16].")
    if args_cli.vla_warmup_steps < 0:
        parser.error("--vla_warmup_steps must be non-negative.")
    # 두 VLA 학습 dataset과 modality metadata의 원본 해상도는 224x224다.
    # GR00T VideoToTensor는 입력 해상도를 metadata와 엄격히 비교하므로, deploy에서
    # 기본 640x480을 그대로 쓰면 resize transform에 도달하기 전에 요청이 거절된다.
    # PI0.5도 같은 세 camera contract를 사용하므로 두 backend 모두 여기서 통일한다.
    if (args_cli.camera_width, args_cli.camera_height) != (224, 224):
        print(
            "[flip-policy] overriding camera resolution to 224x224 for the dual-VLA contract",
            flush=True,
        )
    args_cli.camera_width = 224
    args_cli.camera_height = 224
if args_cli.ready_communication and args_cli.dual_vla_backend != "groot":
    parser.error("--ready_communication currently requires --dual_vla_backend groot.")
if args_cli.ready_communication and args_cli.face_assignment_mode not in {"oracle", "external_vlm"}:
    parser.error("--ready_communication requires oracle or external_vlm face assignment.")
if args_cli.face_assignment_mode != "fixed" and args_cli.dual_vla_backend != "groot":
    parser.error("non-fixed --face_assignment_mode currently requires GR00T.")
if args_cli.face_assignment_mode in {"oracle", "external_vlm"} and not args_cli.ready_communication:
    parser.error("oracle/external_vlm face assignment requires --ready_communication.")
if args_cli.face_assignment_mode == "external_vlm" and not args_cli.face_vlm_endpoint:
    parser.error("--face_assignment_mode external_vlm requires --face_vlm_endpoint.")
if args_cli.audit_external_face_plan and args_cli.face_assignment_mode != "external_vlm":
    parser.error("--audit_external_face_plan is valid only with external_vlm mode.")
if args_cli.face_vlm_timeout_s <= 0.0:
    parser.error("--face_vlm_timeout_s must be positive.")
if args_cli.completion_vlm_endpoint and not args_cli.enable_cameras:
    parser.error("--completion_vlm_endpoint requires --enable_cameras")
if args_cli.diagnostic_skip_completion_vlm and (not args_cli.demo_dry_run or args_cli.completion_vlm_endpoint):
    parser.error("Completion bypass is only a --demo_dry_run motion diagnostic without a VLM endpoint")
if args_cli.contact_align_before_flip and not (args_cli.completion_vlm_endpoint or args_cli.diagnostic_skip_completion_vlm):
    parser.error("The contact-align task requires --completion_vlm_endpoint; motion-only dry runs must explicitly use --diagnostic_skip_completion_vlm")
if args_cli.completion_vlm_endpoint and (args_cli.dual_vla_backend or args_cli.policy_path):
    parser.error("Completion VLM is currently wired to the expert FSM; staged learned-policy integration is pending")
if args_cli.contact_align_before_flip and (args_cli.contact_tool != "pad" or args_cli.contact_driven_clamp):
    parser.error("--contact_align_before_flip requires pad mode without --contact_driven_clamp; use --physical_contact_align for force control")
if args_cli.physical_contact_align and not args_cli.contact_align_before_flip:
    parser.error("--physical_contact_align requires --contact_align_before_flip")
if args_cli.physical_continuous_attitude_feedback and not args_cli.physical_contact_align:
    parser.error("Continuous attitude feedback requires --physical_contact_align")
if args_cli.physical_separate_normal_action and not args_cli.physical_contact_align:
    parser.error("Separate normal action requires --physical_contact_align")
if not 2. <= args_cli.physical_force_target_n <= 20.:
    parser.error("--physical_force_target_n must be between 2 and 20 N")
contact_heights = (args_cli.physical_contact_height_m, args_cli.physical_landing_contact_height_m)
if any(v is not None for v in contact_heights) and (
    not args_cli.physical_contact_align or any(v is None or not math.isfinite(v) for v in contact_heights)
):
    parser.error("Both physical contact heights require --physical_contact_align and finite values")
if not (0 <= args_cli.pad_dynamic_friction <= args_cli.pad_static_friction < float("inf")):
    parser.error("Pad friction must be finite with 0 <= dynamic <= static")
if args_cli.spawn_x_jitter_m < 0.0 or args_cli.spawn_y_jitter_m < 0.0:
    parser.error("--spawn_x_jitter_m and --spawn_y_jitter_m must be non-negative.")
if args_cli.belt_entry_distance_m <= 0.0 or args_cli.belt_exit_distance_m <= 0.0:
    parser.error("--belt_entry_distance_m and --belt_exit_distance_m must be positive.")
if args_cli.belt_speed_m_s <= 0.0:
    parser.error("--belt_speed_m_s must be positive.")
if args_cli.phase_blend_steps < 0:
    parser.error("--phase_blend_steps must be non-negative.")
if args_cli.pad_approach_steps < 80:
    parser.error("--pad_approach_steps must be at least 80.")
if not 0.0 <= args_cli.spawn_yaw_jitter_deg <= 12.0:
    parser.error("--spawn_yaw_jitter_deg must be between 0 and 12 degrees.")
if not 0.0 <= args_cli.spawn_yaw_exclusion_deg < 22.5:
    parser.error("--spawn_yaw_exclusion_deg must be in [0, 22.5) degrees.")
if args_cli.spawn_yaw_deg is not None and (
    not math.isfinite(args_cli.spawn_yaw_deg) or args_cli.debug_box_rpy is not None
    or args_cli.full_3d_spawn or args_cli.contact_tool != "pad"
):
    parser.error("--spawn_yaw_deg requires a finite angle and support-face pad spawn, without debug RPY/full-3D overrides")
if args_cli.full_3d_spawn and args_cli.spawn_barcode_mode != "side":
    parser.error("--full_3d_spawn cannot be combined with a discrete --spawn_barcode_mode.")

# ``pad`` is the historical yellow rectangular tool.  Internally it follows
# the same non-prehensile planning arc as the old tool-driven branch.  The
# small yellow collision/visual plate is authored as a spatially separated
# child of each panda_hand (so it follows the IK frame without a FixedJoint,
# spherical constraint, or second rigid-body reset path).
args_cli.pad_mode = args_cli.contact_tool == "pad"
if args_cli.pad_mode:
    args_cli.contact_tool = "pusher"

if args_cli.num_envs != 1:
    parser.error("This bimanual state-machine runner currently supports only --num_envs 1.")
if not any(arg == "--device" or arg.startswith("--device=") for arg in sys.argv[1:]):
    args_cli.device = "cpu"

def _scripted_clamp_enabled() -> bool:
    """Identify the legacy box-pose assistance used by archived experiments.

    This mode directly writes box pose and zeros velocity. It is not a physical
    magnetic/suction constraint and is not evidence of a friction grasp.
    """

    return (
        (
            (
                args_cli.contact_tool == "grasp"
                and args_cli.grasp_layout == "clamp"
            )
            or getattr(args_cli, "pad_mode", False)
        )
        and not args_cli.contact_driven_clamp
        and not args_cli.physical_contact_align
    )


RUN_HEADLESS = bool(args_cli.headless)
app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app


import cv2
import carb
import gymnasium as gym
import numpy as np
import torch
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

if args_cli.seed is not None:
    torch.manual_seed(args_cli.seed)

import isaaclab_tasks  # noqa: F401
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.sensors import CameraCfg
from isaaclab_tasks.utils import parse_env_cfg

from isaaclab_tasks.manager_based.manipulation.FlipBoxes_v2.face_reasoning import (
    DualAgentMemoryBank,
    assign_task_faces,
    quaternion_wxyz_to_matrix,
)
from isaaclab_tasks.manager_based.manipulation.FlipBoxes_v2.hybrid_factory_env_cfg import (
    FLIP_BUTTON_PUSH_DEPTH_M,
    flip_button_press_depth,
)
from isaaclab_tasks.manager_based.manipulation.FlipBoxes_v2.face_image_labels import (
    project_face_assignment_to_cameras,
    verify_polygon_depth_visibility,
)
from isaaclab_tasks.manager_based.manipulation.FlipBoxes_v2.hotkey_utils import KeyboardHotkeys


CONVEYOR_ROOT = "/World/HybridFactoryConveyorVisual"
MOVING_BELT_ROOT = "/World/HybridFactoryMovingBeltSurface"
BARCODE_AXIS_BOX = (0.0, 1.0, 0.0)


@dataclass(frozen=True)
class BoxSpec:
    """Geometry values after the task's authored spawn scale."""

    center_b: tuple[float, float, float]
    half_extents_b: tuple[float, float, float]


BOX_SPECS = {
    "Standard": BoxSpec((0.0, 0.100825, 0.059100), (0.125000, 0.100825, 0.066050)),
    "Middle": BoxSpec((0.0, 0.105000, 0.000000), (0.105000, 0.105000, 0.105000)),
    "NarrowWide": BoxSpec((0.001250, 0.020849, 0.073165), (0.187500, 0.020801, 0.161115)),
    "LongNarrow": BoxSpec((0.000500, 0.090825, 0.062281), (0.100000, 0.090825, 0.156731)),
}


ARM_TERMS = {
    "north_right_arm": ("robot_north_right", "north_right_gripper"),
    "south_right_arm": ("robot_south_right", "south_right_gripper"),
}

# Stock Franka geometry for the FlipBoxes_v2 IK frame.  In this task the
# panda_hand origin is controlled directly (body_offset=0), and the measured
# center of the closed finger pad is 58.4 mm along hand +Z.
FINGERTIP_OFFSET_M = 0.0584
FINGERTIP_HALF_THICKNESS_M = 0.009
# PushT-style tool: a short cylindrical puck whose flat circular face is the
# contact surface.  The pusher is driven from the panda_hand pose and has no
# grasping action; the stock gripper remains closed behind it.
PUSHER_FACE_OFFSET_M = 0.145
PUSHER_CENTER_OFFSET_M = 0.125
PUSHER_RADIUS_M = 0.040
PUSHER_HEIGHT_M = 0.040
# Rectangular contact pad mounted as a dedicated Franka end effector.  Its
# local +Z face is the contact face.  A slim cylindrical stem fills the space
# between panda_hand and the pad while the unused stock fingers are hidden.
# CROSS_RAIL moves the panda_hand itself through the opening before descent, so
# this compact stem can reverse through the rail after a physical top-pad yaw.
# Cardinal side-face singularities are handled by rotating the same physical
# L face to a safe diagonal heading, not by lengthening the collision tool.
PAD_CENTER_OFFSET_M = 0.165
PAD_FACE_OFFSET_M = 0.1775
PAD_SIZE_M = (0.075, 0.050, 0.025)
PAD_COLOR = (1.0, 0.78, 0.02)
# Start slightly inside the panda_hand housing so the rendered shank has no
# visible seam or air gap at the wrist mount.
PAD_STEM_START_OFFSET_M = 0.045
PAD_STEM_END_OFFSET_M = PAD_CENTER_OFFSET_M - 0.5 * PAD_SIZE_M[2]
PAD_STEM_CENTER_OFFSET_M = 0.5 * (PAD_STEM_START_OFFSET_M + PAD_STEM_END_OFFSET_M)
PAD_STEM_LENGTH_M = PAD_STEM_END_OFFSET_M - PAD_STEM_START_OFFSET_M
PAD_STEM_RADIUS_M = 0.012
PAD_STEM_COLOR = (0.16, 0.18, 0.20)
# TakingBalls RailButton mesh의 local +Y 범위(2.0..3.5)에 0.03 scale과 +90° X
# rotation을 적용하면 red cap top은 rigid root보다 약 0.105 m 높다.
FLIP_BUTTON_TOP_OFFSET_M = 0.102
FLIP_BUTTON_APPROACH_CLEARANCE_M = 0.080
# 기울어진 post-flip pad도 10 mm TakingBalls trigger를 지나도록 target에는
# joint trigger보다 충분한 overtravel을 둔다. 성공 판정은 target이 아니라 실제
# prismatic travel이므로 32 mm command가 접촉 없는 성공을 만들지는 않는다.
# Post-flip wrist branch에 따라 south Cartesian press가 target보다 최대 약 4 cm
# 위에서 정지할 수 있다. Command overtravel만 80 mm로 두고, 성공은 여전히
# TakingBalls prismatic joint의 실제 10 mm travel로 판정한다. 도달 tolerance로
# 성공을 위조하지 않으며, 정상 branch는 10 mm에서 즉시 종료한다.
FLIP_BUTTON_PRESS_OVERTRAVEL_M = 0.080
# Sensor noise와 미세한 resting impulse를 제외하고 "실제 pad가 box를 누르기 시작함"으로
# 판정할 최소 힘. 이 값은 dataset audit/evaluation에만 쓰며 arm action을 막지 않는다.
COMMUNICATION_EARLY_CONTACT_FORCE_N = 0.35
COMMUNICATION_VIOLATION_MARKER = "[flip-policy] COMMUNICATION_VIOLATION"
# READY timing은 barcode class에 따라 인위적으로 정하지 않는다. 두 arm이 같은
# Cartesian 평균 속도로 서로 다른 길이의 경로를 이동한 결과 먼저 도착한 쪽만
# READY를 publish한다. 대칭 spawn은 곧바로 00->11이 될 수 있고, 비대칭 spawn은
# 자연스럽게 00->10->11 또는 00->01->11이 된다.
# 두 Franka의 relative DLS가 rail 안쪽의 수직-pad pose에서 약 3.0 cm steady-state
# 오차를 남기는 경우가 있다. Target 자체는 여전히 contact 전 pose이고 sensor audit가
# memory=11 전 실제 접촉을 0.35 N에서 거부하므로, 3.5 cm는 가짜 READY가 아니라
# 실제 도달 가능한 pre-contact envelope의 허용오차다.
COMMUNICATION_READY_POSITION_TOLERANCE_M = 0.035
# Explicit simulation parameters, not calibrated rubber properties. The parcel
# uses 0.8 / 0.6 with multiply combination (legacy defaults give 9.6 / 6.0).
PAD_STATIC_FRICTION = args_cli.pad_static_friction
PAD_DYNAMIC_FRICTION = args_cli.pad_dynamic_friction
# PhysX가 보고하는 양 pad 접촉력이 이 값 이상이면 실제 면 접촉이 유지된
# 것으로 본다. down 두 번째 clamp는 3.0~3.3 N에서 안정적으로 박스를
# 지지했는데 과거 4 N 이분 임계값이 roll 명령을 영구 정지시켰다. 2.5 N
# 미만의 순간 unload에서는 여전히 roll을 멈추고 squeeze만 회복시킨다.
PAD_ROLL_CONTACT_MIN_FORCE_N = 2.5
# The flip is a twist about the pad-face normal.  Give PhysX the finite patch
# radius of the real 75 x 50 mm plate so that this broad contact produces
# torsional friction instead of behaving like a frictional point contact.
PAD_TORSIONAL_PATCH_RADIUS_M = 0.034
PAD_MIN_TORSIONAL_PATCH_RADIUS_M = 0.024
# Lift the cube far enough that small roll/translation errors cannot bring its
# lower corner back onto the conveyor structure during the in-air wrist roll.
# The completion check below deliberately uses a smaller *measured* clearance
# so a few millimetres of compliant pad slip do not make the phase deadlock.
PAD_LIFT_HEIGHT_M = 0.185
# A 0.21 m cube rotating about a horizontal center axis needs
# sqrt(2)*0.105 - 0.105 ~= 43.5 mm beyond its upright support extent.
# Seventy millimetres therefore keeps the lowest corner physically clear of
# the belt while avoiding a needless 100 mm gate that arbitrary-yaw clamps
# cannot always hold after compliant tilt.
PAD_MIN_BOTTOM_CLEARANCE_M = 0.070


def _smootherstep01(value: float) -> float:
    """Quintic 0..1 blend with zero velocity and acceleration at both ends."""

    value = max(0.0, min(1.0, float(value)))
    return value * value * value * (value * (value * 6.0 - 15.0) + 10.0)


def _smoothstep01(value: float) -> float:
    """Cubic 0..1 blend with a quicker, still zero-velocity start and stop."""

    value = max(0.0, min(1.0, float(value)))
    return value * value * (3.0 - 2.0 * value)


def _robot_speed_ratio(*, loaded: bool = False) -> float:
    """Return speed relative to the verified 3.0 baseline.

    Values below the baseline can deliberately slow every phase.  Values
    above it accelerate only unloaded/free-space motion; loaded pad contact
    remains at the verified limit so the flip and landing cannot become an
    impulse or outrun the physical box face.
    """

    ratio = float(args_cli.robot_speed_scale) / 3.0
    return min(ratio, 1.0) if loaded else min(ratio, 2.0)


def _tool_contact_offset_m() -> float:
    if getattr(args_cli, "pad_mode", False):
        return PAD_FACE_OFFSET_M
    return PUSHER_FACE_OFFSET_M if args_cli.contact_tool == "pusher" else FINGERTIP_OFFSET_M


def _tool_half_thickness_m() -> float:
    if getattr(args_cli, "pad_mode", False):
        return 0.5 * PAD_SIZE_M[2]
    return PUSHER_RADIUS_M if args_cli.contact_tool == "pusher" else FINGERTIP_HALF_THICKNESS_M


@dataclass
class Tuning:
    max_pos_step_m: float = 0.010
    max_rot_step_rad: float = 0.055
    pregrasp_clearance_m: float = 0.035
    descent_clearance_m: float = 0.100
    rail_outer_y_m: float = 0.69
    rail_inner_safe_y_m: float = 0.24
    rail_top_z_m: float = 1.155
    rail_vertical_clearance_m: float = 0.13
    # Positive means that the closed fingertip is commanded this far into the
    # nominal box surface.
    contact_preload_m: float = 0.004
    yaw_world_preload_m: float = 0.006
    yaw_fingertip_feed_m: float = 0.012
    yaw_recenter_step_m: float = 0.030
    yaw_lateral_recenter_step_m: float = 0.020
    yaw_contact_height_ratio: float = 0.12
    roll_low_height_min_ratio: float = 0.68
    roll_low_height_max_ratio: float = 0.74
    roll_brace_height_min_ratio: float = 0.40
    roll_brace_height_max_ratio: float = 0.48
    yaw_contact_width_ratio: float = 0.10
    roll_center_width_ratio: float = 0.15
    roll_contact_min_width_ratio: float = 0.60
    roll_contact_max_width_ratio: float = 0.85
    roll_primary_lift_m: float = 0.12
    roll_secondary_lift_m: float = 0.015
    roll_normal_press_m: float = 0.250
    roll_brace_press_m: float = 0.120
    roll_active_lift_m: float = 0.180
    roll_arc_preload_m: float = 0.012
    roll_arc_lead_deg: float = 4.0
    roll_arc_max_step_deg: float = 0.30
    pinch_depth_m: float = 0.003
    pinch_lift_m: float = 0.080
    pinch_squeeze_steps: int = 60
    pinch_lift_steps: int = 160
    roll_contact_force_low_n: float = 0.4
    roll_contact_force_healthy_n: float = 1.0
    roll_contact_force_target_n: float = 5.0
    roll_force_squeeze_gain_m_n: float = 0.0006
    roll_force_squeeze_max_m: float = 0.003
    roll_tracking_lead_deg: float = 45.0
    roll_release_angle_deg: float = 55.0
    position_tolerance_m: float = 0.025
    rotation_tolerance_rad: float = 0.14
    alignment_rotation_tolerance_rad: float = 0.70
    settle_speed_m_s: float = 0.06
    settle_angular_speed_rad_s: float = 0.15
    settle_steps: int = 15
    contact_hold_steps: int = 25
    yaw_push_steps: int = 90
    roll_push_steps: int = 450
    release_steps: int = 20
    clear_support_steps: int = 4
    max_motion_steps: int = 1500
    max_manipulation_attempts: int = 20
    yaw_tolerance_deg: float = 5.0
    push_goal_tolerance_deg: float = 5.0
    barcode_tolerance_deg: float = 12.0


class Phase(Enum):
    IDLE = auto()
    WAIT_BOX = auto()
    SETTLE = auto()
    APPROACH = auto()
    ALIGN = auto()
    CROSS_RAIL = auto()
    DESCEND = auto()
    CONTACT = auto()
    LIFT = auto()
    GRASP_CLOSE = auto()
    GRASP_ALIGN = auto()
    GRASP_LIFT = auto()
    GRASP_FLIP = auto()
    GRASP_RELEASE = auto()
    GRASP_RELEASE_ESCAPE = auto()
    YAW_PUSH = auto()
    ROLL_PUSH = auto()
    RELEASE = auto()
    RETRACT_CONTACT = auto()
    SECURE_TOP = auto()
    CLEAR_SUPPORT = auto()
    SET_DOWN = auto()
    CLEAR_TOP = auto()
    RETREAT_UP = auto()
    REPLAN_INSIDE = auto()
    RETREAT_OUT = auto()
    POST_SETTLE = auto()
    VERIFY = auto()
    VLM_VERIFY = auto()
    VLM_REPLAN = auto()
    BUTTON_APPROACH = auto()
    BUTTON_PRESS = auto()
    BUTTON_RELEASE = auto()
    BELT_EXIT = auto()
    DONE = auto()
    FAILED = auto()


@dataclass
class FlipState:
    phase: Phase = Phase.IDLE
    phase_step: int = 0
    box_name: str | None = None
    belt_stopped: bool = False
    belt_repositioning: bool = False
    stable_steps: int = 0
    start_requested: bool = False
    manipulation_kind: str | None = None
    # 전방위 yaw spawn에서는 옆면 pad pose가 Franka의 X workspace 경계에
    # 걸릴 수 있다. 이 flag가 켜진 yaw는 두 pad를 box 상면에 내려놓고 서로
    # 반대인 접선 방향으로 움직여 순수 Z축 torque를 만드는 사전 정렬이다.
    # box pose를 직접 쓰는 scripted motion이 아니라 실제 pad collision/friction과
    # 두 Cartesian IK action만 사용한다.
    yaw_top_down: bool = False
    yaw_command_angle_rad: float = 0.0
    yaw_exit_stage: int = 0
    # Top-down yaw 진입 때 두 IK controller가 실제로 통과한 Cartesian frame을
    # 함께 저장한다. 회전 후 단순 endpoint 보간으로 빠져나오면 south Franka가
    # 다른 redundant IK branch를 선택해 rail 쪽으로 내려가는 경우가 있었다.
    # 따라서 접촉 전 DESCEND/ALIGN의 측정 pose를 역순으로 재생한다.
    yaw_entry_waypoints: list[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = field(default_factory=list)
    yaw_exit_waypoint_index: int = 0
    # Qwen/oracle가 최초 RGB에서 고른 L face의 물리적 box-local 축을 episode
    # 동안 고정한다. Reachability를 위한 top-down yaw 뒤에 world compass를 다시
    # 계산하면 barcode-down에서 R/L pair 자체가 바뀔 수 있으므로 금지한다.
    task_contact_face_axis: int | None = None
    task_north_face_sign: float | None = None
    task_barcode_status: str | None = None
    reach_prealignment_complete: bool = False
    pad_contact_face_axis: int = 0
    pad_squeeze_m: float = 0.0
    manipulation_attempts: int = 0
    roll_attempts: int = 0
    roll_geometric_fallback: bool = False
    manipulation_goal_hold_steps: int = 0
    sampled_u_m: float = 0.0
    sampled_v_m: float = 0.0
    north_sampled_v_m: float = 0.0
    south_sampled_v_m: float = 0.0
    roll_tangent_half_extent_m: float = 0.0
    planned_angle_rad: float = 0.0
    push_steps: int = 1
    goal_box_quat: torch.Tensor | None = None
    box_center_start: torch.Tensor | None = None
    box_quat_start: torch.Tensor | None = None
    north_pregrasp_pos: torch.Tensor | None = None
    south_pregrasp_pos: torch.Tensor | None = None
    north_pregrasp_quat: torch.Tensor | None = None
    south_pregrasp_quat: torch.Tensor | None = None
    north_rail_quat: torch.Tensor | None = None
    south_rail_quat: torch.Tensor | None = None
    north_clear_pos: torch.Tensor | None = None
    south_clear_pos: torch.Tensor | None = None
    north_inside_high_pos: torch.Tensor | None = None
    south_inside_high_pos: torch.Tensor | None = None
    north_descent_pos: torch.Tensor | None = None
    south_descent_pos: torch.Tensor | None = None
    north_contact_pos: torch.Tensor | None = None
    south_contact_pos: torch.Tensor | None = None
    north_contact_point_pos: torch.Tensor | None = None
    south_contact_point_pos: torch.Tensor | None = None
    north_contact_offset_b: torch.Tensor | None = None
    south_contact_offset_b: torch.Tensor | None = None
    north_contact_quat: torch.Tensor | None = None
    south_contact_quat: torch.Tensor | None = None
    north_lift_pos: torch.Tensor | None = None
    south_lift_pos: torch.Tensor | None = None
    north_push_pos: torch.Tensor | None = None
    south_push_pos: torch.Tensor | None = None
    north_push_quat: torch.Tensor | None = None
    south_push_quat: torch.Tensor | None = None
    roll_pivot_pos: torch.Tensor | None = None
    roll_axis_w_start: torch.Tensor | None = None
    roll_tangent_w_start: torch.Tensor | None = None
    roll_face_normal_w_start: torch.Tensor | None = None
    support_clear_direction_w: torch.Tensor | None = None
    roll_drive_angle_rad: float = 0.0
    roll_command_angle_rad: float = 0.0
    north_retreat_pos: torch.Tensor | None = None
    south_retreat_pos: torch.Tensor | None = None
    north_retreat_quat: torch.Tensor | None = None
    south_retreat_quat: torch.Tensor | None = None
    grasp_lift_center: torch.Tensor | None = None
    grasp_align_goal_quat: torch.Tensor | None = None
    grasp_align_goal_center: torch.Tensor | None = None
    grasp_align_complete: bool = False
    measured_teacher_clamp: object | None = None
    physical_controller: object | None = None
    physical_last_measurement: dict | None = None
    completion_vlm_result: dict | None = None
    completion_vlm_requests: int = 0
    button_north_max_error_m: float = 0.0
    button_north_max_rotation_rad: float = 0.0
    button_north_max_joint_error_rad: float = 0.0
    completion_vlm_event_paths: list[str] = field(default_factory=list)
    reveal_vlm_requests: int = 0
    reveal_vlm_event_paths: list[str] = field(default_factory=list)
    staged_memory: object | None = None
    grasp_face_assignment: dict | None = None
    reveal_regrasp_reference_quats: dict[str, torch.Tensor] = field(default_factory=dict)
    task_frame: int = 0
    grasp_release_center: torch.Tensor | None = None
    grasp_release_start_center: torch.Tensor | None = None
    release_escape_clear_steps: int = 0
    align_position_ready: bool = False
    # If the nominal edge wrist roll is outside the rail-safe IK envelope,
    # keep the measured reachable frame through close/lift instead of twisting
    # the loaded fingers back into the rail.
    grasp_nominal_blend_allowed: bool = True
    # Accumulated orientation command for the contact-only in-air turn.  The
    # target must lead the measured box pose; recomputing it only as
    # ``current + 4 deg`` each frame lets both wrists settle with almost no
    # tangential force and produces zero turning torque.
    grasp_flip_command_quat: torch.Tensor | None = None
    # Contact-only pad rotation asks the wrists to finish 12 degrees beyond
    # the exact box goal so frictional slip still leaves turning torque.  The
    # progress fields below detect a stalled two-quarter-turn plan and enable
    # only a bounded physical tangential pad assist; the box pose is never
    # written and the task acceptance tolerance is unchanged.
    grasp_flip_overtravel_deg: float = 12.0
    grasp_flip_best_goal_error_rad: float = math.inf
    grasp_flip_stall_steps: int = 0
    grasp_two_stage_episode: bool = False
    grasp_flip_lead_limit_deg: float = 15.0
    grasp_flip_recovery_lead_deg: float = 15.0
    # Hold the measured barcode-up attitude during the gentle landing.  If
    # this is recomputed from the box every frame, belt contact can rotate the
    # box while both closed hands simply follow that rotation.
    grasp_release_quat: torch.Tensor | None = None
    grasp_release_north_start_pos: torch.Tensor | None = None
    grasp_release_south_start_pos: torch.Tensor | None = None
    grasp_release_north_start_quat: torch.Tensor | None = None
    grasp_release_south_start_quat: torch.Tensor | None = None
    grasp_release_drop_m: float = 0.0
    # Non-decreasing Cartesian target correction used only while lowering.
    # Loaded dual-arm IK can retain a few centimetres of steady-state height
    # error.  Latching this correction lets the pads descend until the belt
    # physically supports the parcel without ever raising the target again.
    grasp_release_overtravel_m: float = 0.0
    grasp_release_recovery_attempts: int = 0
    # Assisted magnetic-pad task에서는 barcode-down도 같은 grasp로 연속 180도를
    # 수행하므로 False다. ``--contact_driven_clamp`` 물리 진단에서만 과거의
    # 90도 release/replan 실험을 표시할 수 있도록 field를 남긴다.
    grasp_intermediate_replan: bool = False
    # Barcode-down의 첫 착지 뒤 startup Cartesian pose로 복귀할 때
    # 0.6 m 이상 translation과 2 rad 이상 wrist rotation을 한 번에
    # 요구하면 redundant Franka IK가 잘못된 branch에 고정될 수 있다.
    # stage 0은 현재 wrist quaternion을 유지하며 home position으로 이동하고,
    # stage 1은 그 위치에서 home quaternion만 회복한다.
    intermediate_home_stage: int = 0
    # Actual end-effector frames captured on phase entry.  The controller
    # blends from these frames to the new phase targets, preventing position
    # and quaternion commands from changing discontinuously at state borders.
    transition_blend_phase: Phase | None = None
    north_transition_start_pos: torch.Tensor | None = None
    south_transition_start_pos: torch.Tensor | None = None
    north_transition_start_quat: torch.Tensor | None = None
    south_transition_start_quat: torch.Tensor | None = None
    # Exact Cartesian IK frames recorded after startup homing.  A successful
    # episode ends only after both arms have smoothly returned to these poses.
    north_home_pos: torch.Tensor | None = None
    south_home_pos: torch.Tensor | None = None
    north_home_quat: torch.Tensor | None = None
    south_home_quat: torch.Tensor | None = None
    # Teacher와 learned policy가 공유할 수 있는 유일한 communication state다.
    # 이 bank는 READY를 저장할 뿐 contact action을 차단하거나 생성하지 않는다.
    communication_memory: DualAgentMemoryBank = field(default_factory=DualAgentMemoryBank)
    communication_teacher_enabled: bool = False
    # 첫 READY는 barcode class로 미리 지정하지 않는다. 아래 값은 실제 Cartesian
    # 도착을 관측한 뒤 provenance로만 채우며 controller target 선택에는 쓰지 않는다.
    communication_first_ready_agent: str | None = None
    # 두 agent가 같은 평균 Cartesian 속도로 서로 다른 경로를 이동하도록 계산한
    # episode/phase별 duration이다. 짧은 path가 자연스럽게 먼저 끝난다.
    communication_approach_steps_by_agent: dict[str, int] = field(default_factory=dict)
    communication_ready_arrival_steps: dict[str, int] = field(default_factory=dict)
    communication_ready_hold_poses: dict = field(default_factory=dict)
    # Flip 검증 뒤 south arm이 누르는 physical completion button의 Cartesian target.
    button_north_hold_pos: torch.Tensor | None = None
    button_north_hold_quat: torch.Tensor | None = None
    button_south_approach_pos: torch.Tensor | None = None
    button_south_press_pos: torch.Tensor | None = None
    button_south_quat: torch.Tensor | None = None
    button_origin_z_m: float | None = None
    button_max_press_depth_m: float = 0.0


@dataclass
class PolicyMagneticClampState:
    """Learned-policy rollout용 switchable bilateral magnetic clamp 상태.

    Teacher가 사용하는 industrial magnetic-pad 가정을 deploy에서도 동일하게 적용한다.
    두 READY가 latch된 뒤 양쪽 pad가 실제 box contact를 만들기 전에는 절대 attach하지
    않는다. Attach 뒤 box는 두 실제 pad frame의 평균 rigid motion만 따라가므로 teacher
    FSM phase나 oracle goal pose를 읽지 않는다.
    """

    attached: bool = False
    released: bool = False
    box_name: str | None = None
    box_center_at_attach: torch.Tensor | None = None
    box_quat_at_attach: torch.Tensor | None = None
    north_face_at_attach: torch.Tensor | None = None
    south_face_at_attach: torch.Tensor | None = None
    north_quat_at_attach: torch.Tensor | None = None
    south_quat_at_attach: torch.Tensor | None = None
    north_radius_at_attach_m: float = 0.0
    south_radius_at_attach_m: float = 0.0


def set_phase(state: FlipState, phase: Phase) -> None:
    if phase == Phase.GRASP_ALIGN and state.staged_memory is not None:
        if state.staged_memory.phase in {"reveal_approach", "l_approach"}:
            state.staged_memory.mark_contact(bilateral_contact=True)
    state.phase = phase
    state.phase_step = 0
    print(f"[flip] -> {phase.name}")


def _action_slices(env) -> dict[str, slice]:
    slices: dict[str, slice] = {}
    offset = 0
    for name, dim in zip(env.action_manager.active_terms, env.action_manager.action_term_dim):
        slices[name] = slice(offset, offset + dim)
        offset += dim
    return slices


def _controlled_frame_pose_w(env, arm_term_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Read the exact body-offset frame controlled by an IK action term."""

    term = env.action_manager.get_term(arm_term_name)
    robot = env.scene[term.cfg.asset_name]
    hand_pos = robot.data.body_pos_w[:, term._body_idx]
    hand_quat = robot.data.body_quat_w[:, term._body_idx]
    if term.cfg.body_offset is None:
        return hand_pos, hand_quat
    offset_pos = torch.tensor(term.cfg.body_offset.pos, dtype=torch.float32, device=env.device).unsqueeze(0)
    offset_quat = torch.tensor(term.cfg.body_offset.rot, dtype=torch.float32, device=env.device).unsqueeze(0)
    return math_utils.combine_frame_transforms(hand_pos, hand_quat, offset_pos, offset_quat)


def _set_arm_ik_damping(env, lambda_val: float) -> None:
    """두 relative-pose DLS controller의 damping만 같은 값으로 바꾼다.

    Action contract(각 arm 6D relative pose, scale=0.5)은 전혀 바뀌지 않는다.
    0.04는 top-down 진입·회전·역복귀의 한 묶음에서 사용하고, 실제
    side clamp/flip 전에 Isaac Lab 기본값 0.01로 반드시 복원한다.
    """

    for arm_term_name in ("north_right_arm", "south_right_arm"):
        term = env.action_manager.get_term(arm_term_name)
        term._ik_controller.cfg.ik_params["lambda_val"] = float(lambda_val)


def _spawn_yellow_flip_pads(env) -> None:
    """Create one stem-mounted collision pad on each panda_hand.

    The cuboid is collision geometry beneath the existing panda_hand rigid
    body.  The slim stem is its visual mounting shank; it intentionally has no
    collider because the wrist remains outside the side rail while the pad is
    inside it.  The end-effector contact is therefore the visible yellow pad,
    without an auxiliary rigid body, FixedJoint, spherical constraint, or
    box-pose control.
    """

    stage = env.sim.get_initial_stage()
    pad_material_path = "/World/YellowFlipPadMaterial"
    if not stage.GetPrimAtPath(pad_material_path).IsValid():
        # The parcel uses 0.8 / 0.6 multiply-combination.  Coefficients above
        # one model a high-grip rubber face without modifying the box asset.
        pad_material_cfg = sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=PAD_STATIC_FRICTION,
            dynamic_friction=PAD_DYNAMIC_FRICTION,
            restitution=0.0,
        )
        pad_material_cfg.func(pad_material_path, pad_material_cfg)
    for label, arm_name in (("north", "north_right_arm"), ("south", "south_right_arm")):
        term = env.action_manager.get_term(arm_name)
        robot = env.scene[term.cfg.asset_name]
        root_path = str(robot.root_physx_view.prim_paths[0])
        stem_path = f"{root_path}/panda_hand/YellowFlipPadStem"
        stem_prim = UsdGeom.Cylinder.Define(stage, stem_path).GetPrim()
        stem = UsdGeom.Cylinder(stem_prim)
        stem.CreateAxisAttr("Z")
        stem.CreateRadiusAttr(PAD_STEM_RADIUS_M)
        stem.CreateHeightAttr(PAD_STEM_LENGTH_M)
        stem.CreateDisplayColorAttr([Gf.Vec3f(*PAD_STEM_COLOR)])
        stem.CreateDisplayOpacityAttr([1.0])
        stem_xformable = UsdGeom.Xformable(stem_prim)
        stem_xformable.ClearXformOpOrder()
        stem_xformable.AddTranslateOp().Set(
            Gf.Vec3d(0.0, 0.0, PAD_STEM_CENTER_OFFSET_M)
        )
        pad_path = f"{root_path}/panda_hand/YellowFlipPad"
        pad_prim = UsdGeom.Cube.Define(stage, pad_path).GetPrim()
        cube = UsdGeom.Cube(pad_prim)
        cube.CreateSizeAttr(1.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(*PAD_COLOR)])
        cube.CreateDisplayOpacityAttr([1.0])
        xformable = UsdGeom.Xformable(pad_prim)
        xformable.ClearXformOpOrder()
        xformable.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, PAD_CENTER_OFFSET_M))
        xformable.AddScaleOp().Set(Gf.Vec3f(*PAD_SIZE_M))
        collision_api = UsdPhysics.CollisionAPI.Apply(pad_prim)
        collision_api.CreateCollisionEnabledAttr(True)
        physx_collision = PhysxSchema.PhysxCollisionAPI.Apply(pad_prim)
        physx_collision.CreateContactOffsetAttr(0.003)
        physx_collision.CreateRestOffsetAttr(0.0)
        physx_collision.CreateTorsionalPatchRadiusAttr(PAD_TORSIONAL_PATCH_RADIUS_M)
        physx_collision.CreateMinTorsionalPatchRadiusAttr(PAD_MIN_TORSIONAL_PATCH_RADIUS_M)
        if stage.GetPrimAtPath(pad_material_path).IsValid():
            sim_utils.bind_physics_material(
                pad_path,
                pad_material_path,
                stage=stage,
                stronger_than_descendants=True,
            )
        print(
            f"[flip] stem-mounted physical yellow hand pad: {label}, path={pad_path}, "
            f"size={PAD_SIZE_M}, center_offset={PAD_CENTER_OFFSET_M:.3f} m, "
            f"stem=(length={PAD_STEM_LENGTH_M:.3f} m, radius={PAD_STEM_RADIUS_M:.3f} m), "
            f"friction=({PAD_STATIC_FRICTION:.1f}, {PAD_DYNAMIC_FRICTION:.1f}), "
            f"torsional_patch={PAD_TORSIONAL_PATCH_RADIUS_M:.3f} m"
        )


def _set_attached_pad_collision(
    env, enabled: bool, arm_names: tuple[str, ...] = ("north_right_arm", "south_right_arm")
) -> None:
    """Set pad colliders for legacy assisted runs; physical runs keep them on.

    Disabling a collider is an artificial release mechanism, not a physical
    model of disengaging a frictional grasp.
    """

    if args_cli.physical_contact_align and not enabled:
        raise RuntimeError("Physical contact mode cannot disable pad collision to release the box")
    stage = env.sim.get_initial_stage()
    changed = 0
    for arm_name in arm_names:
        term = env.action_manager.get_term(arm_name)
        robot = env.scene[term.cfg.asset_name]
        root_path = str(robot.root_physx_view.prim_paths[0])
        pad_prim = stage.GetPrimAtPath(
            f"{root_path}/panda_hand/YellowFlipPad"
        )
        if not pad_prim.IsValid():
            continue
        attr = pad_prim.GetAttribute("physics:collisionEnabled")
        if not attr.IsValid():
            attr = UsdPhysics.CollisionAPI.Apply(
                pad_prim
            ).CreateCollisionEnabledAttr()
        attr.Set(bool(enabled))
        changed += 1
    print(
        f"[flip] assisted pad contact={'engaged' if enabled else 'released'} "
        f"({changed} colliders)",
        flush=True,
    )


def _spawn_pad_tools(env) -> dict[str, str]:
    """Return the visible rigid pads used for physical contact.

    There is exactly one pad per arm.  The yellow rendered cuboid and its
    collider are the same prim; no visual-only duplicate is authored on the
    Franka hand.
    """

    for name in ("pad_north", "pad_south"):
        if name not in set(env.scene.keys()):
            raise RuntimeError(f"missing configured yellow pad entity: {name}")
    print(
        "[flip] visible physical yellow pads ready: "
        f"size={PAD_SIZE_M}, center_offset={PAD_CENTER_OFFSET_M:.3f} m, "
        f"face_offset={PAD_FACE_OFFSET_M:.3f} m"
    )
    return {"north": "pad_north", "south": "pad_south"}


def _update_pad_tools(env, tools: dict[str, str]) -> None:
    """Follow the controlled hand frame with the detached contact plates."""

    center_offset = torch.tensor(
        [[0.0, 0.0, PAD_CENTER_OFFSET_M]], dtype=torch.float32, device=env.device
    )
    for label, arm_name in (("north", "north_right_arm"), ("south", "south_right_arm")):
        hand_pos, hand_quat = _controlled_frame_pose_w(env, arm_name)
        center = hand_pos + math_utils.quat_apply(hand_quat, center_offset)
        env.scene[tools[label]].write_root_pose_to_sim(torch.cat((center, hand_quat), dim=1))


def _set_pad_kinematic(env, tools: dict[str, str], enabled: bool) -> None:
    """Use dynamic pads during reset and kinematic hand-following in flight."""

    stage = env.sim.get_initial_stage()
    changed = 0
    for name in tools.values():
        root_path = env.scene[name].root_physx_view.prim_paths[0]
        root = stage.GetPrimAtPath(str(root_path))
        if not root.IsValid():
            continue
        attr = root.GetAttribute("physics:kinematicEnabled")
        if not attr.IsValid():
            attr = UsdPhysics.RigidBodyAPI.Apply(root).CreateKinematicEnabledAttr()
        attr.Set(bool(enabled))
        changed += 1
    print(f"[flip] separated pad kinematic={'on' if enabled else 'off'} ({changed} bodies)", flush=True)


def _spawn_pusher_tools(env) -> dict[str, str]:
    """Return the configured PushT pusher rigid-object entities."""

    scene_keys = set(env.scene.keys())
    for name in ("pusher_north", "pusher_south"):
        if name not in scene_keys:
            raise RuntimeError(f"missing configured pusher entity: {name}")
    print(
        "[flip] PushT circular pushers ready: "
        f"radius={PUSHER_RADIUS_M:.3f} m, face_offset={PUSHER_FACE_OFFSET_M:.3f} m, "
        "driver=kinematic_rigid_object"
    )
    return {"north": "pusher_north", "south": "pusher_south"}


def _set_pusher_collision(env, enabled: bool) -> None:
    """Gate puck collisions while the wrists cross the conveyor steel."""

    stage = env.sim.get_initial_stage()
    changed = 0
    for name in ("pusher_north", "pusher_south"):
        # RigidObjectCfg stores an env-regex path; use the instantiated PhysX
        # view path so the USD collision attribute is addressed directly.
        root_path = env.scene[name].root_physx_view.prim_paths[0]
        root = stage.GetPrimAtPath(str(root_path))
        for prim in Usd.PrimRange(root):
            attr = prim.GetAttribute("physics:collisionEnabled")
            if not attr.IsValid() and not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if attr.IsValid():
                attr.Set(enabled)
            else:
                UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(enabled)
            changed += 1
    print(f"[flip] PushT collision={'on' if enabled else 'off'} ({changed} shapes)")


def _set_stock_finger_collision(env, enabled: bool) -> None:
    """Keep the visual Franka gripper closed without letting it fight the puck."""

    stage = env.sim.get_initial_stage()
    changed = 0
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if "RobotNorthRight" not in path and "RobotSouthRight" not in path:
            continue
        if "finger" not in path.lower():
            continue
        attr = prim.GetAttribute("physics:collisionEnabled")
        if not attr.IsValid() and not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if attr.IsValid():
            attr.Set(enabled)
        else:
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(enabled)
        changed += 1
    print(f"[flip] stock finger collision={'on' if enabled else 'off'} ({changed} shapes)")


def _set_stock_finger_visibility(env, visible: bool) -> None:
    """Hide the unused two-finger jaws when the stem-mounted pad is active."""

    stage = env.sim.get_initial_stage()
    changed = 0
    for arm_name in ("north_right_arm", "south_right_arm"):
        term = env.action_manager.get_term(arm_name)
        robot = env.scene[term.cfg.asset_name]
        root_path = str(robot.root_physx_view.prim_paths[0])
        for finger_name in ("panda_leftfinger", "panda_rightfinger"):
            finger_prim = stage.GetPrimAtPath(f"{root_path}/{finger_name}")
            if not finger_prim.IsValid():
                continue
            imageable = UsdGeom.Imageable(finger_prim)
            if visible:
                imageable.MakeVisible()
            else:
                imageable.MakeInvisible()
            changed += 1
    print(f"[flip] stock finger visibility={'on' if visible else 'off'} ({changed} links)")


def _update_pusher_tools(env, tools: dict[str, str]) -> None:
    """Track pusher rigid-object poses from the two panda_hand world frames."""

    center_offset = torch.tensor(
        [[0.0, 0.0, PUSHER_CENTER_OFFSET_M]], dtype=torch.float32, device=env.device
    )
    for label, arm_name in (("north", "north_right_arm"), ("south", "south_right_arm")):
        hand_pos, hand_quat = _controlled_frame_pose_w(env, arm_name)
        center = hand_pos + math_utils.quat_apply(hand_quat, center_offset)
        pusher = env.scene[tools[label]]
        pose = torch.cat((center, hand_quat), dim=1)
        pusher.write_root_pose_to_sim(pose)


def _drive_scripted_demo_box(env, state: FlipState) -> None:
    """Apply the planned demonstration arc for non-contact-perfect data modes.

    The puck is a kinematic contact tool.  On this CPU/rail asset the authored
    conveyor side rails block a 40 mm puck before it can form the required
    two-point couple, so the pusher mode keeps the box on the planned rigid-body
    arc while the arms provide the visible contact motion.

    The default clamp grasp is used for dataset / IL / RL collection.  The two
    stock grippers still move to the side-face clamp poses, but the parcel pose
    is guided along the same lift, flip, and release arc.  This avoids collecting
    demonstrations dominated by incidental finger slip.  Pass
    ``--contact_driven_clamp`` when the goal is to test raw contact physics.
    """

    if args_cli.physical_contact_align:
        return
    if args_cli.contact_align_before_flip and getattr(args_cli, "pad_mode", False):
        if state.phase in {Phase.GRASP_ALIGN, Phase.GRASP_LIFT, Phase.GRASP_FLIP,
                           Phase.GRASP_RELEASE, Phase.GRASP_RELEASE_ESCAPE}:
            if state.measured_teacher_clamp is None:
                state.measured_teacher_clamp = PolicyMagneticClampState()
            _update_policy_magnetic_clamp(
                env, state.measured_teacher_clamp,
                memory=state.communication_memory.observation() if state.communication_teacher_enabled else np.ones(2),
                requires_flip=state.manipulation_attempts > 0,
                barcode_tolerance_deg=12.0,
                allow_intermediate_release=(state.grasp_intermediate_replan
                                            and state.phase == Phase.GRASP_RELEASE_ESCAPE),
            )
        return
    scripted_clamp = _scripted_clamp_enabled()
    if args_cli.contact_tool != "pusher" and not scripted_clamp:
        return
    if state.box_name is None or state.box_center_start is None or state.box_quat_start is None:
        return
    box = env.scene[state.box_name]
    _, spec = _box_spec(box)
    center = state.box_center_start
    if scripted_clamp and state.phase == Phase.GRASP_LIFT and state.grasp_lift_center is not None:
        lift_tau = min(1.0, max(0.0, (state.phase_step - 20) / 120.0))
        center = torch.lerp(state.box_center_start, state.grasp_lift_center, lift_tau)
        quat = state.box_quat_start
    elif scripted_clamp and state.phase == Phase.GRASP_FLIP and state.goal_box_quat is not None:
        # A down-facing barcode is turned 180 degrees without an artificial
        # release/replan. Keep the same 90-degree angular rate as ordinary
        # side-visible turns, hence twice the duration for the half-turn.
        flip_duration = (
            360.0
            if state.grasp_two_stage_episode
            and not state.grasp_intermediate_replan
            else 180.0
        )
        flip_tau = min(1.0, max(0.0, state.phase_step / flip_duration))
        center = state.grasp_lift_center if state.grasp_lift_center is not None else state.box_center_start
        quat = math_utils.quat_slerp(
            state.box_quat_start[0], state.goal_box_quat[0], flip_tau
        ).unsqueeze(0)
    elif scripted_clamp and state.phase == Phase.GRASP_RELEASE:
        if state.grasp_release_start_center is None or state.grasp_release_center is None:
            return
        release_tau = min(1.0, max(0.0, state.phase_step / 120.0))
        center = torch.lerp(
            state.grasp_release_start_center, state.grasp_release_center, release_tau
        )
        quat = (
            state.grasp_release_quat
            if state.grasp_release_quat is not None
            else state.goal_box_quat
        )
    elif scripted_clamp and state.phase in {
        Phase.GRASP_RELEASE_ESCAPE,
        Phase.CLEAR_SUPPORT,
        Phase.RETREAT_UP,
        Phase.RETREAT_OUT,
        Phase.POST_SETTLE,
        Phase.VERIFY,
    }:
        if state.grasp_release_center is None:
            return
        center = state.grasp_release_center
        quat = (
            state.grasp_release_quat
            if state.grasp_release_quat is not None
            else state.goal_box_quat
        )
    elif state.phase == Phase.ROLL_PUSH:
        axis = state.roll_axis_w_start[0]
        quat = math_utils.quat_mul(
            _axis_angle_quat(env.device, axis, state.roll_command_angle_rad),
            state.box_quat_start,
        )
    elif state.phase in {
        Phase.RETRACT_CONTACT,
        Phase.RETREAT_UP,
        Phase.RETREAT_OUT,
        Phase.POST_SETTLE,
        Phase.VERIFY,
    } and state.manipulation_kind == "roll_x" and state.goal_box_quat is not None:
        # Once the commanded quarter-turn is reached, hold the barcode-up
        # pose while both arms clear the puck and rail.
        quat = state.goal_box_quat
    else:
        return
    center_b = torch.tensor([spec.center_b], dtype=torch.float32, device=env.device)
    root_pos = center - math_utils.quat_apply(quat, center_b)
    pose = torch.cat((root_pos, quat), dim=1)
    box.write_root_pose_to_sim(pose)
    box.write_root_velocity_to_sim(torch.zeros((1, 6), device=env.device))


def _finger_reference_position_w(
    env, arm_term_name: str, offset_b: torch.Tensor
) -> torch.Tensor:
    """Return a point fixed to the stock closed gripper in world coordinates."""

    hand_pos, hand_quat = _controlled_frame_pose_w(env, arm_term_name)
    return hand_pos + math_utils.quat_apply(hand_quat, offset_b)


def _finger_sensor_force(sensor) -> torch.Tensor:
    """Aggregate box-filtered force over both finger links."""

    return torch.sum(sensor.data.force_matrix_w[0, :, 0], dim=0)


def _print_finger_box_contact_forces(env, prefix: str = "contact") -> None:
    """Print box-filtered contact force on each stock Franka gripper."""

    values = []
    active_names = getattr(env, "_dynamic_belt_cube_active_names", [])
    active_box = env.scene[active_names[0]] if active_names else None
    active_spec = _box_spec(active_box)[1] if active_box is not None else None
    active_center = (
        _box_center_w(active_box, active_spec)
        if active_box is not None and active_spec is not None
        else None
    )
    active_inv_quat = (
        math_utils.quat_inv(active_box.data.root_quat_w)
        if active_box is not None
        else None
    )
    half_extents = (
        torch.tensor(active_spec.half_extents_b, dtype=torch.float32, device=env.device)
        if active_spec is not None
        else None
    )
    box_center_tensor = (
        env.scene[active_names[0]].data.root_com_pos_w[0]
        if active_names
        else torch.zeros(3, device=env.device)
    )
    estimated_box_torque = torch.zeros(3, device=env.device)
    for sensor_name in ("north_finger_box_contact", "south_finger_box_contact"):
        sensor = env.scene[sensor_name]
        normal_by_finger = sensor.data.force_matrix_w[0, :, 0]
        friction_by_finger = sensor.data.friction_forces_w[0, :, 0]
        total_by_finger = normal_by_finger + friction_by_finger
        force_norms_by_finger = torch.linalg.vector_norm(total_by_finger, dim=1)
        force = torch.sum(normal_by_finger, dim=0)
        friction = torch.sum(friction_by_finger, dim=0)
        points = sensor.data.contact_pos_w[0, :, 0]
        finite_points = points[torch.isfinite(points).all(dim=1)]
        point = (
            torch.mean(finite_points, dim=0)
            if finite_points.shape[0] > 0
            else torch.full((3,), float("nan"), device=env.device)
        )
        edge_score = float("nan")
        local_point = torch.full((3,), float("nan"), device=env.device)
        local_contacts: list[tuple[float, float, float]] = []
        if finite_points.shape[0] > 0 and active_center is not None and active_inv_quat is not None:
            local_points = math_utils.quat_apply(
                active_inv_quat,
                finite_points - active_center,
            )
            local_point = torch.mean(local_points, dim=0)
            local_contacts = [
                tuple(round(float(value), 3) for value in contact)
                for contact in local_points
            ]
            horizontal_ratio = torch.abs(local_point[:2]) / half_extents[:2].clamp_min(1.0e-6)
            edge_score = float(torch.min(horizontal_ratio).item())
        for finger_index in range(points.shape[0]):
            if not bool(torch.isfinite(points[finger_index]).all()):
                continue
            box_force = -(normal_by_finger[finger_index] + friction_by_finger[finger_index])
            estimated_box_torque += torch.linalg.cross(
                points[finger_index] - box_center_tensor,
                box_force,
            )
        values.append(
            (
                f"{sensor_name.removesuffix('_finger_box_contact')}="
                f"({float(force[0]):+.2f}, {float(force[1]):+.2f}, {float(force[2]):+.2f}) N"
                f" |F|={float(torch.linalg.vector_norm(force)):.2f}, "
                f"p={tuple(round(float(v), 3) for v in point)}, "
                f"local={tuple(round(float(v), 3) for v in local_point)}, "
                f"edge_score={edge_score:.2f}, "
                f"finger_forces={[round(float(v), 2) for v in force_norms_by_finger]}, "
                + (f"contacts={local_contacts}, " if prefix == "GRASP_CLOSE" else "")
                + f"Ft={tuple(round(float(v), 2) for v in friction)}"
            )
        )
    box_center = None
    if active_names:
        box_center = tuple(round(float(v), 3) for v in box_center_tensor)
    print(
        f"[flip] {prefix} finger-box forces: " + "; ".join(values)
        + f"; box_com={box_center}; estimated_tau_box="
        + str(tuple(round(float(v), 3) for v in estimated_box_torque))
    )


def _finger_box_contact_force_norms(env) -> tuple[float, float]:
    """Return north/south stock-gripper force magnitudes on the active cube."""

    values = []
    for sensor_name in ("north_finger_box_contact", "south_finger_box_contact"):
        force = _finger_sensor_force(env.scene[sensor_name])
        values.append(float(torch.linalg.vector_norm(force).item()))
    return values[0], values[1]


def _pad_box_contact_force_norms(env) -> tuple[float, float]:
    """Return force magnitudes reported by the two visible yellow pads."""

    values = []
    for sensor_name in ("north_pad_box_contact", "south_pad_box_contact"):
        sensor = env.scene[sensor_name]
        force_matrix = getattr(sensor.data, "force_matrix_w", None)
        friction_matrix = getattr(sensor.data, "friction_forces_w", None)
        if force_matrix is not None:
            force = torch.sum(force_matrix[0, :, 0], dim=0)
            if friction_matrix is not None:
                force = force + torch.sum(friction_matrix[0, :, 0], dim=0)
        else:
            force = torch.sum(sensor.data.net_forces_w[0], dim=0)
        values.append(float(torch.linalg.vector_norm(force).item()))
    return values[0], values[1]


def _policy_pad_face_frames(env) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """두 yellow pad의 실제 contact-face center와 hand quaternion을 반환한다."""

    offset = torch.tensor(
        [[0.0, 0.0, PAD_FACE_OFFSET_M]],
        dtype=torch.float32,
        device=env.device,
    )
    result = {}
    for agent in ("north", "south"):
        hand_pos, hand_quat = _controlled_frame_pose_w(env, f"{agent}_right_arm")
        result[agent] = (
            hand_pos + math_utils.quat_apply(hand_quat, offset),
            hand_quat.detach().clone(),
        )
    return result


def _average_unit_quaternions(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """같은 hemisphere로 맞춘 두 `(1,4)` quaternion의 정규화 평균."""

    aligned_second = second
    if float(torch.sum(first[0] * second[0]).item()) < 0.0:
        aligned_second = -second
    value = first + aligned_second
    norm = torch.linalg.vector_norm(value, dim=1, keepdim=True).clamp_min(1.0e-8)
    return value / norm


def _update_policy_magnetic_clamp(
    env,
    clamp: PolicyMagneticClampState,
    *,
    memory: np.ndarray,
    requires_flip: bool,
    barcode_tolerance_deg: float,
    allow_intermediate_release: bool = False,
) -> None:
    """정책 pad의 실제 motion을 따라가는 deploy-side magnetic constraint.

    이것은 성공 자세를 재생하는 scripted teacher가 아니다. Attach 조건은
    `memory=(1,1)`과 양쪽 실제 contact force이고, attach 뒤 transform은 현재 두 pad
    frame의 평균 변화에서만 계산된다. Barcode가 위로 향한 뒤 두 pad가 실제로
    바깥으로 벌어지면 constraint를 한 번 release하고 다시 붙이지 않는다.
    """

    if clamp.released or not requires_flip:
        return
    box_name = _active_box_name(env)
    if box_name is None:
        return
    box = env.scene[box_name]
    _, spec = _box_spec(box)
    frames = _policy_pad_face_frames(env)
    north_face, north_quat = frames["north"]
    south_face, south_quat = frames["south"]

    if not clamp.attached:
        if not np.all(np.asarray(memory, dtype=np.float32).reshape(2) >= 0.5):
            return
        north_force, south_force = _pad_box_contact_force_norms(env)
        if min(north_force, south_force) < COMMUNICATION_EARLY_CONTACT_FORCE_N:
            return
        center = _box_center_w(box, spec).detach().clone()
        clamp.attached = True
        clamp.box_name = box_name
        clamp.box_center_at_attach = center
        clamp.box_quat_at_attach = box.data.root_quat_w.detach().clone()
        clamp.north_face_at_attach = north_face.detach().clone()
        clamp.south_face_at_attach = south_face.detach().clone()
        clamp.north_quat_at_attach = north_quat
        clamp.south_quat_at_attach = south_quat
        clamp.north_radius_at_attach_m = float(
            torch.linalg.vector_norm(north_face - center).item()
        )
        clamp.south_radius_at_attach_m = float(
            torch.linalg.vector_norm(south_face - center).item()
        )
        print(
            "[flip-policy-magnetic-clamp] attached after bilateral physical contact: "
            f"forces_n=({north_force:.3f},{south_force:.3f})",
            flush=True,
        )
        return

    if box_name != clamp.box_name:
        raise RuntimeError("Active box changed while policy magnetic clamp was attached")
    initial_midpoint = 0.5 * (
        clamp.north_face_at_attach + clamp.south_face_at_attach
    )
    current_midpoint = 0.5 * (north_face + south_face)
    north_delta = math_utils.quat_mul(
        north_quat, math_utils.quat_inv(clamp.north_quat_at_attach)
    )
    south_delta = math_utils.quat_mul(
        south_quat, math_utils.quat_inv(clamp.south_quat_at_attach)
    )
    average_delta = _average_unit_quaternions(north_delta, south_delta)
    target_quat = math_utils.quat_mul(average_delta, clamp.box_quat_at_attach)
    from isaaclab_tasks.manager_based.manipulation.FlipBoxes_v2.pad_motion import center_from_pad_motion
    target_center = center_from_pad_motion(
        clamp.box_center_at_attach, initial_midpoint, current_midpoint, average_delta
    )

    barcode_axis = torch.tensor(
        [BARCODE_AXIS_BOX], dtype=torch.float32, device=env.device
    )
    barcode_score = float(
        math_utils.quat_apply(target_quat, barcode_axis)[0, 2].item()
    )
    north_radius = float(torch.linalg.vector_norm(north_face - target_center).item())
    south_radius = float(torch.linalg.vector_norm(south_face - target_center).item())
    release_margin_m = 0.025
    pads_open = (
        north_radius >= clamp.north_radius_at_attach_m + release_margin_m
        and south_radius >= clamp.south_radius_at_attach_m + release_margin_m
    )
    barcode_up = barcode_score > math.cos(math.radians(barcode_tolerance_deg))
    if (barcode_up or allow_intermediate_release) and pads_open:
        clamp.attached = False
        clamp.released = True
        box.write_root_velocity_to_sim(torch.zeros((1, 6), device=box.device))
        print(
            "[flip-policy-magnetic-clamp] released after bilateral retreat",
            flush=True,
        )
        return

    center_b = torch.tensor(
        [spec.center_b], dtype=torch.float32, device=env.device
    )
    root_pos = target_center - math_utils.quat_apply(target_quat, center_b)
    box.write_root_pose_to_sim(torch.cat((root_pos, target_quat), dim=1))
    box.write_root_velocity_to_sim(torch.zeros((1, 6), device=box.device))


def _tool_box_contact_force_norms(env) -> tuple[float, float]:
    """Read forces from the contact geometry active in the current mode."""

    if getattr(args_cli, "pad_mode", False):
        return _pad_box_contact_force_norms(env)
    return _finger_box_contact_force_norms(env)


def _print_pad_box_contact_forces(env, prefix: str) -> None:
    north_force, south_force = _pad_box_contact_force_norms(env)
    print(
        f"[flip] {prefix} physical-pad forces: "
        f"north={north_force:.2f} N, south={south_force:.2f} N"
    )


def _print_pad_geometry(env, state: FlipState, prefix: str) -> None:
    """Report the rendered rigid-pad center/front face against the box COM."""

    box = env.scene[state.box_name]
    _, spec = _box_spec(box)
    box_center = _box_center_w(box, spec)[0]
    local_face = torch.tensor(
        [[0.0, 0.0, PAD_FACE_OFFSET_M]], dtype=torch.float32, device=env.device
    )
    values = []
    for label, arm_name in (("north", "north_right_arm"), ("south", "south_right_arm")):
        hand_pos, hand_quat = _controlled_frame_pose_w(env, arm_name)
        front = hand_pos + math_utils.quat_apply(hand_quat, local_face)
        center_offset = torch.tensor(
            [[0.0, 0.0, PAD_CENTER_OFFSET_M]], dtype=torch.float32, device=env.device
        )
        center = hand_pos + math_utils.quat_apply(hand_quat, center_offset)
        values.append(
            f"{label}_center={tuple(round(float(v), 3) for v in center[0])}, "
            f"front={tuple(round(float(v), 3) for v in front[0])}, "
            f"front_to_box={float(torch.linalg.vector_norm(front[0] - box_center)):.3f} m"
        )
    print(
        f"[flip] {prefix} pad geometry: " + "; ".join(values)
        + f"; box_center={tuple(round(float(v), 3) for v in box_center)}"
    )


def _print_box_dynamics(env, state: FlipState, prefix: str) -> None:
    box = env.scene[state.box_name]
    center = box.data.root_com_pos_w[0]
    omega = box.data.root_com_ang_vel_w[0]
    linear = box.data.root_com_lin_vel_w[0]
    if state.box_quat_start is None:
        delta_rpy = (0.0, 0.0, 0.0)
    else:
        delta_quat = math_utils.quat_mul(
            box.data.root_quat_w, math_utils.quat_inv(state.box_quat_start)
        )
        delta_rpy = tuple(
            math.degrees(float(angle[0])) for angle in math_utils.euler_xyz_from_quat(delta_quat)
        )
    print(
        f"[flip] {prefix} box dynamics: "
        f"com={tuple(round(float(v), 4) for v in center)}, "
        f"v={tuple(round(float(v), 3) for v in linear)}, "
        f"omega={tuple(round(float(v), 3) for v in omega)}, "
        f"delta_rpy={tuple(round(v, 2) for v in delta_rpy)} deg"
    )


def _print_box_mass_properties(box) -> None:
    masses = box.root_physx_view.get_masses()[0]
    inertias = box.root_physx_view.get_inertias()[0]
    coms = box.root_physx_view.get_coms()[0]
    print(
        f"[flip] box mass properties: mass={tuple(round(float(v), 5) for v in masses)}, "
        f"com_b={tuple(round(float(v), 5) for v in coms)}, "
        f"inertia={tuple(round(float(v), 6) for v in inertias)}"
    )


def _target_pose_to_relative_action(
    env,
    arm_term_name: str,
    target_pos_w: torch.Tensor,
    target_quat_w: torch.Tensor,
    tuning: Tuning,
    phase: Phase | None = None,
) -> tuple[torch.Tensor, float, float]:
    """Convert a world-frame control-point target to this arm's relative IK action."""

    term = env.action_manager.get_term(arm_term_name)
    robot = env.scene[term.cfg.asset_name]
    target_pos_b, target_quat_b = math_utils.subtract_frame_transforms(
        robot.data.root_pos_w,
        robot.data.root_quat_w,
        target_pos_w,
        target_quat_w,
    )
    current_pos_b, current_quat_b = term._compute_frame_pose()
    pos_error, rot_error = math_utils.compute_pose_error(
        current_pos_b,
        current_quat_b,
        target_pos_b,
        target_quat_b,
        rot_error_type="axis_angle",
    )
    # The stock edge-grasp controller may leave contact-normal wrist twist
    # unconstrained.  Do not apply this projection to yellow-pad mode: wrist
    # roll about the pad normal is the actuator motion that physically turns
    # the parcel.  Projecting it out was the post-collection regression that
    # left both pads loaded while the box never rotated.
    free_tool_twist = args_cli.contact_tool == "grasp" and phase in {
        Phase.GRASP_FLIP,
        Phase.GRASP_RELEASE,
        Phase.GRASP_RELEASE_ESCAPE,
    }
    free_tool_twist = free_tool_twist or (
        args_cli.free_pad_approach_twist and getattr(args_cli, "pad_mode", False)
        and phase in {Phase.DESCEND, Phase.ALIGN}
    )
    if free_tool_twist:
        # Once both grippers have a physical edge grasp, rotation about the
        # hand's own +Z/contact-normal axis is mostly redundant.  Leaving that
        # twist in the pose IK makes the redundant Franka wrist solve it with a
        # sudden panda_joint6-style spin while the fingertip contact point
        # barely changes.  Project out that free wrist-roll component and let
        # the controller prioritize contact-point motion plus the non-roll
        # orientation needed to keep the fingers pointed into the box.
        tool_z_b = math_utils.quat_apply(
            current_quat_b,
            torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device),
        )
        twist_error = torch.sum(rot_error * tool_z_b, dim=1, keepdim=True)
        rot_error = rot_error - twist_error * tool_z_b
        if args_cli.free_pad_approach_twist and getattr(args_cli, "pad_mode", False):
            target_z_b = math_utils.quat_apply(target_quat_b, torch.tensor(
                [[0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device))
            normal_delta = _align_vectors_quat(env.device, tool_z_b[0], target_z_b[0])
            rot_error = math_utils.axis_angle_from_quat(normal_delta)
    pos_norm = torch.linalg.vector_norm(pos_error, dim=1, keepdim=True).clamp_min(1.0e-8)
    rot_norm = torch.linalg.vector_norm(rot_error, dim=1, keepdim=True).clamp_min(1.0e-8)
    # The approach/cross-rail route can use the full speed scale, but a full
    # 30--35 mm Cartesian step while a stock finger is already touching the
    # box makes the contact alternate between the two adjacent faces.  Limit
    # only the contact phases; this keeps the fast free-space motion unchanged.
    contact_phase = phase in {
        Phase.DESCEND,
        Phase.ALIGN,
        Phase.GRASP_CLOSE,
        Phase.GRASP_ALIGN,
        Phase.GRASP_LIFT,
        Phase.GRASP_FLIP,
        Phase.GRASP_RELEASE,
        Phase.GRASP_RELEASE_ESCAPE,
        Phase.RETRACT_CONTACT,
        Phase.BUTTON_PRESS,
    }
    pad_precontact_phase = getattr(args_cli, "pad_mode", False) and phase in {
        Phase.DESCEND,
        Phase.ALIGN,
    }
    if pad_precontact_phase:
        # The yellow plate has not touched the parcel yet.  The generic 8 mm
        # loaded-contact cap made the arm spend hundreds of extra steps
        # catching up after the combined XYZ/orientation approach finished.
        # Use a moderate free-space cap here, still well below the unrestricted
        # rail-crossing limit, then restore the strict cap at GRASP_CLOSE.
        contact_phase = False
    phase_speed_ratio = _robot_speed_ratio(loaded=contact_phase)
    if pad_precontact_phase:
        free_speed_ratio = _robot_speed_ratio()
        max_pos_step_m = min(
            tuning.max_pos_step_m, 0.014 * free_speed_ratio
        )
        max_rot_step_rad = min(
            tuning.max_rot_step_rad, 0.095 * free_speed_ratio
        )
    else:
        max_pos_step_m = (
            min(tuning.max_pos_step_m, 0.008 * phase_speed_ratio)
            if contact_phase
            else tuning.max_pos_step_m
        )
        max_rot_step_rad = (
            min(tuning.max_rot_step_rad, 0.070 * phase_speed_ratio)
            if contact_phase
            else tuning.max_rot_step_rad
        )
    if args_cli.contact_tool == "grasp" and phase == Phase.GRASP_FLIP:
        # The in-air flip should be driven by a smooth contact couple.  Large
        # one-step orientation corrections mostly excite wrist redundancy, not
        # useful box rotation.
        max_rot_step_rad = min(
            max_rot_step_rad, 0.025 * _robot_speed_ratio(loaded=True)
        )
    pos_step = pos_error * torch.clamp(max_pos_step_m / pos_norm, max=1.0)
    if args_cli.physical_separate_normal_action and phase in {
        Phase.GRASP_ALIGN, Phase.GRASP_FLIP, Phase.GRASP_RELEASE
    }:
        from isaaclab_tasks.manager_based.manipulation.FlipBoxes_v2.force_grasp_controller import limit_contact_position_error
        normal_b = math_utils.quat_apply(current_quat_b, torch.tensor(
            [[0., 0., 1.]], dtype=pos_error.dtype, device=env.device))
        pos_step = limit_contact_position_error(pos_error, normal_b, max_pos_step_m)
    rot_step = rot_error * torch.clamp(max_rot_step_rad / rot_norm, max=1.0)
    processed_step = torch.cat((pos_step, rot_step), dim=1)
    raw_action = processed_step / term._scale
    return raw_action, float(pos_norm.item()), float(rot_norm.item())


def _make_action(
    env,
    slices: dict[str, slice],
    tuning: Tuning,
    targets: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    phase: Phase | None = None,
) -> tuple[torch.Tensor, float, float]:
    action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
    max_pos_error = 0.0
    max_rot_error = 0.0
    targets = targets or {}
    for arm_term_name, (_, gripper_term_name) in ARM_TERMS.items():
        if arm_term_name in targets:
            target_pos, target_quat = targets[arm_term_name]
            arm_action, pos_error, rot_error = _target_pose_to_relative_action(
                env, arm_term_name, target_pos, target_quat, tuning, phase
            )
            action[:, slices[arm_term_name]] = arm_action
            max_pos_error = max(max_pos_error, pos_error)
            max_rot_error = max(max_rot_error, rot_error)
        if args_cli.contact_tool == "grasp":
            current_phase = phase if phase is not None else Phase.IDLE
            close_phases = {
                Phase.GRASP_CLOSE,
                Phase.GRASP_LIFT,
                Phase.GRASP_FLIP,
                Phase.GRASP_RELEASE,
                Phase.GRASP_RELEASE_ESCAPE,
            }
            action[:, slices[gripper_term_name]] = -1.0 if current_phase in close_phases else 1.0
        else:
            # Non-prehensile modes keep the stock fingers closed throughout.
            action[:, slices[gripper_term_name]] = -1.0
    return action, max_pos_error, max_rot_error


def _configure_grasp_hold(env) -> None:
    """Replace the binary close target with a small compliant edge-hold gap."""

    if args_cli.contact_tool != "grasp":
        return
    _set_grasp_close_target(env, max(float(args_cli.grasp_gap_m), 0.035))


def _set_grasp_close_target(env, gap_m: float, *, verbose: bool = True) -> None:
    """Set the binary term's physical close target without changing its open target."""

    gap = max(0.0, min(0.035, float(gap_m)))
    for gripper_term_name in ("north_right_gripper", "south_right_gripper"):
        term = env.action_manager.get_term(gripper_term_name)
        if hasattr(term, "_close_command"):
            term._close_command.fill_(gap)
    if verbose:
        print(f"[flip] grasp hold gap={gap:.3f} m (binary close target overridden)")


def _set_conveyor_speed(env, speed_m_s: float) -> None:
    stage = env.sim.get_initial_stage()
    surface_count = 0
    graph_count = 0
    for root_path in (CONVEYOR_ROOT, MOVING_BELT_ROOT):
        root = stage.GetPrimAtPath(root_path)
        if not root.IsValid():
            print(f"[flip] conveyor root missing: {root_path}")
            continue
        for prim in Usd.PrimRange(root):
            if prim.HasAPI(PhysxSchema.PhysxSurfaceVelocityAPI):
                api = PhysxSchema.PhysxSurfaceVelocityAPI(prim)
                api.GetSurfaceVelocityAttr().Set(Gf.Vec3f(speed_m_s, 0.0, 0.0))
                surface_count += 1
            if prim.GetName() == "ConveyorBeltGraph":
                velocity_attr = prim.GetAttribute("graph:variable:Velocity")
                if velocity_attr.IsValid():
                    velocity_attr.Set(abs(speed_m_s))
                node = stage.GetPrimAtPath(f"{prim.GetPath()}/ConveyorNode")
                if node.IsValid():
                    velocity_input = node.GetAttribute("inputs:velocity")
                    if velocity_input.IsValid():
                        velocity_input.Set(abs(speed_m_s))
                graph_count += 1
    print(f"[flip] conveyor speed={speed_m_s:.3f} m/s (surfaces={surface_count}, graphs={graph_count})")


def _drive_active_box_with_conveyor(env, speed_m_s: float) -> None:
    """Keep physical belt-axis transport active without teleporting the parcel.

    The conveyor USD consumes its authored surface velocity reliably at startup,
    but some PhysX versions do not re-consume a runtime surface-velocity edit after
    a stop. In the two short transport phases we therefore also impose only the
    parcel's world-X linear velocity. Y/Z velocity, angular velocity, gravity, and
    all belt/rail collisions remain simulated.
    """

    name = _active_box_name(env)
    if name is None:
        return
    box = env.scene[name]
    velocity = box.data.root_vel_w.clone()
    velocity[:, 0] = float(speed_m_s)
    box.write_root_velocity_to_sim(velocity)


def _print_conveyor_colliders(env) -> None:
    stage = env.sim.get_initial_stage()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    for root_path in (CONVEYOR_ROOT, MOVING_BELT_ROOT):
        root = stage.GetPrimAtPath(root_path)
        if not root.IsValid():
            print(f"[flip-collider] missing root={root_path}", flush=True)
            continue
        for prim in Usd.PrimRange(root):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            lower = tuple(round(float(value), 3) for value in bounds.GetMin())
            upper = tuple(round(float(value), 3) for value in bounds.GetMax())
            collision_enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            print(
                f"[flip-collider] {prim.GetPath()} {prim.GetTypeName()} "
                f"enabled={collision_enabled} lower={lower} upper={upper}",
                flush=True,
            )


def _print_gripper_geometry(env) -> None:
    stage = env.sim.get_initial_stage()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    local_z = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    for arm_term_name, (robot_name, _) in ARM_TERMS.items():
        term = env.action_manager.get_term(arm_term_name)
        robot = env.scene[robot_name]
        finger_indices = robot.find_bodies("panda_leftfinger")[0]
        finger_idx = finger_indices[0]
        hand_pos = robot.data.body_pos_w[:, term._body_idx]
        hand_quat = robot.data.body_quat_w[:, term._body_idx]
        finger_pos = robot.data.body_pos_w[:, finger_idx]
        hand_z_w = math_utils.quat_apply(hand_quat, local_z)
        along_z = float(torch.sum((finger_pos - hand_pos) * hand_z_w, dim=1).item())
        finger_names = ("panda_leftfinger", "panda_rightfinger")
        finger_indices = [robot.find_bodies(name)[0][0] for name in finger_names]
        finger_positions_b = []
        for idx in finger_indices:
            pos_b, _ = math_utils.subtract_frame_transforms(
                hand_pos,
                hand_quat,
                robot.data.body_pos_w[:, idx],
                robot.data.body_quat_w[:, idx],
            )
            finger_positions_b.append(tuple(round(float(v), 4) for v in pos_b[0]))
        print(
            f"[flip-geometry] {robot_name}: finger_center_along_hand_z={along_z:+.4f} m, "
            f"finger_centers_hand={finger_positions_b}"
        )
    for prim in stage.Traverse():
        if "panda_leftfinger" not in str(prim.GetPath()) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        lower = tuple(round(float(value), 3) for value in bounds.GetMin())
        upper = tuple(round(float(value), 3) for value in bounds.GetMax())
        print(f"[flip-geometry] collider={prim.GetPath()} lower={lower} upper={upper}")


def _print_box_colliders(env) -> None:
    # Use the live USD stage: the pooled box pose is rewritten after reset and
    # ``get_initial_stage()`` can retain the pre-write transform in diagnostics.
    stage = sim_utils.get_current_stage()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    for name in getattr(env, "_dynamic_belt_cube_active_names", []):
        configured_path = str(env.scene[name].cfg.prim_path)
        root = stage.GetPrimAtPath(configured_path)
        if not root.IsValid() and name.startswith("cube_"):
            # Scene dictionary names are lower-case (cube_000000), whereas the
            # globally pooled USD prim names use ``Cube_000000``.
            root = stage.GetPrimAtPath(
                f"/World/DynamicBeltCubes/Cube_{int(name.rsplit('_', 1)[1]):06d}"
            )
        print(
            f"[flip-box-collider] scene={name} configured_path={configured_path} "
            f"resolved_path={root.GetPath() if root.IsValid() else '<invalid>'}",
            flush=True,
        )
        for prim in Usd.PrimRange(root):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            cache.Clear()
            bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            lower = tuple(round(float(value), 3) for value in bounds.GetMin())
            upper = tuple(round(float(value), 3) for value in bounds.GetMax())
            print(
                f"[flip-box-collider] {prim.GetPath()} lower={lower} upper={upper}",
                flush=True,
            )


def _active_box_name(env) -> str | None:
    active = getattr(env, "_dynamic_belt_cube_active_names", [])
    return active[0] if active else None


def _episode_station_x(env) -> float:
    """Return this episode's randomized flip-station X coordinate.

    ``args_cli.station_x`` is the nominal cell center.  The sampled offset is
    latched on the environment when the box is placed so conveyor gating,
    motion planning, recording, and evaluation all use the same physical
    station rather than randomizing only the distant entry pose.
    """

    return float(getattr(env, "_flip_episode_station_x", args_cli.station_x))


def _distance_to_nearest_diagonal_yaw_rad(yaw_rad: float) -> float:
    """Return circular distance to 45/135/225/315-degree face-assignment boundaries."""

    return min(
        abs(_wrap_to_pi(yaw_rad - (math.pi / 4.0 + index * math.pi / 2.0)))
        for index in range(4)
    )


def _sample_full_circle_yaw_rad(device) -> float:
    """Uniformly sample yaw while rejecting a practical band around diagonal ambiguity."""

    exclusion = math.radians(float(args_cli.spawn_yaw_exclusion_deg))
    for _ in range(1024):
        yaw = -math.pi + 2.0 * math.pi * float(torch.rand((), device=device).item())
        if _distance_to_nearest_diagonal_yaw_rad(yaw) >= exclusion:
            return yaw
    raise RuntimeError("Could not sample a yaw outside the diagonal exclusion bands")


def _place_active_box_on_belt(env, center_x: float) -> None:
    name = _active_box_name(env)
    if name is None:
        raise RuntimeError("Dynamic box pool has no active box after reset.")
    box = env.scene[name]
    asset_name, spec = _box_spec(box)
    pose = box.data.root_state_w[:, :7].clone()
    debug_pose = args_cli.debug_box_rpy is not None
    support_face_pad_spawn = (
        getattr(args_cli, "pad_mode", False)
        and not args_cli.full_3d_spawn
        and not debug_pose
    )
    legacy_narrow_pad_spawn = support_face_pad_spawn and not args_cli.unrestricted_yaw_spawn and args_cli.spawn_yaw_deg is None
    spawn_description = ""
    sampled_yaw_deg = None
    barcode_mode = args_cli.spawn_barcode_mode
    if debug_pose:
        roll, pitch, yaw = (
            torch.tensor(math.radians(value), dtype=torch.float32, device=box.device)
            for value in args_cli.debug_box_rpy
        )
        pose[:, 3:7] = math_utils.quat_from_euler_xyz(roll, pitch, yaw).unsqueeze(0)
        print(f"[flip] debug box RPY override={tuple(args_cli.debug_box_rpy)} deg")
    else:
        if barcode_mode == "mixed":
            # episode seed로 torch RNG를 다시 맞추므로 같은 demo seed는 같은 mode를
            # 재현한다. 세 상태의 정확한 개수가 필요한 최종 dataset은 side/down/up
            # 명령을 따로 실행하고 같은 output directory에 이어서 저장한다.
            barcode_mode = ("side", "down", "up")[
                int(torch.randint(0, 3, (1,), device=box.device).item())
            ]
        # A z-parallel box edge is a geometric prerequisite of this grasp. Keep
        # the environment callback untouched and replace its unrestricted
        # orientation only in this runner.
        if args_cli.full_3d_spawn:
            pose[:, 3:7] = math_utils.random_orientation(1, device=box.device)
            spawn_description = "unrestricted 3-D"
        elif legacy_narrow_pad_spawn:
            # The two 180-degree-related diagonal poses are geometrically
            # similar but not dynamically equivalent for the two fixed-base
            # Frankas.  The +40-degree branch drives the useful pad roll into
            # a weak wrist configuration.  The -141.4-degree neighborhood is
            # the branch previously verified at barcode_score=1.0; continuous
            # yaw plus X/Y jitter still gives a non-degenerate demo distribution.
            band_center_deg = -141.4
            jitter_limit = math.radians(args_cli.spawn_yaw_jitter_deg)
            yaw_jitter = (2.0 * torch.rand(1, device=box.device) - 1.0) * jitter_limit
            yaw = yaw_jitter + math.radians(band_center_deg)
            sampled_yaw_deg = math.degrees(float(yaw.item()))
            zeros = torch.zeros_like(yaw)
            roll = torch.full_like(
                yaw,
                math.radians({"side": 0.0, "down": -90.0, "up": 90.0}[barcode_mode]),
            )
            pose[:, 3:7] = math_utils.quat_from_euler_xyz(roll, zeros, yaw)
            spawn_description = (
                f"task-feasible barcode={barcode_mode} pad band(center={band_center_deg:+.0f} deg, "
                f"jitter={math.degrees(float(yaw_jitter.item())):+.1f} deg)"
            )
        else:
            if support_face_pad_spawn:
                sampled_yaw = (math.radians(args_cli.spawn_yaw_deg) if args_cli.spawn_yaw_deg is not None
                               else _sample_full_circle_yaw_rad(box.device))
                yaw = torch.tensor([sampled_yaw], dtype=torch.float32, device=box.device)
                sampled_yaw_deg = math.degrees(sampled_yaw)
            else:
                yaw = 2.0 * math.pi * torch.rand(1, device=box.device)
                sampled_yaw_deg = math.degrees(float(yaw.item()))
            roll = torch.full_like(
                yaw,
                math.radians({"side": 0.0, "down": -90.0, "up": 90.0}[barcode_mode]),
            )
            pose[:, 3:7] = math_utils.quat_from_euler_xyz(
                roll, torch.zeros_like(yaw), yaw
            )
            if support_face_pad_spawn:
                spawn_description = (
                    f"barcode={barcode_mode}, full-circle support-face yaw="
                    f"{sampled_yaw_deg:+.1f} deg, diagonal exclusion="
                    f"+/-{args_cli.spawn_yaw_exclusion_deg:.1f} deg"
                )
            else:
                spawn_description = f"barcode={barcode_mode}, uniform support-face yaw"
        print(
            f"[flip] {spawn_description}: quaternion="
            f"{tuple(round(float(value), 4) for value in pose[0, 3:7])}"
        )
    quat = pose[:, 3:7]
    local_center = torch.tensor([spec.center_b], dtype=torch.float32, device=box.device)
    rotated_center = math_utils.quat_apply(quat, local_center)
    vertical_extent = _support_extent(spec, quat, 2)
    belt_top_z = 0.890 + args_cli.conveyor_z_offset
    target_x = center_x
    target_y = args_cli.debug_box_y
    episode_station_x = float(args_cli.station_x)
    sampled_station_x_offset_m = 0.0
    if support_face_pad_spawn:
        # X randomization must move the actual flip station, not merely the
        # upstream entry point.  Otherwise every box is stopped again at the
        # same X and the VLA never observes positional diversity at contact.
        sampled_station_x_offset_m = args_cli.spawn_x_jitter_m * (
            2.0 * float(torch.rand((), device=box.device).item()) - 1.0
        )
        target_x += sampled_station_x_offset_m
        episode_station_x += sampled_station_x_offset_m
        target_y += args_cli.spawn_y_jitter_m * (
            2.0 * float(torch.rand((), device=box.device).item()) - 1.0
        )
    env._flip_episode_station_x = episode_station_x
    target_center = torch.tensor(
        [[target_x, target_y, belt_top_z + vertical_extent + 0.015]],
        dtype=torch.float32,
        device=box.device,
    )
    pose[:, :3] = target_center - rotated_center
    box.write_root_pose_to_sim(pose)
    box.write_root_velocity_to_sim(torch.zeros((1, 6), device=box.device))
    print(
        f"[flip] placed {name}/{asset_name} gently on belt: "
        f"center=({target_x:.3f}, {target_y:.3f}, {float(target_center[0, 2]):.3f})"
    )
    env._flip_spawn_record = {
        "barcode_mode": barcode_mode,
        "yaw_deg": sampled_yaw_deg,
        "station_x_m": episode_station_x,
        "station_x_offset_m": sampled_station_x_offset_m,
        "yaw_sampling": (
            "debug"
            if debug_pose
            else "fixed_support_face_yaw"
            if support_face_pad_spawn and args_cli.spawn_yaw_deg is not None
            else "full_circle_diagonal_excluded"
            if support_face_pad_spawn and args_cli.unrestricted_yaw_spawn
            else "legacy_narrow_band"
            if legacy_narrow_pad_spawn
            else "other"
        ),
        "yaw_exclusion_deg": float(args_cli.spawn_yaw_exclusion_deg),
        "spawn_center_x_m": float(target_x),
        "spawn_center_y_m": float(target_y),
        "position_randomization_enabled": bool(support_face_pad_spawn),
        "position_jitter_bounds_m": {"x": float(args_cli.spawn_x_jitter_m), "y": float(args_cli.spawn_y_jitter_m)},
    }
    if support_face_pad_spawn:
        rotation = math_utils.matrix_from_quat(quat)[0]
        clamp_alignment = abs(float(rotation[1, 0].item()))
        barcode = math_utils.quat_apply(
            quat, torch.tensor([BARCODE_AXIS_BOX], dtype=torch.float32, device=box.device)
        )[0]
        print(
            "[flip] feasible-spawn metrics: "
            f"|local-X dot world-Y|={clamp_alignment:.3f}, "
            f"barcode_normal=({float(barcode[0]):+.3f}, {float(barcode[1]):+.3f}, {float(barcode[2]):+.3f})"
        )


def _box_spec(box) -> tuple[str, BoxSpec]:
    asset_name = Path(str(box.cfg.spawn.usd_path)).stem.removesuffix("_standalone")
    if asset_name not in BOX_SPECS:
        raise KeyError(f"Unknown box asset '{asset_name}'. Known assets: {tuple(BOX_SPECS)}")
    return asset_name, BOX_SPECS[asset_name]


def _box_center_w(box, spec: BoxSpec) -> torch.Tensor:
    center_b = torch.tensor([spec.center_b], dtype=torch.float32, device=box.device)
    return box.data.root_pos_w + math_utils.quat_apply(box.data.root_quat_w, center_b)


def _barcode_normal_w(box) -> torch.Tensor:
    axis_b = torch.tensor([BARCODE_AXIS_BOX], dtype=torch.float32, device=box.device)
    return math_utils.quat_apply(box.data.root_quat_w, axis_b)


def _barcode_score(box) -> float:
    return float(_barcode_normal_w(box)[0, 2].item())


def _fingertip_quaternion_for_direction(
    device, inward_direction: torch.Tensor, current_quat: torch.Tensor
) -> torch.Tensor:
    """Point panda_hand +Z—and therefore both fingertips—into a surface."""

    tool_z = inward_direction / torch.linalg.vector_norm(inward_direction)
    world_up = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=device)
    reference = world_up
    if abs(float(torch.dot(reference, tool_z))) > 0.90:
        reference = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    tool_x = reference - torch.dot(reference, tool_z) * tool_z
    tool_x = tool_x / torch.linalg.vector_norm(tool_x)
    tool_y = torch.linalg.cross(tool_z, tool_x, dim=0)
    rotation = torch.stack((tool_x, tool_y, tool_z), dim=1).unsqueeze(0)
    return math_utils.quat_from_matrix(rotation)


def _pad_quaternion_for_direction_near(
    device, inward_direction: torch.Tensor, current_quat: torch.Tensor
) -> tuple[torch.Tensor, float]:
    """같은 local +Z 접촉 법선 중 현재 wrist에 가장 가까운 roll을 고른다.

    상면 접촉 법선은 고정되어도 tool Z 둘레 회전은 자유도다. Mirrored north/south
    Franka에 같은 roll을 강제하면 한쪽이 wrist/elbow 특이점으로 향하므로, 90도 간격
    후보 중 quaternion 거리가 가장 작은 자세를 각 arm에 독립적으로 선택한다.
    """

    inward_direction = inward_direction.to(dtype=torch.float32, device=device)
    inward_direction = inward_direction / torch.linalg.vector_norm(inward_direction)
    base = _fingertip_quaternion_for_direction(
        device, inward_direction, current_quat
    )
    candidates: list[tuple[float, torch.Tensor, float]] = []
    for yaw_deg in (0.0, 90.0, 180.0, -90.0):
        candidate = math_utils.quat_mul(
            _axis_angle_quat(device, inward_direction, math.radians(yaw_deg)),
            base,
        )
        dot = float(torch.abs(torch.sum(candidate[0] * current_quat[0])).item())
        distance = 2.0 * math.acos(max(0.0, min(1.0, dot)))
        candidates.append((distance, candidate, yaw_deg))
    _, quaternion, yaw_deg = min(candidates, key=lambda item: item[0])
    return quaternion, yaw_deg


def _prepare_completion_button_targets(env, state: FlipState) -> None:
    """현재 실제 arm/button pose에서 south-only button press 경로를 만든다.

    North는 이미 box/rail에서 안전한 현재 pose를 그대로 유지한다. South pad의
    local +Z contact face를 world -Z로 향하게 한 뒤 red cap 위 8 cm 접근점과
    16 mm overtravel press점을 만든다. 성공 판정은 target 도달이 아니라 실제
    prismatic joint travel(``flip_button_press_depth``)이다.
    """

    north_pos, north_quat = _controlled_frame_pose_w(env, "north_right_arm")
    _, south_current_quat = _controlled_frame_pose_w(env, "south_right_arm")
    button = env.scene["flip_button_red"]
    button_root = button.data.root_pos_w.clone()
    button_top = button_root.clone()
    button_top[:, 2] += FLIP_BUTTON_TOP_OFFSET_M
    down = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=env.device)
    if _scripted_clamp_enabled() or args_cli.physical_contact_align:
        # Keep the arbitrary but currently reachable post-flip wrist
        # orientation. Forcing a down-facing tool quaternion can trap the
        # redundant Franka IK branch. The button only needs downward travel,
        # so translate the actual cuboid pad until its world-lowest surface is
        # over the cap; the same visible collider still makes the contact.
        south_quat = south_current_quat.detach().clone()
        rotation = math_utils.matrix_from_quat(south_quat)[0]
        half_extents = torch.tensor(
            [0.5 * value for value in PAD_SIZE_M],
            dtype=torch.float32,
            device=env.device,
        )
        center_offset_b = torch.tensor(
            [[0.0, 0.0, PAD_CENTER_OFFSET_M]],
            dtype=torch.float32,
            device=env.device,
        )
        center_offset_w = math_utils.quat_apply(
            south_quat, center_offset_b
        )
        vertical_extent = torch.sum(torch.abs(rotation[2]) * half_extents)
        lowest_point_z_from_hand = center_offset_w[0, 2] - vertical_extent
        approach_point = button_top.clone()
        approach_point[:, 2] += FLIP_BUTTON_APPROACH_CLEARANCE_M
        press_point = button_top.clone()
        press_point[:, 2] -= FLIP_BUTTON_PRESS_OVERTRAVEL_M
        state.button_south_approach_pos = approach_point.clone()
        state.button_south_press_pos = press_point.clone()
        for target in (
            state.button_south_approach_pos,
            state.button_south_press_pos,
        ):
            target[:, :2] -= center_offset_w[:, :2]
            target[:, 2] -= lowest_point_z_from_hand
        selected_roll = float("nan")
    elif getattr(args_cli, "pad_mode", False):
        south_quat, selected_roll = _pad_quaternion_for_direction_near(
            env.device,
            down,
            south_current_quat,
        )
    else:
        south_quat = _fingertip_quaternion_for_direction(
            env.device,
            down,
            south_current_quat,
        )
        selected_roll = float("nan")
    state.button_north_hold_pos = north_pos.detach().clone()
    state.button_north_hold_quat = north_quat.detach().clone()
    env.action_manager.get_term("north_right_arm").hold_current_joints()
    if not (_scripted_clamp_enabled() or args_cli.physical_contact_align):
        contact_offset = torch.tensor(
            [[0.0, 0.0, _tool_contact_offset_m()]],
            dtype=torch.float32,
            device=env.device,
        )
        approach_point = button_top.clone()
        approach_point[:, 2] += FLIP_BUTTON_APPROACH_CLEARANCE_M
        press_point = button_top.clone()
        press_point[:, 2] -= FLIP_BUTTON_PRESS_OVERTRAVEL_M
        state.button_south_approach_pos = (
            approach_point - math_utils.quat_apply(south_quat, contact_offset)
        )
        state.button_south_press_pos = (
            press_point - math_utils.quat_apply(south_quat, contact_offset)
        )
    state.button_south_quat = south_quat.detach().clone()
    state.button_origin_z_m = float(button_root[0, 2].item())
    state.button_max_press_depth_m = 0.0
    state.stable_steps = 0
    print(
        "[flip-button] prepared south press: "
        f"root={tuple(round(float(v), 3) for v in button_root[0])}, "
        f"top_z={float(button_top[0, 2]):.3f}, selected_pad_roll={selected_roll:+.1f} deg, "
        f"required_depth={FLIP_BUTTON_PUSH_DEPTH_M:.3f} m",
        flush=True,
    )


def _dynamic_assisted_button_target(
    env,
    state: FlipState,
    *,
    contact_height_w: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """현재 pad 자세를 보존하면서 실제 최저 surface를 button 위로 이동한다.

    Post-flip quaternion을 한 번 고정 목표로 저장하면 Cartesian DLS가 긴 translation
    중 다른 redundant wrist branch로 천천히 이동해, 계산 당시 pad geometry와 실제
    geometry가 달라졌다. 여기서는 매 step 측정 quaternion을 그대로 다음 목표로 쓰고
    그 자세에서의 pad center/vertical extent를 다시 계산한다. 따라서 controller에는
    회전 명령을 주지 않고, 실제 pad의 최저 surface만 고정된 world contact height로
    내린다. Button z는 움직이는 red cap이 아니라 reset 시 origin을 기준으로 해야
    spring travel을 끝까지 누를 수 있다.
    """

    _, south_quat = _controlled_frame_pose_w(env, "south_right_arm")
    rotation = math_utils.matrix_from_quat(south_quat)[0]
    half_extents = torch.tensor(
        [0.5 * value for value in PAD_SIZE_M],
        dtype=torch.float32,
        device=env.device,
    )
    center_offset_b = torch.tensor(
        [[0.0, 0.0, PAD_CENTER_OFFSET_M]],
        dtype=torch.float32,
        device=env.device,
    )
    center_offset_w = math_utils.quat_apply(south_quat, center_offset_b)
    vertical_extent = torch.sum(torch.abs(rotation[2]) * half_extents)
    lowest_point_z_from_hand = center_offset_w[0, 2] - vertical_extent
    button_root = env.scene["flip_button_red"].data.root_pos_w
    target = button_root.clone()
    target[:, :2] -= center_offset_w[:, :2]
    target[:, 2] = float(contact_height_w) - lowest_point_z_from_hand
    return target, south_quat.detach().clone()


def _support_extent(spec: BoxSpec, quat_w: torch.Tensor, world_axis: int) -> float:
    rotation = math_utils.matrix_from_quat(quat_w)[0]
    half = torch.tensor(spec.half_extents_b, dtype=torch.float32, device=quat_w.device)
    return float(torch.sum(torch.abs(rotation[world_axis]) * half).item())


def _wrap_to_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _axis_angle_quat(
    device, axis: tuple[float, float, float] | torch.Tensor, angle: float
) -> torch.Tensor:
    if isinstance(axis, torch.Tensor):
        axis_tensor = axis.to(dtype=torch.float32, device=device).reshape(3).clone()
    else:
        axis_tensor = torch.tensor(axis, dtype=torch.float32, device=device)
    axis_tensor = axis_tensor / torch.linalg.vector_norm(axis_tensor)
    half_angle = 0.5 * angle
    return torch.cat(
        (
            torch.tensor([math.cos(half_angle)], dtype=torch.float32, device=device),
            axis_tensor * math.sin(half_angle),
        )
    ).unsqueeze(0)


def _align_vectors_quat(device, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return the shortest quaternion rotating one world vector onto another."""

    source = source.to(device=device, dtype=torch.float32).reshape(3)
    target = target.to(device=device, dtype=torch.float32).reshape(3)
    source = source / torch.linalg.vector_norm(source).clamp_min(1.0e-8)
    target = target / torch.linalg.vector_norm(target).clamp_min(1.0e-8)
    dot = torch.clamp(torch.dot(source, target), -1.0, 1.0)
    if float(dot) > 1.0 - 1.0e-6:
        return torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    if float(dot) < -1.0 + 1.0e-6:
        basis = torch.tensor((1.0, 0.0, 0.0), dtype=torch.float32, device=device)
        if abs(float(torch.dot(source, basis))) > 0.8:
            basis = torch.tensor((0.0, 1.0, 0.0), dtype=torch.float32, device=device)
        axis = torch.linalg.cross(source, basis, dim=0)
        axis /= torch.linalg.vector_norm(axis).clamp_min(1.0e-8)
        return _axis_angle_quat(device, axis, math.pi)
    cross = torch.linalg.cross(source, target, dim=0)
    quat = torch.cat(((1.0 + dot).sqrt().unsqueeze(0), cross), dim=0)
    quat /= torch.linalg.vector_norm(quat).clamp_min(1.0e-8)
    return quat.unsqueeze(0)


def _rotation_about_axis_to_align(
    device,
    source: torch.Tensor,
    target: torch.Tensor,
    axis: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Return the one-DOF rotation about ``axis`` that best aligns two vectors.

    A two-pad clamp can only turn the parcel about the line joining the pad
    contact centers.  Using an unconstrained shortest-arc quaternion asks the
    wrists to apply rotation about components that this physical clamp cannot
    generate, which makes some random-yaw samples stall midway through the
    flip.  Projecting both vectors onto the plane normal to the measured clamp
    axis gives the attainable signed rotation directly.
    """

    axis = axis / torch.linalg.vector_norm(axis).clamp_min(1.0e-8)
    source = source / torch.linalg.vector_norm(source).clamp_min(1.0e-8)
    target = target / torch.linalg.vector_norm(target).clamp_min(1.0e-8)
    source_plane = source - torch.dot(source, axis) * axis
    target_plane = target - torch.dot(target, axis) * axis
    source_plane /= torch.linalg.vector_norm(source_plane).clamp_min(1.0e-8)
    target_plane /= torch.linalg.vector_norm(target_plane).clamp_min(1.0e-8)
    sine = torch.dot(axis, torch.linalg.cross(source_plane, target_plane, dim=0))
    cosine = torch.dot(source_plane, target_plane)
    angle = math.atan2(float(sine.item()), float(cosine.item()))
    return _axis_angle_quat(device, axis, angle), angle


def _grasp_quaternion_for_direction(
    device,
    inward_direction: torch.Tensor,
    current_quat: torch.Tensor,
    opening_axis: torch.Tensor | None = None,
) -> torch.Tensor:
    """Orient a gripper toward a contact edge while preserving wrist roll."""

    # The stock Franka gripper opening axis is panda_hand local Y.  For a
    # vertical box edge, spread the fingers along the horizontal tangent of
    # that edge's corner; local +Z points radially into the edge.
    tool_z = inward_direction / torch.linalg.vector_norm(inward_direction).clamp_min(1.0e-8)
    if opening_axis is None:
        opening_axis = torch.tensor((1.0, 0.0, 0.0), dtype=torch.float32, device=device)
    opening_axis = opening_axis.to(device=device, dtype=torch.float32)
    tool_y = opening_axis - torch.dot(opening_axis, tool_z) * tool_z
    if torch.linalg.vector_norm(tool_y) < 1.0e-6:
        opening_axis = torch.tensor((0.0, 0.0, 1.0), dtype=torch.float32, device=device)
        tool_y = opening_axis - torch.dot(opening_axis, tool_z) * tool_z
    tool_y /= torch.linalg.vector_norm(tool_y).clamp_min(1.0e-8)
    tool_x = torch.linalg.cross(tool_y, tool_z, dim=0)
    rotation = torch.stack((tool_x, tool_y, tool_z), dim=1).unsqueeze(0)
    target_quat = math_utils.quat_from_matrix(rotation)
    # Choose the quaternion sign closest to the current wrist orientation.
    if float(torch.dot(target_quat[0], current_quat[0])) < 0.0:
        target_quat = -target_quat
    return target_quat


def _assign_local_edges_to_arms_by_reach(
    env,
    center: torch.Tensor,
    rotation: torch.Tensor,
    edge_pair_candidates: list[tuple[torch.Tensor, torch.Tensor, int | None, float | None]],
) -> tuple[torch.Tensor, torch.Tensor, int | None, float | None, float]:
    """Pick the selected edge pair and north/south assignment by robot reach.

    Each candidate contains two local box-frame vertical-edge points.  For each
    pair, test both possible north/south assignments and choose the one with
    the smallest horizontal distance from robot base to target edge.
    """

    north_root = env.scene["robot_north_right"].data.root_pos_w[0]
    south_root = env.scene["robot_south_right"].data.root_pos_w[0]
    best_score = float("inf")
    best_result = None
    for first, second, face_axis, face_sign in edge_pair_candidates:
        for north_local, south_local in ((first, second), (second, first)):
            north_world = center[0] + rotation @ north_local
            south_world = center[0] + rotation @ south_local
            north_dist = torch.linalg.vector_norm((north_world - north_root)[:2])
            south_dist = torch.linalg.vector_norm((south_world - south_root)[:2])
            # Keep each arm on its own side of the conveyor opening.  A small
            # soft penalty was not enough: the distance metric could still
            # choose a crossed assignment, after which the wrists aimed at
            # reachable-looking but physically wrong face points instead of the
            # intended vertical edges.
            crossing_penalty = 0.0
            if north_world[1] < south_world[1]:
                crossing_penalty = 10.0
            score = float((north_dist + south_dist).item()) + crossing_penalty
            if score < best_score:
                best_score = score
                best_result = (north_local, south_local, face_axis, face_sign, score)

    if best_result is None:
        raise RuntimeError("No valid grasp edge-pair candidate was generated.")
    return best_result


def _prepare_corner_grasp_targets(env, state: FlipState, spec: BoxSpec, tuning: Tuning) -> None:
    """Plan opposing vertical-edge grasps, a lift, and an in-air barcode alignment."""

    box = env.scene[state.box_name]
    center = _box_center_w(box, spec)
    start_quat = box.data.root_quat_w.clone()
    rotation = math_utils.matrix_from_quat(start_quat)[0]
    half = torch.tensor(spec.half_extents_b, dtype=torch.float32, device=env.device)
    # Select points on vertical edges, not the zero-area top vertices.
    #
    # barcode_face:
    #   Use the two vertical edges on the barcode side of the box.  This keeps
    #   both hands near the visible barcode, but it is not the default because
    #   the current lift/flip trajectory was designed for an opposing diagonal
    #   grasp.  A same-face grasp needs a different flip trajectory to look
    #   natural.
    #
    # same_face:
    #   Keep the older heuristic that picks whichever side face gives the best
    #   north/south reach.
    #
    # diagonal:
    #   Conservative layout using opposite diagonal vertical edges.  The two
    #   possible diagonals are tested and assigned to the north/south robots by
    #   reach, so the default no longer blindly chases one hard-coded rear
    #   corner.
    edge_x = 0.995 * half[0]
    edge_y = 0.995 * half[1]
    # Bias the contact below the edge midpoint so the finger pads retain
    # vertical overlap while the box is lifted clear of the belt.
    edge_z = -0.30 * half[2]
    barcode_normal = _barcode_normal_w(box)[0]
    goal_delta = _align_vectors_quat(
        env.device, barcode_normal, torch.tensor((0.0, 0.0, 1.0), device=env.device)
    )
    if args_cli.grasp_layout == "clamp":
        # Bimanual clamp primitive for dataset / IL / RL collection.
        #
        # The stock Franka parallel gripper is not a V-groove jaw.  Asking one
        # gripper to "bite" a 90-degree box corner often produces only a
        # single-finger contact.  For learning data, that is poisonous because
        # it looks like success in a summed force log but the policy actually
        # learns to push with one finger.
        #
        # Instead, each robot uses both finger pads as a flat contact tool on
        # one side face, while the other robot presses the opposite side face.
        # The two robots together form the grasp: normal force comes from the
        # opposing Cartesian press, and lift/turning come from friction.
        candidate_axes = []
        for axis_index in (0, 1):
            positive_normal_b = torch.zeros(3, dtype=torch.float32, device=env.device)
            positive_normal_b[axis_index] = 1.0
            positive_normal_w = rotation @ positive_normal_b
            if float(positive_normal_w[1]) >= 0.0:
                north_sign = 1.0
                south_sign = -1.0
                north_normal_w = positive_normal_w
            else:
                north_sign = -1.0
                south_sign = 1.0
                north_normal_w = -positive_normal_w
            # Prefer the face pair whose normals point most directly toward
            # the north/south robots.  This avoids asking the arms to clamp
            # along the belt direction when a side-face pair is available.
            score = abs(float(north_normal_w[1].item()))
            candidate_axes.append((score, axis_index, north_sign, south_sign))
        _, clamp_axis, north_sign, south_sign = max(candidate_axes, key=lambda item: item[0])
        other_axis = 1 - clamp_axis
        clamp_z = -0.10 * half[2]
        tangential_offset = 0.18 * half[other_axis]
        north_local = torch.zeros(3, dtype=torch.float32, device=env.device)
        south_local = torch.zeros(3, dtype=torch.float32, device=env.device)
        north_local[clamp_axis] = north_sign * half[clamp_axis]
        south_local[clamp_axis] = south_sign * half[clamp_axis]
        # A small opposite tangential offset gives the clamp a diagonal bias
        # without relying on each gripper to catch a geometric corner.
        north_local[other_axis] = tangential_offset
        south_local[other_axis] = -tangential_offset
        north_local[2] = clamp_z
        south_local[2] = clamp_z

        north_surface = center[0] + rotation @ north_local
        south_surface = center[0] + rotation @ south_local
        north_outward = rotation @ torch.nn.functional.one_hot(
            torch.tensor(clamp_axis, device=env.device), num_classes=3
        ).to(dtype=torch.float32)
        north_outward = north_outward * north_sign
        south_outward = -north_outward
        north_inward = -north_outward
        south_inward = -south_outward
        opening_axis = torch.tensor((0.0, 0.0, 1.0), dtype=torch.float32, device=env.device)
        _, north_current_quat = _controlled_frame_pose_w(env, "north_right_arm")
        _, south_current_quat = _controlled_frame_pose_w(env, "south_right_arm")
        north_quat = _grasp_quaternion_for_direction(
            env.device, north_inward, north_current_quat, opening_axis
        )
        south_quat = _grasp_quaternion_for_direction(
            env.device, south_inward, south_current_quat, opening_axis
        )
        offset_b = torch.tensor(
            [[0.0, 0.0, FINGERTIP_OFFSET_M]], dtype=torch.float32, device=env.device
        )
        # Put the fingertip reference slightly inside the surface so the
        # Cartesian target creates a repeatable preload before lifting.
        preload = max(0.006, tuning.contact_preload_m)
        north_contact = (north_surface + north_inward * preload).unsqueeze(0)
        south_contact = (south_surface + south_inward * preload).unsqueeze(0)
        north_hand = north_contact - math_utils.quat_apply(north_quat, offset_b)
        south_hand = south_contact - math_utils.quat_apply(south_quat, offset_b)
        goal_quat = math_utils.quat_mul(goal_delta, start_quat)

        state.manipulation_kind = "grasp"
        state.yaw_top_down = False
        state.manipulation_attempts += 1
        state.align_position_ready = False
        state.grasp_nominal_blend_allowed = True
        state.grasp_release_recovery_attempts = 0
        state.planned_angle_rad = math.pi / 2.0
        state.push_steps = 280
        state.box_center_start = center.clone()
        state.box_quat_start = start_quat
        state.goal_box_quat = goal_quat
        state.north_contact_pos = north_hand
        state.south_contact_pos = south_hand
        state.north_contact_point_pos = north_contact
        state.south_contact_point_pos = south_contact
        state.north_contact_offset_b = offset_b
        state.south_contact_offset_b = offset_b.clone()
        state.north_contact_quat = north_quat
        state.south_contact_quat = south_quat
        clamp_clearance = max(0.07, tuning.pregrasp_clearance_m)
        state.north_pregrasp_pos = north_hand + north_outward.unsqueeze(0) * clamp_clearance
        state.south_pregrasp_pos = south_hand + south_outward.unsqueeze(0) * clamp_clearance
        state.north_pregrasp_quat = north_quat.clone()
        state.south_pregrasp_quat = south_quat.clone()
        state.north_rail_quat = north_current_quat.clone()
        state.south_rail_quat = south_current_quat.clone()
        rail_top = tuning.rail_top_z_m + args_cli.conveyor_z_offset
        grasp_clear_z = rail_top + max(tuning.rail_vertical_clearance_m, 0.32)
        state.north_clear_pos = center.clone()
        state.south_clear_pos = center.clone()
        state.north_clear_pos[:, 1] = tuning.rail_outer_y_m
        state.south_clear_pos[:, 1] = -tuning.rail_outer_y_m
        state.north_clear_pos[:, 2] = grasp_clear_z
        state.south_clear_pos[:, 2] = grasp_clear_z
        state.north_inside_high_pos = state.north_pregrasp_pos.clone()
        state.south_inside_high_pos = state.south_pregrasp_pos.clone()
        state.north_inside_high_pos[:, 1] = tuning.rail_inner_safe_y_m
        state.south_inside_high_pos[:, 1] = -tuning.rail_inner_safe_y_m
        state.north_inside_high_pos[:, 2] = grasp_clear_z
        state.south_inside_high_pos[:, 2] = grasp_clear_z
        state.north_descent_pos = state.north_pregrasp_pos.clone()
        state.south_descent_pos = state.south_pregrasp_pos.clone()
        state.roll_axis_w_start = torch.tensor([[1.0, 0.0, 0.0]], device=env.device)
        state.grasp_lift_center = center.clone()
        state.grasp_lift_center[:, 2] += 0.08
        print(
            "[flip] bimanual clamp targets: "
            f"axis={clamp_axis}, north_sign={north_sign:+.0f}, "
            f"north={tuple(round(float(v), 3) for v in north_contact[0])}, "
            f"south={tuple(round(float(v), 3) for v in south_contact[0])}, "
            f"lift_z={float(state.grasp_lift_center[0, 2]):.3f}"
        )
        return

    grasp_face_axis = None
    grasp_face_sign = None
    if args_cli.grasp_layout == "barcode_face":
        # Barcode is authored on local +Y.  Use the two vertical edges on
        # that face, but assign them by actual robot reach rather than by
        # world-Y alone.
        edge_pair_candidates = [
            (
                torch.stack((edge_x, edge_y, edge_z)),
                torch.stack((-edge_x, edge_y, edge_z)),
                1,
                1.0,
            )
        ]
        local_north, local_south, grasp_face_axis, grasp_face_sign, reach_score = _assign_local_edges_to_arms_by_reach(
            env, center, rotation, edge_pair_candidates
        )
    elif args_cli.grasp_layout == "same_face":
        # Pick the side face whose two adjacent vertical edges have the
        # largest world-Y separation.  For a yaw-only spawn this normally
        # gives one edge for each arm (and switches from an X face to a Y
        # face near 90 degrees) without asking either wrist to cross the
        # steel rail at contact height.
        edge_pair_candidates = []
        for face_axis, face_extent in ((0, edge_x), (1, edge_y)):
            other_extent = edge_y if face_axis == 0 else edge_x
            for face_sign in (-1.0, 1.0):
                if face_axis == 0:
                    first = torch.stack((face_sign * face_extent, other_extent, edge_z))
                    second = torch.stack((face_sign * face_extent, -other_extent, edge_z))
                else:
                    first = torch.stack((other_extent, face_sign * face_extent, edge_z))
                    second = torch.stack((-other_extent, face_sign * face_extent, edge_z))
                edge_pair_candidates.append((first, second, face_axis, face_sign))
        local_north, local_south, grasp_face_axis, grasp_face_sign, reach_score = _assign_local_edges_to_arms_by_reach(
            env, center, rotation, edge_pair_candidates
        )
    else:
        # There are two possible opposite-edge diagonals.  The old code fixed
        # only (+X,+Y) <-> (-X,-Y), which can send one arm to the far rear
        # corner.  Keep diagonal available for comparison, but choose the
        # shorter diagonal/assignment for the current robot and box pose.
        edge_pair_candidates = [
            (
                torch.stack((edge_x, edge_y, edge_z)),
                torch.stack((-edge_x, -edge_y, edge_z)),
                None,
                None,
            ),
            (
                torch.stack((edge_x, -edge_y, edge_z)),
                torch.stack((-edge_x, edge_y, edge_z)),
                None,
                None,
            ),
        ]
        local_north, local_south, grasp_face_axis, grasp_face_sign, reach_score = _assign_local_edges_to_arms_by_reach(
            env, center, rotation, edge_pair_candidates
        )

    # The earlier diagonal prototype assigned roles by the predicted vertical
    # motion after the barcode-up rotation.  That can make one arm chase the
    # farther edge, which is exactly the awkward "rear corner" behavior seen in
    # the GUI.  Every layout now uses the same reach score instead.
    face_sign_text = "None" if grasp_face_sign is None else f"{grasp_face_sign:+.0f}"
    print(
        "[flip] grasp reach assignment: "
        f"layout={args_cli.grasp_layout}, face_axis={grasp_face_axis}, "
        f"face_sign={face_sign_text}, reach_score={reach_score:.3f}"
    )
    local_north_edge = local_north.clone()
    local_south_edge = local_south.clone()
    north_edge = center[0] + rotation @ local_north_edge
    south_edge = center[0] + rotation @ local_south_edge
    north_outward = north_edge - center[0]
    south_outward = south_edge - center[0]
    north_outward[2] = 0.0
    south_outward[2] = 0.0
    north_outward /= torch.linalg.vector_norm(north_outward).clamp_min(1.0e-8)
    south_outward /= torch.linalg.vector_norm(south_outward).clamp_min(1.0e-8)
    north_inward = -north_outward
    south_inward = -south_outward
    # The edge tangent is z x outward for either adjacent corner.  Computing
    # it from the selected local edge also handles the dynamically selected
    # Y-side face and the diagonal diagnostic layout.
    local_tangent_north = torch.stack(
        (-local_north_edge[1], local_north_edge[0], torch.tensor(0.0, dtype=torch.float32, device=env.device))
    )
    local_tangent_south = torch.stack(
        (-local_south_edge[1], local_south_edge[0], torch.tensor(0.0, dtype=torch.float32, device=env.device))
    )
    north_opening_axis = rotation @ local_tangent_north
    # Keep the jaw-opening basis in the same world-facing sense for both
    # opposite corners.  Mirroring the south wrist roll leaves the two
    # fingers with unequal edge preload after the box begins to turn.
    south_opening_axis = -(rotation @ local_tangent_south)
    # A parallel gripper cannot be planned from a single "corner point" alone.
    # The controlled reference is the midpoint between the two finger pads.
    # For a corner pinch, that midpoint must sit slightly *inside* the corner:
    # then one finger pad lands on the X face and the other on the Y face.  The
    # previous target put this midpoint outside the convex edge, which looked
    # plausible from the hand pose but made the pads miss the actual corner.
    desired_corner_gap = min(0.035, max(0.025, float(args_cli.grasp_gap_m)))

    def corner_midpoint_local(edge_local: torch.Tensor) -> torch.Tensor:
        sx = 1.0 if float(edge_local[0]) >= 0.0 else -1.0
        sy = 1.0 if float(edge_local[1]) >= 0.0 else -1.0
        inset = desired_corner_gap / (2.0 * math.sqrt(2.0))
        return torch.stack(
            (
                sx * torch.clamp(edge_x - inset, min=0.0),
                sy * torch.clamp(edge_y - inset, min=0.0),
                edge_local[2],
            )
        )

    local_north_mid = corner_midpoint_local(local_north_edge)
    local_south_mid = corner_midpoint_local(local_south_edge)
    north_corner = center[0] + rotation @ local_north_mid
    south_corner = center[0] + rotation @ local_south_mid
    _, north_current_quat = _controlled_frame_pose_w(env, "north_right_arm")
    _, south_current_quat = _controlled_frame_pose_w(env, "south_right_arm")
    north_quat = _grasp_quaternion_for_direction(
        env.device, north_inward, north_current_quat, north_opening_axis
    )
    south_quat = _grasp_quaternion_for_direction(
        env.device, south_inward, south_current_quat, south_opening_axis
    )
    offset_b = torch.tensor(
        [[0.0, 0.0, FINGERTIP_OFFSET_M]], dtype=torch.float32, device=env.device
    )
    north_contact = north_corner.unsqueeze(0)
    south_contact = south_corner.unsqueeze(0)
    north_hand = north_contact - math_utils.quat_apply(north_quat, offset_b)
    south_hand = south_contact - math_utils.quat_apply(south_quat, offset_b)

    goal_quat = math_utils.quat_mul(goal_delta, start_quat)
    # The fingertip target is outside the convex edge, but the open stock
    # gripper also has finger-link and palm collision geometry behind that
    # point.  A 60 mm radial offset let the housing clip the box during the
    # final approach and yaw it before GRASP_CLOSE.  Keep the fingertip about
    # 80 mm outside the edge: this clears the housing while remaining within
    # the reachable diagonal-edge workspace.
    grasp_clearance = max(0.08, tuning.pregrasp_clearance_m)
    state.manipulation_kind = "grasp"
    state.yaw_top_down = False
    state.manipulation_attempts += 1
    state.align_position_ready = False
    state.grasp_nominal_blend_allowed = True
    state.grasp_release_recovery_attempts = 0
    state.planned_angle_rad = math.pi / 2.0
    state.push_steps = 280
    state.box_center_start = center.clone()
    state.box_quat_start = start_quat
    state.goal_box_quat = goal_quat
    state.north_contact_pos = north_hand
    state.south_contact_pos = south_hand
    state.north_contact_point_pos = north_contact
    state.south_contact_point_pos = south_contact
    state.north_contact_offset_b = offset_b
    state.south_contact_offset_b = offset_b.clone()
    state.north_contact_quat = north_quat
    state.south_contact_quat = south_quat
    state.north_pregrasp_pos = north_hand + north_outward.unsqueeze(0) * grasp_clearance
    state.south_pregrasp_pos = south_hand + south_outward.unsqueeze(0) * grasp_clearance
    state.north_pregrasp_quat = north_quat.clone()
    state.south_pregrasp_quat = south_quat.clone()
    state.north_rail_quat = north_current_quat.clone()
    state.south_rail_quat = south_current_quat.clone()
    rail_top = tuning.rail_top_z_m + args_cli.conveyor_z_offset
    grasp_clear_z = rail_top + max(tuning.rail_vertical_clearance_m, 0.32)
    state.north_clear_pos = center.clone()
    state.south_clear_pos = center.clone()
    state.north_clear_pos[:, 1] = tuning.rail_outer_y_m
    state.south_clear_pos[:, 1] = -tuning.rail_outer_y_m
    state.north_clear_pos[:, 2] = grasp_clear_z
    state.south_clear_pos[:, 2] = grasp_clear_z
    state.north_inside_high_pos = state.north_pregrasp_pos.clone()
    state.south_inside_high_pos = state.south_pregrasp_pos.clone()
    state.north_inside_high_pos[:, 1] = tuning.rail_inner_safe_y_m
    state.south_inside_high_pos[:, 1] = -tuning.rail_inner_safe_y_m
    state.north_inside_high_pos[:, 2] = grasp_clear_z
    state.south_inside_high_pos[:, 2] = grasp_clear_z
    state.north_descent_pos = state.north_pregrasp_pos.clone()
    state.south_descent_pos = state.south_pregrasp_pos.clone()
    state.roll_axis_w_start = torch.tensor([[1.0, 0.0, 0.0]], device=env.device)
    state.grasp_lift_center = center.clone()
    state.grasp_lift_center[:, 2] += 0.08
    print(
        f"[flip] {args_cli.grasp_layout} vertical-edge grasp targets: "
        f"north={tuple(round(float(v), 3) for v in north_contact[0])}, "
        f"south={tuple(round(float(v), 3) for v in south_contact[0])}"
        + (
            f", face_axis={grasp_face_axis}, face_sign={grasp_face_sign:+.0f}"
            if args_cli.grasp_layout in ("barcode_face", "same_face")
            else ""
        )
        + ", "
        f"lift_z={float(state.grasp_lift_center[0, 2]):.3f}"
    )


def _rebase_planned_grasp_targets_to_box(env, state: FlipState) -> None:
    """Follow the planned local edge points if the box moved during approach.

    The edge targets are generated at SETTLE, while the arms still have to
    cross the rail and descend.  A small collision during that route can move
    the dynamic box by a few millimetres.  Keeping the original world-frame
    target then makes the final close drive past the actual edge (most visibly
    on the north/right arm).  Preserve each selected edge point in the box
    frame and rebuild its world position from the measured pose immediately
    before GRASP_CLOSE.
    """

    if (
        state.box_name is None
        or state.box_center_start is None
        or state.box_quat_start is None
        or state.north_contact_point_pos is None
        or state.south_contact_point_pos is None
    ):
        return
    box = env.scene[state.box_name]
    _, spec = _box_spec(box)
    old_center = state.box_center_start
    old_quat = state.box_quat_start
    old_inv = math_utils.quat_inv(old_quat)
    north_local = math_utils.quat_apply(
        old_inv, state.north_contact_point_pos - old_center
    )
    south_local = math_utils.quat_apply(
        old_inv, state.south_contact_point_pos - old_center
    )
    center = _box_center_w(box, spec).clone()
    quat = box.data.root_quat_w.clone()
    box_delta = math_utils.quat_mul(quat, old_inv)
    state.box_center_start = center
    state.box_quat_start = quat
    if state.north_contact_quat is not None:
        state.north_contact_quat = math_utils.quat_mul(
            box_delta, state.north_contact_quat
        )
    if state.south_contact_quat is not None:
        state.south_contact_quat = math_utils.quat_mul(
            box_delta, state.south_contact_quat
        )
    state.north_contact_point_pos = center + math_utils.quat_apply(quat, north_local)
    state.south_contact_point_pos = center + math_utils.quat_apply(quat, south_local)
    if state.north_contact_quat is not None and state.north_contact_offset_b is not None:
        state.north_contact_pos = state.north_contact_point_pos - math_utils.quat_apply(
            state.north_contact_quat, state.north_contact_offset_b
        )
    if state.south_contact_quat is not None and state.south_contact_offset_b is not None:
        state.south_contact_pos = state.south_contact_point_pos - math_utils.quat_apply(
            state.south_contact_quat, state.south_contact_offset_b
        )
    barcode_normal = _barcode_normal_w(box)[0]
    goal_delta = _align_vectors_quat(
        env.device,
        barcode_normal,
        torch.tensor((0.0, 0.0, 1.0), dtype=torch.float32, device=env.device),
    )
    state.goal_box_quat = math_utils.quat_mul(goal_delta, quat)
    state.grasp_lift_center = center.clone()
    state.grasp_lift_center[:, 2] += 0.08
    print(
        "[flip] grasp target rebase: "
        f"box_center={tuple(round(float(v), 3) for v in center[0])}, "
        f"north={tuple(round(float(v), 3) for v in state.north_contact_point_pos[0])}, "
        f"south={tuple(round(float(v), 3) for v in state.south_contact_point_pos[0])}"
    )


def _rebase_grasp_from_contacts(
    env,
    state: FlipState,
    lift_offset_m: float = 0.08,
    rebase_contact_frames: bool = True,
) -> None:
    """Rebase the lift trajectory on the pose actually supported by both fingers."""

    box = env.scene[state.box_name]
    center = _box_center_w(box, _box_spec(box)[1]).clone()
    start_quat = box.data.root_quat_w.clone()
    state.box_center_start = center
    state.box_quat_start = start_quat
    if rebase_contact_frames:
        state.north_contact_pos, state.north_contact_quat = _controlled_frame_pose_w(
            env, "north_right_arm"
        )
        state.south_contact_pos, state.south_contact_quat = _controlled_frame_pose_w(
            env, "south_right_arm"
        )
        state.north_contact_point_pos = _finger_reference_position_w(
            env, "north_right_arm", state.north_contact_offset_b
        ).clone()
        state.south_contact_point_pos = _finger_reference_position_w(
            env, "south_right_arm", state.south_contact_offset_b
        ).clone()
    barcode_normal = _barcode_normal_w(box)[0]
    world_up = torch.tensor((0.0, 0.0, 1.0), device=env.device)
    if getattr(args_cli, "pad_mode", False) and rebase_contact_frames:
        if _scripted_clamp_enabled() or args_cli.physical_contact_align:
            # The selected physical L-face pair defines the turn axis.
            # Small wrist tracking errors must not change the selected axis.
            rotation = math_utils.matrix_from_quat(start_quat)[0]
            flip_axis = rotation[:, state.pad_contact_face_axis]
            flip_axis /= torch.linalg.vector_norm(flip_axis).clamp_min(1.0e-8)
        elif state.pad_contact_face_axis == 0:
            # With local-X face contact, the measured opposing pad normals are
            # also the flip axis.  Using their measured direction absorbs a
            # small skew introduced during the physical lift.
            tool_z = torch.tensor([[0.0, 0.0, 1.0]], device=env.device)
            north_pad_normal = math_utils.quat_apply(
                state.north_contact_quat, tool_z
            )[0]
            south_pad_normal = math_utils.quat_apply(
                state.south_contact_quat, tool_z
            )[0]
            flip_axis = north_pad_normal - south_pad_normal
            flip_axis /= torch.linalg.vector_norm(flip_axis).clamp_min(1.0e-8)
        else:
            # Barcode/local-Y faces are selected specifically when local-X
            # face contact is unreachable.  Their opposing normals cannot be
            # used as the turn axis (the barcode itself is parallel to them);
            # both pads instead follow the box's measured local-X arc.
            flip_axis = math_utils.matrix_from_quat(start_quat)[0, :, 0]
            flip_axis /= torch.linalg.vector_norm(flip_axis).clamp_min(1.0e-8)
        goal_delta, constrained_angle = _rotation_about_axis_to_align(
            env.device, barcode_normal, world_up, flip_axis
        )
        if args_cli.contact_align_before_flip:
            from isaaclab_tasks.manager_based.vla.groot.FlipBoxes_v2.staged_coordination import turn_angle_for_stage
            constrained_angle = turn_angle_for_stage(constrained_angle, reveal=state.grasp_intermediate_replan)
            goal_delta = _axis_angle_quat(env.device, flip_axis, constrained_angle)
        elif (
            state.grasp_intermediate_replan
            and abs(constrained_angle) > 0.5 * math.pi
        ):
            # barcode-down에서는 source와 target이 정확히 반대 방향이라
            # 회전축에 대한 atan2의 sine가 거의 0이다. 따라서 수치 오차만으로
            # 첫 quarter-turn 부호가 seed마다 +90/-90도로 뒤집힐 수 있다.
            # flip_axis는 두 실제 pad 법선의 ``north - south``로 만들었으므로
            # 방향이 항상 동일하다. 이 축 기준 -90도는 양 Franka의 관절 여유가
            # 검증된 방향이며, 첫 착지 후의 두 번째 부호는 현재 barcode 법선으로
            # 다시 계산한다. 즉 180도 특이점에서의 첫 선택만 결정론적으로 만든다.
            constrained_angle = -0.5 * math.pi
            goal_delta = _axis_angle_quat(
                env.device, flip_axis, constrained_angle
            )
        elif (
            _scripted_clamp_enabled()
            and state.grasp_two_stage_episode
            and abs(constrained_angle) > math.radians(135.0)
        ):
            # At exactly 180 degrees atan2 has an unavoidable sign ambiguity.
            # Either sign reaches the same barcode-up pose, but choosing one
            # deterministically keeps demonstrations consistent across seeds.
            constrained_angle = -math.pi
            goal_delta = _axis_angle_quat(
                env.device, flip_axis, constrained_angle
            )
        state.roll_axis_w_start = flip_axis.unsqueeze(0).clone()
        state.planned_angle_rad = constrained_angle
        print(
            "[flip] clamp rotation axis: "
            f"axis={tuple(round(float(v), 3) for v in flip_axis)}, "
            f"angle={math.degrees(constrained_angle):+.1f} deg"
        )
    else:
        goal_delta = _align_vectors_quat(env.device, barcode_normal, world_up)
    state.goal_box_quat = math_utils.quat_mul(goal_delta, start_quat)
    state.grasp_lift_center = center.clone()
    state.grasp_lift_center[:, 2] += lift_offset_m
    print(
        "[flip] grasp contact rebase: "
        f"center={tuple(round(float(v), 3) for v in center[0])}, "
        f"north={tuple(round(float(v), 3) for v in state.north_contact_point_pos[0])}, "
        f"south={tuple(round(float(v), 3) for v in state.south_contact_point_pos[0])}"
    )


def _grasp_contacts_ready(
    env, *, minimum_force_n: float = 1.0, minimum_finger_force_n: float = 0.25, verbose: bool = True
) -> bool:
    """Require real bilateral finger collision before starting the lift."""

    gripper_force_norms = []
    finger_force_norms = []
    finite_contact_counts = []
    for sensor_name in ("north_finger_box_contact", "south_finger_box_contact"):
        sensor = env.scene[sensor_name]
        total_by_finger = sensor.data.force_matrix_w[0, :, 0] + sensor.data.friction_forces_w[0, :, 0]
        per_finger = torch.linalg.vector_norm(total_by_finger, dim=1)
        points = sensor.data.contact_pos_w[0, :, 0]
        finite_contacts = torch.isfinite(points).all(dim=1)
        gripper_force_norms.append(float(torch.linalg.vector_norm(torch.sum(total_by_finger, dim=0)).item()))
        finger_force_norms.append([float(value.item()) for value in per_finger])
        finite_contact_counts.append(int(torch.count_nonzero(finite_contacts).item()))

    north_force, south_force = gripper_force_norms
    north_bilateral = (
        finite_contact_counts[0] >= 2
        and len(finger_force_norms[0]) >= 2
        and min(finger_force_norms[0]) >= minimum_finger_force_n
    )
    south_bilateral = (
        finite_contact_counts[1] >= 2
        and len(finger_force_norms[1]) >= 2
        and min(finger_force_norms[1]) >= minimum_finger_force_n
    )
    ready = (
        north_force >= minimum_force_n
        and south_force >= minimum_force_n
        and north_bilateral
        and south_bilateral
    )
    if verbose:
        print(
            f"[flip] contact-only grasp check: north={north_force:.2f} N, "
            f"south={south_force:.2f} N, "
            f"north_fingers={[round(v, 2) for v in finger_force_norms[0]]}, "
            f"south_fingers={[round(v, 2) for v in finger_force_norms[1]]}, "
            f"contact_counts={finite_contact_counts}, ready={ready}"
        )
    return ready


def _signed_quat_angle_about_axis(quat: torch.Tensor, axis: torch.Tensor) -> float:
    """Return the signed twist angle of ``quat`` about a world-frame axis."""

    normalized_axis = axis.reshape(3) / torch.linalg.vector_norm(axis)
    parallel = float(torch.dot(quat[1:4], normalized_axis).item())
    scalar = float(quat[0].item())
    return _wrap_to_pi(2.0 * math.atan2(parallel, scalar))


def _sample_range(device, low: float, high: float) -> float:
    return low + (high - low) * float(torch.rand((), device=device).item())


def _box_orientation_error_rad(current_quat: torch.Tensor, goal_quat: torch.Tensor) -> float:
    dot = float(torch.abs(torch.sum(current_quat[0] * goal_quat[0])).clamp(max=1.0).item())
    return 2.0 * math.acos(dot)


def _signed_face_and_tangents(
    rotation: torch.Tensor,
    face_axis: int,
    desired_face_after_yaw: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return north-facing normal plus approximately world +X/+Z face tangents."""

    face_normal = rotation[:, face_axis].clone()
    if desired_face_after_yaw is not None:
        if float(desired_face_after_yaw[1]) < 0.0:
            face_normal = -face_normal
    elif float(face_normal[1]) < 0.0:
        face_normal = -face_normal

    tangent_axes = [axis for axis in range(3) if axis != face_axis]
    z_axis = max(tangent_axes, key=lambda axis: abs(float(rotation[2, axis])))
    x_axis = tangent_axes[0] if tangent_axes[1] == z_axis else tangent_axes[1]
    x_direction = rotation[:, x_axis].clone()
    z_direction = rotation[:, z_axis].clone()
    if float(x_direction[0]) < 0.0:
        x_direction = -x_direction
    if float(z_direction[2]) < 0.0:
        z_direction = -z_direction
    return face_normal, x_direction, z_direction


def _choose_yaw_plan(box, spec: BoxSpec, tuning: Tuning) -> tuple[float, int]:
    """Use reachable side contacts to align the barcode with world +Y."""

    rotation = math_utils.matrix_from_quat(box.data.root_quat_w)[0]
    barcode = rotation[:, 1].clone()
    horizontal_axes = [axis for axis in range(3) if abs(float(rotation[2, axis])) < 0.40]
    if not horizontal_axes:
        horizontal_axes = list(range(3))
    face_axis = max(horizontal_axes, key=lambda axis: abs(float(rotation[1, axis])))
    if abs(float(barcode[2])) >= 0.40:
        return 0.0, face_axis
    yaw_to_positive_y = _wrap_to_pi(math.atan2(float(barcode[0]), float(barcode[1])))
    # Normalize to +Y even when -Y is closer.  The positive quarter-roll keeps
    # both fingertips engaged; its mirrored negative roll loses the lower
    # contact near the support edge and can leave the cube on the wrist.
    yaw = yaw_to_positive_y
    max_yaw_step = math.radians(45.0)
    if abs(yaw) < 1.0e-6:
        return 0.0, face_axis
    return math.copysign(min(abs(yaw), max_yaw_step), yaw), face_axis


def _choose_roll_plan(box) -> tuple[float, str]:
    """Choose the shortest signed quarter-roll from the rail-parallel state."""

    barcode = _barcode_normal_w(box)[0]
    if abs(float(barcode[1])) >= 0.40:
        angle = math.copysign(0.5 * math.pi, float(barcode[1]))
    else:
        # Barcode-down needs two positive quarter-turns; after the first one it
        # becomes a horizontal face and the next plan chooses its signed roll.
        angle = 0.5 * math.pi
    return angle, "roll_x"


def _choose_pad_clamp_prealign_yaw(box) -> tuple[float, int, float]:
    """Rotate the box's local-X line into the verified diagonal clamp workspace.

    The barcode is local +Y, so local X is the axis about which the final
    barcode-up quarter turn must happen.  If local X points along the conveyor,
    clamping its two faces sends the wrists toward opposite X workspace limits.
    In that case the mounted pads first contact the more north/south-facing
    pair (normally the barcode faces) and apply a bounded planar yaw.
    """

    rotation = math_utils.matrix_from_quat(box.data.root_quat_w)[0]
    flip_axis = rotation[:, 0]
    current_heading = math.atan2(float(flip_axis[1].item()), float(flip_axis[0].item()))
    # The successful physical demonstrations occupy the *local-X axis line*
    # at -141.4 +/- 6 degrees.  An axis line has only the antipodal 180-degree
    # equivalence: +38.6 degrees is the same opposing local-X face pair with
    # its sign reversed.  The former 90-degree candidate spacing incorrectly
    # treated the perpendicular local-Z pair as robot-kinematically
    # equivalent.  A square box is geometrically symmetric under that turn,
    # but the north/south Franka workspaces are not; arbitrary-yaw down trials
    # then selected the unverified local-Z clamp and repeatedly lost a pad.
    # Select only the nearest antipodal representation of the proven local-X
    # line.  At most two bounded 45-degree top-down cycles reach it from any
    # full-circle spawn yaw.  A single 80--90 degree sweep can rotate the box,
    # but its measured entry path is not safely reversible by both Frankas.
    canonical_heading = math.radians(-141.4)
    candidates = [
        _wrap_to_pi(canonical_heading + turns * math.pi - current_heading)
        for turns in range(-2, 3)
    ]
    yaw = min(candidates, key=abs)
    yaw_limit = math.radians(45.0)
    yaw = math.copysign(min(abs(yaw), yaw_limit), yaw) if abs(yaw) > 1.0e-8 else 0.0
    lateral_alignment = abs(float(flip_axis[1].item()))
    return yaw, 0, lateral_alignment


def _prepare_nonprehensile_targets(
    env,
    state: FlipState,
    spec: BoxSpec,
    tuning: Tuning,
    manipulation_kind: str,
    planned_angle: float,
    face_axis: int,
) -> None:
    """Sample paired face contacts and build collision-aware IK waypoints."""

    box = env.scene[state.box_name]
    center = _box_center_w(box, spec)
    rotation = math_utils.matrix_from_quat(box.data.root_quat_w)[0]
    delta_axes = {
        "yaw": (0.0, 0.0, 1.0),
        "roll_y": (0.0, 1.0, 0.0),
        "roll_x": (1.0, 0.0, 0.0),
    }
    delta_axis = delta_axes[manipulation_kind]
    delta_quat = _axis_angle_quat(env.device, delta_axis, planned_angle)
    raw_face = rotation[:, face_axis]
    rotated_face = math_utils.quat_apply(delta_quat, raw_face.unsqueeze(0))[0]
    face_normal, x_direction, z_direction = _signed_face_and_tangents(
        rotation, face_axis, desired_face_after_yaw=rotated_face if manipulation_kind == "yaw" else None
    )
    if manipulation_kind == "roll_x":
        # Roll around the face's measured horizontal tangent, not an assumed
        # world X axis.  This absorbs the residual yaw left by frictional
        # alignment instead of turning it into an off-axis release torque.
        delta_quat = _axis_angle_quat(env.device, x_direction, planned_angle)
    half_extent = float(spec.half_extents_b[face_axis])
    tangent_half_extent = min(spec.half_extents_b)

    if manipulation_kind == "yaw":
        fine_yaw = abs(planned_angle) < math.radians(10.0)
        leverage_low = 0.15 if fine_yaw else 0.45
        leverage_high = 0.25 if fine_yaw else 0.65
        yaw_leverage = _sample_range(
            env.device,
            leverage_low * tangent_half_extent,
            leverage_high * tangent_half_extent,
        )
        yaw_sign = 1.0 if planned_angle > 0.0 else -1.0
        sampled_u_north = -yaw_sign * yaw_leverage
        sampled_u_south = yaw_sign * yaw_leverage
        sampled_u = yaw_leverage
        # The pad has a long wrist-to-contact offset.  Keep its tangential
        # speed comparable to the old 45-degree maneuver when asking for the
        # larger one-shot reachability correction.
        push_steps = max(
            tuning.yaw_push_steps,
            int(math.ceil(3.0 * abs(math.degrees(planned_angle)))),
        )
    elif manipulation_kind == "roll_y":
        leverage = _sample_range(
            env.device,
            tuning.roll_contact_min_width_ratio * tangent_half_extent,
            tuning.roll_contact_max_width_ratio * tangent_half_extent,
        )
        # For either sign, the gripper that travels over the top starts on the
        # opposite side of the requested Y rotation axis.
        sampled_u_north = leverage
        sampled_u_south = -leverage
        sampled_u = sampled_u_north
        push_steps = tuning.roll_push_steps
    else:
        sampled_u = _sample_range(
            env.device,
            -tuning.roll_center_width_ratio * tangent_half_extent,
            tuning.roll_center_width_ratio * tangent_half_extent,
        )
        sampled_u_north = sampled_u
        sampled_u_south = sampled_u
        push_steps = tuning.roll_push_steps

    # Define physical reference points on the stock closed fingers.  Hand
    # targets are recovered from the measured finger-body/fingertip offsets.
    contact_preload = -0.005 if manipulation_kind == "yaw" else tuning.contact_preload_m
    finger_contact_radius = half_extent - contact_preload
    rail_top = tuning.rail_top_z_m + args_cli.conveyor_z_offset
    # The hand crosses above the rail before descending inside it.  Roll uses a
    # diagonal force couple: one closed gripper contacts below the face center
    # and lifts, while the opposite gripper presses its fingertips on top.
    # The points remain sampled regions rather than one scripted coordinate.
    if manipulation_kind == "yaw":
        yaw_height = tuning.yaw_contact_height_ratio * tangent_half_extent
        sampled_v_north = _sample_range(env.device, -yaw_height, yaw_height)
        sampled_v_south = sampled_v_north
    elif manipulation_kind == "roll_x":
        # Keep a genuine lever arm below the COM.  The former -0.18..-0.08
        # region could be reached only a few millimetres below the center once
        # IK tracking error was included; the fingers then slid upward with almost
        # no toppling moment for some randomly settled cube frames.  This is
        # still a continuous 12.6 mm contact region on a 0.21 m cube, not a
        # privileged scripted point.
        if planned_angle > 0.0:
            low_minimum_v = -0.38 * tangent_half_extent
            low_maximum_v = -0.28 * tangent_half_extent
        else:
            # The mirrored north wrist reaches about 30 mm below its nominal
            # low-side target in this installation.  Bias its sampled region
            # upward so the measured contact matches the south-arm roll.
            low_minimum_v = -0.16 * tangent_half_extent
            low_maximum_v = -0.08 * tangent_half_extent
        high_minimum_v = 0.30 * tangent_half_extent
        high_maximum_v = 0.45 * tangent_half_extent
        high_v = _sample_range(env.device, high_minimum_v, high_maximum_v)
        low_v = _sample_range(env.device, low_minimum_v, low_maximum_v)
        if planned_angle > 0.0:
            sampled_v_north, sampled_v_south = high_v, low_v
        else:
            sampled_v_north, sampled_v_south = low_v, high_v
    else:
        height = tuning.yaw_contact_height_ratio * tangent_half_extent
        sampled_v_north = _sample_range(env.device, -height, height)
        sampled_v_south = sampled_v_north
    sampled_v = 0.5 * (sampled_v_north + sampled_v_south)

    north_contact_point = (
        center[0]
        + x_direction * sampled_u_north
        + z_direction * sampled_v_north
        + face_normal * finger_contact_radius
    ).unsqueeze(0)
    south_contact_point = (
        center[0]
        + x_direction * sampled_u_south
        + z_direction * sampled_v_south
        - face_normal * finger_contact_radius
    ).unsqueeze(0)
    tip_offset_b = torch.tensor(
        [[0.0, 0.0, _tool_contact_offset_m()]],
        dtype=torch.float32,
        device=env.device,
    )
    north_offset_b = tip_offset_b
    south_offset_b = tip_offset_b
    _, north_current_quat = _controlled_frame_pose_w(env, "north_right_arm")
    _, south_current_quat = _controlled_frame_pose_w(env, "south_right_arm")
    # Always present the closed fingertip ends normal to the observed cube
    # faces.  The old yaw path fixed panda_hand +Z to world +/-Y; on a rotated
    # cube that let a palm/actuator-housing corner reach the box before the
    # finger pads.  Face-normal alignment keeps the palm one full finger length
    # behind the physical contact point.
    north_inward = -face_normal
    south_inward = face_normal
    north_outward = face_normal
    south_outward = -face_normal
    north_quat = _fingertip_quaternion_for_direction(
        env.device, north_inward, north_current_quat
    )
    south_quat = _fingertip_quaternion_for_direction(
        env.device, south_inward, south_current_quat
    )
    if getattr(args_cli, "pad_mode", False) and manipulation_kind == "roll_x":
        # After the yaw, the separated pads already face the two roll faces.
        # Re-solving a stock-fingertip quaternion here rotates the long forearm
        # through an unreachable posture and leaves DESCEND stranded.  Keep
        # the measured pad frames and only replan their contact positions.
        north_quat = north_current_quat.clone()
        south_quat = south_current_quat.clone()

    north_contact = north_contact_point - math_utils.quat_apply(north_quat, north_offset_b)
    south_contact = south_contact_point - math_utils.quat_apply(south_quat, south_offset_b)
    if manipulation_kind == "yaw":
        # A small symmetric feed ensures both real finger pads establish
        # normal load before their face-following tangential yaw motion.
        north_contact += north_inward.unsqueeze(0) * tuning.yaw_world_preload_m
        south_contact += south_inward.unsqueeze(0) * tuning.yaw_world_preload_m

    state.manipulation_kind = manipulation_kind
    state.yaw_top_down = False
    state.yaw_command_angle_rad = 0.0
    state.roll_geometric_fallback = False
    state.manipulation_goal_hold_steps = 0
    state.sampled_u_m = sampled_u
    state.sampled_v_m = sampled_v
    state.north_sampled_v_m = sampled_v_north
    state.south_sampled_v_m = sampled_v_south
    state.roll_tangent_half_extent_m = tangent_half_extent
    state.planned_angle_rad = planned_angle
    state.push_steps = push_steps
    state.box_center_start = center.clone()
    state.box_quat_start = box.data.root_quat_w.clone()
    state.goal_box_quat = math_utils.quat_mul(delta_quat, state.box_quat_start)
    state.north_contact_pos = north_contact
    state.south_contact_pos = south_contact
    state.north_contact_point_pos = north_contact_point
    state.south_contact_point_pos = south_contact_point
    state.north_contact_offset_b = north_offset_b
    state.south_contact_offset_b = south_offset_b
    state.north_contact_quat = north_quat
    state.south_contact_quat = south_quat
    state.roll_pivot_pos = center.clone() if manipulation_kind == "roll_x" else None
    state.roll_axis_w_start = x_direction.unsqueeze(0).clone()
    state.roll_tangent_w_start = z_direction.unsqueeze(0).clone()
    state.roll_face_normal_w_start = face_normal.unsqueeze(0).clone()
    state.roll_drive_angle_rad = planned_angle if manipulation_kind == "roll_x" else 0.0
    state.roll_command_angle_rad = 0.0

    clearance = min(tuning.pregrasp_clearance_m, 0.10)
    state.north_pregrasp_pos = north_contact + north_outward.unsqueeze(0) * clearance
    state.south_pregrasp_pos = south_contact + south_outward.unsqueeze(0) * clearance
    # Descend with the whole stock gripper clear of the cube's top edge, then
    # translate inward at contact height.  A single 35 mm-clearance descent
    # works only for axis-aligned faces; after a yaw step the angled palm can
    # otherwise rest on the upper corner before the fingertips reach the side.
    descent_clearance = (
        max(clearance, tuning.descent_clearance_m)
        if manipulation_kind == "yaw"
        else clearance
    )
    state.north_descent_pos = (
        north_contact + north_outward.unsqueeze(0) * descent_clearance
    )
    state.south_descent_pos = (
        south_contact + south_outward.unsqueeze(0) * descent_clearance
    )
    # Orient the closed stock fingers while still high/outside, then descend
    # with local +Z already pointing down.
    state.north_pregrasp_quat = north_quat.clone()
    state.south_pregrasp_quat = south_quat.clone()
    state.north_rail_quat = north_current_quat.clone()
    state.south_rail_quat = south_current_quat.clone()

    # Keep the pusher puck and the wrist above the steel rail during the
    # horizontal crossing.  The stock fingertip can use the tighter rail
    # clearance, while the round puck is 40 mm thick and its hand-mounted
    # collision geometry needs a little more vertical margin.
    # The wrist target alone is not enough to keep the elbow/forearm clear of
    # the blue steel rail.  Use the same conservative overhead route for
    # stock-finger grasping as for the round pusher: cross laterally at least
    # 32 cm above the rail, then descend only after both wrists are inside.
    clear_z = rail_top + max(tuning.rail_vertical_clearance_m, 0.32)
    state.north_clear_pos = center.clone()
    state.south_clear_pos = center.clone()
    state.north_clear_pos[:, 1] = tuning.rail_outer_y_m
    state.south_clear_pos[:, 1] = -tuning.rail_outer_y_m
    state.north_clear_pos[:, 2] = clear_z
    state.south_clear_pos[:, 2] = clear_z
    state.north_inside_high_pos = state.north_descent_pos.clone()
    state.south_inside_high_pos = state.south_descent_pos.clone()
    state.north_inside_high_pos[:, 1] = tuning.rail_inner_safe_y_m
    state.south_inside_high_pos[:, 1] = -tuning.rail_inner_safe_y_m
    state.north_inside_high_pos[:, 2] = clear_z
    state.south_inside_high_pos[:, 2] = clear_z

    if manipulation_kind == "yaw":
        # Follow the same signed circular path as the desired object yaw.  The
        # opposing X offsets above make the initial normal-force couple carry
        # the same sign, independent of small IK asymmetry.
        drive_delta_quat = delta_quat
        north_radius = north_contact_point - center
        south_radius = south_contact_point - center
        north_contact_push = center + math_utils.quat_apply(drive_delta_quat, north_radius)
        south_contact_push = center + math_utils.quat_apply(drive_delta_quat, south_radius)
        recenter_x_error = 2.0 * (_episode_station_x(env) - float(center[0, 0]))
        recenter_x = max(
            -tuning.yaw_recenter_step_m,
            min(tuning.yaw_recenter_step_m, recenter_x_error),
        )
        recenter_y = max(
            -tuning.yaw_lateral_recenter_step_m,
            min(tuning.yaw_lateral_recenter_step_m, -float(center[0, 1])),
        )
        recenter = torch.tensor(
            [[recenter_x, recenter_y, 0.0]], dtype=torch.float32, device=env.device
        )
        north_contact_push += recenter
        south_contact_push += recenter
        # Rotate the gripper frames with the contacted faces.  This keeps the
        # real finger pads flush throughout yaw instead of turning the cube
        # with the square panda_hand housing.
        state.north_push_quat = math_utils.quat_mul(drive_delta_quat, north_quat)
        state.south_push_quat = math_utils.quat_mul(drive_delta_quat, south_quat)
        state.north_push_pos = north_contact_push - math_utils.quat_apply(
            state.north_push_quat, north_offset_b
        )
        state.south_push_pos = south_contact_push - math_utils.quat_apply(
            state.south_push_quat, south_offset_b
        )
    elif manipulation_kind == "roll_x":
        state.north_push_pos = north_contact.clone()
        state.south_push_pos = south_contact.clone()
        if planned_angle > 0.0:
            upper_arm, lower_arm = "north", "south"
        else:
            upper_arm, lower_arm = "south", "north"
        state.north_push_quat = north_quat.clone()
        state.south_push_quat = south_quat.clone()
        print(
            f"[flip] signed normal-force couple: upper_arm={upper_arm}, "
            f"lower_arm={lower_arm}, "
            f"pinch={tuning.pinch_depth_m:.3f} m"
        )
    else:
        # Apply a short vertical force couple, then release and let gravity
        # complete the face transition.  Keeping this target for too long
        # turns static friction into large tangential box translation.
        lift = torch.tensor([[0.0, 0.0, tuning.roll_primary_lift_m]], device=env.device)
        press = torch.tensor([[0.0, 0.0, -tuning.roll_secondary_lift_m]], device=env.device)
        tool_z = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
        north_squeeze = math_utils.quat_apply(north_quat, tool_z) * tuning.roll_normal_press_m
        south_squeeze = math_utils.quat_apply(south_quat, tool_z) * tuning.roll_normal_press_m
        if (manipulation_kind == "roll_x" and planned_angle > 0.0) or (
            manipulation_kind == "roll_y" and planned_angle < 0.0
        ):
            state.north_push_pos = north_contact + lift + north_squeeze
            state.south_push_pos = south_contact + press + south_squeeze
            lift_arm = "north"
        else:
            state.north_push_pos = north_contact + press + north_squeeze
            state.south_push_pos = south_contact + lift + south_squeeze
            lift_arm = "south"
        state.north_push_quat = north_quat.clone()
        state.south_push_quat = south_quat.clone()
        print(f"[flip] roll differential stroke: lift_arm={lift_arm}")

    state.manipulation_attempts += 1
    if manipulation_kind.startswith("roll"):
        state.roll_attempts += 1
    print(
        f"[flip] {manipulation_kind} contact-region sample: "
        f"u=({sampled_u_north:+.3f}, {sampled_u_south:+.3f}) m, "
        f"v=({sampled_v_north:+.3f}, {sampled_v_south:+.3f}) m, "
        f"angle={math.degrees(planned_angle):+.1f} deg, attempt={state.manipulation_attempts}"
    )
    print(
        f"[flip] finger contact targets: north={tuple(round(float(value), 3) for value in north_contact_point[0])}, "
        f"south={tuple(round(float(value), 3) for value in south_contact_point[0])}"
    )


def _prepare_top_down_yaw_targets(
    env,
    state: FlipState,
    spec: BoxSpec,
    tuning: Tuning,
    planned_angle: float,
) -> None:
    """상면의 두 실제 pad로 box를 제자리 yaw 회전시키는 사전 정렬을 만든다.

    north pad는 box 중심의 +Y, south pad는 -Y에 놓인다. +yaw일 때 두
    contact는 각각 -X/+X로 움직이고, -yaw일 때는 그 반대로 움직인다.
    따라서 두 힘의 합력은 거의 0이고 같은 부호의 Z torque가 더해진다.
    긴 pad stem의 hand origin은 box 위에 있으므로 cardinal yaw에서도 두
    Franka의 side-clamp singularity를 피한다.
    """

    box = env.scene[state.box_name]
    # 진입과 역복귀가 동일한 joint-space branch를 따르도록 top-down cycle
    # 전체에 같은 damping을 쓴다. 진입은 0.01, 복귀만 0.04로 바꾸면 이미
    # 다른 branch에서 시작해 measured Cartesian waypoint도 재현되지 않았다.
    _set_arm_ik_damping(env, 0.04)
    center = _box_center_w(box, spec).clone()
    start_quat = box.data.root_quat_w.clone()
    top_z = float(center[0, 2]) + _support_extent(spec, start_quat, 2)

    _, north_current_quat = _controlled_frame_pose_w(env, "north_right_arm")
    _, south_current_quat = _controlled_frame_pose_w(env, "south_right_arm")
    north_inward = torch.tensor(
        (0.0, 0.0, -1.0),
        dtype=torch.float32,
        device=env.device,
    )
    south_inward = torch.tensor(
        (0.0, 0.0, -1.0),
        dtype=torch.float32,
        device=env.device,
    )
    north_quat, north_tool_yaw_deg = _pad_quaternion_for_direction_near(
        env.device, north_inward, north_current_quat
    )
    south_quat, south_tool_yaw_deg = _pad_quaternion_for_direction_near(
        env.device, south_inward, south_current_quat
    )
    pad_face_offset = torch.tensor(
        [[0.0, 0.0, PAD_FACE_OFFSET_M]], dtype=torch.float32, device=env.device
    )

    # 두 75 x 50 mm pad가 서로 겹치지 않으면서 210 mm 상면 안에 충분히
    # 머무는 반경이다. 회전 중에도 square box의 모서리보다 안쪽이다.
    horizontal_half_extent = min(float(spec.half_extents_b[0]), float(spec.half_extents_b[1]))
    lever_radius = min(0.078, 0.75 * horizontal_half_extent)
    contact_penetration = 0.003
    north_contact_point = center.clone()
    south_contact_point = center.clone()
    north_contact_point[:, 1] += lever_radius
    south_contact_point[:, 1] -= lever_radius
    north_contact_point[:, 2] = top_z - contact_penetration
    south_contact_point[:, 2] = top_z - contact_penetration
    north_hand = north_contact_point - math_utils.quat_apply(
        north_quat, pad_face_offset
    )
    south_hand = south_contact_point - math_utils.quat_apply(
        south_quat, pad_face_offset
    )

    state.manipulation_kind = "yaw"
    state.yaw_top_down = True
    state.yaw_command_angle_rad = 0.0
    state.yaw_exit_stage = 0
    state.yaw_entry_waypoints.clear()
    state.yaw_exit_waypoint_index = 0
    state.pad_contact_face_axis = 2
    state.pad_squeeze_m = 0.0
    state.manipulation_goal_hold_steps = 0
    state.manipulation_attempts += 1
    state.planned_angle_rad = planned_angle
    # 0.35 deg/step의 접선 sweep와 초기 preload를 모두 수용한다.
    #
    # top pad가 함께 미끄러지 않고 넓은 면을 물고 있으면 명령 원호보다
    # 실제 box yaw가 느리게 따라온다. 예전 180 step timeout은 45° 시도에서
    # 실제 yaw가 15°까지 만들어지는 중간에 정상적인 물리 적용을 끝내
    # 버렸다. 그러므로 각도 명령 속도는 유지하되, 실제 box가 따라올 시간을
    # 충분히 준다. 완료는 여전히 시간이 아니라 측정 quaternion으로 판정한다.
    state.push_steps = max(
        450, int(math.ceil(abs(math.degrees(planned_angle)) / 0.35)) + 250
    )
    state.box_center_start = center.clone()
    state.box_quat_start = start_quat.clone()
    state.goal_box_quat = math_utils.quat_mul(
        _axis_angle_quat(env.device, (0.0, 0.0, 1.0), planned_angle),
        start_quat,
    )
    state.north_contact_pos = north_hand
    state.south_contact_pos = south_hand
    state.north_contact_point_pos = north_contact_point
    state.south_contact_point_pos = south_contact_point
    state.north_contact_offset_b = pad_face_offset
    state.south_contact_offset_b = pad_face_offset.clone()
    state.north_contact_quat = north_quat
    state.south_contact_quat = south_quat
    state.north_push_pos = north_hand.clone()
    state.south_push_pos = south_hand.clone()
    state.north_push_quat = north_quat.clone()
    state.south_push_quat = south_quat.clone()

    contact_clearance = 0.055
    state.north_pregrasp_pos = (
        north_hand - north_inward.unsqueeze(0) * contact_clearance
    )
    state.south_pregrasp_pos = (
        south_hand - south_inward.unsqueeze(0) * contact_clearance
    )
    state.north_pregrasp_quat = north_quat.clone()
    state.south_pregrasp_quat = south_quat.clone()
    state.north_descent_pos = state.north_pregrasp_pos.clone()
    state.south_descent_pos = state.south_pregrasp_pos.clone()
    state.north_rail_quat = north_current_quat.clone()
    state.south_rail_quat = south_current_quat.clone()

    rail_top = tuning.rail_top_z_m + args_cli.conveyor_z_offset
    clear_z = rail_top + max(tuning.rail_vertical_clearance_m, 0.34)
    state.north_clear_pos = center.clone()
    state.south_clear_pos = center.clone()
    state.north_clear_pos[:, 1] = tuning.rail_outer_y_m
    state.south_clear_pos[:, 1] = -tuning.rail_outer_y_m
    state.north_clear_pos[:, 2] = clear_z
    state.south_clear_pos[:, 2] = clear_z
    state.north_inside_high_pos = state.north_pregrasp_pos.clone()
    state.south_inside_high_pos = state.south_pregrasp_pos.clone()
    state.north_inside_high_pos[:, 1] = tuning.rail_inner_safe_y_m
    state.south_inside_high_pos[:, 1] = -tuning.rail_inner_safe_y_m
    state.north_inside_high_pos[:, 2] = clear_z
    state.south_inside_high_pos[:, 2] = clear_z

    print(
        "[flip] top-down physical yaw pre-alignment planned: "
        f"angle={math.degrees(planned_angle):+.1f} deg, "
        f"lever_radius={lever_radius:.3f} m, "
        f"contact_normal=world-down, "
        f"tool_yaw=(north={north_tool_yaw_deg:+.0f}, south={south_tool_yaw_deg:+.0f}) deg, "
        f"north={tuple(round(float(value), 3) for value in north_contact_point[0])}, "
        f"south={tuple(round(float(value), 3) for value in south_contact_point[0])}, "
        f"attempt={state.manipulation_attempts}"
    )


def _prepare_pad_clamp_targets(
    env,
    state: FlipState,
    spec: BoxSpec,
    tuning: Tuning,
    contact_face_axis: int = 0,
    north_face_sign: float | None = None,
) -> None:
    """Plan a physical two-pad face clamp, lift, and in-air quarter turn.

    Local-X faces retain the historically successful in-plane pad rotation.
    Other stable support-face poses clamp the opposing L-face pair selected by
    the shared face oracle. After lifting clear of the belt, both pads follow
    the measured arc around that same physical L-face axis.
    """

    box = env.scene[state.box_name]
    center = _box_center_w(box, spec).clone()
    start_quat = box.data.root_quat_w.clone()
    rotation = math_utils.matrix_from_quat(start_quat)[0]
    barcode_normal = _barcode_normal_w(box)[0]
    world_up = torch.tensor((0.0, 0.0, 1.0), dtype=torch.float32, device=env.device)
    # 두 pad가 누르는 L face의 법선이 곧 rigid clamp의 회전축이다. legacy side
    # dataset은 contact_face_axis=0이므로 과거 local-X 궤적과 완전히 같고, barcode가
    # 아래인 안정 자세에서는 배정된 다른 L축을 사용해 180도 뒤집는다.
    flip_axis = rotation[:, contact_face_axis].clone()
    goal_delta, planned_angle = _rotation_about_axis_to_align(
        env.device, barcode_normal, world_up, flip_axis
    )
    needs_half_turn = abs(planned_angle) > math.radians(135.0)
    # The current task first reveals a hidden barcode with a quarter turn,
    # releases, and asks the VLM for a fresh L-face plan. The legacy unaligned
    # mode retains its historical continuous turn only for archive replay.
    intermediate_replan = needs_half_turn and (args_cli.contact_align_before_flip or not _scripted_clamp_enabled())
    if intermediate_replan:
        planned_angle = math.copysign(0.5 * math.pi, planned_angle)
        goal_delta = _axis_angle_quat(env.device, flip_axis, planned_angle)
    goal_quat = math_utils.quat_mul(goal_delta, start_quat)

    positive_face_normal = rotation[:, contact_face_axis].clone()
    if north_face_sign is not None:
        # The semantic oracle already solved the one-to-one north/south face
        # assignment from the fixed robot-base geometry.  Reusing only the
        # local axis and deciding the sign again from world-Y silently swaps
        # EAST/WEST targets at cardinal yaw, exactly where both Y distances
        # are tied.  Carry the oracle's physical face sign into the motion
        # planner so dataset language and actual contact remain identical.
        north_outward = positive_face_normal * float(north_face_sign)
    elif float(positive_face_normal[1]) >= 0.0:
        north_outward = positive_face_normal
    else:
        north_outward = -positive_face_normal
    south_outward = -north_outward
    north_inward = -north_outward
    south_inward = -south_outward

    half_extent = float(spec.half_extents_b[contact_face_axis])
    preload = 0.006
    vertical_axis = int(torch.argmax(torch.abs(rotation[2])).item())
    vertical_half_extent = float(spec.half_extents_b[vertical_axis])
    # Legacy upper-half heuristic. It is not a reachability proof: after a
    # quarter turn this contact band may become a low, unreachable wrist pose.
    # Physical runs can instead specify and validate both contact heights below.
    contact_height = center[0, 2] + 0.45 * vertical_half_extent
    north_surface = center[0] + north_outward * half_extent
    south_surface = center[0] + south_outward * half_extent
    if contact_face_axis == 1 and args_cli.debug_contact_tangent_m is None and not args_cli.physical_contact_align:
        # Do not ask the two mirrored Frankas to meet at exactly the same X.
        # That symmetric barcode-face pose is an elbow singularity for the
        # long stems and makes the north wrist escape along -X.  Stagger the
        # contacts along local X (the flip axis); rotation about that axis
        # leaves these offsets invariant, so this improves reach without
        # changing the requested object motion.
        stagger = min(0.055, 0.55 * float(spec.half_extents_b[0]))
        # Both robot bases share the same conveyor-X workspace bias.  Use
        # corresponding points on the two opposing faces so this remains a
        # proper parallel clamp and the offsets stay invariant under the
        # subsequent local-X turn.
        north_surface -= stagger * flip_axis
        south_surface -= stagger * flip_axis
    north_surface[2] = contact_height
    south_surface[2] = contact_height
    if args_cli.physical_contact_height_m is not None:
        from isaaclab_tasks.manager_based.manipulation.FlipBoxes_v2.physical_grasp_geometry import plan_quarter_turn_contacts
        sign = float(torch.dot(north_outward, rotation[:, contact_face_axis]))
        contacts = plan_quarter_turn_contacts(
            center, rotation, spec.half_extents_b, contact_face_axis, sign,
            math_utils.matrix_from_quat(goal_delta)[0], args_cli.physical_contact_height_m,
            args_cli.physical_landing_contact_height_m, .5 * math.hypot(PAD_SIZE_M[0], PAD_SIZE_M[1]))
        north_surface, south_surface = contacts["north"][0], contacts["south"][0]
        print("[flip-physical-contact-plan] " + json.dumps({
            "initial_height_m": args_cli.physical_contact_height_m,
            "final_height_m": args_cli.physical_landing_contact_height_m,
            "surface_points_w": {a: p[0].tolist() for a, p in contacts.items()},
        }), flush=True)
    if args_cli.debug_contact_tangent_m is not None:
        # Diagnose feasible points on the SAME opposing physical faces. Keep
        # both contact points corresponding and the full pad within the face.
        tangent = torch.cross(north_outward, torch.tensor(
            [0.0, 0.0, 1.0], device=env.device), dim=0)
        tangent /= torch.linalg.vector_norm(tangent).clamp_min(1e-8)
        if float(tangent[0]) < 0.0:
            tangent = -tangent
        offset = float(args_cli.debug_contact_tangent_m)
        if abs(offset) > 0.055:
            raise ValueError("Diagnostic contact offset must stay within +/-55 mm")
        north_surface += offset * tangent
        south_surface += offset * tangent
    north_contact_point = (north_surface + north_inward * preload).unsqueeze(0)
    south_contact_point = (south_surface + south_inward * preload).unsqueeze(0)

    _, north_current_quat = _controlled_frame_pose_w(env, "north_right_arm")
    _, south_current_quat = _controlled_frame_pose_w(env, "south_right_arm")
    # Face normal은 task semantics가 강제하지만, 그 normal 주위 wrist
    # roll은 정사각 pad가 같은 면을 누르는 데 영향을 주지 않는
    # redundancy다. 고정 world-up roll을 모든 yaw에 강제하면 대각선 L face에서
    # 두 Franka가 wrist 회전을 맞추느라 실제 접촉 위치를 0.5 m 이상
    # 포기하는 IK branch로 빠졌다. 각 arm의 현재 quaternion에 가장 가까운
    # 90° 간격 roll을 독립적으로 고르되, local +Z=face inward normal은
    # 정확히 유지한다.
    if args_cli.direct_l_face_clamp and not (args_cli.contact_align_before_flip and state.reveal_vlm_requests):
        # Empirical reachability sweep over the full yaw circle showed that
        # the quaternion closest to the home wrist (usually roll=0) is not the
        # Cartesian pose most reachable by a redundant Franka.  The old
        # one-pass planner is recovered by fixing the pad-normal roll before
        # the single DESCEND.  Most headings use 180/180; near a world-Y clamp
        # the north arm uses 0 degrees to avoid its elbow singularity.  These
        # rolls do not change the square pad face normal or the selected L face.
        if abs(float(north_outward[1])) > 0.94:
            north_tool_roll_deg, south_tool_roll_deg = 0.0, 180.0
        else:
            north_tool_roll_deg, south_tool_roll_deg = 180.0, 180.0
        north_quat = math_utils.quat_mul(
            _axis_angle_quat(
                env.device, north_inward, math.radians(north_tool_roll_deg)
            ),
            _fingertip_quaternion_for_direction(
                env.device, north_inward, north_current_quat
            ),
        )
        south_quat = math_utils.quat_mul(
            _axis_angle_quat(
                env.device, south_inward, math.radians(south_tool_roll_deg)
            ),
            _fingertip_quaternion_for_direction(
                env.device, south_inward, south_current_quat
            ),
        )
    else:
        north_quat, north_tool_roll_deg = _pad_quaternion_for_direction_near(
            env.device, north_inward,
            state.reveal_regrasp_reference_quats.get("north", north_current_quat)
        )
        south_quat, south_tool_roll_deg = _pad_quaternion_for_direction_near(
            env.device, south_inward,
            state.reveal_regrasp_reference_quats.get("south", south_current_quat)
        )
    if args_cli.debug_clamp_roll_deg is not None:
        # Reachability 튜닝 전용. 이 option은 dataset command에서는 사용하지
        # 않으며, 임의 face normal 주위의 여러 redundant wrist roll을 비교할
        # 때만 쓴다.
        north_tool_roll_deg = float(args_cli.debug_clamp_roll_deg[0])
        south_tool_roll_deg = float(args_cli.debug_clamp_roll_deg[1])
        north_quat = math_utils.quat_mul(
            _axis_angle_quat(env.device, north_inward, math.radians(north_tool_roll_deg)),
            _fingertip_quaternion_for_direction(env.device, north_inward, north_current_quat),
        )
        south_quat = math_utils.quat_mul(
            _axis_angle_quat(env.device, south_inward, math.radians(south_tool_roll_deg)),
            _fingertip_quaternion_for_direction(env.device, south_inward, south_current_quat),
        )
    pad_face_offset = torch.tensor(
        [[0.0, 0.0, PAD_FACE_OFFSET_M]], dtype=torch.float32, device=env.device
    )
    north_hand = north_contact_point - math_utils.quat_apply(north_quat, pad_face_offset)
    south_hand = south_contact_point - math_utils.quat_apply(south_quat, pad_face_offset)

    state.manipulation_kind = "grasp"
    state.yaw_top_down = False
    state.pad_contact_face_axis = contact_face_axis
    state.pad_squeeze_m = 0.0
    state.manipulation_attempts += 1
    state.align_position_ready = False
    state.grasp_nominal_blend_allowed = True
    state.grasp_release_recovery_attempts = 0
    state.grasp_intermediate_replan = intermediate_replan
    # Latch this across the intermediate landing/replan.  Using the raw
    # manipulation-attempt count would incorrectly classify an unrelated
    # one-turn retry as a barcode-down episode.
    state.grasp_two_stage_episode = (
        state.grasp_two_stage_episode or needs_half_turn
    )
    state.grasp_flip_overtravel_deg = 12.0
    state.grasp_flip_best_goal_error_rad = math.inf
    state.grasp_flip_stall_steps = 0
    state.grasp_flip_lead_limit_deg = 15.0
    state.grasp_flip_recovery_lead_deg = 15.0
    state.box_center_start = center
    state.box_quat_start = start_quat
    state.goal_box_quat = goal_quat
    state.planned_angle_rad = planned_angle
    state.push_steps = 900
    state.north_contact_pos = north_hand
    state.south_contact_pos = south_hand
    state.north_contact_point_pos = north_contact_point
    state.south_contact_point_pos = south_contact_point
    state.north_contact_offset_b = pad_face_offset
    state.south_contact_offset_b = pad_face_offset.clone()
    state.north_contact_quat = north_quat
    state.south_contact_quat = south_quat
    state.north_pregrasp_quat = north_quat.clone()
    state.south_pregrasp_quat = south_quat.clone()
    state.north_rail_quat = north_current_quat.clone()
    state.south_rail_quat = south_current_quat.clone()

    # The barcode-face hand origin already sits about 0.245 m behind the pad.
    # Reusing the 80 mm local-X staging gap places it near the Franka's outer
    # reach limit, where IK sacrifices pad pitch and the stem contacts below
    # the intended face center.  A 35 mm gap still provides collision-free
    # preload travel while preserving the parallel face orientation.
    clearance = 0.035 if (contact_face_axis == 1 or state.reveal_vlm_requests) else 0.080
    if args_cli.debug_precontact_gap_m is not None:
        clearance = float(args_cli.debug_precontact_gap_m)
        if not 0.008 <= clearance <= 0.080:
            raise ValueError("Diagnostic precontact gap must be within 8--80 mm")
    state.north_pregrasp_pos = north_hand + north_outward.unsqueeze(0) * clearance
    state.south_pregrasp_pos = south_hand + south_outward.unsqueeze(0) * clearance
    state.north_descent_pos = state.north_pregrasp_pos.clone()
    state.south_descent_pos = state.south_pregrasp_pos.clone()
    rail_top = tuning.rail_top_z_m + args_cli.conveyor_z_offset
    clear_z = rail_top + max(tuning.rail_vertical_clearance_m, 0.34)
    state.north_clear_pos = center.clone()
    state.south_clear_pos = center.clone()
    state.north_clear_pos[:, 1] = tuning.rail_outer_y_m
    state.south_clear_pos[:, 1] = -tuning.rail_outer_y_m
    state.north_clear_pos[:, 2] = clear_z
    state.south_clear_pos[:, 2] = clear_z
    state.north_inside_high_pos = state.north_pregrasp_pos.clone()
    state.south_inside_high_pos = state.south_pregrasp_pos.clone()
    state.north_inside_high_pos[:, 1] = tuning.rail_inner_safe_y_m
    state.south_inside_high_pos[:, 1] = -tuning.rail_inner_safe_y_m
    state.north_inside_high_pos[:, 2] = clear_z
    state.south_inside_high_pos[:, 2] = clear_z
    state.grasp_lift_center = center.clone()
    state.grasp_lift_center[:, 2] += PAD_LIFT_HEIGHT_M
    state.roll_axis_w_start = flip_axis.unsqueeze(0)
    if args_cli.kinematics_report is not None:
        report = {"spawn": getattr(env, "_flip_spawn_record", {}), "arms": {}}
        for agent in ("north", "south"):
            term = env.action_manager.get_term(f"{agent}_right_arm")
            robot = env.scene[term.cfg.asset_name]
            current_pos, current_quat = _controlled_frame_pose_w(env, f"{agent}_right_arm")
            report["arms"][agent] = {
                "root_pos": robot.data.root_pos_w[0].tolist(),
                "root_quat_wxyz": robot.data.root_quat_w[0].tolist(),
                "joint_names": [robot.joint_names[i] for i in term._joint_ids],
                "joint_pos": robot.data.joint_pos[0, term._joint_ids].tolist(),
                "joint_limits": robot.data.soft_joint_pos_limits[0, term._joint_ids].tolist(),
                "current_pos": current_pos[0].tolist(),
                "current_quat_wxyz": current_quat[0].tolist(),
                "contact_pos": getattr(state, f"{agent}_contact_pos")[0].tolist(),
                "pregrasp_pos": getattr(state, f"{agent}_pregrasp_pos")[0].tolist(),
                "contact_quat_wxyz": getattr(state, f"{agent}_contact_quat")[0].tolist(),
            }
        args_cli.kinematics_report.parent.mkdir(parents=True, exist_ok=True)
        args_cli.kinematics_report.write_text(json.dumps(report, indent=2) + "\n")
    face_name = {0: "local-X", 1: "barcode/local-Y", 2: "local-Z"}[contact_face_axis]
    print(
        f"[flip] physical pad clamp planned on opposing {face_name} faces: "
        f"north={tuple(round(float(v), 3) for v in north_contact_point[0])}, "
        f"south={tuple(round(float(v), 3) for v in south_contact_point[0])}, "
        f"lift={PAD_LIFT_HEIGHT_M:.3f} m, "
        f"flip={math.degrees(planned_angle):+.1f} deg, "
        f"intermediate_replan={intermediate_replan}, "
        f"tool_roll=(north={north_tool_roll_deg:+.0f}, "
        f"south={south_tool_roll_deg:+.0f}) deg"
    )


def _plan_next_manipulation(env, state: FlipState, spec: BoxSpec, tuning: Tuning) -> bool:
    """Plan yaw first, then one 90-degree-or-less roll. Return False if already done."""

    box = env.scene[state.box_name]
    barcode_score = _barcode_score(box)
    threshold = math.cos(math.radians(tuning.barcode_tolerance_deg))
    if barcode_score > threshold:
        return False

    if getattr(args_cli, "pad_mode", False):
        face_axis = {
            "POS_X": 0,
            "NEG_X": 0,
            "POS_Y_BARCODE": 1,
            "NEG_Y_OPPOSITE": 1,
            "POS_Z": 2,
            "NEG_Z": 2,
        }
        face_sign = {
            "POS_X": 1.0,
            "NEG_X": -1.0,
            "POS_Y_BARCODE": 1.0,
            "NEG_Y_OPPOSITE": -1.0,
            "POS_Z": 1.0,
            "NEG_Z": -1.0,
        }
        if state.task_contact_face_axis is None:
            assignment = _oracle_face_assignment_dict(
                env, source="teacher_contact_face_selection"
            )
            if not assignment["requires_flip"]:
                return False
            north_face = assignment["targets"]["north"]["target_face_id"]
            state.task_contact_face_axis = face_axis[north_face]
            state.task_north_face_sign = face_sign[north_face]
            state.task_barcode_status = str(assignment["barcode_status"])
            state.grasp_face_assignment = assignment
            if args_cli.contact_align_before_flip:
                from isaaclab_tasks.manager_based.vla.groot.FlipBoxes_v2.staged_coordination import StagedTaskMemory
                state.staged_memory = StagedTaskMemory()
                if state.task_barcode_status == "down_hidden":
                    costs = {agent: {face["visual_key"]: assignment["agent_face_distances_m"][agent][face_id]
                                     for face_id, face in assignment["faces"].items()
                                     if face["visual_key"] in {"NORTH", "SOUTH", "EAST", "WEST"}}
                             for agent in ("north", "south")}
                    state.staged_memory.begin_reveal(costs, image_frame=state.task_frame)
                else:
                    labels = {face["visual_key"]: face["semantic_label"] for face in assignment["faces"].values()
                              if face["image_label_enabled"]}
                    targets = {agent: assignment["targets"][agent]["target_visual_key"] for agent in ("north", "south")}
                    state.staged_memory.accept_visible_plan(labels, targets, image_frame=state.task_frame)

        contact_face_axis = state.task_contact_face_axis
        rotation = math_utils.matrix_from_quat(box.data.root_quat_w)[0]
        north_face_normal = (
            rotation[:, contact_face_axis] * float(state.task_north_face_sign)
        )
        # Long-stem pad로 EAST/WEST face를 직접 누르려면 wrist가 약 1 m 떨어진
        # low-z pose까지 가야 해 구조적으로 불가능하다. 최초에 선택한 *같은 물리
        # L face*를 유지한 채, 두 top pad의 실제 마찰 torque로 north target face를
        # 도달 가능한 world 대각 heading에 정렬한다. Qwen은 한 번만 호출되고
        # target identity도 바뀌지 않는다.
        # 이 pre-alignment도 실제 box 접촉이 필요한 cooperative manipulation이다.
        # 따라서 두 tool은 먼저 top-pad yaw용 *무접촉* pose에 도착해 READY를
        # publish하고, shared memory가 11이 된 다음에만 CONTACT/YAW_PUSH를 시작한다.
        # 같은 physical L-face identity는 yaw 뒤에도 유지한다.
        north_face_heading = math.atan2(
            float(north_face_normal[1]), float(north_face_normal[0])
        )
        reach_yaw = _wrap_to_pi(0.5 * math.pi - north_face_heading)
        # Near world-X, the long-stem low pose is outside the direct Cartesian
        # workspace. A side-visible L face almost exactly on world-Y also puts
        # one wrist on a poor low-z branch. Those two narrow sectors use the
        # physical top-pad yaw; diagonal targets retain the shorter direct path.
        if (
            not args_cli.direct_l_face_clamp
            and not state.reach_prealignment_complete
            and state.task_barcode_status in {"side_visible", "down_hidden"}
            and (
                abs(float(north_face_normal[1])) < 0.65
                or abs(float(north_face_normal[1])) > 0.94
            )
        ):
            # Do not align exactly to world +Y: that cardinal face normal is
            # itself a redundant-IK singular sector for one mirrored Franka.
            # Rotate the *same latched physical L face* to the nearest safe
            # diagonal observed in successful direct clamps (58° or 122°).
            safe_heading_deg = 58.0 if float(north_face_normal[0]) >= 0.0 else 122.0
            safe_heading = math.radians(safe_heading_deg)
            reach_yaw = _wrap_to_pi(safe_heading - north_face_heading)
            state.reach_prealignment_complete = True
            _prepare_top_down_yaw_targets(
                env, state, spec, tuning, planned_angle=reach_yaw
            )
            return True

        print(
            f"[flip] grasp-stage face clamp ({state.task_barcode_status}): "
            f"local_axis={contact_face_axis}, north_sign={state.task_north_face_sign:+.0f}, "
            f"|normal dot world-Y|={abs(float(rotation[1, contact_face_axis])):.3f}; "
            f"direct_yaw_error_to_north={math.degrees(reach_yaw):+.1f} deg"
        )
        _prepare_pad_clamp_targets(
            env,
            state,
            spec,
            tuning,
            contact_face_axis=contact_face_axis,
            north_face_sign=state.task_north_face_sign,
        )
        return True

    if args_cli.contact_tool == "grasp":
        _prepare_corner_grasp_targets(env, state, spec, tuning)
        return True

    yaw_angle, yaw_face_axis = _choose_yaw_plan(box, spec, tuning)
    if abs(yaw_angle) > math.radians(tuning.yaw_tolerance_deg):
        _prepare_nonprehensile_targets(
            env, state, spec, tuning, "yaw", yaw_angle, yaw_face_axis
        )
        return True

    rotation = math_utils.matrix_from_quat(box.data.root_quat_w)[0]
    horizontal_axes = [axis for axis in range(3) if abs(float(rotation[2, axis])) < 0.40]
    if not horizontal_axes:
        horizontal_axes = list(range(3))
    roll_face_axis = max(horizontal_axes, key=lambda axis: abs(float(rotation[1, axis])))
    roll_angle, roll_kind = _choose_roll_plan(box)
    if abs(roll_angle) < math.radians(4.0):
        return False
    _prepare_nonprehensile_targets(env, state, spec, tuning, roll_kind, roll_angle, roll_face_axis)
    return True


def _validate_box_physics(env, box) -> bool:
    stage = env.sim.get_initial_stage()
    root = stage.GetPrimAtPath(str(box.cfg.prim_path))
    if not root.IsValid():
        print(f"[flip] invalid box prim: {box.cfg.prim_path}")
        return False
    meshes = [prim for prim in Usd.PrimRange(root) if prim.IsA(UsdGeom.Mesh)]
    colliders = [prim for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.CollisionAPI)]
    if not meshes or not colliders:
        print(f"[flip] box asset has no usable mesh/collider: meshes={len(meshes)}, colliders={len(colliders)}")
        return False
    return True


def _rebase_roll_from_measured_contacts(env, state: FlipState) -> None:
    """Start the roll arc from the contacts the IK actually reached."""

    box = env.scene[state.box_name]
    _, spec = _box_spec(box)
    state.box_center_start = _box_center_w(box, spec).clone()
    state.box_quat_start = box.data.root_quat_w.clone()
    delta_quat = _axis_angle_quat(
        env.device, state.roll_axis_w_start[0], state.planned_angle_rad
    )
    state.goal_box_quat = math_utils.quat_mul(delta_quat, state.box_quat_start)
    state.roll_pivot_pos = state.box_center_start.clone()
    state.north_contact_point_pos = _finger_reference_position_w(
        env, "north_right_arm", state.north_contact_offset_b
    ).clone()
    state.south_contact_point_pos = _finger_reference_position_w(
        env, "south_right_arm", state.south_contact_offset_b
    ).clone()
    tangent = state.roll_tangent_w_start[0]
    state.north_sampled_v_m = float(
        torch.dot(state.north_contact_point_pos[0] - state.box_center_start[0], tangent).item()
    )
    state.south_sampled_v_m = float(
        torch.dot(state.south_contact_point_pos[0] - state.box_center_start[0], tangent).item()
    )
    print(
        "[flip] measured-contact rebase: "
        f"north_v={state.north_sampled_v_m:+.3f} m, "
        f"south_v={state.south_sampled_v_m:+.3f} m"
    )


def _rigid_grasp_targets(env, state: FlipState, center, quat):
    """Carry the original two contact frames through one common rigid motion."""
    delta = math_utils.quat_mul(quat, math_utils.quat_inv(state.box_quat_start))
    targets = {}
    for agent in ("north", "south"):
        point = getattr(state, f"{agent}_contact_point_pos")
        wrist_quat = math_utils.quat_mul(delta, getattr(state, f"{agent}_contact_quat"))
        carried_point = center + math_utils.quat_apply(delta, point - state.box_center_start)
        wrist_pos = carried_point - math_utils.quat_apply(wrist_quat, getattr(state, f"{agent}_contact_offset_b"))
        targets[f"{agent}_right_arm"] = (wrist_pos, wrist_quat)
    return targets


def _restore_physical_box_guard(env):
    saved = getattr(env, "_physical_box_guard", None)
    if saved is not None:
        box, pose_writer, velocity_writer = saved
        box.write_root_pose_to_sim = pose_writer
        box.write_root_velocity_to_sim = velocity_writer
        env._physical_box_guard = None


def _physical_grasp_measurement(env, state):
    box = env.scene[state.box_name]
    center = _box_center_w(box, _box_spec(box)[1])
    forces = dict(zip(("north", "south"), _pad_box_contact_force_norms(env)))
    points = {a: frame[0] for a, frame in _policy_pad_face_frames(env).items()}
    speed = float(torch.linalg.vector_norm(box.data.root_lin_vel_w[0]))
    result = state.physical_controller.measure(center, box.data.root_quat_w, forces, points, speed)
    result["barcode_up_score"] = float(_barcode_score(box))
    if state.phase_step % 100 == 0:
        result["center_w_m"] = center[0].tolist()
        result["command_center_w_m"] = state.physical_controller.last_center[0].tolist()
        result["position_bias_m"] = state.physical_controller.position_bias[0].tolist()
        result["joint_limit_margin_deg"] = {}
        result["contact_force_components_w_n"] = {}
        for agent in ("north", "south"):
            term = env.action_manager.get_term(f"{agent}_right_arm")
            robot = env.scene[term.cfg.asset_name]
            joints = robot.data.joint_pos[0, term._joint_ids]
            limits = robot.data.soft_joint_pos_limits[0, term._joint_ids]
            margin = torch.minimum(joints - limits[:, 0], limits[:, 1] - joints)
            result["joint_limit_margin_deg"][agent] = torch.rad2deg(margin).tolist()
            data = env.scene[f"{agent}_pad_box_contact"].data
            components = {}
            for name, field in (("normal", "force_matrix_w"), ("friction", "friction_forces_w")):
                values = getattr(data, field, None)
                components[name] = None if values is None else torch.sum(values[0, :, 0], dim=0).tolist()
            result["contact_force_components_w_n"][agent] = components
    state.physical_last_measurement = result
    return result


def _physical_pad_gaps(env, state):
    from isaaclab_tasks.manager_based.vla.groot.FlipBoxes_v2.completion_training_geometry import obb_separation_margin
    box = env.scene[state.box_name]
    _, spec = _box_spec(box)
    center = _box_center_w(box, spec)[0].detach().cpu().numpy()
    rotation = math_utils.matrix_from_quat(box.data.root_quat_w)[0].detach().cpu().numpy()
    gaps = {}
    for agent in ("north", "south"):
        pos, quat = _controlled_frame_pose_w(env, f"{agent}_right_arm")
        pad_rot = math_utils.matrix_from_quat(quat)[0].detach().cpu().numpy()
        pad_center = pos[0].detach().cpu().numpy() + pad_rot @ np.array([0., 0., PAD_CENTER_OFFSET_M])
        gaps[agent] = obb_separation_margin(center, rotation, spec.half_extents_b,
                                           pad_center, pad_rot, np.asarray(PAD_SIZE_M) / 2)
    return gaps


def _physical_grasp_targets(env, state):
    box = env.scene[state.box_name]
    center = _box_center_w(box, _box_spec(box)[1])
    if getattr(env, "_physical_box_guard", None) is None:
        env._physical_box_guard = (box, box.write_root_pose_to_sim, box.write_root_velocity_to_sim)
        def forbidden_write(*args, **kwargs):
            raise RuntimeError("Physical contact execution attempted a box pose/velocity write")
        box.write_root_pose_to_sim = forbidden_write
        box.write_root_velocity_to_sim = forbidden_write
        print("[flip-physical] box pose/velocity write guard enabled", flush=True)
        print("[flip-physical-material] " + json.dumps({
            "box_mass_kg": box.root_physx_view.get_masses()[0].tolist(),
            "box_shape_material_properties": box.root_physx_view.get_material_properties()[0].tolist(),
            "pad_static_friction": PAD_STATIC_FRICTION, "pad_dynamic_friction": PAD_DYNAMIC_FRICTION,
        }), flush=True)
    if state.physical_controller is None:
        from isaaclab_tasks.manager_based.manipulation.FlipBoxes_v2.force_grasp_controller import ForceGraspController
        state.physical_controller = ForceGraspController(
            math_utils, state.box_center_start, state.box_quat_start,
            {a: getattr(state, f"{a}_contact_point_pos") for a in ("north", "south")},
            {a: getattr(state, f"{a}_contact_quat") for a in ("north", "south")},
            {a: getattr(state, f"{a}_contact_offset_b") for a in ("north", "south")},
            force_target_n=args_cli.physical_force_target_n,
            continuous_attitude_feedback=args_cli.physical_continuous_attitude_feedback)
        lift_goal = state.box_center_start.clone()
        lift_goal[:, 2] += PAD_LIFT_HEIGHT_M
        state.physical_controller.begin_stage("lift", center, box.data.root_quat_w,
                                             lift_goal, state.box_quat_start, 900)
    forces = dict(zip(("north", "south"), _pad_box_contact_force_norms(env)))
    targets = state.physical_controller.targets(center, box.data.root_quat_w, forces)
    return {f"{a}_right_arm": value for a, value in targets.items()}


def _advance_physical_grasp(env, state, tuning, pos_error):
    box = env.scene[state.box_name]
    _, spec = _box_spec(box)
    center, quat = _box_center_w(box, spec), box.data.root_quat_w
    belt_z = .890 + args_cli.conveyor_z_offset
    gap = float(center[0, 2]) - _support_extent(spec, quat, 2) - belt_z
    speed = float(torch.linalg.vector_norm(box.data.root_lin_vel_w[0]))
    angular_speed = float(torch.linalg.vector_norm(box.data.root_ang_vel_w[0]))
    score = float(_barcode_score(box))
    if state.phase == Phase.GRASP_RELEASE_ESCAPE:
        gaps = _physical_pad_gaps(env, state)
        forces = _pad_box_contact_force_norms(env)
        clear = min(gaps.values()) >= .008 and max(forces) < .5
        pose_valid = abs(score) < math.sin(math.radians(5)) if state.grasp_intermediate_replan else score >= math.cos(math.radians(5))
        ready = clear and pos_error < .012 and -.006 <= gap <= .003 and speed < .02 and angular_speed < .15 and pose_valid
        state.release_escape_clear_steps = state.release_escape_clear_steps + 1 if ready else 0
        if state.phase_step % 50 == 0:
            print(f"[flip-physical-release] gaps={gaps}, forces={forces}, bottom_gap={gap:.4f}, score={score:.4f}, ready={ready}", flush=True)
        if state.release_escape_clear_steps >= 10:
            state.staged_memory.mark_released(frame=state.task_frame)
            print("[flip-physical] measured landing and bilateral separation verified", flush=True)
            set_phase(state, Phase.VLM_REPLAN if state.grasp_intermediate_replan else Phase.VERIFY)
        elif state.phase_step >= 1500:
            set_phase(state, Phase.FAILED)
        return
    ctrl = state.physical_controller
    if ctrl is None:
        return
    measured = _physical_grasp_measurement(env, state)
    ctrl.drift_violation_steps = (getattr(ctrl, "drift_violation_steps", 0) + 1
                                 if max(measured["tangential_drift_m"].values()) > .008 else 0)
    if state.phase_step % 100 == 0:
        print("[flip-physical] " + json.dumps(measured), flush=True)
    valid = measured["within_tolerance"]
    if state.phase == Phase.GRASP_FLIP:
        valid = valid and (abs(score) < math.sin(math.radians(5)) if state.grasp_intermediate_replan else score >= math.cos(math.radians(5)))
    if state.phase == Phase.GRASP_RELEASE:
        valid = valid and -.006 <= gap <= .002 and angular_speed < .15
    ctrl.stable = ctrl.stable + 1 if valid else 0
    if ctrl.stable >= 50:
        print(f"[flip-physical] measured stage complete: {ctrl.stage}", flush=True)
        if ctrl.stage == "lift":
            ctrl.begin_stage("align", center, quat, state.grasp_align_goal_center, state.grasp_align_goal_quat, 1200)
        elif ctrl.stage == "align":
            _rebase_grasp_from_contacts(env, state, lift_offset_m=0., rebase_contact_frames=True)
            if state.grasp_intermediate_replan:
                state.reveal_regrasp_reference_quats = {a: getattr(state, f"{a}_contact_quat").clone() for a in ("north", "south")}
            state.grasp_align_complete = True
            ctrl.begin_stage("flip", center, quat, center, state.goal_box_quat, 1200)
            set_phase(state, Phase.GRASP_FLIP)
        elif ctrl.stage == "flip":
            landing_center = center.clone()
            landing_center[:, 0] = args_cli.station_x
            landing_center[:, 1] = 0.
            landing_center[:, 2] = belt_z + _support_extent(spec, ctrl.goal_quat, 2) - .001
            ctrl.begin_stage("land", center, quat, landing_center, ctrl.goal_quat, 1000)
            set_phase(state, Phase.GRASP_RELEASE)
        elif ctrl.stage == "land":
            tool_z = torch.tensor([[0., 0., 1.]], device=env.device)
            for agent in ("north", "south"):
                pos, hand_quat = _controlled_frame_pose_w(env, f"{agent}_right_arm")
                setattr(state, f"{agent}_retreat_pos", pos - .035 * math_utils.quat_apply(hand_quat, tool_z))
                setattr(state, f"{agent}_retreat_quat", hand_quat.clone())
            state.release_escape_clear_steps = 0
            set_phase(state, Phase.GRASP_RELEASE_ESCAPE)
    elif ctrl.drift_violation_steps >= 100:
        print("[flip-physical] contact point drift exceeded 8 mm for 2 seconds", flush=True)
        set_phase(state, Phase.FAILED)
    elif ctrl.steps >= 3000 or gap < -.03:
        print("[flip-physical] stage failed to reach the measured goal", flush=True)
        set_phase(state, Phase.FAILED)


def _grasp_phase_targets(env, state: FlipState, phase: Phase):
    """Return hand poses that follow the planned vertical-edge contacts."""

    if args_cli.physical_contact_align and phase in {Phase.GRASP_ALIGN, Phase.GRASP_FLIP, Phase.GRASP_RELEASE}:
        return _physical_grasp_targets(env, state)
    start_quat = state.box_quat_start
    goal_quat = state.goal_box_quat
    if start_quat is None or goal_quat is None:
        return {}
    if phase == Phase.GRASP_ALIGN:
        # Clear the belt gently while translating to the rail center. Start
        # yaw only after the lift has begun; both original contact frames stay
        # attached and there is no retreat/regrasp or box-goal pose write.
        center_tau = _smootherstep01(state.phase_step / 400.0)
        yaw_tau = _smootherstep01(max(0.0, (state.phase_step - 120) / 480.0))
        center = torch.lerp(state.box_center_start, state.grasp_align_goal_center, center_tau)
        quat = math_utils.quat_slerp(start_quat[0], state.grasp_align_goal_quat[0], yaw_tau).unsqueeze(0)
        return _rigid_grasp_targets(env, state, center, quat)
    if args_cli.contact_align_before_flip and state.grasp_align_complete and phase == Phase.GRASP_FLIP:
        duration = 600.0 * max(1.0, abs(state.planned_angle_rad) / (0.5 * math.pi))
        tau = _smootherstep01(state.phase_step / duration)
        quat = math_utils.quat_slerp(start_quat[0], goal_quat[0], tau).unsqueeze(0)
        return _rigid_grasp_targets(env, state, state.grasp_lift_center, quat)
    if args_cli.contact_align_before_flip and state.grasp_align_complete and phase == Phase.GRASP_RELEASE:
        tau = _smootherstep01(state.phase_step / 450.0)
        center = torch.lerp(state.grasp_release_start_center, state.grasp_release_center, tau)
        return _rigid_grasp_targets(env, state, center, state.grasp_release_quat)
    if phase == Phase.GRASP_CLOSE:
        tau = 0.0
        center = state.box_center_start
    elif phase == Phase.GRASP_LIFT:
        tau = 0.0
        # First squeeze in place at the already-established edge contact, then
        # lift.  Moving upward while the fingers are still closing was another
        # way the box could be pushed instead of pinched.
        if getattr(args_cli, "pad_mode", False):
            # Bilateral force has already been verified in GRASP_CLOSE.  Start
            # the quintic vertical lift immediately instead of spending 120
            # steps rotating/following the parcel before it leaves the belt.
            lift_tau = _smoothstep01(state.phase_step / 420.0)
        else:
            lift_tau = min(1.0, max(0.0, (state.phase_step - 40) / 100.0))
        center = torch.lerp(state.box_center_start, state.grasp_lift_center, lift_tau)
    elif phase == Phase.GRASP_RELEASE:
        tau = 1.0
        # Lower the contact-driven box back onto the conveyor before opening
        # the fingers.  Using the lifted center here was the source of the
        # visually floating box after a successful rotation.
        center = (
            state.grasp_release_center
            if state.grasp_release_center is not None
            else state.box_center_start
        )
    else:
        tau = min(1.0, state.phase_step / 900.0)
        center = state.grasp_lift_center
    if getattr(args_cli, "pad_mode", False) and phase == Phase.GRASP_LIFT:
        # Start lifting immediately, while keeping both plate faces parallel
        # to the measured side faces during the ascent.  This small closed-loop
        # correction prevents a broad pad from peeling onto one corner; unlike
        # the old 120-step preload hold, it happens concurrently with lift.
        box = env.scene[state.box_name]
        current_center = _box_center_w(box, _box_spec(box)[1])
        current_quat = box.data.root_quat_w.clone()
        lift_tau = _smoothstep01(state.phase_step / 420.0)
        command_center = current_center.clone()
        # The top-down yaw maneuver can leave the parcel a few centimetres
        # away from the nominal station center.  That offset is harmless for
        # perception but materially changes the mirrored Frankas' joint
        # leverage: failed down trials matched the successful trajectory for
        # 50 flip steps, then dropped from a clamp that began about 35 mm
        # forward and 18 mm lateral to the proven workspace.  Once bilateral
        # contact has been verified, use the same slow 420-step lift to carry
        # the parcel physically back toward the station center.  The correction
        # is capped at 40 mm per horizontal axis; no box pose or velocity is
        # written, and the pads must transmit the translation through contact.
        station_center_xy = torch.tensor(
            [[_episode_station_x(env), 0.0]],
            dtype=torch.float32,
            device=env.device,
        )
        recenter_delta_xy = torch.clamp(
            station_center_xy - state.box_center_start[:, :2],
            min=-0.040,
            max=0.040,
        )
        recenter_tau = _smootherstep01(state.phase_step / 420.0)
        command_center[:, :2] = (
            state.box_center_start[:, :2]
            + recenter_delta_xy * recenter_tau
        )
        command_center[:, 2] = torch.lerp(
            state.box_center_start[:, 2], state.grasp_lift_center[:, 2], lift_tau
        )
        start_inv = math_utils.quat_inv(start_quat)
        local_points = (
            math_utils.quat_apply(
                start_inv, state.north_contact_point_pos - state.box_center_start
            ),
            math_utils.quat_apply(
                start_inv, state.south_contact_point_pos - state.box_center_start
            ),
        )
        north_force, south_force = _pad_box_contact_force_norms(env)
        tool_z = torch.tensor(
            [[0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device
        )
        out = {}
        for arm_name, local_point, offset, contact_quat, force in (
            (
                "north_right_arm",
                local_points[0],
                state.north_contact_offset_b,
                state.north_contact_quat,
                north_force,
            ),
            (
                "south_right_arm",
                local_points[1],
                state.south_contact_offset_b,
                state.south_contact_quat,
                south_force,
            ),
        ):
            hand_rel_quat = math_utils.quat_mul(start_inv, contact_quat)
            hand_quat = math_utils.quat_mul(current_quat, hand_rel_quat)
            target_point = command_center + math_utils.quat_apply(current_quat, local_point)
            hand_pos = target_point - math_utils.quat_apply(hand_quat, offset)
            squeeze = min(0.035, max(0.0, (28.0 - force) * 0.0015))
            hand_pos += math_utils.quat_apply(hand_quat, tool_z) * squeeze
            out[arm_name] = (hand_pos, hand_quat)
        return out

    if (
        getattr(args_cli, "pad_mode", False)
        and state.pad_contact_face_axis == 1
        and phase == Phase.GRASP_FLIP
    ):
        # Opposing barcode-face pads create the local-X turning moment by
        # following different vertical arcs.  The generic measured-pose
        # follower caps pad/box lead at 18 degrees; in this layout that cap
        # stops the differential motion before the box can pass its quarter
        # turn.  Command the full, slow rigid arc from the post-lift physical
        # contact frames while retaining symmetric force feedback.
        turn_tau = _smootherstep01(state.phase_step / 900.0)
        scheduled_angle = state.planned_angle_rad * turn_tau
        box = env.scene[state.box_name]
        actual_delta = math_utils.quat_mul(
            box.data.root_quat_w, math_utils.quat_inv(state.box_quat_start)
        )
        actual_angle = _signed_quat_angle_about_axis(
            actual_delta[0], state.roll_axis_w_start[0]
        )
        # Never let the pad planes rotate far ahead of the measured parcel
        # face.  The former open-loop arc accumulated about nine degrees of
        # lead at 20 degrees and both broad contacts peeled off together.
        maximum_lead = math.radians(5.0)
        if state.planned_angle_rad >= 0.0:
            command_angle = min(scheduled_angle, actual_angle + maximum_lead)
            command_angle = max(0.0, command_angle)
        else:
            command_angle = max(scheduled_angle, actual_angle - maximum_lead)
            command_angle = min(0.0, command_angle)
        delta = _axis_angle_quat(
            env.device, state.roll_axis_w_start[0], command_angle
        )
        pivot = state.box_center_start.clone()
        pivot[:, 2] += 0.015 * turn_tau
        north_force, south_force = _pad_box_contact_force_norms(env)
        # The two pads need only enough normal load to carry this 0.12 kg box.
        # Chasing an 18 N mean drove a 35 mm inward correction once either
        # contact dipped, saturated the Cartesian IK, and peeled both pads off
        # around 30 degrees.  Regulate symmetrically from the weaker sensor so
        # the clamp stays centered without demanding an unreachable wrist pose.
        minimum_force = min(north_force, south_force)
        desired_squeeze = min(
            0.020, max(0.0, (15.0 - minimum_force) * 0.0015)
        )
        # Contact force can jump from zero to tens of newtons in one PhysX
        # frame.  Rate-limit the Cartesian correction so the two wrists do not
        # alternate between a 12 mm squeeze and no squeeze (the visible grasp
        # shake that preceded the drop).
        squeeze_step = 0.00015
        squeeze_delta = max(
            -squeeze_step,
            min(squeeze_step, desired_squeeze - state.pad_squeeze_m),
        )
        state.pad_squeeze_m += squeeze_delta
        shared_squeeze = state.pad_squeeze_m
        tool_z = torch.tensor(
            [[0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device
        )
        out = {}
        for arm_name, point, offset, contact_quat in (
            (
                "north_right_arm",
                state.north_contact_point_pos,
                state.north_contact_offset_b,
                state.north_contact_quat,
            ),
            (
                "south_right_arm",
                state.south_contact_point_pos,
                state.south_contact_offset_b,
                state.south_contact_quat,
            ),
        ):
            radius = point - state.box_center_start
            target_point = pivot + math_utils.quat_apply(delta, radius)
            hand_quat = math_utils.quat_mul(delta, contact_quat)
            hand_pos = target_point - math_utils.quat_apply(hand_quat, offset)
            hand_pos += (
                math_utils.quat_apply(hand_quat, tool_z) * shared_squeeze
            )
            out[arm_name] = (hand_pos, hand_quat)
        return out

    if phase in (Phase.GRASP_FLIP, Phase.GRASP_RELEASE):
        # Contact-only closed loop: use the measured rigid-body pose as the
        # current state and command only a small incremental rotation toward
        # the barcode-up goal.  The previous open-loop trajectory used the
        # pose at the end of GRASP_LIFT for every target.  Friction then moved
        # the box center while the hands kept chasing stale points, which
        # lifted the box and stalled the turn at a nonzero orientation error.
        box = env.scene[state.box_name]
        _, spec = _box_spec(box)
        current_center = _box_center_w(box, spec)
        current_quat = box.data.root_quat_w.clone()
        if phase == Phase.GRASP_RELEASE:
            if (
                getattr(args_cli, "pad_mode", False)
                and state.grasp_release_start_center is not None
                and state.grasp_release_center is not None
                and state.grasp_release_quat is not None
                and state.grasp_release_north_start_quat is not None
                and state.grasp_release_south_start_quat is not None
            ):
                # Keep the same box-relative pad frames throughout landing.
                # Freezing the world-frame wrist quaternions at flip success
                # let a few degrees of residual box settling incline both pads
                # away from their faces and unload the clamp.
                release_tau = _smootherstep01(state.phase_step / 360.0)
                command_center = torch.lerp(
                    state.grasp_release_start_center,
                    state.grasp_release_center,
                    release_tau,
                )
                # Compensate only for measured *vertical* IK lag near the end
                # of the descent.  This changes the end-effector target, not
                # the box pose: PhysX contact with the conveyor remains the
                # mechanism that stops and supports the parcel.  The value is
                # monotonic so acquiring belt contact cannot make the command
                # jump upward and unload the pads again.
                belt_top_z = 0.890 + args_cli.conveyor_z_offset
                bottom_z = float(
                    current_center[0, 2]
                    - _support_extent(spec, current_quat, 2)
                )
                landing_gate = _smootherstep01(
                    (state.phase_step - 120.0) / 180.0
                )
                measured_clearance = max(
                    0.0, bottom_z - (belt_top_z + 0.003)
                )
                requested_overtravel = min(
                    0.045, landing_gate * measured_clearance
                )
                state.grasp_release_overtravel_m = max(
                    state.grasp_release_overtravel_m,
                    requested_overtravel,
                )
                command_center[:, 2] -= state.grasp_release_overtravel_m
                box_start_inv = math_utils.quat_inv(start_quat)
                release_start_inv = math_utils.quat_inv(
                    state.grasp_release_quat
                )
                local_points = (
                    math_utils.quat_apply(
                        box_start_inv,
                        state.north_contact_point_pos - state.box_center_start,
                    ),
                    math_utils.quat_apply(
                        box_start_inv,
                        state.south_contact_point_pos - state.box_center_start,
                    ),
                )
                north_force, south_force = _tool_box_contact_force_norms(env)
                minimum_force = min(north_force, south_force)
                hold_final_down_attitude = (
                    state.grasp_two_stage_episode
                    and not state.grasp_intermediate_replan
                )
                if hold_final_down_attitude:
                    release_squeeze = min(
                        0.022,
                        max(0.008, (18.0 - minimum_force) * 0.0015),
                    )
                    landing_quat = state.grasp_release_quat
                elif (
                    state.grasp_intermediate_replan
                    and state.goal_box_quat is not None
                ):
                    # The first barcode-down turn approaches the side-plane
                    # tipping boundary in free space, then completes the last
                    # few degrees while descending.  The belt supplies a
                    # physical support edge and the pads continue to actuate
                    # the box; no simulator pose is written.  Starting this
                    # short supported-rocking segment slightly before 90 deg
                    # avoids holding an airborne static-friction plateau for
                    # thousands of extra frames.
                    release_turn_tau = _smootherstep01(
                        state.phase_step / 240.0
                    )
                    landing_quat = math_utils.quat_slerp(
                        state.grasp_release_quat[0],
                        state.goal_box_quat[0],
                        release_turn_tau,
                    ).unsqueeze(0)
                    release_squeeze = min(
                        0.014,
                        max(0.004, (12.0 - minimum_force) * 0.0010),
                    )
                else:
                    release_squeeze = min(
                        0.012, max(0.003, (10.0 - minimum_force) * 0.0010)
                    )
                    landing_quat = current_quat
                tool_z = torch.tensor(
                    [[0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device
                )
                out = {}
                for arm_name, local_point, offset, release_hand_quat in (
                    (
                        "north_right_arm",
                        local_points[0],
                        state.north_contact_offset_b,
                        state.grasp_release_north_start_quat,
                    ),
                    (
                        "south_right_arm",
                        local_points[1],
                        state.south_contact_offset_b,
                        state.grasp_release_south_start_quat,
                    ),
                ):
                    hand_rel_release = math_utils.quat_mul(
                        release_start_inv, release_hand_quat
                    )
                    # Intermediate/ordinary landings may follow measured
                    # settling.  The final barcode-down landing instead holds
                    # the physically reached barcode-up attitude; following
                    # current_quat here made both wrists accompany a fall back
                    # to the side even with normal preload present.
                    hand_quat = math_utils.quat_mul(
                        landing_quat, hand_rel_release
                    )
                    target_point = command_center + math_utils.quat_apply(
                        landing_quat, local_point
                    )
                    hand_pos = target_point - math_utils.quat_apply(
                        hand_quat, offset
                    )
                    hand_pos += (
                        math_utils.quat_apply(hand_quat, tool_z)
                        * release_squeeze
                    )
                    out[arm_name] = (hand_pos, hand_quat)
                return out
            # Preserve the measured residual tilt while lowering.  The lowest
            # support edge then reaches the belt first and PhysX can settle
            # the box naturally; forcing the exact goal quaternion in the air
            # makes the fingers pull it upright and release it from a height.
            # Use the actual hand frames captured at release start.  Rebuilding
            # them from stale box-local contact points can introduce a large
            # x/y jump (especially after frictional translation during flip),
            # so the arms should descend vertically in place.
            if (
                state.grasp_release_north_start_pos is not None
                and state.grasp_release_south_start_pos is not None
                and state.grasp_release_north_start_quat is not None
                and state.grasp_release_south_start_quat is not None
            ):
                # Lower the physically clamped parcel through the *full*
                # measured distance to its tilted support pose.  The former
                # trajectory subtracted a 55 mm preliminary raise from the
                # final drop, leaving the pads that far above the conveyor and
                # making the parcel free-fall for the last part of landing.
                release_tau = _smootherstep01(state.phase_step / 360.0)
                drop = torch.tensor(
                    [[0.0, 0.0, state.grasp_release_drop_m * release_tau]],
                    dtype=torch.float32,
                    device=env.device,
                )
                north_force, south_force = _tool_box_contact_force_norms(env)
                minimum_force = min(north_force, south_force)
                # A symmetric normal preload carries the 0.12 kg parcel during
                # descent without forcing either pad through the box.  The
                # ordinary one-turn path needs only a light hold.  The final
                # barcode-down descent is almost 9 cm and previously unloaded
                # to about 2 N, losing a 0.954 barcode-up attitude before belt
                # contact, so that path targets a still-compliant 12 N hold.
                if getattr(args_cli, "pad_mode", False):
                    if (
                        state.grasp_two_stage_episode
                        and not state.grasp_intermediate_replan
                    ):
                        release_squeeze = min(
                            0.012,
                            max(0.004, (12.0 - minimum_force) * 0.0010),
                        )
                    else:
                        release_squeeze = min(
                            0.006,
                            max(0.002, (8.0 - minimum_force) * 0.0008),
                        )
                else:
                    release_squeeze = 0.0
                tool_z = torch.tensor(
                    [[0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device
                )
                return {
                    "north_right_arm": (
                        state.grasp_release_north_start_pos
                        - drop
                        + math_utils.quat_apply(
                            state.grasp_release_north_start_quat, tool_z
                        )
                        * release_squeeze,
                        state.grasp_release_north_start_quat,
                    ),
                    "south_right_arm": (
                        state.grasp_release_south_start_pos
                        - drop
                        + math_utils.quat_apply(
                            state.grasp_release_south_start_quat, tool_z
                        )
                        * release_squeeze,
                        state.grasp_release_south_start_quat,
                    ),
                }
            target_quat = (
                state.grasp_release_quat.clone()
                if state.grasp_release_quat is not None
                else current_quat.clone()
            )
        else:
            # Accumulate a small lead toward the goal.  A purely measured
            # ``current + 4 deg`` target is reached by the wrists every frame
            # while the box remains still, so the contact pair sees almost no
            # tangential displacement and cannot generate a turning torque.
            if state.grasp_flip_command_quat is None:
                state.grasp_flip_command_quat = current_quat.clone()
            command_quat = state.grasp_flip_command_quat.clone()
            command_to_current = math_utils.quat_mul(
                command_quat, math_utils.quat_inv(current_quat)
            )
            if float(command_to_current[0, 0]) < 0.0:
                command_to_current = -command_to_current
            lead_angle = 2.0 * math.acos(
                max(-1.0, min(1.0, float(command_to_current[0, 0].item())))
            )
            command_goal_quat = goal_quat
            if getattr(args_cli, "pad_mode", False):
                # The broad pads can reach their nominal 90-degree wrist roll
                # while the parcel trails by static/dynamic friction slip.  A
                # modest command-only overtravel preserves turning torque; the
                # state machine still evaluates success against the exact
                # barcode-up goal and stops as soon as the parcel reaches it.
                # The finite torsional contact patch now transfers wrist roll
                # efficiently, so only a small terminal overtravel is needed.
                # The previous 25-degree value intentionally tolerated pad/box
                # slip and could unload one pad near the end of the turn.
                # Side-visible demonstrations keep the verified fixed 12-degree
                # command lead.  Barcode-down needs two physical quarter turns:
                # the first is marked intermediate_replan and the second has
                # manipulation_attempts >= 2.  Only those plans may gradually
                # extend the wrist target after the *measured box* has stopped
                # improving.  This is feedback control, not a relaxed success
                # threshold or a scripted box-pose write.
                overtravel = math.copysign(
                    math.radians(state.grasp_flip_overtravel_deg),
                    state.planned_angle_rad,
                )
                command_goal_quat = math_utils.quat_mul(
                    _axis_angle_quat(
                        env.device, state.roll_axis_w_start[0], overtravel
                    ),
                    goal_quat,
                )
            error_delta = math_utils.quat_mul(
                command_goal_quat, math_utils.quat_inv(command_quat)
            )
            if float(error_delta[0, 0]) < 0.0:
                error_delta = -error_delta
            error_angle = 2.0 * math.acos(
                max(-1.0, min(1.0, float(error_delta[0, 0].item())))
            )
            # Hold the command if the box is already lagging too far; this
            # limits the tangential impulse while still maintaining a useful
            # friction lead when the box is static.
            # Pad centers are projected back onto the measured face planes
            # below.  Keep a moderate wrist torque lead; 30 degrees completed
            # quickly but could unload both pads during the middle of the turn.
            lead_limit_deg = 15.0 if getattr(args_cli, "pad_mode", False) else 10.0
            pad_contacts_ready = True
            pad_contact_speed_scale = 1.0
            measured_goal_error = error_angle
            if getattr(args_cli, "pad_mode", False):
                measured_goal_delta = math_utils.quat_mul(
                    goal_quat, math_utils.quat_inv(current_quat)
                )
                if float(measured_goal_delta[0, 0]) < 0.0:
                    measured_goal_delta = -measured_goal_delta
                measured_goal_error = 2.0 * math.acos(
                    max(
                        -1.0,
                        min(1.0, float(measured_goal_delta[0, 0].item())),
                    )
                )
                # The end-effector command below is a pure in-plane twist.  A
                # 15-degree lead is sufficient with the full physical contact
                # patch while visibly reducing relative pad/box rotation.
                early_north_force, early_south_force = (
                    _tool_box_contact_force_norms(env)
                )
                minimum_early_force = min(early_north_force, early_south_force)
                pad_contacts_ready = (
                    minimum_early_force >= PAD_ROLL_CONTACT_MIN_FORCE_N
                )
                # ``stall_steps`` alone is not a reliable clock for the first
                # barcode-down quarter turn.  Tiny (>=0.2 deg) intermittent
                # improvements reset that counter even when the box is still
                # trapped on the same static-friction plateau.  For that
                # intermediate turn only, also use total phase age while both
                # *measured* pad contacts remain loaded.  This does not move or
                # rotate the box directly; it merely permits a gradually
                # larger wrist lead after a long, physically stalled clamp.
                down_final_recovery = (
                    state.grasp_two_stage_episode
                    and not state.grasp_intermediate_replan
                )
                intermediate_recovery_age = (
                    max(0, state.phase_step - 700)
                    if state.grasp_intermediate_replan
                    else (
                        max(0, state.phase_step - 500)
                        if down_final_recovery
                        else 0
                    )
                )
                recovery_age = max(
                    max(0, state.grasp_flip_stall_steps - 120),
                    intermediate_recovery_age,
                )
                recovery_lead_update = (
                    recovery_age > 0
                    and minimum_early_force >= PAD_ROLL_CONTACT_MIN_FORCE_N
                )
                if recovery_lead_update:
                    # Both pads are still physically loaded, but the generic
                    # weak-contact branch below would cap the wrist/box lead
                    # at 12 degrees forever.  Recover only enough twist to
                    # overcome that static torsional plateau.  The historical
                    # 30-degree command completed the turn but could unload a
                    # pad; here it is enabled only while both measured contacts
                    # remain above the same measured-contact threshold used by
                    # ``pad_contacts_ready`` and drops back immediately
                    # otherwise. A fixed 4 N threshold also stopped a stable
                    # 3.0--3.3 N second clamp indefinitely.
                    recovery_lead_cap_deg = (
                        60.0
                        if state.grasp_intermediate_replan
                        else (50.0 if down_final_recovery else 30.0)
                    )
                    recovery_lead_deg = min(
                        recovery_lead_cap_deg,
                        15.0 + 0.025 * recovery_age,
                    )
                    state.grasp_flip_recovery_lead_deg = max(
                        state.grasp_flip_recovery_lead_deg,
                        recovery_lead_deg,
                    )
                recovery_lead_active = (
                    state.grasp_flip_recovery_lead_deg > 15.0
                    and minimum_early_force >= PAD_ROLL_CONTACT_MIN_FORCE_N
                )
                if recovery_lead_active:
                    # Keep an already proven loaded lead through small measured
                    # improvements.  Resetting to 12 degrees after every 0.2
                    # degree gain produced a saw-tooth command that never
                    # crossed the static-friction plateau.
                    lead_limit_deg = max(
                        lead_limit_deg,
                        state.grasp_flip_recovery_lead_deg,
                    )
                    pad_contact_speed_scale = max(
                        0.60,
                        min(
                            1.0,
                            (
                                minimum_early_force
                                - PAD_ROLL_CONTACT_MIN_FORCE_N
                            )
                            / 3.0,
                        ),
                    )
                elif minimum_early_force < 7.0:
                    # Back off before a weak contact becomes a visible gap.
                    # The symmetric squeeze below remains active while roll
                    # advance is slowed or held.
                    lead_limit_deg = min(lead_limit_deg, 12.0)
                    pad_contact_speed_scale = max(
                        0.20,
                        (
                            minimum_early_force
                            - PAD_ROLL_CONTACT_MIN_FORCE_N
                        )
                        / 3.0,
                    )
                if not pad_contacts_ready:
                    # Hold the accumulated wrist command for this frame.  The
                    # face projection and squeeze controller below can then
                    # close the gap before any additional roll is requested.
                    lead_limit_deg = min(lead_limit_deg, 6.0)
                state.grasp_flip_lead_limit_deg = lead_limit_deg
            if getattr(args_cli, "pad_mode", False):
                # Ramp wrist-roll speed up from rest.  Do not stretch the
                # loaded rotation with a long goal-side taper: the physical
                # pads need to finish the turn before compliant contact can
                # creep.  The feedback lead limiter still bounds box slip.
                start_ramp = _smootherstep01(state.phase_step / 60.0)
                goal_scale = max(
                    0.45,
                    min(1.0, measured_goal_error / math.radians(12.0)),
                )
                step_deg = (
                    1.2
                    * max(0.10, start_ramp)
                    * goal_scale
                    * pad_contact_speed_scale
                )
            else:
                step_deg = 0.8
            if (
                pad_contacts_ready
                and lead_angle < math.radians(lead_limit_deg)
                and error_angle > 1.0e-5
            ):
                identity = torch.tensor(
                    [1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=env.device
                )
                command_delta = math_utils.quat_slerp(
                    identity,
                    error_delta[0],
                    min(1.0, math.radians(step_deg) / error_angle),
                ).unsqueeze(0)
                command_quat = math_utils.quat_mul(command_delta, command_quat)
                state.grasp_flip_command_quat = command_quat.clone()
            target_quat = command_quat
        start_inv = math_utils.quat_inv(start_quat)
        local_points = (
            math_utils.quat_apply(start_inv, state.north_contact_point_pos - state.box_center_start),
            math_utils.quat_apply(start_inv, state.south_contact_point_pos - state.box_center_start),
        )
        if phase == Phase.GRASP_FLIP or state.grasp_release_center is None:
            command_center = current_center.clone()
            if phase == Phase.GRASP_FLIP and state.grasp_lift_center is not None:
                # Keep the box physically clear of the belt while the
                # incremental rotation starts.  This is a normal Cartesian
                # lift target for both wrists, not a box pose/velocity write.
                # Keep the horizontal pivot at the measured lift center
                # instead of chasing frictional translation every frame.  If
                # the pivot follows the drifting COM, both arms translate the
                # box toward the rail and the SouthRight forearm can collapse
                # onto the blue side rail.
                if getattr(args_cli, "pad_mode", False):
                    # Follow measured horizontal drift only inside a bounded
                    # 25 mm window.  Keeping X/Y completely fixed lets a
                    # physically translated face move out from under its pad;
                    # following it without a bound can pull an arm into a rail
                    # or let one loaded pad keep pushing a lost-contact trial
                    # down the conveyor axis indefinitely.
                    horizontal_delta = torch.clamp(
                        current_center[:, :2] - state.box_center_start[:, :2],
                        min=-0.025,
                        max=0.025,
                    )
                    command_center[:, :2] = (
                        state.box_center_start[:, :2] + horizontal_delta
                    )
                    # Hold the post-lift support height.  Feeding an incidental
                    # upward displacement back through max(current_z, target_z)
                    # ratcheted the parcel ever higher (observed COM >1.07 m),
                    # making a later contact loss turn into a large drop.
                    command_center[:, 2] = state.grasp_lift_center[:, 2]
                else:
                    command_center[:, :2] = state.box_center_start[:, :2]
                    command_center[:, 2] = torch.maximum(
                        command_center[:, 2], state.grasp_lift_center[:, 2]
                    )
        else:
            release_start = (
                state.grasp_release_start_center
                if state.grasp_release_start_center is not None
                else current_center
            )
            release_tau = min(1.0, state.phase_step / 100.0)
            command_center = torch.lerp(release_start, state.grasp_release_center, release_tau)
        if getattr(args_cli, "pad_mode", False) and phase == Phase.GRASP_FLIP:
            # Latch each pad center to the same measured box-local face point.
            # Moving the center tangentially, even with a 12 mm cap, eventually
            # walked a plate onto a corner.  Rotation is generated only by the
            # in-plane wrist twist constructed below.
            measured_face_points = tuple(
                command_center + math_utils.quat_apply(current_quat, local_point)
                for local_point in local_points
            )
            down_final_recovery = (
                state.grasp_two_stage_episode
                and not state.grasp_intermediate_replan
            )
            intermediate_recovery_age = (
                max(0, state.phase_step - 700)
                if state.grasp_intermediate_replan
                else (
                    max(0, state.phase_step - 500)
                    if down_final_recovery
                    else 0
                )
            )
            recovery_age = max(
                max(0, state.grasp_flip_stall_steps - 120),
                intermediate_recovery_age,
            )
            if recovery_age > 0:
                # Pure in-plane pad twist is sufficient for the ordinary
                # one-turn task, but after the first barcode-down landing the
                # new clamp can retain bilateral normal force while torsional
                # friction alone stalls around 45 degrees.  Add a small,
                # symmetric tangential Cartesian lead toward the accumulated
                # rigid-body command. It ramps from 1.5 to at most 10 mm and is
                # recomputed from the measured face points every frame, so it
                # cannot walk a pad indefinitely toward a convex corner.
                rigid_command_points = tuple(
                    command_center + math_utils.quat_apply(target_quat, local_point)
                    for local_point in local_points
                )
                # The intermediate barcode-down turn may need slightly more
                # travel because it starts from the opposite stable face.  It
                # is still bounded (32 mm), symmetric, and recomputed from the
                # measured face points on every frame.
                assist_cap_m = (
                    0.032
                    if state.grasp_intermediate_replan
                    else (0.024 if down_final_recovery else 0.010)
                )
                assist_limit_m = min(
                    assist_cap_m,
                    0.0015 + 0.00002 * recovery_age,
                )
                assisted_points = []
                for measured_point, rigid_point in zip(
                    measured_face_points, rigid_command_points
                ):
                    assist = rigid_point - measured_point
                    assist_norm = torch.linalg.vector_norm(
                        assist, dim=1, keepdim=True
                    ).clamp_min(1.0e-8)
                    assist = assist * torch.clamp(
                        assist_limit_m / assist_norm, max=1.0
                    )
                    assisted_points.append(measured_point + assist)
                target_points = tuple(assisted_points)
            else:
                target_points = measured_face_points
            # Build a *pure twist* around the measured local-X face normal.
            # Applying target_quat directly also contains small swing errors
            # from box yaw/tilt; those errors incline the pad plane relative to
            # the real face.  A twist preserves the measured pad normal and
            # therefore keeps the whole rectangular contact patch flush.
            measured_roll_axis = math_utils.matrix_from_quat(current_quat)[0, :, 0]
            measured_roll_axis /= torch.linalg.vector_norm(
                measured_roll_axis
            ).clamp_min(1.0e-8)
            if float(torch.dot(measured_roll_axis, state.roll_axis_w_start[0])) < 0.0:
                measured_roll_axis = -measured_roll_axis
            command_from_measured = math_utils.quat_mul(
                target_quat, math_utils.quat_inv(current_quat)
            )
            pad_twist_angle = _signed_quat_angle_about_axis(
                command_from_measured[0], measured_roll_axis
            )
            pad_twist_cap_deg = (
                (
                    60.0
                    if state.grasp_intermediate_replan
                    else (50.0 if down_final_recovery else 30.0)
                )
                if state.grasp_flip_recovery_lead_deg > 22.0
                and min(
                    _tool_box_contact_force_norms(env)
                ) >= PAD_ROLL_CONTACT_MIN_FORCE_N
                else 22.0
            )
            pad_twist_angle = max(
                -math.radians(pad_twist_cap_deg),
                min(math.radians(pad_twist_cap_deg), pad_twist_angle),
            )
            pad_twist_delta = _axis_angle_quat(
                env.device, measured_roll_axis, pad_twist_angle
            )
        else:
            pad_twist_delta = None
            target_points = tuple(
                command_center + math_utils.quat_apply(target_quat, local_point)
                for local_point in local_points
            )
        north_force, south_force = _tool_box_contact_force_norms(env)
        mean_force = 0.5 * (north_force + south_force)
        # Maintain a moderate symmetric preload while turning.  Using the
        # measured mean keeps one arm from over-driving the box when the
        # opposite contact briefly unloads.
        if getattr(args_cli, "pad_mode", False):
            # The stem-mounted plates need a little more normal load than the stock
            # fingers during wrist roll.  Mean-force feedback provides the
            # normal preload, while a small weak-side term prevents one plate
            # from unloading unnoticed when the opposite plate still reports
            # a large force.  Both wrists receive the same correction, so the
            # extra grip cannot create an artificial one-sided yaw impulse.
            minimum_force = min(north_force, south_force)
            mean_squeeze = max(0.0, (27.0 - mean_force) * 0.00125)
            weak_side_squeeze = max(0.0, (11.0 - minimum_force) * 0.0011)
            desired_squeeze = min(0.038, mean_squeeze + weak_side_squeeze)
            # Preserve preload between noisy PhysX force samples.  Recomputing
            # the full correction independently each frame made the target
            # alternate between deep squeeze and zero, which looked like the
            # parcel sliding between the pads.  This bounded integrator changes
            # normal compression by at most 0.35 mm per control step.
            squeeze_delta = max(
                -0.00035,
                min(0.00035, desired_squeeze - state.pad_squeeze_m),
            )
            state.pad_squeeze_m = min(
                0.038, max(0.004, state.pad_squeeze_m + squeeze_delta)
            )
            shared_squeeze = state.pad_squeeze_m
        else:
            shared_squeeze = min(0.014, max(0.0, (8.0 - mean_force) * 0.0015))
        tool_z = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
        out = {}
        for arm_name, target_point, offset, contact_quat in (
            (
                "north_right_arm",
                target_points[0],
                state.north_contact_offset_b,
                state.north_contact_quat,
            ),
            (
                "south_right_arm",
                target_points[1],
                state.south_contact_offset_b,
                state.south_contact_quat,
            ),
        ):
            hand_rel_quat = math_utils.quat_mul(start_inv, contact_quat)
            if pad_twist_delta is not None:
                measured_hand_quat = math_utils.quat_mul(
                    current_quat, hand_rel_quat
                )
                hand_quat = math_utils.quat_mul(
                    pad_twist_delta, measured_hand_quat
                )
            else:
                hand_quat = math_utils.quat_mul(target_quat, hand_rel_quat)
            hand_pos = target_point - math_utils.quat_apply(hand_quat, offset)
            # Regulate the real finger contact load while rotating.  If a
            # fingertip starts to unload, advance that wrist along its actual
            # inward tool axis by a few millimetres; if the load is healthy,
            # no additional preload is applied.  This prevents the lower arm
            # from losing contact without coupling either robot to the box.
            # Keep the force feedback compliant and symmetric.  The previous
            # 25 mm / 3 mm-per-newton correction was large enough to make the
            # two wrists alternately over-correct when PhysX contact forces
            # changed by one frame, which looked like a shaking grasp and
            # injected an unwanted yaw torque.  The stronger turning preload
            # remains bounded and symmetric so it does not chase sensor noise.
            # Use the mean force for both wrists so a one-frame sensor
            # imbalance cannot make one hand push harder and twist the box.
            hand_pos += math_utils.quat_apply(hand_quat, tool_z) * shared_squeeze
            out[arm_name] = (hand_pos, hand_quat)
        return out

    target_quat = math_utils.quat_slerp(start_quat[0], goal_quat[0], tau).unsqueeze(0)
    delta = math_utils.quat_mul(target_quat, math_utils.quat_inv(start_quat))
    north_force, south_force = _tool_box_contact_force_norms(env)
    mean_force = 0.5 * (north_force + south_force)
    # Do not drive the wrist through the convex corner while closing.  The
    # fingertip target is already 4 mm outside the edge; the old 10 mm
    # no-force preload made the north/right arm pass the edge and load a flat
    # face before the south arm had established contact.  Use only a tiny
    # contact assist here, then allow the stronger lift preload once bilateral
    # force is confirmed.
    if phase == Phase.GRASP_CLOSE:
        if getattr(args_cli, "pad_mode", False):
            # Establish a real bilateral pad preload before asking friction to
            # carry the box.  Seven millimetres remains compliant relative to
            # the opposing-pad spacing while establishing useful normal load.
            shared_squeeze = min(0.007, max(0.0, (10.0 - mean_force) * 0.0009))
        else:
            shared_squeeze = min(0.0015, max(0.0, (2.5 - mean_force) * 0.0006))
    elif getattr(args_cli, "pad_mode", False):
        shared_squeeze = min(0.024, max(0.0, (24.0 - mean_force) * 0.0013))
    else:
        shared_squeeze = min(0.010, max(0.0, (10.0 - mean_force) * 0.0010))
    tool_z = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
    out = {}
    for arm_name, point, offset, contact_quat in (
        (
            "north_right_arm",
            state.north_contact_point_pos,
            state.north_contact_offset_b,
            state.north_contact_quat,
        ),
        (
            "south_right_arm",
            state.south_contact_point_pos,
            state.south_contact_offset_b,
            state.south_contact_quat,
        ),
    ):
        if (
            phase == Phase.GRASP_CLOSE
            and state.align_position_ready
            and state.grasp_nominal_blend_allowed
        ):
            # The rail-safe frame gets the hand origin to the edge without
            # sweeping the forearm into the steel.  It is not, however,
            # guaranteed to put +Z exactly through the convex corner.  Blend
            # to the planned edge frame only after the position is settled;
            # this gives the two pads time to load instead of closing with a
            # tangential, near-zero-force orientation.
            nominal_quat = (
                state.north_pregrasp_quat
                if arm_name == "north_right_arm"
                else state.south_pregrasp_quat
            )
            if nominal_quat is not None:
                if float(torch.dot(contact_quat[0], nominal_quat[0])) < 0.0:
                    nominal_quat = -nominal_quat
                blend_tau = min(1.0, max(0.0, state.phase_step / 80.0))
                contact_quat = math_utils.quat_slerp(
                    contact_quat[0], nominal_quat[0], blend_tau
                ).unsqueeze(0)
        relative = point - state.box_center_start
        # During the in-air turn both grippers follow the same desired rigid
        # rotation around the measured box center.  Previously north led while
        # south only followed the measured pose; that asymmetric couple made
        # one edge slip away even though the other hand remained loaded.
        point_delta = delta
        # Keep the contact couple centered over the measured lift location.  If
        # the center itself is allowed to chase every frictional displacement,
        # both fingertips slowly translate the box out of the station while
        # they rotate it.
        point_center = center
        target_point = point_center + math_utils.quat_apply(point_delta, relative)
        hand_quat = math_utils.quat_mul(point_delta, contact_quat)
        hand_pos = target_point - math_utils.quat_apply(hand_quat, offset)
        hand_pos += math_utils.quat_apply(hand_quat, tool_z) * shared_squeeze
        out[arm_name] = (hand_pos, hand_quat)
    return out


def _phase_targets(env, state: FlipState, tuning: Tuning):
    if state.phase == Phase.APPROACH:
        north_quat = (
            state.north_rail_quat
            if args_cli.contact_tool in ("pusher", "grasp") and state.north_rail_quat is not None
            else state.north_pregrasp_quat
        )
        south_quat = (
            state.south_rail_quat
            if args_cli.contact_tool in ("pusher", "grasp") and state.south_rail_quat is not None
            else state.south_pregrasp_quat
        )
        return {
            "north_right_arm": (state.north_clear_pos, north_quat),
            "south_right_arm": (state.south_clear_pos, south_quat),
        }
    if state.phase == Phase.ALIGN:
        # Reach the point outside the box with the already-proven rail-safe
        # wrist frame first.  Rotating the stock hand toward the convex-edge
        # frame while it is still translating makes the north arm spend its
        # Cartesian motion correcting wrist roll and stop short of the edge.
        if (
            args_cli.contact_tool == "grasp"
            and not state.align_position_ready
        ):
            north_quat = (
                state.north_rail_quat
                if state.north_rail_quat is not None
                else state.north_contact_quat
            )
            south_quat = (
                state.south_rail_quat
                if state.south_rail_quat is not None
                else state.south_contact_quat
            )
        else:
            north_quat = state.north_contact_quat
            south_quat = state.south_contact_quat
        return {
            "north_right_arm": (state.north_pregrasp_pos, north_quat),
            "south_right_arm": (state.south_pregrasp_pos, south_quat),
        }
    if state.phase == Phase.CROSS_RAIL:
        north_quat = (
            state.north_rail_quat
            if args_cli.contact_tool in ("pusher", "grasp") and state.north_rail_quat is not None
            else state.north_pregrasp_quat
        )
        south_quat = (
            state.south_rail_quat
            if args_cli.contact_tool in ("pusher", "grasp") and state.south_rail_quat is not None
            else state.south_pregrasp_quat
        )
        return {
            "north_right_arm": (state.north_inside_high_pos, north_quat),
            "south_right_arm": (state.south_inside_high_pos, south_quat),
        }
    if state.phase == Phase.DESCEND:
        if getattr(args_cli, "pad_mode", False):
            # Once CROSS_RAIL has put both tools safely above and inside the
            # steel, use one continuous Cartesian curve to the low pre-contact
            # pose.  In the direct legacy-style route, wrist orientation leads
            # translation and finishes in the upper half of this same curve.
            # This avoids the cardinal-yaw DLS singularity without rotating the
            # box, retracting, or performing a second approach.
            approach_steps = int(args_cli.pad_approach_steps)
            if (
                state.communication_teacher_enabled
                and not state.yaw_top_down
                and not state.communication_memory.both_ready
            ):
                if not state.communication_approach_steps_by_agent:
                    path_lengths = {
                        agent: float(
                            torch.linalg.vector_norm(
                                getattr(state, f"{agent}_descent_pos")
                                - getattr(state, f"{agent}_inside_high_pos")
                            ).item()
                        )
                        for agent in ("north", "south")
                    }
                    longest = max(path_lengths.values())
                    state.communication_approach_steps_by_agent = {
                        agent: max(
                            80,
                            int(round(approach_steps * length / max(longest, 1.0e-6))),
                        )
                        for agent, length in path_lengths.items()
                    }
                    print(
                        "[flip-communication] natural equal-speed approach: "
                        + ", ".join(
                            f"{agent}=path {path_lengths[agent]:.3f} m/"
                            f"{state.communication_approach_steps_by_agent[agent]} steps"
                            for agent in ("north", "south")
                        ),
                        flush=True,
                    )
                taus = {
                    agent: _smootherstep01(
                        min(
                            1.0,
                            state.phase_step
                            / state.communication_approach_steps_by_agent[agent],
                        )
                    )
                    for agent in ("north", "south")
                }
                quat_taus = taus
                if args_cli.direct_l_face_clamp:
                    quat_taus = {
                        agent: _smootherstep01(
                            min(
                                1.0,
                                state.phase_step
                                / max(
                                    60,
                                    int(
                                        round(
                                            0.45
                                            * state.communication_approach_steps_by_agent[
                                                agent
                                            ]
                                        )
                                    ),
                                ),
                            )
                        )
                        for agent in ("north", "south")
                    }
                north_pos = torch.lerp(
                    state.north_inside_high_pos, state.north_descent_pos, taus["north"]
                )
                south_pos = torch.lerp(
                    state.south_inside_high_pos, state.south_descent_pos, taus["south"]
                )
                north_quat = math_utils.quat_slerp(
                    state.north_rail_quat[0],
                    state.north_pregrasp_quat[0],
                    quat_taus["north"],
                ).unsqueeze(0)
                south_quat = math_utils.quat_slerp(
                    state.south_rail_quat[0],
                    state.south_pregrasp_quat[0],
                    quat_taus["south"],
                ).unsqueeze(0)
                return {
                    "north_right_arm": (north_pos, north_quat),
                    "south_right_arm": (south_pos, south_quat),
                }
            if state.phase_step < approach_steps:
                tau = _smootherstep01(state.phase_step / approach_steps)
                quat_tau = tau
                if args_cli.direct_l_face_clamp:
                    quat_tau = _smootherstep01(
                        min(1.0, state.phase_step / max(60, int(round(0.45 * approach_steps))))
                    )
                return {
                    "north_right_arm": (
                        torch.lerp(state.north_inside_high_pos, state.north_descent_pos, tau),
                        math_utils.quat_slerp(
                            state.north_rail_quat[0], state.north_pregrasp_quat[0], quat_tau
                        ).unsqueeze(0),
                    ),
                    "south_right_arm": (
                        torch.lerp(state.south_inside_high_pos, state.south_descent_pos, tau),
                        math_utils.quat_slerp(
                            state.south_rail_quat[0], state.south_pregrasp_quat[0], quat_tau
                        ).unsqueeze(0),
                    ),
                }
            return {
                "north_right_arm": (state.north_descent_pos, state.north_pregrasp_quat),
                "south_right_arm": (state.south_descent_pos, state.south_pregrasp_quat),
            }
        if args_cli.contact_tool == "grasp":
            # Bring both wrists to the final x/y contact region while still
            # above the steel rail, then descend vertically.  Dropping a
            # diagonal wrist trajectory from the outer waypoint makes the
            # forearm/palm catch the blue rail even when the fingertip target
            # itself is inside the belt.
            clear_z = tuning.rail_top_z_m + args_cli.conveyor_z_offset + max(
                tuning.rail_vertical_clearance_m, 0.32
            )
            north_high = state.north_descent_pos.clone()
            south_high = state.south_descent_pos.clone()
            north_high[:, 2] = clear_z
            south_high[:, 2] = clear_z
            high_tau = min(1.0, state.phase_step / 180.0)
            north_pos = torch.lerp(state.north_inside_high_pos, north_high, high_tau)
            south_pos = torch.lerp(state.south_inside_high_pos, south_high, high_tau)
            if state.phase_step < 180:
                return {
                    "north_right_arm": (north_pos, state.north_pregrasp_quat),
                    "south_right_arm": (south_pos, state.south_pregrasp_quat),
                }
            return {
                "north_right_arm": (state.north_descent_pos, state.north_pregrasp_quat),
                "south_right_arm": (state.south_descent_pos, state.south_pregrasp_quat),
            }
        return {
            "north_right_arm": (state.north_descent_pos, state.north_pregrasp_quat),
            "south_right_arm": (state.south_descent_pos, state.south_pregrasp_quat),
        }
    if state.phase == Phase.CONTACT:
        if state.manipulation_kind == "roll_x":
            # Feed the low and opposite high-side fingertips together so their
            # horizontal normal forces self-center the cube.
            north_contact = state.north_contact_pos
            south_contact = state.south_contact_pos
            contact_feed_steps = 180
            contact_tau = min(1.0, state.phase_step / contact_feed_steps)
            north_pos = torch.lerp(state.north_pregrasp_pos, north_contact, contact_tau)
            south_pos = torch.lerp(state.south_pregrasp_pos, south_contact, contact_tau)
            return {
                "north_right_arm": (north_pos, state.north_contact_quat),
                "south_right_arm": (south_pos, state.south_contact_quat),
            }
        if state.manipulation_kind == "yaw":
            if state.yaw_top_down:
                # 상면 위 55 mm pre-contact pose에서 두 pad를 동시에 수직으로
                # 내린다. 한 pad만 먼저 비스듬히 닿아 box를 밀지 않도록 같은
                # smootherstep을 공유한다.
                feed_tau = _smootherstep01(min(1.0, state.phase_step / 100.0))
                return {
                    "north_right_arm": (
                        torch.lerp(
                            state.north_pregrasp_pos,
                            state.north_contact_pos,
                            feed_tau,
                        ),
                        state.north_contact_quat,
                    ),
                    "south_right_arm": (
                        torch.lerp(
                            state.south_pregrasp_pos,
                            state.south_contact_pos,
                            feed_tau,
                        ),
                        state.south_contact_quat,
                    ),
                }
            # Side-contact yaw legacy path.
            feed_tau = min(1.0, state.phase_step / 80.0)
            tool_z = torch.tensor(
                [[0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device
            )
            north_inward = math_utils.quat_apply(state.north_contact_quat, tool_z)
            south_inward = math_utils.quat_apply(state.south_contact_quat, tool_z)
            feed = tuning.yaw_fingertip_feed_m * feed_tau
            return {
                "north_right_arm": (
                    state.north_contact_pos + feed * north_inward,
                    state.north_contact_quat,
                ),
                "south_right_arm": (
                    state.south_contact_pos + feed * south_inward,
                    state.south_contact_quat,
                ),
            }
        return {
            "north_right_arm": (state.north_contact_pos, state.north_contact_quat),
            "south_right_arm": (state.south_contact_pos, state.south_contact_quat),
        }
    if state.phase == Phase.GRASP_RELEASE_ESCAPE:
        return {
            "north_right_arm": (state.north_retreat_pos, state.north_retreat_quat),
            "south_right_arm": (state.south_retreat_pos, state.south_retreat_quat),
        }
    if state.phase in (
        Phase.GRASP_CLOSE,
        Phase.GRASP_ALIGN,
        Phase.GRASP_LIFT,
        Phase.GRASP_FLIP,
        Phase.GRASP_RELEASE,
    ):
        return _grasp_phase_targets(env, state, state.phase)
    if state.phase == Phase.LIFT:
        squeeze_tau = min(1.0, state.phase_step / max(1, tuning.pinch_squeeze_steps))
        lift_tau = min(
            1.0,
            max(0.0, state.phase_step - tuning.pinch_squeeze_steps)
            / max(1, tuning.pinch_lift_steps),
        )
        tool_z = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
        north_squeeze = math_utils.quat_apply(state.north_contact_quat, tool_z) * tuning.pinch_depth_m
        south_squeeze = math_utils.quat_apply(state.south_contact_quat, tool_z) * tuning.pinch_depth_m
        lift = torch.tensor([[0.0, 0.0, tuning.pinch_lift_m]], dtype=torch.float32, device=env.device)
        return {
            "north_right_arm": (
                state.north_contact_pos + north_squeeze * squeeze_tau + lift * lift_tau,
                state.north_contact_quat,
            ),
            "south_right_arm": (
                state.south_contact_pos + south_squeeze * squeeze_tau + lift * lift_tau,
                state.south_contact_quat,
            ),
        }
    if state.phase in (Phase.YAW_PUSH, Phase.ROLL_PUSH):
        tau = min(1.0, state.phase_step / max(1, state.push_steps))
        if state.phase == Phase.YAW_PUSH and state.yaw_top_down:
            box = env.scene[state.box_name]
            _, spec = _box_spec(box)
            current_center = _box_center_w(box, spec).clone()
            actual_delta = math_utils.quat_mul(
                box.data.root_quat_w, math_utils.quat_inv(state.box_quat_start)
            )
            world_z = torch.tensor((0.0, 0.0, 1.0), device=env.device)
            actual_yaw = _signed_quat_angle_about_axis(actual_delta[0], world_z)

            # Pad가 box보다 너무 앞서가면 상면에서 미끄러져 접촉을 잃는다.
            # 명령은 시간 schedule과 실제 yaw+유한 lead 중 작은 쪽만
            # 허용한다. 8° lead는 두 넓은 pad의 정지 마찰을 넘기기 전에
            # torque가 상쇄되어 45° 사전 정렬이 약 15°에 멈췄다. 18°는
            # pad가 box를 과도하게 앞서가지 않으면서 정지 마찰을 넘는
            # 충분한 회전 torque를 제공한다.
            preload_steps = 35
            scheduled_magnitude = math.radians(0.35) * max(
                0, state.phase_step - preload_steps
            )
            lead_limit = math.radians(18.0)
            if state.planned_angle_rad > 0.0:
                scheduled_angle = min(state.planned_angle_rad, scheduled_magnitude)
                command_angle = min(scheduled_angle, actual_yaw + lead_limit)
                command_angle = max(0.0, command_angle)
            else:
                scheduled_angle = max(state.planned_angle_rad, -scheduled_magnitude)
                command_angle = max(scheduled_angle, actual_yaw - lead_limit)
                command_angle = min(0.0, command_angle)
            state.yaw_command_angle_rad = command_angle
            command_delta = _axis_angle_quat(
                env.device, (0.0, 0.0, 1.0), command_angle
            )

            # X/Y는 측정된 box translation을 따라가되 두 contact 반경은 시작
            # 상태에서 같은 yaw만큼 회전시켜 합력이 상쇄되는 force couple을 유지한다.
            north_radius = state.north_contact_point_pos - state.box_center_start
            south_radius = state.south_contact_point_pos - state.box_center_start
            north_point = current_center + math_utils.quat_apply(
                command_delta, north_radius
            )
            south_point = current_center + math_utils.quat_apply(
                command_delta, south_radius
            )
            top_z = float(current_center[0, 2]) + _support_extent(
                spec, box.data.root_quat_w, 2
            )
            north_point[:, 2] = top_z - 0.003
            south_point[:, 2] = top_z - 0.003
            # 접촉점 원호와 함께 pad frame도 world-Z 둘레로 회전시킨다. 넓은
            # 75x50 mm pad의 유한 torsional-friction patch가 이 wrist twist를
            # 실제 box yaw torque로 전달한다.
            north_quat = math_utils.quat_mul(
                command_delta, state.north_contact_quat
            )
            south_quat = math_utils.quat_mul(
                command_delta, state.south_contact_quat
            )
            north_pos = north_point - math_utils.quat_apply(
                north_quat, state.north_contact_offset_b
            )
            south_pos = south_point - math_utils.quat_apply(
                south_quat, state.south_contact_offset_b
            )

            # 두 pad 중 약한 쪽도 정상력을 회복하도록 동일한 수직 correction을
            # 적용한다. 대칭 correction이므로 추가 yaw/translation 편향은 없다.
            north_force, south_force = _pad_box_contact_force_norms(env)
            minimum_force = min(north_force, south_force)
            normal_correction = max(
                -0.002, min(0.004, (6.0 - minimum_force) * 0.00045)
            )
            north_pos += math_utils.quat_apply(
                north_quat,
                torch.tensor(
                    [[0.0, 0.0, normal_correction]],
                    dtype=torch.float32,
                    device=env.device,
                ),
            )
            south_pos += math_utils.quat_apply(
                south_quat,
                torch.tensor(
                    [[0.0, 0.0, normal_correction]],
                    dtype=torch.float32,
                    device=env.device,
                ),
            )
        elif state.phase == Phase.ROLL_PUSH and state.roll_pivot_pos is not None:
            box = env.scene[state.box_name]
            _, spec = _box_spec(box)
            current_center = _box_center_w(box, spec)
            actual_delta = math_utils.quat_mul(
                box.data.root_quat_w, math_utils.quat_inv(state.box_quat_start)
            )
            actual_roll = _signed_quat_angle_about_axis(
                actual_delta[0], state.roll_axis_w_start[0]
            )
            north_force, south_force = _finger_box_contact_force_norms(env)
            minimum_force = min(north_force, south_force)
            if args_cli.contact_tool == "pusher":
                # The current task sensors are attached to the stock finger
                # links.  A kinematic pusher is therefore gated geometrically
                # and does not receive a finger-force squeeze correction.
                minimum_force = tuning.roll_contact_force_target_n

            # After a short symmetric preload, advance the diagonal lift/press
            # arc gradually.  Bound it relative to the measured cube attitude so
            # the finger contacts keep applying torque without running away.
            preload_steps = 45
            scheduled_magnitude = math.radians(tuning.roll_arc_max_step_deg) * max(
                0, state.phase_step - preload_steps
            )
            maximum_lead = math.radians(tuning.roll_tracking_lead_deg)
            if state.roll_drive_angle_rad > 0.0:
                scheduled_angle = min(state.roll_drive_angle_rad, scheduled_magnitude)
                command_angle = min(scheduled_angle, actual_roll + maximum_lead)
                command_angle = max(0.0, command_angle)
            else:
                scheduled_angle = max(state.roll_drive_angle_rad, -scheduled_magnitude)
                command_angle = max(scheduled_angle, actual_roll - maximum_lead)
                command_angle = min(0.0, command_angle)
            state.roll_command_angle_rad = command_angle
            command_delta = _axis_angle_quat(
                env.device, state.roll_axis_w_start[0], command_angle
            )
            actual_follow_delta = _axis_angle_quat(
                env.device, state.roll_axis_w_start[0], actual_roll
            )
            actual_face_normal = math_utils.quat_apply(
                actual_follow_delta, state.roll_face_normal_w_start
            )
            target_center = current_center.clone()
            target_center[:, :2] = state.box_center_start[:, :2]

            def contact_target_on_measured_face(start_point: torch.Tensor) -> torch.Tensor:
                start_radius = start_point - state.box_center_start
                commanded_radius = math_utils.quat_apply(command_delta, start_radius)
                measured_radius = math_utils.quat_apply(actual_follow_delta, start_radius)
                normal_correction = torch.sum(
                    (measured_radius - commanded_radius) * actual_face_normal,
                    dim=1,
                    keepdim=True,
                ) * actual_face_normal
                return target_center + commanded_radius + normal_correction

            north_contact_point = contact_target_on_measured_face(state.north_contact_point_pos)
            south_contact_point = contact_target_on_measured_face(state.south_contact_point_pos)

            belt_top_z = 0.890 + args_cli.conveyor_z_offset
            safe_tip_z = belt_top_z + _tool_half_thickness_m() + 0.006
            if state.roll_drive_angle_rad > 0.0:
                south_contact_point[:, 2] = torch.clamp_min(
                    south_contact_point[:, 2], safe_tip_z
                )
            else:
                north_contact_point[:, 2] = torch.clamp_min(
                    north_contact_point[:, 2], safe_tip_z
                )

            # Both sampled points remain on opposite side faces.  The measured
            # roll arc lifts the low fingertip and lowers the high fingertip,
            # so their tangential friction forces create the same X torque.
            diagonal_finish_tau = max(
                0.0,
                min(
                    1.0,
                    (abs(actual_roll) - math.radians(30.0)) / math.radians(15.0),
                ),
            )
            signed_finish = 0.020 * diagonal_finish_tau
            if state.roll_drive_angle_rad > 0.0:
                north_contact_point[:, 2] += signed_finish
                south_contact_point[:, 2] -= signed_finish
            else:
                north_contact_point[:, 2] -= signed_finish
                south_contact_point[:, 2] += signed_finish

            # Keep the closed-gripper orientation fixed so both finger links
            # remain aligned with the sampled contact regions.
            north_quat = state.north_contact_quat
            south_quat = state.south_contact_quat
            north_pos = north_contact_point - math_utils.quat_apply(
                north_quat, state.north_contact_offset_b
            )
            south_pos = south_contact_point - math_utils.quat_apply(
                south_quat, state.south_contact_offset_b
            )

            # Ramp in the nominal pinch, then add a symmetric force-feedback
            # correction.  Symmetry prevents the cube from being pushed toward
            # whichever arm happens to report the weaker contact.
            # Bidirectional force regulation.  CONTACT already establishes the
            # required preload, so a permanent inward offset only makes force
            # climb above 20 N as the cube tilts.  Back both grippers off when the
            # measured minimum exceeds the 5 N target.
            force_correction = tuning.roll_force_squeeze_gain_m_n * (
                tuning.roll_contact_force_target_n - minimum_force
            )
            force_correction = max(-0.008, min(tuning.roll_force_squeeze_max_m, force_correction))
            tool_z = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
            north_pos += math_utils.quat_apply(north_quat, tool_z) * force_correction
            south_pos += math_utils.quat_apply(south_quat, tool_z) * force_correction

            # Give only the lifting fingers enough normal load to transmit an
            # upward friction force.  With the 0.21 m / 0.12 kg cube, the old
            # symmetric correction left the low contact around 0.4 N and the
            # fingers simply slid upward without moving the box.
            lower_force = south_force if state.roll_drive_angle_rad > 0.0 else north_force
            if state.roll_geometric_fallback:
                lower_squeeze = min(0.020, max(0.0, 5.0 - lower_force) * 0.0040)
            else:
                lower_squeeze = min(0.010, max(0.0, 2.5 - lower_force) * 0.0035)
            lower_squeeze += 0.020 * diagonal_finish_tau
            if state.roll_drive_angle_rad > 0.0:
                south_pos += math_utils.quat_apply(south_quat, tool_z) * lower_squeeze
            else:
                north_pos += math_utils.quat_apply(north_quat, tool_z) * lower_squeeze

        elif state.phase == Phase.ROLL_PUSH and state.manipulation_kind == "roll_x":
            preload_steps = 90
            preload_tau = min(1.0, state.phase_step / preload_steps)
            drive_tau = min(
                1.0,
                max(0.0, state.phase_step - preload_steps)
                / max(1, state.push_steps - preload_steps),
            )
            tool_z = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device)
            north_inward = math_utils.quat_apply(state.north_contact_quat, tool_z)
            south_inward = math_utils.quat_apply(state.south_contact_quat, tool_z)
            small_lift = torch.tensor([[0.0, 0.0, 0.045]], dtype=torch.float32, device=env.device)
            small_brace = torch.tensor(
                [[0.0, 0.0, -tuning.roll_secondary_lift_m]], dtype=torch.float32, device=env.device
            )
            north_preload = state.north_contact_pos + north_inward * tuning.pinch_depth_m
            south_preload = state.south_contact_pos + south_inward * tuning.pinch_depth_m
            if state.planned_angle_rad > 0.0:
                north_preload += small_lift
                south_preload += small_brace
            else:
                north_preload += small_brace
                south_preload += small_lift
            if state.phase_step <= preload_steps:
                north_pos = torch.lerp(state.north_contact_pos, north_preload, preload_tau)
                south_pos = torch.lerp(state.south_contact_pos, south_preload, preload_tau)
            else:
                north_pos = torch.lerp(north_preload, state.north_push_pos, drive_tau)
                south_pos = torch.lerp(south_preload, state.south_push_pos, drive_tau)
            north_quat = state.north_contact_quat
            south_quat = state.south_contact_quat
        else:
            north_pos = torch.lerp(state.north_contact_pos, state.north_push_pos, tau)
            south_pos = torch.lerp(state.south_contact_pos, state.south_push_pos, tau)
            north_quat = math_utils.quat_slerp(
                state.north_contact_quat[0], state.north_push_quat[0], tau
            ).unsqueeze(0)
            south_quat = math_utils.quat_slerp(
                state.south_contact_quat[0], state.south_push_quat[0], tau
            ).unsqueeze(0)
        return {
            "north_right_arm": (north_pos, north_quat),
            "south_right_arm": (south_pos, south_quat),
        }
    if state.phase == Phase.RELEASE:
        return {
            "north_right_arm": (state.north_push_pos, state.north_push_quat),
            "south_right_arm": (state.south_push_pos, state.south_push_quat),
        }
    if state.phase == Phase.RETRACT_CONTACT:
        return {
            "north_right_arm": (state.north_push_pos, state.north_push_quat),
            "south_right_arm": (state.south_push_pos, state.south_push_quat),
        }
    if state.phase in (
        Phase.SECURE_TOP, Phase.CLEAR_SUPPORT, Phase.SET_DOWN, Phase.CLEAR_TOP
    ):
        return {
            "north_right_arm": (state.north_push_pos, state.north_push_quat),
            "south_right_arm": (state.south_push_pos, state.south_push_quat),
        }
    if state.phase == Phase.RETREAT_UP and state.yaw_top_down:
        if state.yaw_exit_stage == 0:
            # Pad는 box에서 떨어져 있다. Tool +Z(수직 아래)는 유지하고 yaw
            # sweep 동안 누적된 tool-Z 둘레 회전만 원래 pre-contact 값으로
            # 되감는다. Position은 고정하므로 box에 새 힘을 주지 않는다.
            tau = _smootherstep01(min(1.0, state.phase_step / 120.0))
            return {
                "north_right_arm": (
                    state.north_retreat_pos,
                    math_utils.quat_slerp(
                        state.north_contact_quat[0],
                        state.north_retreat_quat[0],
                        tau,
                    ).unsqueeze(0),
                ),
                "south_right_arm": (
                    state.south_retreat_pos,
                    math_utils.quat_slerp(
                        state.south_contact_quat[0],
                        state.south_retreat_quat[0],
                        tau,
                    ).unsqueeze(0),
                ),
            }
        if not state.yaw_entry_waypoints:
            return {}
        waypoint_index = min(
            state.yaw_exit_waypoint_index,
            len(state.yaw_entry_waypoints) - 1,
        )
        north_pos, north_quat, south_pos, south_quat = (
            state.yaw_entry_waypoints[waypoint_index]
        )
        return {
            "north_right_arm": (north_pos, north_quat),
            "south_right_arm": (south_pos, south_quat),
        }
    if state.phase in (Phase.RETREAT_UP, Phase.REPLAN_INSIDE, Phase.RETREAT_OUT):
        return {
            "north_right_arm": (state.north_retreat_pos, state.north_retreat_quat),
            "south_right_arm": (state.south_retreat_pos, state.south_retreat_quat),
        }
    if state.phase == Phase.BUTTON_APPROACH:
        if _scripted_clamp_enabled() or args_cli.physical_contact_align:
            button_top_z = state.button_origin_z_m + FLIP_BUTTON_TOP_OFFSET_M
            south_target = _dynamic_assisted_button_target(
                env,
                state,
                contact_height_w=button_top_z + FLIP_BUTTON_APPROACH_CLEARANCE_M,
            )
            return {
                "north_right_arm": (
                    state.button_north_hold_pos,
                    state.button_north_hold_quat,
                ),
                "south_right_arm": south_target,
            }
        return {
            "north_right_arm": (
                state.button_north_hold_pos,
                state.button_north_hold_quat,
            ),
            "south_right_arm": (
                state.button_south_approach_pos,
                state.button_south_quat,
            ),
        }
    if state.phase == Phase.BUTTON_PRESS:
        press_tau = _smootherstep01(min(1.0, state.phase_step / 160.0))
        if _scripted_clamp_enabled() or args_cli.physical_contact_align:
            button_top_z = state.button_origin_z_m + FLIP_BUTTON_TOP_OFFSET_M
            contact_height = (
                button_top_z
                + FLIP_BUTTON_APPROACH_CLEARANCE_M
                + (
                    -FLIP_BUTTON_PRESS_OVERTRAVEL_M
                    - FLIP_BUTTON_APPROACH_CLEARANCE_M
                )
                * press_tau
            )
            south_target = _dynamic_assisted_button_target(
                env,
                state,
                contact_height_w=contact_height,
            )
            return {
                "north_right_arm": (
                    state.button_north_hold_pos,
                    state.button_north_hold_quat,
                ),
                "south_right_arm": south_target,
            }
        south_pos = torch.lerp(
            state.button_south_approach_pos,
            state.button_south_press_pos,
            press_tau,
        )
        return {
            "north_right_arm": (
                state.button_north_hold_pos,
                state.button_north_hold_quat,
            ),
            "south_right_arm": (south_pos, state.button_south_quat),
        }
    if state.phase == Phase.BUTTON_RELEASE:
        if _scripted_clamp_enabled() or args_cli.physical_contact_align:
            button_top_z = state.button_origin_z_m + FLIP_BUTTON_TOP_OFFSET_M
            south_target = _dynamic_assisted_button_target(
                env,
                state,
                contact_height_w=button_top_z + FLIP_BUTTON_APPROACH_CLEARANCE_M,
            )
            return {
                "north_right_arm": (
                    state.button_north_hold_pos,
                    state.button_north_hold_quat,
                ),
                "south_right_arm": south_target,
            }
        return {
            "north_right_arm": (
                state.button_north_hold_pos,
                state.button_north_hold_quat,
            ),
            "south_right_arm": (
                state.button_south_approach_pos,
                state.button_south_quat,
            ),
        }
    if state.phase == Phase.BELT_EXIT:
        return {
            "north_right_arm": (state.north_home_pos, state.north_home_quat),
            "south_right_arm": (state.south_home_pos, state.south_home_quat),
        }
    return {}


def _blend_phase_entry_targets(
    env,
    state: FlipState,
    targets: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Blend a new phase target from the measured pose at the phase boundary.

    State completion is deliberately evaluated against ``targets`` rather
    than this returned intermediate target (see the main loop).  Otherwise a
    freshly entered phase would appear complete because the first blended
    sample is necessarily close to the current end-effector pose.
    """

    if args_cli.physical_contact_align and state.phase in {
        Phase.GRASP_ALIGN, Phase.GRASP_FLIP, Phase.GRASP_RELEASE
    }:
        # The force controller already blends its object trajectory. Blending
        # its loaded wrist setpoint from the measured wrist again erases the
        # preload at each phase boundary and drops the unsupported object.
        return targets
    blend_steps = int(args_cli.phase_blend_steps)
    if blend_steps <= 0 or not targets:
        return targets
    if state.phase in {
        Phase.IDLE,
        Phase.WAIT_BOX,
        Phase.SETTLE,
        Phase.BELT_EXIT,
        Phase.DONE,
        Phase.FAILED,
    }:
        return targets

    if state.transition_blend_phase != state.phase:
        (
            state.north_transition_start_pos,
            state.north_transition_start_quat,
        ) = _controlled_frame_pose_w(env, "north_right_arm")
        (
            state.south_transition_start_pos,
            state.south_transition_start_quat,
        ) = _controlled_frame_pose_w(env, "south_right_arm")
        state.north_transition_start_pos = state.north_transition_start_pos.clone()
        state.south_transition_start_pos = state.south_transition_start_pos.clone()
        state.north_transition_start_quat = state.north_transition_start_quat.clone()
        state.south_transition_start_quat = state.south_transition_start_quat.clone()
        state.transition_blend_phase = state.phase

    if state.phase_step >= blend_steps:
        return targets

    tau = _smootherstep01((state.phase_step + 1.0) / blend_steps)
    starts = {
        "north_right_arm": (
            state.north_transition_start_pos,
            state.north_transition_start_quat,
        ),
        "south_right_arm": (
            state.south_transition_start_pos,
            state.south_transition_start_quat,
        ),
    }
    blended: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for arm_name, (target_pos, target_quat) in targets.items():
        start_pos, start_quat = starts.get(arm_name, (None, None))
        if start_pos is None or start_quat is None:
            blended[arm_name] = (target_pos, target_quat)
            continue
        # Keep interpolation on the shortest quaternion hemisphere.  This
        # avoids a visually abrupt full revolution when equivalent q/-q
        # representations happen to straddle a phase boundary.
        blend_target_quat = target_quat
        if float(torch.sum(start_quat[0] * blend_target_quat[0]).item()) < 0.0:
            blend_target_quat = -blend_target_quat
        blended[arm_name] = (
            torch.lerp(start_pos, target_pos, tau),
            math_utils.quat_slerp(
                start_quat[0], blend_target_quat[0], tau
            ).unsqueeze(0),
        )
    return blended


def _approach_waypoint_arrived(pos_error: float, rot_error: float) -> bool:
    # The pusher face extends farther than the stock fingers and can touch the
    # rail-safe approach envelope before the wrist origin reaches its nominal
    # waypoint.  Its tool-face pose is already inside the usable tolerance.
    # The pusher-equipped wrist must stay just outside the rail until the
    # dedicated CROSS_RAIL waypoint.  Depending on the box face normal, the
    # circular pad and its palm can stop 0.3 m short of the nominal y=rail
    # waypoint while still being safely above the rail; allow that handoff so
    # CROSS_RAIL can finish the collision-aware entry.
    if getattr(args_cli, "pad_mode", False):
        position_tolerance = 0.13
    else:
        position_tolerance = 0.35 if args_cli.contact_tool == "pusher" else (0.18 if args_cli.contact_tool == "grasp" else 0.13)
    if args_cli.contact_tool in ("pusher", "grasp"):
        # Face-normal orientation is deliberately deferred until the arm has
        # crossed the steel.  Requiring it here makes the wrist fight the rail
        # while the puck is still outside; CROSS_RAIL and DESCEND perform the
        # orientation correction in free space.
        return pos_error < position_tolerance
    return pos_error < position_tolerance and rot_error < 0.50


def _contact_arrived(pos_error: float, rot_error: float, tuning: Tuning) -> bool:
    return pos_error < 0.035 and rot_error < tuning.alignment_rotation_tolerance_rad


def _rail_waypoint_arrived(pos_error: float, rot_error: float) -> bool:
    if getattr(args_cli, "pad_mode", False):
        # The pad center is intentionally offset from the panda_hand; the
        # wrist can remain a few centimetres outside the nominal waypoint while
        # the small plate itself is already through the rail opening.
        return pos_error < 0.075
    return pos_error < 0.060


def _alignment_waypoint_arrived(pos_error: float, rot_error: float, tuning: Tuning) -> bool:
    rotation_tolerance = tuning.alignment_rotation_tolerance_rad
    if args_cli.contact_tool == "grasp" and args_cli.grasp_layout in ("barcode_face", "same_face"):
        # The optional adjacent-edge layout intentionally keeps each finger
        # tangent to its own convex corner.  Its reachable wrist roll can
        # remain several tenths of a radian from the nominal frame; bilateral
        # force and the contact sensor gate remain mandatory before lifting.
        rotation_tolerance = max(rotation_tolerance, 0.82)
    return pos_error < 0.060 and rot_error < rotation_tolerance


def _descent_waypoint_arrived(pos_error: float, rot_error: float) -> bool:
    # The low fingers must actually clear the box edge before rotating inward.
    # An 80 mm tolerance allowed CONTACT to start while it was still above the
    # top face, so the commanded descent was physically blocked by the cube.
    position_tolerance = 0.070 if args_cli.contact_tool == "pusher" else (0.040 if args_cli.contact_tool == "grasp" else 0.025)
    return pos_error < position_tolerance


def _print_motion_status(env, state: FlipState, tuning: Tuning) -> None:
    for arm_name, (target_pos, _) in _phase_targets(env, state, tuning).items():
        current_pos, _ = _controlled_frame_pose_w(env, arm_name)
        print(
            f"[flip] {arm_name}: current={tuple(round(float(v), 3) for v in current_pos[0])}, "
            f"target={tuple(round(float(v), 3) for v in target_pos[0])}"
        )


def _arms_safely_outside_rail(env, tuning: Tuning) -> bool:
    north_pos, _ = _controlled_frame_pose_w(env, "north_right_arm")
    south_pos, _ = _controlled_frame_pose_w(env, "south_right_arm")
    # The steel collider ends at about |y|=0.575 m.  This check describes the
    # physical rail boundary, independently of the farther cross-rail waypoint.
    safe_y = 0.575
    safe_z = tuning.rail_top_z_m + args_cli.conveyor_z_offset + 0.12
    return (
        float(north_pos[0, 1]) > safe_y
        and float(south_pos[0, 1]) < -safe_y
        and float(north_pos[0, 2]) > safe_z
        and float(south_pos[0, 2]) > safe_z
    )


def _arms_safely_above_rail(env, tuning: Tuning) -> bool:
    """Require the active contact tool—not just the wrist origin—to clear the rail."""

    north_pos, north_quat = _controlled_frame_pose_w(env, "north_right_arm")
    south_pos, south_quat = _controlled_frame_pose_w(env, "south_right_arm")
    north_wrist_pos = north_pos.clone()
    south_wrist_pos = south_pos.clone()
    safe_z = tuning.rail_top_z_m + args_cli.conveyor_z_offset + 0.20
    if getattr(args_cli, "pad_mode", False):
        # The historical pad is deliberately far in front of the wrist.  The
        # wrist can therefore remain below the rail top while the actual pad
        # face is already clear; checking the hand origin here deadlocked the
        # old pad sequence in RETREAT_UP.
        local_face = torch.tensor(
            [[0.0, 0.0, PAD_FACE_OFFSET_M]], dtype=torch.float32, device=env.device
        )
        north_pos = north_pos + math_utils.quat_apply(north_quat, local_face)
        south_pos = south_pos + math_utils.quat_apply(south_quat, local_face)
        safe_z = tuning.rail_top_z_m + args_cli.conveyor_z_offset + 0.04
        # A pad/hand that is already outside its corresponding rail is clear
        # even when its wrist is low.  This is important for the mirrored arm:
        # during the old pad maneuver it exits laterally, not vertically.
        # For a horizontal pad after a quarter turn, its front-face center can
        # remain just below ``safe_z`` even though the entire wrist is already
        # more than 12 cm above the steel. That is also a valid collision-free
        # replan pose and avoids waiting forever on an unreachable redundant-IK
        # endpoint.
        wrist_safe_z = tuning.rail_top_z_m + args_cli.conveyor_z_offset + 0.12
        north_clear = (
            float(north_pos[0, 2]) > safe_z
            or float(north_pos[0, 1]) > 0.575
            or float(north_wrist_pos[0, 2]) > wrist_safe_z
        )
        south_clear = (
            float(south_pos[0, 2]) > safe_z
            or float(south_pos[0, 1]) < -0.575
            or float(south_wrist_pos[0, 2]) > wrist_safe_z
        )
        return north_clear and south_clear
    return float(north_pos[0, 2]) > safe_z and float(south_pos[0, 2]) > safe_z


def _roll_support_is_clear(env, state: FlipState) -> tuple[bool, float, float]:
    """Check whether the lower stock fingertip has exited the cube footprint."""

    box = env.scene[state.box_name]
    _, spec = _box_spec(box)
    center = _box_center_w(box, spec)
    if state.roll_drive_angle_rad > 0.0:
        arm_name = "south_right_arm"
        offset = state.south_contact_offset_b
    else:
        arm_name = "north_right_arm"
        offset = state.north_contact_offset_b
    outward = state.support_clear_direction_w.clone()
    outward[:, 2] = 0.0
    outward /= torch.linalg.vector_norm(outward, dim=1, keepdim=True).clamp_min(1.0e-6)
    support_point = _finger_reference_position_w(env, arm_name, offset)
    clearance = float(torch.sum((support_point - center) * outward, dim=1).item())
    # This distance is measured along the face tangent; the fingertip's 9 mm
    # half-thickness is vertical here and must not be added to the Y clearance.
    required = state.roll_tangent_half_extent_m
    return clearance >= required, clearance, required


def _home_arms_before_box(env, slices: dict[str, slice], tuning: Tuning) -> None:
    """Move the unchanged initial joint pose clear before gating a box at the station."""

    clear_z = tuning.rail_top_z_m + args_cli.conveyor_z_offset + 0.245
    home_y = tuning.rail_outer_y_m - 0.06
    current_targets = {}
    for arm_name in ARM_TERMS:
        pos, quat = _controlled_frame_pose_w(env, arm_name)
        pos = pos.clone()
        pos[:, 2] = torch.clamp_min(pos[:, 2], clear_z)
        current_targets[arm_name] = (pos, quat.clone())
    for _ in range(100):
        action, lift_error, _ = _make_action(env, slices, tuning, current_targets)
        env.step(action)
        if lift_error < 0.015:
            break

    outside_targets = {}
    for arm_name, y in (("north_right_arm", home_y), ("south_right_arm", -home_y)):
        _, quat = _controlled_frame_pose_w(env, arm_name)
        pos = torch.tensor(
            [[args_cli.station_x, y, clear_z]], dtype=torch.float32, device=env.device
        )
        outside_targets[arm_name] = (pos, quat.clone())
    final_error = 0.0
    settled_steps = 0
    for _ in range(160):
        action, final_error, _ = _make_action(env, slices, tuning, outside_targets)
        env.step(action)
        settled_steps = settled_steps + 1 if final_error < 0.015 else 0
        if settled_steps >= 5:
            break
    print(f"[flip] startup homing complete: position_error={final_error:.3f} m")
    if final_error >= 0.050:
        raise RuntimeError(
            "Both Frankas must reach the collision-free startup pose before a "
            f"box is admitted; residual position error was {final_error:.3f} m."
        )


def _advance_state(
    env,
    state: FlipState,
    tuning: Tuning,
    pos_error: float,
    rot_error: float,
) -> None:
    state.phase_step += 1
    state.task_frame += 1
    if args_cli.physical_contact_align and state.phase in {
        Phase.GRASP_ALIGN, Phase.GRASP_FLIP, Phase.GRASP_RELEASE, Phase.GRASP_RELEASE_ESCAPE
    }:
        _advance_physical_grasp(env, state, tuning, pos_error)
        return
    if state.phase in {Phase.BUTTON_APPROACH, Phase.BUTTON_PRESS, Phase.BUTTON_RELEASE}:
        north_pos, north_quat = _controlled_frame_pose_w(env, "north_right_arm")
        state.button_north_max_error_m = max(state.button_north_max_error_m,
            float(torch.linalg.vector_norm(north_pos - state.button_north_hold_pos).item()))
        state.button_north_max_rotation_rad = max(state.button_north_max_rotation_rad,
            _box_orientation_error_rad(north_quat, state.button_north_hold_quat))
        north_term = env.action_manager.get_term("north_right_arm")
        state.button_north_max_joint_error_rad = max(state.button_north_max_joint_error_rad,
            float(torch.max(torch.abs(north_term._asset.data.joint_pos[:, north_term._joint_ids]
                                      - north_term.hold_joint_positions)).item()))
        if (state.button_north_max_error_m > 0.003
                or state.button_north_max_rotation_rad > math.radians(3.0)
                or state.button_north_max_joint_error_rad > math.radians(0.5)):
            print(f"[flip-button] stopping: north moved during button execution; "
                  f"position={state.button_north_max_error_m:.5f} m, "
                  f"joint={math.degrees(state.button_north_max_joint_error_rad):.3f} deg")
            set_phase(state, Phase.FAILED)
            return
    if (
        state.yaw_top_down
        and state.phase in {Phase.DESCEND, Phase.ALIGN}
        and state.phase_step % 10 == 0
    ):
        # 목표 pose가 아니라 실제 controlled-frame pose를 기록한다. 두 arm의
        # frame은 반드시 같은 simulation step의 한 묶음으로 저장해야 reverse
        # replay에서도 원래의 bilateral timing이 유지된다.
        north_pos, north_quat = _controlled_frame_pose_w(
            env, "north_right_arm"
        )
        south_pos, south_quat = _controlled_frame_pose_w(
            env, "south_right_arm"
        )
        state.yaw_entry_waypoints.append(
            (
                north_pos.clone(),
                north_quat.clone(),
                south_pos.clone(),
                south_quat.clone(),
            )
        )
    if state.phase == Phase.WAIT_BOX:
        name = _active_box_name(env)
        if name is None:
            return
        box = env.scene[name]
        _, box_spec = _box_spec(box)
        if float(_box_center_w(box, box_spec)[0, 0]) <= _episode_station_x(env):
            state.box_name = name
            if not _validate_box_physics(env, box):
                set_phase(state, Phase.FAILED)
                return
            _set_conveyor_speed(env, 0.0)
            state.belt_stopped = True
            # Remove residual belt velocity so the first contact prototype is repeatable.
            box.write_root_velocity_to_sim(torch.zeros((1, 6), device=box.device))
            set_phase(state, Phase.SETTLE)
        else:
            _drive_active_box_with_conveyor(env, -args_cli.belt_speed_m_s)
    elif state.phase == Phase.SETTLE:
        box = env.scene[state.box_name]
        linear_speed = float(torch.linalg.vector_norm(box.data.root_lin_vel_w[0]).item())
        angular_speed = float(torch.linalg.vector_norm(box.data.root_ang_vel_w[0]).item())
        if linear_speed < tuning.settle_speed_m_s and angular_speed < tuning.settle_angular_speed_rad_s:
            state.stable_steps += 1
        else:
            state.stable_steps = 0
        if state.phase_step >= 60 and state.stable_steps >= tuning.settle_steps:
            _, spec = _box_spec(box)
            _print_box_status(env, state)
            _print_box_mass_properties(box)
            _print_gripper_geometry(env)
            if _plan_next_manipulation(env, state, spec, tuning):
                set_phase(state, Phase.APPROACH)
            else:
                print("[flip] barcode is already up; no manipulation required")
                set_phase(state, Phase.VERIFY)
    elif state.phase == Phase.APPROACH and _approach_waypoint_arrived(pos_error, rot_error):
        set_phase(state, Phase.CROSS_RAIL)
    elif state.phase == Phase.CROSS_RAIL and _rail_waypoint_arrived(pos_error, rot_error):
        if getattr(args_cli, "pad_mode", False):
            # CROSS_RAIL은 충돌을 피하기 위해 느슨한 도달 tolerance를
            # 사용한다. 이 경계에서 nominal inside-high pose를 실제로
            # 방문했다고 가정하고 DESCEND 보간을 시작하면 첫 frame부터
            # 수십 cm 뛰는 경로가 되고, 특히 대각선 L face에서 잘못된
            # elbow branch로 들어간다. 두 arm의 현재 측정 pose를 각자의
            # 실제 하강 시작점으로 잡아 같은 nominal Cartesian 속도와
            # 자연스러운 도착 시간차를 올바르게 계산한다.
            (
                state.north_inside_high_pos,
                state.north_rail_quat,
            ) = _controlled_frame_pose_w(env, "north_right_arm")
            (
                state.south_inside_high_pos,
                state.south_rail_quat,
            ) = _controlled_frame_pose_w(env, "south_right_arm")
            state.north_inside_high_pos = state.north_inside_high_pos.clone()
            state.south_inside_high_pos = state.south_inside_high_pos.clone()
            state.north_rail_quat = state.north_rail_quat.clone()
            state.south_rail_quat = state.south_rail_quat.clone()
            if state.yaw_top_down:
                state.yaw_entry_waypoints.append(
                    (
                        state.north_inside_high_pos.clone(),
                        state.north_rail_quat.clone(),
                        state.south_inside_high_pos.clone(),
                        state.south_rail_quat.clone(),
                    )
                )
                print(
                    "[flip] captured measured top-down entry waypoint for "
                    "collision-safe reverse exit"
                )
            else:
                print(
                    "[flip] captured measured per-arm rail-crossing poses as "
                    "continuous DESCEND starts"
                )
        set_phase(state, Phase.DESCEND)
    elif state.phase == Phase.DESCEND:
        pad_staged_descent_steps = int(args_cli.pad_approach_steps)
        if (
            getattr(args_cli, "pad_mode", False)
            and state.manipulation_kind == "yaw"
            and state.phase_step >= pad_staged_descent_steps
            and (
                not state.communication_teacher_enabled
                or state.communication_memory.both_ready
            )
        ):
            # The verified barcode-face yaw entry rotates at the high inside
            # waypoint, then lets ALIGN approach the side face with its
            # rail-safe fallback and physical force gate.  Forcing the final
            # low wrist pose inside DESCEND is unreachable for this layout.
            set_phase(state, Phase.ALIGN)
            return
        pad_route_complete = (
            # At the final combined sample the interpolation is just reaching
            # the real low target. Require one full-target command before the
            # next phase can consume the arrival error.
            not getattr(args_cli, "pad_mode", False)
            or state.phase_step >= pad_staged_descent_steps + 1
        )
        pad_reachable_face_fallback = (
            getattr(args_cli, "pad_mode", False)
            and state.phase_step >= 500
            and pos_error < (0.130 if state.pad_contact_face_axis == 1 else 0.145)
        )
        if (
            pad_route_complete
            and (
                _descent_waypoint_arrived(pos_error, rot_error)
                or pad_reachable_face_fallback
            )
            and (
                not state.communication_teacher_enabled
                or state.communication_memory.both_ready
            )
        ):
            if (
                getattr(args_cli, "pad_mode", False)
                and (
                    state.pad_contact_face_axis == 1
                    or args_cli.direct_l_face_clamp
                )
            ):
                # The staged pad descent has already solved translation and
                # face orientation independently at a safe height.  Sending
                # the identical pose through ALIGN resets the differential IK
                # solve and can jump to a distant elbow branch (3 mm error at
                # DESCEND became >200 mm immediately after the phase change).
                # Preserve the reached frame and begin the short physical
                # preload directly.
                state.north_pregrasp_pos, _ = _controlled_frame_pose_w(
                    env, "north_right_arm"
                )
                state.south_pregrasp_pos, _ = _controlled_frame_pose_w(
                    env, "south_right_arm"
                )
                _rebase_planned_grasp_targets_to_box(env, state)
                if args_cli.free_pad_approach_twist:
                    for agent in ("north", "south"):
                        _, reached_quat = _controlled_frame_pose_w(env, f"{agent}_right_arm")
                        setattr(state, f"{agent}_contact_quat", reached_quat.clone())
                        setattr(state, f"{agent}_pregrasp_quat", reached_quat.clone())
                        point = getattr(state, f"{agent}_contact_point_pos")
                        offset = getattr(state, f"{agent}_contact_offset_b")
                        setattr(state, f"{agent}_contact_pos", point - math_utils.quat_apply(reached_quat, offset))
                state.align_position_ready = True
                state.grasp_nominal_blend_allowed = True
                if pad_reachable_face_fallback:
                    print(
                        "[flip] barcode-face descent using stable reachable "
                        f"pad pose: position_error={pos_error:.3f} m; "
                        "bilateral force remains mandatory"
                    )
                route_name = (
                    "legacy direct L-face"
                    if args_cli.direct_l_face_clamp
                    else "barcode-face"
                )
                print(
                    f"[flip] {route_name} descent complete; applying physical "
                    "face preload without a redundant ALIGN solve"
                )
                set_phase(state, Phase.GRASP_CLOSE)
            else:
                set_phase(state, Phase.ALIGN)
    elif state.phase == Phase.ALIGN:
        aligned = _alignment_waypoint_arrived(pos_error, rot_error, tuning)
        if state.manipulation_kind == "grasp":
            if _scripted_clamp_enabled():
                # Guided clamp demonstrations care about repeatable hand
                # positions around the parcel.  Some yaw samples make the exact
                # side-face wrist roll unreachable near the rail; forcing that
                # roll makes the IK trade away the already-good clamp position.
                # Use the reached wrist frames for the visible demonstration and
                # let the scripted parcel arc provide the clean flip label.
                aligned = state.phase_step >= 80 and pos_error < 0.060
            else:
            # Position is solved first with the rail-safe wrist frames.  Once
            # both hand origins reach the pregrasp envelope, latch that fact
            # and let the following ALIGN steps rotate toward the edge grasp
            # frame.  Previously this branch set ``aligned=True`` immediately
            # after latching position, so the edge-orientation target was
            # skipped and GRASP_CLOSE began from a sideways rail-safe wrist.
            # Requiring the nominal edge quaternion here can make the DLS IK
            # trade away position to rotate a forearm into the rail.
                just_latched_position = False
                if state.phase_step >= 80 and pos_error < 0.060:
                    if not state.align_position_ready:
                        state.align_position_ready = True
                        just_latched_position = True
                        print("[flip] grasp ALIGN position ready; rotating wrists toward edge frame")
                if not state.align_position_ready:
                    aligned = False
                elif just_latched_position:
                    # The pos_error/rot_error passed into this function were
                    # measured against the rail-safe ALIGN target from the previous
                    # step.  After latching position, give the control loop at
                    # least one frame to command the planned face/edge orientation
                    # before deciding that ALIGN is complete.
                    aligned = False
                else:
                    aligned = _alignment_waypoint_arrived(pos_error, rot_error, tuning)
        yaw_position_aligned = (
            state.manipulation_kind == "yaw"
            and state.phase_step >= 50
            and pos_error < 0.025
            and (not state.yaw_top_down or rot_error < 0.25)
        )
        top_edge_fallback = (
            state.manipulation_kind != "grasp"
            and
            state.phase_step >= 250
            and pos_error < 0.105
            and rot_error < tuning.alignment_rotation_tolerance_rad
        )
        full_yaw_pad_fallback = (
            getattr(args_cli, "pad_mode", False)
            and args_cli.unrestricted_yaw_spawn
            and state.manipulation_kind == "yaw"
            and not state.yaw_top_down
            and state.phase_step >= 250
            and pos_error < 0.200
            and rot_error < 0.75
        )
        top_down_yaw_fallback = (
            getattr(args_cli, "pad_mode", False)
            and state.yaw_top_down
            and state.phase_step >= 250
            and pos_error < 0.045
            and rot_error < 0.30
        )
        pad_grasp_fallback = (
            getattr(args_cli, "pad_mode", False)
            and state.manipulation_kind == "grasp"
            and state.phase_step >= 250
            and pos_error < 0.070
            and rot_error < 0.20
        )
        if (
            aligned
            or yaw_position_aligned
            or top_edge_fallback
            or full_yaw_pad_fallback
            or top_down_yaw_fallback
            or pad_grasp_fallback
        ) and (
            not state.communication_teacher_enabled
            or state.communication_memory.both_ready
        ):
            if top_edge_fallback and not aligned:
                print(
                    "[flip] ALIGN using rail-safe top-edge fallback: "
                    f"position_error={pos_error:.3f} m"
                )
            if full_yaw_pad_fallback and not aligned:
                print(
                    "[flip] full-yaw ALIGN using reachable pre-alignment pose: "
                    f"position_error={pos_error:.3f} m, "
                    f"rotation_error={rot_error:.3f} rad; "
                    "physical contact force is still mandatory"
                )
            if top_down_yaw_fallback and not aligned:
                print(
                    "[flip] top-down yaw ALIGN using bounded reachable pose: "
                    f"position_error={pos_error:.3f} m, "
                    f"rotation_error={rot_error:.3f} rad; "
                    "bilateral top-pad force remains mandatory"
                )
            if pad_grasp_fallback and not aligned:
                print(
                    "[flip] pad ALIGN using reachable face approach: "
                    f"position_error={pos_error:.3f} m, "
                    f"rotation_error={rot_error:.3f} rad"
                )
            # The rail-safe fallback may stop short of the nominal pregrasp.
            # Start CONTACT from the pose actually reached, otherwise the first
            # interpolation sample jumps back to an unreachable waypoint.
            state.north_pregrasp_pos, _ = _controlled_frame_pose_w(
                env, "north_right_arm"
            )
            state.south_pregrasp_pos, _ = _controlled_frame_pose_w(
                env, "south_right_arm"
            )
            if state.manipulation_kind == "grasp":
                # The box may have shifted slightly when the two wrists
                # descended beside it.  Recompute the world-frame edge
                # targets from the measured box pose before the final close;
                # otherwise the old target can sit on the far side of the
                # actual north/right corner and make that arm overshoot.
                _rebase_planned_grasp_targets_to_box(env, state)
                # Compare the actual rail-safe wrist frames with the planned
                # edge frames.  ``rot_error`` above is the ALIGN waypoint
                # error against the *rail* quaternion, so it can be near zero
                # even when the nominal edge roll is several radians away.
                # In that case blending back to the nominal roll during close
                # twists loaded fingers into the rail and makes the box fall
                # back onto the belt.
                _, north_reached_quat = _controlled_frame_pose_w(
                    env, "north_right_arm"
                )
                _, south_reached_quat = _controlled_frame_pose_w(
                    env, "south_right_arm"
                )
                nominal_gap_n = 2.0 * math.acos(
                    min(1.0, abs(float(torch.dot(
                        north_reached_quat[0], state.north_pregrasp_quat[0]
                    ).item())))
                )
                nominal_gap_s = 2.0 * math.acos(
                    min(1.0, abs(float(torch.dot(
                        south_reached_quat[0], state.south_pregrasp_quat[0]
                    ).item())))
                )
                frame_gap_limit = math.radians(50.0)
                nominal_gap = max(nominal_gap_n, nominal_gap_s)
                state.grasp_nominal_blend_allowed = (
                    getattr(args_cli, "pad_mode", False)
                    or (args_cli.grasp_layout == "clamp" and not _scripted_clamp_enabled())
                    or nominal_gap < frame_gap_limit
                )
                if not state.grasp_nominal_blend_allowed:
                    state.north_contact_quat = north_reached_quat.clone()
                    state.north_contact_pos = state.north_contact_point_pos - math_utils.quat_apply(
                        state.north_contact_quat, state.north_contact_offset_b
                    )
                    state.south_contact_quat = south_reached_quat.clone()
                    state.south_contact_pos = state.south_contact_point_pos - math_utils.quat_apply(
                        state.south_contact_quat, state.south_contact_offset_b
                    )
                if not state.grasp_nominal_blend_allowed:
                    print(
                        "[flip] grasp ALIGN using measured reachable wrist frames: "
                        f"nominal_gap={math.degrees(nominal_gap):.1f} deg"
                    )
                if getattr(args_cli, "pad_mode", False):
                    print("[flip] opposing yellow pad faces aligned; applying physical preload")
                else:
                    print(
                        f"[flip] {args_cli.grasp_layout} vertical edges aligned; closing grippers"
                    )
                set_phase(state, Phase.GRASP_CLOSE)
            else:
                set_phase(state, Phase.CONTACT)
    elif state.phase == Phase.GRASP_CLOSE:
        if getattr(args_cli, "pad_mode", False):
            north_force, south_force = _pad_box_contact_force_norms(env)
            if state.phase_step % 20 == 0:
                _print_pad_box_contact_forces(env, "PAD_CLAMP")
            if state.phase_step in (20, 100, 180):
                _print_pad_geometry(env, state, "PAD_CLAMP")
            # The yellow plates are single contact bodies, so the stock
            # gripper's two-finger bilateral criterion does not apply.  Require
            # contact on both actual pad sensors; a tight geometric fallback
            # is allowed only after the preload has been held long enough.
            sensed = north_force >= 1.50 and south_force >= 1.50
            # A lower-force fallback remains for difficult yaw samples, but it
            # now requires genuine bilateral sensor contact and a longer hold;
            # position alone can no longer launch a slipping lift.
            settled_contact = (
                state.phase_step >= 220
                and north_force >= 0.35
                and south_force >= 0.35
                and pos_error < 0.020
            )
            required_preload_steps = (
                10 if state.pad_contact_face_axis == 1 else 100
            )
            if state.phase_step >= required_preload_steps and (sensed or settled_contact):
                lift_offset_m = (
                    PAD_LIFT_HEIGHT_M
                    if state.pad_contact_face_axis == 1
                    else 0.120
                )
                _rebase_grasp_from_contacts(
                    env,
                    state,
                    lift_offset_m=lift_offset_m,
                    rebase_contact_frames=True,
                )
                state.grasp_flip_command_quat = None
                print(
                    "[flip] physical pad clamp ready: "
                    f"north={north_force:.2f} N, south={south_force:.2f} N, "
                    f"sensor_confirmed={sensed}"
                )
                if args_cli.contact_align_before_flip:
                    normal = math_utils.matrix_from_quat(state.box_quat_start)[0, :, state.task_contact_face_axis]
                    normal = normal * float(state.task_north_face_sign)
                    heading = math.atan2(float(normal[1]), float(normal[0]))
                    yaw = _wrap_to_pi(math.pi / 2 - heading)
                    delta = _axis_angle_quat(env.device, torch.tensor([0., 0., 1.], device=env.device), yaw)
                    state.grasp_align_goal_quat = math_utils.quat_mul(delta, state.box_quat_start)
                    state.grasp_align_goal_center = state.box_center_start.clone()
                    state.grasp_align_goal_center[:, 0] = args_cli.station_x
                    state.grasp_align_goal_center[:, 1] = 0.0
                    state.grasp_align_goal_center[:, 2] += PAD_LIFT_HEIGHT_M
                    state.stable_steps = 0
                    print(f"[flip] contact-preserving rail alignment: yaw={math.degrees(yaw):+.2f} deg, "
                          f"center={state.grasp_align_goal_center[0].tolist()}")
                    set_phase(state, Phase.GRASP_ALIGN)
                else:
                    set_phase(state, Phase.GRASP_LIFT)
            elif state.phase_step >= 320:
                print(
                    "[flip] pad clamp failed: no bilateral physical contact, "
                    f"north={north_force:.2f} N, south={south_force:.2f} N"
                )
                set_phase(state, Phase.FAILED)
            return
        # Keep the stock fingers at the minimum physically usable edge-hold
        # opening.  Closing below this value drives the pad collision meshes
        # through the convex corner, leaving one-sided contact that plows the
        # box into a face before the opposite finger can load.
        requested_gap = max(float(args_cli.grasp_gap_m), 0.035)
        # Hold the wide approach gap until bilateral force is present.  After
        # that point the narrower pinch target is left latched; repeatedly
        # writing 35 mm then 25 mm on alternating frames would itself make the
        # fingers chatter.
        if state.phase_step < 80:
            _set_grasp_close_target(env, requested_gap, verbose=False)
        if state.phase_step in (40, 80):
            _print_finger_box_contact_forces(env, "GRASP_CLOSE")
        if state.phase_step >= 80:
            # Once both hand origins have reached the edge envelope, narrow
            # the jaws even if the first compliant 35 mm sample produced no
            # sensor force.  Waiting for force before closing further leaves
            # a pad on the adjacent flat face with zero load forever.
            pinch_gap = min(0.025, requested_gap)
            _set_grasp_close_target(env, pinch_gap, verbose=False)
            contact_ready = _grasp_contacts_ready(
                env, verbose=state.phase_step % 40 == 0
            )
            if _scripted_clamp_enabled() and state.phase_step >= 140:
                # For IL/RL data collection the clamp primitive is guided by the
                # planned parcel pose.  Keep the real contact logging above, but
                # do not discard an otherwise useful demonstration because one
                # stock Franka finger briefly unloads on the cube side face.
                contact_ready = True
            if not contact_ready:
                # ALIGN can legally finish on the rail-safe fallback before
                # both fingertips have reached the nominal edge targets.  Do
                # not declare failure at the first 80-step sample: keep the
                # two wrists on the same Cartesian contact targets and let the
                # low-speed contact IK close the remaining gap.  Rotating or
                # rebasing from a zero-force hand would only turn the box on
                # the belt.
                if state.phase_step % 40 == 0:
                    print(
                        "[flip] GRASP_CLOSE waiting for bilateral contact: "
                        f"step={state.phase_step}"
                    )
                if state.phase_step >= 300:
                    print("[flip] GRASP_CLOSE failed: bilateral contact timeout")
                    set_phase(state, Phase.FAILED)
                return
            # Load both convex-edge contacts first, then narrow the stock
            # finger gap while the wrists remain stationary.  This gives the
            # box a real pinch margin before the vertical lift starts instead
            # of relying on a 35 mm compliant opening throughout the lift.
            if state.phase_step < 120:
                if state.phase_step % 20 == 0:
                    print(
                        f"[flip] GRASP_CLOSE pinch settling: gap={pinch_gap:.3f} m, "
                        f"step={state.phase_step}"
                    )
                return
            if state.north_pregrasp_quat is not None and state.grasp_nominal_blend_allowed:
                # GRASP_CLOSE has completed the measured-to-edge quaternion
                # blend by this point.  Keep that edge frame for lift/flip;
                # retaining the rail-safe frame would leave the pads tangent
                # to the box and make the lift lose one side.
                state.north_contact_quat = state.north_pregrasp_quat.clone()
            if state.south_pregrasp_quat is not None and state.grasp_nominal_blend_allowed:
                state.south_contact_quat = state.south_pregrasp_quat.clone()
            _rebase_grasp_from_contacts(env, state, rebase_contact_frames=False)
            # Keep the small compliant edge gap during lift/flip.  A hard
            # zero-position squeeze can pass the convex edge between the pads
            # when the low-z descent has just completed; the closed binary
            # action plus the measured force preload below still keeps both
            # grippers physically closed on the box.
            _set_grasp_close_target(env, pinch_gap)
            print("[flip] contact-only vertical-edge grasp ready; holding compliant contact")
            set_phase(state, Phase.GRASP_LIFT)
    elif state.phase == Phase.GRASP_ALIGN:
        box = env.scene[state.box_name]
        center = _box_center_w(box, _box_spec(box)[1])
        center_error = float(torch.linalg.vector_norm(center - state.grasp_align_goal_center).item())
        angle_error = _box_orientation_error_rad(box.data.root_quat_w, state.grasp_align_goal_quat)
        attached = state.measured_teacher_clamp is not None and state.measured_teacher_clamp.attached
        aligned = (state.phase_step >= 600 and attached and center_error < 0.018
                   and angle_error < math.radians(5) and pos_error < 0.025 and rot_error < 0.15)
        state.stable_steps = state.stable_steps + 1 if aligned else 0
        if state.phase_step % 100 == 0:
            print(f"[flip] GRASP_ALIGN measured: center_error={center_error:.4f} m, "
                  f"angle_error={math.degrees(angle_error):.2f} deg, attached={attached}")
        if state.stable_steps >= 10:
            _rebase_grasp_from_contacts(env, state, lift_offset_m=0.0, rebase_contact_frames=True)
            if state.grasp_intermediate_replan:
                # Remember the actually reached wrist orientation before the
                # first turn. After releasing, unwind toward this known pose
                # while clear of the box. Greedily keeping the post-turn roll
                # consumes another quarter turn of joint range during final flip.
                state.reveal_regrasp_reference_quats = {
                    agent: getattr(state, f"{agent}_contact_quat").detach().clone()
                    for agent in ("north", "south")}
            state.grasp_align_complete = True
            state.grasp_flip_command_quat = box.data.root_quat_w.clone()
            print("[flip] rail alignment verified with the original bilateral attachment; starting flip")
            set_phase(state, Phase.GRASP_FLIP)
    elif state.phase == Phase.GRASP_LIFT:
        if state.phase_step in (40, 100, 140):
            if getattr(args_cli, "pad_mode", False):
                _print_pad_box_contact_forces(env, "GRASP_LIFT")
            else:
                _print_finger_box_contact_forces(env, "GRASP_LIFT")
            _print_box_dynamics(env, state, "GRASP_LIFT")
        lift_check_step = 220 if getattr(args_cli, "pad_mode", False) else 140
        if state.phase_step >= lift_check_step:
            box = env.scene[state.box_name]
            _, spec = _box_spec(box)
            lift_center = _box_center_w(box, spec)
            measured_lift_m = float(
                lift_center[0, 2] - state.box_center_start[0, 2]
            )
            # Decide whether the box is really free from the conveyor using
            # the measured bottom clearance, not the COM displacement.  The
            # latter depends on the box's initial support orientation: a box
            # can be physically lifted with only a few centimetres of COM
            # motion when its long half-extent is vertical.  Conversely, a
            # large COM motion does not guarantee that its lowest corner has
            # cleared the belt.  Keep a small positive clearance before
            # starting the in-air rotation so the belt does not supply an
            # unwanted yaw/skid torque.
            belt_top_z = 0.890 + args_cli.conveyor_z_offset
            bottom_z = float(
                lift_center[0, 2]
                - _support_extent(spec, box.data.root_quat_w, 2)
            )
            bottom_clearance_m = bottom_z - belt_top_z
            required_bottom_clearance = (
                (
                    0.075
                    if state.pad_contact_face_axis == 1
                    else PAD_MIN_BOTTOM_CLEARANCE_M
                )
                if getattr(args_cli, "pad_mode", False)
                else 0.015
            )
            if bottom_clearance_m < required_bottom_clearance:
                state.stable_steps = 0
                if state.phase_step % 20 == 0:
                    print(
                        "[flip] GRASP_LIFT waiting for physical lift: "
                        f"delta_z={measured_lift_m:.3f} m, "
                        f"bottom_clearance={bottom_clearance_m:.3f} m"
                    )
                lift_timeout = 850 if getattr(args_cli, "pad_mode", False) else 320
                if state.phase_step >= lift_timeout:
                    print(
                        "[flip] GRASP_LIFT failed: box did not leave the belt, "
                        f"delta_z={measured_lift_m:.3f} m, "
                        f"bottom_clearance={bottom_clearance_m:.3f} m"
                    )
                    set_phase(state, Phase.FAILED)
                return
            # Do not start rolling on the first threshold crossing.  Holding
            # the measured high-clearance pose briefly lets the compliant
            # contacts and vertical box velocity settle before torque is
            # introduced, which produces cleaner learning trajectories.
            vertical_speed = abs(float(box.data.root_lin_vel_w[0, 2].item()))
            if vertical_speed < 0.040:
                state.stable_steps += 1
            else:
                state.stable_steps = 0
            if state.stable_steps < 10:
                return
            # The physical pinch can lift the box slightly higher than the
            # nominal IK waypoint. Rebase the rotation center on that measured
            # pose before commanding the in-air turn.
            # Keep the exact measured lift height.  The former +15 mm rebase
            # produced a visible second upward motion just before/during the
            # turn even though the parcel already had sufficient clearance.
            # At this point the box center has moved upward from the belt.  Use
            # the currently measured fingertip references as the rotation
            # points as well; retaining the pre-lift world points makes the
            # next rigid rotation orbit a stale point below the box and can
            # create a spurious yaw torque instead of the barcode-up turn.
            _rebase_grasp_from_contacts(
                env, state, lift_offset_m=0.0, rebase_contact_frames=True
            )
            if getattr(args_cli, "pad_mode", False):
                # Re-basing records the current just-touching pad frames.  Add
                # a small continuous preload on the first flip frame; starting
                # the regulator from zero lets the lifted parcel fall before
                # the 0.15 mm/step force loop can rebuild normal load.
                # Carry the physical lift preload into the first twist frame.
                # Resetting this accumulator to 4 mm unloaded both pads just
                # as rotation began and produced the visible initial slip.
                state.pad_squeeze_m = 0.026
            state.grasp_flip_command_quat = env.scene[state.box_name].data.root_quat_w.clone()
            print("[flip] box lifted; rotating grasped box in air")
            set_phase(state, Phase.GRASP_FLIP)
    elif state.phase == Phase.GRASP_FLIP:
        box = env.scene[state.box_name]
        orientation_error = _box_orientation_error_rad(box.data.root_quat_w, state.goal_box_quat)
        barcode_score = _barcode_score(box)
        # Measure progress using the quantity that this quarter turn actually
        # optimizes.  The intermediate landing needs the planned quaternion;
        # the final turn only needs the barcode normal to face upward.  A
        # 0.2-degree hysteresis avoids treating contact jitter as progress.
        measured_goal_error = (
            orientation_error
            if state.grasp_intermediate_replan
            else math.acos(max(-1.0, min(1.0, barcode_score)))
        )
        if measured_goal_error < (
            state.grasp_flip_best_goal_error_rad - math.radians(0.2)
        ):
            state.grasp_flip_best_goal_error_rad = measured_goal_error
            state.grasp_flip_stall_steps = 0
        else:
            state.grasp_flip_stall_steps += 1
        # Capture the first physically useful barcode-up pose instead of
        # continuing to twist toward an unnecessarily strict 0.985 score.
        # In randomized trials the box reached 0.977, then compliant contact
        # creep reversed the turn while the controller waited for 0.985.  Pad
        # A normal one-turn pad plan may begin its supported landing within
        # three degrees outside the final task tolerance.  After the first
        # barcode-down landing/regrasp, however, forcing the second loaded turn
        # all the way to 15 degrees drove pad force above 14 N even though the
        # barcode face was already inside the cube's 45-degree tipping basin.
        # An ordinary side flip begins the first supported-landing attempt at
        # 40 degrees.  The second turn of a barcode-down episode uses 30
        # degrees because full-yaw trials released at 37--40 degrees sometimes
        # fell back onto the adjacent side instead of the barcode face.
        # If release detects
        # attitude loss and re-enters GRASP_FLIP, the retry uses a 22-degree
        # landing threshold.  Seed 31012 physically recovered to a 0.933 score
        # (about 21 degrees) before contact creep reversed the turn, so the
        # former 18-degree trigger missed the best supported-landing pose.
        # VERIFY always enforces the original 12-degree official success limit.
        if getattr(args_cli, "pad_mode", False) and not state.grasp_intermediate_replan:
            # 정사각 box는 목표 면이 수평에서 45도 안쪽이면 conveyor 접촉 후
            # 중력으로 그 면에 안착한다. 이 물리 landing 조건은 barcode-down의
            # 두 번째 quarter turn에만 특별한 것이 아니다. arbitrary-yaw side
            # episode도 같은 한 번의 final quarter turn이므로 40도에서 안전하게
            # 내려놓고, 아래 VERIFY에서 원래의 엄격한 12도 기준을 적용한다.
            if state.grasp_two_stage_episode:
                # The final turn of a barcode-down episode must cross a little
                # farther into the barcode-up basin than an ordinary side
                # flip.  Measured 37--40 degree releases sometimes fell back
                # onto the adjacent side, whereas trials that reached about
                # 29 degrees settled barcode-up.  Keep the retry stricter still.
                pad_landing_tolerance_deg = (
                    30.0 if state.grasp_release_recovery_attempts == 0 else 22.0
                )
            else:
                pad_landing_tolerance_deg = (
                    40.0 if state.grasp_release_recovery_attempts == 0 else 22.0
                )
        else:
            pad_landing_tolerance_deg = tuning.barcode_tolerance_deg + 3.0
        if args_cli.contact_align_before_flip:
            # The attached parcel is carried to an upright pose before being
            # lowered. The old friction-toppling 30/40-degree early release
            # cannot be used with a maintained magnetic grasp.
            pad_landing_tolerance_deg = 5.0
        barcode_threshold = (
            math.cos(math.radians(pad_landing_tolerance_deg))
            if getattr(args_cli, "pad_mode", False)
            else max(
                math.cos(math.radians(tuning.barcode_tolerance_deg)),
                0.995,
            )
        )
        if state.phase_step % 50 == 0:
            print(
                f"[flip] GRASP_FLIP step={state.phase_step}, "
                f"orientation_error={math.degrees(orientation_error):.1f} deg, "
                f"barcode_score={barcode_score:+.4f}, "
                f"stall={state.grasp_flip_stall_steps}, "
                f"command_overtravel={state.grasp_flip_overtravel_deg:.1f} deg, "
                f"pad_lead_limit={state.grasp_flip_lead_limit_deg:.1f} deg"
            )
            if getattr(args_cli, "pad_mode", False):
                _print_pad_box_contact_forces(env, "GRASP_FLIP")
            else:
                _print_finger_box_contact_forces(env, "GRASP_FLIP")
            _print_box_dynamics(env, state, "GRASP_FLIP")
        # The task objective is the barcode normal, not a particular Euler or
        # quaternion representative.  A cube can be barcode-up while its
        # full orientation error is several degrees because of harmless yaw
        # about the upward normal.  Use the same barcode-facing tolerance as
        # the final VERIFY phase so we do not keep squeezing an already
        # successful physical contact until it slips.
        # The assisted magnetic-pad trajectory reaches its exact quarter-turn
        # at step 180. Accepting it at the old physical-toppling minimum of 120
        # stopped a barcode-down turn after only ~60 degrees and corrupted the
        # second-stage start pose.
        flip_accept_step = (
            (
                360
                if state.grasp_two_stage_episode
                and not state.grasp_intermediate_replan
                else 180
            )
            if _scripted_clamp_enabled()
            else (120 if getattr(args_cli, "pad_mode", False) else 240)
        )
        intermediate_goal_reached = (
            state.grasp_intermediate_replan
            # The intermediate waypoint only needs a stable side support face.
            # Full quaternion error also contains harmless rotation about the
            # contacted face normal; randomized seed 31003 crossed the safe
            # side plane at barcode_score +0.095 while that irrelevant twist
            # kept the quaternion error at 24.2 degrees.  A 30-degree guard
            # still rejects gross swing error without forcing extra loaded
            # wrist twist after the required support-face transition.
            # Near the side plane, harmless twist about the future support
            # normal can raise full-quaternion error while the barcode normal
            # itself is correct.  The barcode-plane test below remains the
            # non-negotiable physical criterion; 38 degrees only bounds gross
            # swing error before the supported landing.
            and orientation_error < math.radians(38.0)
            # A square crosses from the original bottom-face basin into the
            # adjacent side-face basin after 45 degrees.  Once the measured
            # quaternion is also within 38 degrees of the planned side pose,
            # 55 degrees of physical airborne turn (barcode angle <125 deg)
            # is sufficient to begin the supported-rocking descent.  The pads
            # continue commanding the exact side quaternion while the belt
            # supplies the real support edge.  This is only an intermediate
            # waypoint, never task success; final VERIFY still requires the
            # barcode-up pose within 12 degrees after the second turn.
            and barcode_score > math.cos(math.radians(125.0))
        )
        if args_cli.contact_align_before_flip and state.grasp_intermediate_replan:
            intermediate_goal_reached = (orientation_error < math.radians(5.0)
                                         and abs(barcode_score) < math.sin(math.radians(5.0)))
        final_goal_reached = (
            not state.grasp_intermediate_replan
            and barcode_score > barcode_threshold
        )
        if state.phase_step >= flip_accept_step and (
            intermediate_goal_reached or final_goal_reached
        ):
            _, spec = _box_spec(box)
            # Use the measured tilted pose for the first landing point.  The
            # lowest edge of that pose, rather than the ideal goal quaternion,
            # will touch the belt first and let the rigid body settle.
            landing_quat = box.data.root_quat_w.clone()
            release_center = _box_center_w(box, spec).clone()
            belt_top_z = 0.890 + args_cli.conveyor_z_offset
            release_center[:, 2] = (
                belt_top_z
                + _support_extent(spec, landing_quat, 2)
                + 0.004
            )
            state.grasp_release_start_center = _box_center_w(box, spec).clone()
            state.grasp_release_quat = box.data.root_quat_w.clone()
            state.grasp_release_north_start_pos, state.grasp_release_north_start_quat = (
                _controlled_frame_pose_w(env, "north_right_arm")
            )
            state.grasp_release_south_start_pos, state.grasp_release_south_start_quat = (
                _controlled_frame_pose_w(env, "south_right_arm")
            )
            state.grasp_release_drop_m = max(
                0.0,
                float(
                    state.grasp_release_start_center[0, 2]
                    - release_center[0, 2]
                ),
            )
            state.grasp_release_overtravel_m = 0.0
            state.grasp_release_center = release_center
            state.stable_steps = 0
            print(
                f"[flip] grasp rotation complete: orientation_error="
                f"{math.degrees(orientation_error):.1f} deg, "
                f"barcode_score={barcode_score:+.4f}; "
                f"lowering to belt center_z={float(release_center[0, 2]):.3f}, "
                f"intermediate_replan={state.grasp_intermediate_replan}"
            )
            set_phase(state, Phase.GRASP_RELEASE)
        elif state.phase_step >= (
            3600
            if getattr(args_cli, "pad_mode", False)
            and state.grasp_intermediate_replan
            else (
                2800
                if getattr(args_cli, "pad_mode", False)
                and state.grasp_two_stage_episode
                else (
                    2200
                    if getattr(args_cli, "pad_mode", False)
                    and state.pad_contact_face_axis == 1
                    else (2000 if getattr(args_cli, "pad_mode", False) else 1400)
                )
            )
        ):
            print(
                "[flip] contact-only flip timed out without reaching barcode-up pose: "
                f"orientation_error={math.degrees(orientation_error):.1f} deg, "
                f"barcode_score={barcode_score:+.4f}"
            )
            set_phase(state, Phase.FAILED)
    elif state.phase == Phase.GRASP_RELEASE:
        box = env.scene[state.box_name]
        _, spec = _box_spec(box)
        if state.phase_step in (100, 200, 300):
            if getattr(args_cli, "pad_mode", False):
                _print_pad_box_contact_forces(env, "GRASP_RELEASE")
            else:
                _print_finger_box_contact_forces(env, "GRASP_RELEASE")
            _print_box_dynamics(env, state, "GRASP_RELEASE")
        center = _box_center_w(box, spec)
        belt_top_z = 0.890 + args_cli.conveyor_z_offset
        bottom_z = float(center[0, 2] - _support_extent(spec, box.data.root_quat_w, 2))
        barcode_score = _barcode_score(box)
        if (
            state.phase_step >= 80
            and not state.grasp_intermediate_replan
            and state.grasp_release_recovery_attempts < 1
            and bottom_z > belt_top_z + 0.025
            and barcode_score < 0.90
        ):
            state.grasp_release_recovery_attempts += 1
            _rebase_grasp_from_contacts(
                env, state, lift_offset_m=0.02, rebase_contact_frames=True
            )
            state.grasp_flip_command_quat = box.data.root_quat_w.clone()
            print(
                "[flip] release attitude lost in air; "
                f"barcode_score={barcode_score:+.3f}; re-entering contact flip"
            )
            set_phase(state, Phase.GRASP_FLIP)
            return
        linear_speed = float(torch.linalg.vector_norm(box.data.root_lin_vel_w[0]).item())
        angular_speed = float(torch.linalg.vector_norm(box.data.root_ang_vel_w[0]).item())
        # Do not release while the parcel is merely *near* the conveyor.  The
        # previous 18 mm / 0.15 m/s thresholds could classify a still-descending
        # parcel as supported and start the lateral escape in mid-air.
        box_on_belt = bottom_z <= belt_top_z + 0.006
        box_settled = linear_speed < 0.020 and angular_speed < 0.15
        if box_on_belt and box_settled:
            state.stable_steps += 1
        else:
            state.stable_steps = 0
        support_edge_ready = (
            getattr(args_cli, "pad_mode", False)
            and box_on_belt
            and barcode_score > math.cos(math.radians(45.0))
        )
        intermediate_side_supported = (
            getattr(args_cli, "pad_mode", False)
            and state.grasp_intermediate_replan
            and box_on_belt
            # Barcode normal within 20 degrees of the horizontal plane.
            and abs(barcode_score) < math.sin(math.radians(20.0))
        )
        release_ready = (
            (state.phase_step >= 10 and support_edge_ready)
            or (state.phase_step >= 100 and intermediate_side_supported)
            or (state.phase_step >= 100 and state.stable_steps >= 30)
        )
        if release_ready:
            north_pos, north_quat = _controlled_frame_pose_w(env, "north_right_arm")
            south_pos, south_quat = _controlled_frame_pose_w(env, "south_right_arm")
            state.north_retreat_pos = north_pos.clone()
            state.south_retreat_pos = south_pos.clone()
            # First separate along each tool's measured contact normal.  The
            # verified pad spawn is deliberately yaw-randomized, so a fixed
            # world-Y retreat can have a component *into* the diagonal box
            # face and keep both pads loaded indefinitely.  Projecting the
            # outward pad normal onto the belt plane produces a true release
            # while avoiding the upward component that previously re-lifted
            # and rolled an already-correct box.
            if getattr(args_cli, "pad_mode", False):
                tool_z = torch.tensor(
                    [[0.0, 0.0, 1.0]],
                    dtype=torch.float32,
                    device=env.device,
                )
                north_outward = -math_utils.quat_apply(north_quat, tool_z)
                south_outward = -math_utils.quat_apply(south_quat, tool_z)
                north_outward[:, 2] = 0.0
                south_outward[:, 2] = 0.0
                north_outward /= torch.clamp(
                    torch.linalg.vector_norm(north_outward, dim=1, keepdim=True),
                    min=1.0e-6,
                )
                south_outward /= torch.clamp(
                    torch.linalg.vector_norm(south_outward, dim=1, keepdim=True),
                    min=1.0e-6,
                )
                # After rail alignment, a 90 mm low-wrist retreat extends into
                # the rail. A short bilateral release stays inside the opening;
                # the actual waypoint must be reached before completion images.
                release_stroke = 0.035 if args_cli.contact_align_before_flip else 0.090
                state.north_retreat_pos += release_stroke * north_outward
                state.south_retreat_pos += release_stroke * south_outward
            else:
                state.north_retreat_pos[:, 1] = torch.maximum(
                    state.north_retreat_pos[:, 1],
                    torch.full((1,), 0.18, dtype=torch.float32, device=env.device),
                )
                state.south_retreat_pos[:, 1] = torch.minimum(
                    state.south_retreat_pos[:, 1],
                    torch.full((1,), -0.18, dtype=torch.float32, device=env.device),
                )
            # Start the lateral escape slightly below the measured hand
            # height.  A target at the exact current height can still acquire
            # an upward component from the coupled IK solve when the south
            # finger is hooked under the box edge.  Never command below the
            # belt/tool clearance plane.
            belt_top_z = 0.890 + args_cli.conveyor_z_offset
            escape_floor_z = belt_top_z + _tool_half_thickness_m() + 0.006
            state.north_retreat_pos[:, 2] = torch.maximum(
                state.north_retreat_pos[:, 2] - 0.006,
                torch.full((1,), escape_floor_z, dtype=torch.float32, device=env.device),
            )
            state.south_retreat_pos[:, 2] = torch.maximum(
                state.south_retreat_pos[:, 2] - 0.006,
                torch.full((1,), escape_floor_z, dtype=torch.float32, device=env.device),
            )
            state.north_retreat_quat = north_quat.clone()
            state.south_retreat_quat = south_quat.clone()
            state.release_escape_clear_steps = 0
            print(
                "[flip] box reached the goal-side support edge; "
                f"bottom_z={bottom_z:.3f}, barcode_score={barcode_score:+.4f}; "
                "escaping pads so gravity can finish the landing"
            )
            if _scripted_clamp_enabled():
                _set_attached_pad_collision(env, False)
            set_phase(state, Phase.GRASP_RELEASE_ESCAPE)
        elif state.phase_step % 25 == 0:
            print(
                "[flip] GRASP_RELEASE waiting for belt support: "
                f"bottom_z={bottom_z:.3f}, on_belt={box_on_belt}, "
                f"stable={state.stable_steps}"
            )
    elif state.phase == Phase.GRASP_RELEASE_ESCAPE:
        north_force, south_force = _tool_box_contact_force_norms(env)
        sensor_tools_clear = north_force < 0.50 and south_force < 0.50
        # Assisted mode는 GRASP_RELEASE 끝에서 두 pad collider를 명시적으로
        # disable한다. PhysX contact sensor의 force_matrix는 그 뒤에도 이전
        # contact impulse를 여러 frame(특정 down seed에서는 무기한) 보존할 수
        # 있다. Collider가 꺼진 상태에서는 그 pad가 box에 힘을 전달할 수 없으므로
        # 30 frame의 실제 escape command 뒤에는 stale sensor 값을 성공 gate로
        # 사용하지 않는다. Contact-driven mode는 계속 두 센서 <0.5 N을 요구한다.
        collision_disabled_clear = (
            _scripted_clamp_enabled() and state.phase_step >= 30
        )
        tools_clear = sensor_tools_clear or collision_disabled_clear
        box = env.scene[state.box_name]
        box_linear_speed = float(torch.linalg.vector_norm(box.data.root_lin_vel_w[0]).item())
        box_angular_speed = float(torch.linalg.vector_norm(box.data.root_ang_vel_w[0]).item())
        box_stable = box_linear_speed < 0.08 and box_angular_speed < 0.20
        barcode_up = _barcode_score(box) > math.cos(
            math.radians(tuning.barcode_tolerance_deg)
        )
        if tools_clear:
            state.release_escape_clear_steps += 1
        else:
            state.release_escape_clear_steps = 0
        # Keep the lateral escape target at-or-below the height captured when
        # the box settled.  If the IK/physics coupling nudges a wrist upward,
        # following the current height would reproduce the lift that can roll
        # an otherwise barcode-up box back onto its side.
        north_now, _ = _controlled_frame_pose_w(env, "north_right_arm")
        south_now, _ = _controlled_frame_pose_w(env, "south_right_arm")
        state.north_retreat_pos[:, 2] = torch.minimum(
            state.north_retreat_pos[:, 2], north_now[:, 2]
        )
        state.south_retreat_pos[:, 2] = torch.minimum(
            state.south_retreat_pos[:, 2], south_now[:, 2]
        )
        if state.phase_step >= 40 and not getattr(args_cli, "pad_mode", False):
            # If a pad is still hooked on the edge, continue the same
            # horizontal escape toward (but not through) the rail inner safe
            # line instead of opening in mid-contact.
            state.north_retreat_pos[:, 1] = torch.maximum(
                state.north_retreat_pos[:, 1],
                torch.full((1,), tuning.rail_inner_safe_y_m, device=env.device),
            )
            state.south_retreat_pos[:, 1] = torch.minimum(
                state.south_retreat_pos[:, 1],
                torch.full((1,), -tuning.rail_inner_safe_y_m, device=env.device),
            )
        if state.phase_step % 10 == 0:
            print(
                "[flip] GRASP_RELEASE_ESCAPE: "
                f"north={north_force:.2f} N, south={south_force:.2f} N, "
                f"sensor_clear={sensor_tools_clear}, clear={tools_clear}, "
                f"collision_disabled_clear={collision_disabled_clear}, stable={box_stable}, "
                f"barcode_score={_barcode_score(box):+.4f}, barcode_up={barcode_up}"
            )
        # 두 tool이 이미 완전히 떨어졌고 box도 정지했는데 barcode가 위를 향하지
        # 않으면 이 phase 안에는 자세를 다시 바꿀 actuator가 없다. 예전에는 이
        # 복구 불가능한 상태에서도 episode 전체 5,000 step timeout까지 기다렸다.
        # 성공 임계값은 전혀 낮추지 않고, 물리적으로 더 진행될 수 없는 실패만
        # 일찍 종료해 success-only 수집 시간을 낭비하지 않는다.
        if (
            state.phase_step >= 100
            and tools_clear
            and box_stable
            and not barcode_up
            and not state.grasp_intermediate_replan
        ):
            print(
                "[flip] release escape reached a stable non-goal pose; "
                f"barcode_score={_barcode_score(box):+.4f}"
            )
            set_phase(state, Phase.FAILED)
            return
        if (
            state.release_escape_clear_steps >= 10
            and state.phase_step >= 30
            and (not args_cli.contact_align_before_flip or pos_error < 0.012)
            and box_stable
            and (barcode_up or state.grasp_intermediate_replan)
        ):
            if args_cli.contact_align_before_flip:
                if state.measured_teacher_clamp is None or not state.measured_teacher_clamp.released:
                    return
                state.staged_memory.mark_released(frame=state.task_frame)
                if state.grasp_intermediate_replan:
                    print("[flip] reveal landed and pads separated; requesting fresh VLM L-face plan")
                    set_phase(state, Phase.VLM_REPLAN)
                else:
                    print("[flip] final landing released; fresh completion observation is required")
                    set_phase(state, Phase.VERIFY)
                return
            if _scripted_clamp_enabled() and not state.grasp_intermediate_replan:
                # The switchable pad colliders were released when the box
                # reached belt support. Both wrists are already above the rail,
                # so forcing an additional world-frame retreat is unnecessary
                # and can send the redundant south-arm IK into an unreachable
                # branch. Verify from this measured safe pose; the verified
                # south arm then plans directly to the completion button.
                print(
                    "[flip] assisted pads released and arms are rail-clear; "
                    "verifying before the south button press"
                )
                set_phase(state, Phase.VERIFY)
                return
            # Contact is already zero and the tool has escaped laterally.
            # Raising the long-stem wrist 320 mm above the rail forced the
            # mirrored south Franka into an unreachable branch even though
            # its hand was already safely above the steel.  A 200 mm hand
            # clearance keeps the entire pad above the rail and shortens the
            # episode before the outbound conveyor segment.
            clear_z = tuning.rail_top_z_m + args_cli.conveyor_z_offset + 0.20
            _, north_quat = _controlled_frame_pose_w(env, "north_right_arm")
            _, south_quat = _controlled_frame_pose_w(env, "south_right_arm")
            state.north_retreat_pos[:, 2] = clear_z
            state.south_retreat_pos[:, 2] = clear_z
            state.north_retreat_quat = north_quat.clone()
            state.south_retreat_quat = south_quat.clone()
            if state.grasp_intermediate_replan:
                print(
                    "[flip] first barcode-down quarter turn landed; tools clear, "
                    "raising before the second physical 90-degree plan"
                )
            else:
                print(
                    "[flip] contact tools clear of landed box for 10 steps; "
                    "opening and raising"
                )
            set_phase(state, Phase.RETREAT_UP)
    elif state.phase == Phase.CONTACT:
        if state.manipulation_kind == "roll_x":
            north_force, south_force = _finger_box_contact_force_norms(env)
            if state.phase_step % 100 == 0:
                _print_finger_box_contact_forces(env, "CONTACT")
            if args_cli.contact_tool == "pusher":
                force_contact_ready = state.phase_step >= 90 and pos_error < 0.045
            else:
                force_contact_ready = (
                    state.phase_step >= 120
                    and north_force >= tuning.roll_contact_force_low_n
                    and south_force >= tuning.roll_contact_force_low_n
                )
            geometric_contact_fallback = (
                state.phase_step >= 300
                and pos_error < 0.005
                and rot_error < 0.02
            )
            contact_ready = force_contact_ready or geometric_contact_fallback
            if geometric_contact_fallback and not force_contact_ready:
                state.roll_geometric_fallback = True
                print(
                    "[flip] CONTACT using geometric preload fallback: "
                    f"north_force={north_force:.2f} N, south_force={south_force:.2f} N"
                )
        else:
            if getattr(args_cli, "pad_mode", False):
                north_force, south_force = _pad_box_contact_force_norms(env)
                if state.phase_step % 25 == 0:
                    _print_pad_box_contact_forces(env, "PAD_YAW_CONTACT")
                contact_ready = (
                    state.phase_step >= tuning.contact_hold_steps
                    and north_force >= 0.25
                    and south_force >= 0.25
                )
            else:
                north_force, south_force = _finger_box_contact_force_norms(env)
                if state.phase_step % 50 == 0:
                    _print_finger_box_contact_forces(env, "YAW_CONTACT")
            if args_cli.contact_tool == "pusher" and not getattr(args_cli, "pad_mode", False):
                contact_ready = (
                    state.phase_step >= tuning.contact_hold_steps
                    and pos_error < 0.050
                )
            elif not getattr(args_cli, "pad_mode", False):
                contact_ready = (
                    state.phase_step >= tuning.contact_hold_steps
                    and north_force >= 0.30
                    and south_force >= 0.30
                    and pos_error < 0.050
                )
        if contact_ready and state.phase_step >= tuning.contact_hold_steps:
            if getattr(args_cli, "pad_mode", False):
                _print_pad_box_contact_forces(env, "PAD_YAW_CONTACT_READY")
            else:
                _print_finger_box_contact_forces(env, "CONTACT")
            push_phase = Phase.YAW_PUSH if state.manipulation_kind == "yaw" else Phase.ROLL_PUSH
            if args_cli.contact_tool == "pusher":
                # The round pusher face can translate the cube slightly while
                # establishing planar contact.  Rebase the planned arc on the
                # measured post-contact center so the tool keeps transmitting
                # torque instead of chasing the pre-contact x/y point.
                box = env.scene[state.box_name]
                _, spec = _box_spec(box)
                state.box_center_start = _box_center_w(box, spec).clone()
                state.box_quat_start = box.data.root_quat_w.clone()
                axis = (
                    torch.tensor((0.0, 0.0, 1.0), device=env.device)
                    if state.manipulation_kind == "yaw"
                    else state.roll_axis_w_start[0]
                )
                state.goal_box_quat = math_utils.quat_mul(
                    _axis_angle_quat(env.device, axis, state.planned_angle_rad),
                    state.box_quat_start,
                )
            if push_phase == Phase.ROLL_PUSH:
                _rebase_roll_from_measured_contacts(env, state)
            set_phase(state, push_phase)
    elif state.phase == Phase.LIFT:
        box = env.scene[state.box_name]
        if state.phase_step % 50 == 0:
            _print_finger_box_contact_forces(env, "LIFT")
            _print_box_dynamics(env, state, "LIFT")
        lift_finished = state.phase_step >= tuning.pinch_squeeze_steps + tuning.pinch_lift_steps + 40
        if lift_finished:
            _, spec = _box_spec(box)
            lifted_center = _box_center_w(box, spec).clone()
            lift_height = float(lifted_center[0, 2] - state.box_center_start[0, 2])
            if lift_height < 0.040:
                print(f"[flip] friction pinch lift failed: delta_z={lift_height:.3f} m")
                set_phase(state, Phase.FAILED)
                return
            state.north_contact_pos, state.north_contact_quat = _controlled_frame_pose_w(
                env, "north_right_arm"
            )
            state.south_contact_pos, state.south_contact_quat = _controlled_frame_pose_w(
                env, "south_right_arm"
            )
            _rebase_roll_from_measured_contacts(env, state)
            state.roll_drive_angle_rad = state.planned_angle_rad
            state.roll_command_angle_rad = 0.0
            print(
                f"[flip] lift complete: delta_z={lift_height:.3f} m, "
                f"box_center_z={float(state.box_center_start[0, 2]):.3f} m"
            )
            set_phase(state, Phase.ROLL_PUSH)
    elif state.phase in (Phase.YAW_PUSH, Phase.ROLL_PUSH):
        box = env.scene[state.box_name]
        orientation_error = _box_orientation_error_rad(box.data.root_quat_w, state.goal_box_quat)
        if state.manipulation_kind == "yaw":
            if state.yaw_top_down:
                # Use the same geometric margin as clamp planning.  The
                # sampler already excludes +/-7.5 degrees around every
                # ambiguous diagonal, so this residual cannot change which
                # physical face pair belongs to NORTH/SOUTH.
                goal_tolerance_deg = max(
                    tuning.yaw_tolerance_deg,
                    float(args_cli.spawn_yaw_exclusion_deg),
                )
            else:
                goal_tolerance_deg = max(
                    0.5,
                    min(
                        tuning.yaw_tolerance_deg,
                        0.25 * abs(math.degrees(state.planned_angle_rad)),
                    ),
                )
        else:
            goal_tolerance_deg = tuning.push_goal_tolerance_deg
        goal_reached = orientation_error < math.radians(goal_tolerance_deg)
        terminal_hold_steps = 20 if state.manipulation_kind.startswith("roll") else 10
        push_finished = state.phase_step >= state.push_steps + terminal_hold_steps
        minimum_push_steps = 20 if state.manipulation_kind == "yaw" else 35
        yaw_crossed = False
        roll_crossed = False
        if state.phase_step % 50 == 0:
            if state.manipulation_kind == "yaw" and state.yaw_top_down:
                _print_pad_box_contact_forces(env, state.phase.name)
            else:
                _print_finger_box_contact_forces(env, state.phase.name)
            _print_box_dynamics(env, state, state.phase.name)
            if state.phase == Phase.ROLL_PUSH:
                actual_delta = math_utils.quat_mul(
                    box.data.root_quat_w, math_utils.quat_inv(state.box_quat_start)
                )
                actual_roll_debug = _signed_quat_angle_about_axis(
                    actual_delta[0], state.roll_axis_w_start[0]
                )
                print(
                    f"[flip] ROLL tracking: actual={math.degrees(actual_roll_debug):+.2f} deg, "
                    f"command={math.degrees(state.roll_command_angle_rad):+.2f} deg"
                )
                if state.phase_step % 100 == 0:
                    _print_motion_status(env, state, tuning)
        if state.manipulation_kind == "yaw":
            actual_delta = math_utils.quat_mul(
                box.data.root_quat_w, math_utils.quat_inv(state.box_quat_start)
            )
            actual_yaw = _signed_quat_angle_about_axis(
                actual_delta[0],
                torch.tensor((0.0, 0.0, 1.0), device=env.device),
            )
            yaw_crossed = (
                actual_yaw >= state.planned_angle_rad
                if state.planned_angle_rad > 0.0
                else actual_yaw <= state.planned_angle_rad
            )
        elif state.manipulation_kind.startswith("roll"):
            barcode_ready = _barcode_score(box) > math.cos(
                math.radians(tuning.barcode_tolerance_deg)
            )
            if barcode_ready:
                state.manipulation_goal_hold_steps += 1
            else:
                state.manipulation_goal_hold_steps = 0
            # Do not release while the cube is merely balanced near 80 degrees.
            # The verified stock-finger motion succeeds after the full quarter
            # arc is commanded and held, allowing the COM to cross onto the new
            # support face before both grippers withdraw.
            arc_near_finish = abs(state.roll_command_angle_rad) >= (
                abs(state.roll_drive_angle_rad) - math.radians(1.0)
            )
            actual_delta = math_utils.quat_mul(
                box.data.root_quat_w, math_utils.quat_inv(state.box_quat_start)
            )
            actual_roll = _signed_quat_angle_about_axis(
                actual_delta[0], state.roll_axis_w_start[0]
            )
            # Both roll directions must finish the commanded quarter arc and
            # verify the barcode-up pose.  Releasing the mirrored roll around
            # 55 degrees left the cube balanced on the lower gripper.
            roll_crossed = state.manipulation_goal_hold_steps >= 30 and arc_near_finish
        manipulation_ready = (
            goal_reached or yaw_crossed
            if state.manipulation_kind == "yaw"
            else roll_crossed
        )
        # 과거 코드는 yaw가 거의 움직이지 않았어도 push_steps만 끝나면 이
        # 분기를 정상 완료로 처리했다. 그 결과 47도 오차를 남긴 채 final clamp로
        # 넘어갔다. yaw는 실제 quaternion 목표/통과가 확인되지 않으면 실패다.
        if (
            state.manipulation_kind == "yaw"
            and push_finished
            and not manipulation_ready
        ):
            print(
                "[flip] physical yaw pre-alignment timed out without reaching goal: "
                f"actual={math.degrees(actual_yaw):+.1f} deg, "
                f"planned={math.degrees(state.planned_angle_rad):+.1f} deg, "
                f"orientation_error={math.degrees(orientation_error):.1f} deg"
            )
            set_phase(state, Phase.FAILED)
            return
        if (manipulation_ready and state.phase_step >= minimum_push_steps) or (
            state.manipulation_kind != "yaw" and push_finished
        ):
            print(
                f"[flip] {state.manipulation_kind} push complete: "
                f"orientation_error={math.degrees(orientation_error):.1f} deg, "
                f"barcode_hold={state.manipulation_goal_hold_steps}"
            )
            if state.manipulation_kind.startswith("roll"):
                # The cube is already barcode-up and supported by the belt.
                # First move both closed fingertips horizontally outside the
                # cube footprint while keeping their current height.  Only
                # after contact is lost do we raise above the rail.  The old
                # SECURE_TOP/SET_DOWN sequence held the cube against the
                # upper finger and visibly lifted it with the robot.
                north_pos, north_quat = _controlled_frame_pose_w(
                    env, "north_right_arm"
                )
                south_pos, south_quat = _controlled_frame_pose_w(
                    env, "south_right_arm"
                )
                state.north_push_pos = north_pos.clone()
                state.south_push_pos = south_pos.clone()
                state.north_push_pos[:, 1] += 0.180
                state.south_push_pos[:, 1] -= 0.180
                # The upper finger must descend toward the belt while it
                # exits.  A horizontal-only escape releases the cube in mid-
                # air and lets it land on an edge; this diagonal stroke puts
                # it down without carrying it upward with the wrist.
                if state.roll_drive_angle_rad > 0.0:
                    state.north_push_pos[:, 2] -= 0.120
                else:
                    state.south_push_pos[:, 2] -= 0.120
                state.north_push_quat = north_quat.clone()
                state.south_push_quat = south_quat.clone()
                print(
                    "[flip] roll complete; simultaneous contact escape: "
                    "north=+0.180 m, south=-0.180 m"
                )
                set_phase(state, Phase.RETRACT_CONTACT)
                return
            elif getattr(args_cli, "pad_mode", False):
                # This yaw is only a reachability pre-alignment. Top-down pads
                # leave vertically so they cannot add another tangential impulse;
                # the legacy side-contact path still separates horizontally.
                north_pos, north_quat = _controlled_frame_pose_w(
                    env, "north_right_arm"
                )
                south_pos, south_quat = _controlled_frame_pose_w(
                    env, "south_right_arm"
                )
                state.north_push_pos = north_pos.clone()
                state.south_push_pos = south_pos.clone()
                if state.yaw_top_down:
                    # 이 top-down wrist branch의 직접 수직 여유는 약 6 cm다.
                    # 먼저 box 상면에서 55 mm만 이탈하고, 다음 RETREAT_UP에서
                    # y=+/-0.24 m로 벌린다. 다음 CROSS_RAIL이 그 위치에서 안전한
                    # high waypoint로 상승하므로 관절 한계를 넘는 수직 점프가 없다.
                    tool_z = torch.tensor(
                        [[0.0, 0.0, 1.0]],
                        dtype=torch.float32,
                        device=env.device,
                    )
                    state.north_push_pos -= math_utils.quat_apply(
                        north_quat, tool_z
                    ) * 0.065
                    state.south_push_pos -= math_utils.quat_apply(
                        south_quat, tool_z
                    ) * 0.065
                else:
                    state.north_push_pos[:, 1] += 0.140
                    state.south_push_pos[:, 1] -= 0.140
                state.north_push_quat = north_quat.clone()
                state.south_push_quat = south_quat.clone()
                if state.yaw_top_down:
                    print(
                        "[flip] top-down yaw complete; both pads lift "
                        "0.065 m backward along their tilted stem axes"
                    )
                else:
                    print(
                        "[flip] pad reach pre-alignment complete; horizontal "
                        "contact escape north=+0.140 m, south=-0.140 m"
                    )
                set_phase(state, Phase.RETRACT_CONTACT)
                return
            else:
                set_phase(state, Phase.RELEASE)
    elif state.phase == Phase.RELEASE and (
        (
            state.roll_drive_angle_rad > 0.0
            and state.phase_step >= tuning.release_steps
        )
        or (
            state.roll_drive_angle_rad < 0.0
            and state.phase_step >= 10
            and (pos_error < 0.030 or state.phase_step >= 60)
        )
        or (
            not state.manipulation_kind.startswith("roll")
            and state.phase_step >= tuning.release_steps
        )
    ):
        print(
            f"[flip] release transition after {state.phase_step} steps: "
            f"position_error={pos_error:.3f} m"
        )
        if state.manipulation_kind.startswith("roll"):
            north_pos, state.north_push_quat = _controlled_frame_pose_w(
                env, "north_right_arm"
            )
            south_pos, state.south_push_quat = _controlled_frame_pose_w(
                env, "south_right_arm"
            )
            state.north_push_pos = north_pos
            state.south_push_pos = south_pos.clone()
            tool_z = torch.tensor(
                [[0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device
            )
            support_contact_quat = (
                state.south_contact_quat
                if state.roll_drive_angle_rad > 0.0
                else state.north_contact_quat
            )
            support_outward = -math_utils.quat_apply(support_contact_quat, tool_z)
            support_outward[:, 2] = 0.0
            support_outward /= torch.linalg.vector_norm(
                support_outward, dim=1, keepdim=True
            ).clamp_min(1.0e-6)
            state.support_clear_direction_w = support_outward.clone()
            barcode_is_up = _barcode_score(box)[0] >= tuning.barcode_up_threshold
            if state.roll_drive_angle_rad > 0.0:
                state.south_push_pos += 0.180 * support_outward
            else:
                state.north_push_pos += 0.180 * support_outward
                state.south_push_pos = south_pos
            print(
                "[flip] clear-support stroke: distance=0.180 m, direction="
                f"{tuple(round(float(value), 3) for value in support_outward[0])}"
            )
            set_phase(state, Phase.CLEAR_SUPPORT)
            return
        north_pos, north_quat = _controlled_frame_pose_w(env, "north_right_arm")
        south_pos, south_quat = _controlled_frame_pose_w(env, "south_right_arm")
        clear_z = tuning.rail_top_z_m + args_cli.conveyor_z_offset + 0.245
        state.north_retreat_pos = north_pos.clone()
        state.south_retreat_pos = south_pos.clone()
        if state.manipulation_kind == "yaw":
            # Move outward and upward into a reachable rail-inside neutral
            # fingertip pose.  Carrying the face-following arc orientation
            # vertically leaves the mirrored south wrist at a singularity.
            state.north_retreat_pos[:, 0] = _episode_station_x(env)
            state.south_retreat_pos[:, 0] = _episode_station_x(env)
            state.north_retreat_pos[:, 1] = tuning.rail_inner_safe_y_m
            state.south_retreat_pos[:, 1] = -tuning.rail_inner_safe_y_m
        state.north_retreat_pos[:, 2] = torch.clamp_min(state.north_retreat_pos[:, 2], clear_z)
        state.south_retreat_pos[:, 2] = torch.clamp_min(state.south_retreat_pos[:, 2], clear_z)
        if state.manipulation_kind == "yaw":
            if getattr(args_cli, "pad_mode", False):
                # Keep the wrist orientation that made pad contact.  The pad
                # itself is the tool frame, so rotating to the stock-finger
                # neutral frame here only adds an unreachable IK excursion.
                state.north_retreat_quat = north_quat.clone()
                state.south_retreat_quat = south_quat.clone()
            else:
                north_neutral = torch.tensor(
                    (0.0, -1.0, 0.0), dtype=torch.float32, device=env.device
                )
                south_neutral = -north_neutral
                state.north_retreat_quat = _fingertip_quaternion_for_direction(
                    env.device, north_neutral, north_quat
                )
                state.south_retreat_quat = _fingertip_quaternion_for_direction(
                    env.device, south_neutral, south_quat
                )
        else:
            state.north_retreat_quat = north_quat.clone()
            state.south_retreat_quat = south_quat.clone()
        set_phase(state, Phase.RETREAT_UP)
    elif state.phase == Phase.SECURE_TOP:
        north_force, south_force = _finger_box_contact_force_norms(env)
        upper_force = north_force if state.roll_drive_angle_rad > 0.0 else south_force
        if state.phase_step % 20 == 0:
            print(f"[flip] SECURE_TOP upper_finger_force={upper_force:.2f} N")
        if state.phase_step >= 8 and upper_force >= 0.50:
            north_pos, north_quat = _controlled_frame_pose_w(env, "north_right_arm")
            south_pos, south_quat = _controlled_frame_pose_w(env, "south_right_arm")
            state.north_push_quat = north_quat.clone()
            state.south_push_quat = south_quat.clone()
            immediate_escape = 0.180
            if state.roll_drive_angle_rad > 0.0:
                # Preserve the secured upper target; move only the lower arm.
                state.south_push_pos = south_pos + immediate_escape * state.support_clear_direction_w
            else:
                state.north_push_pos = north_pos + immediate_escape * state.support_clear_direction_w
            print(
                f"[flip] upper secured; lower-first escape: stroke={immediate_escape:.3f} m, "
                f"upper_force={upper_force:.2f} N"
            )
            set_phase(state, Phase.CLEAR_SUPPORT)
        elif state.phase_step >= 150:
            print("[flip] SECURE_TOP failed: no upper fingertip contact")
            set_phase(state, Phase.FAILED)
    elif state.phase == Phase.CLEAR_SUPPORT:
        support_clear, clearance, required = _roll_support_is_clear(env, state)
        north_force, south_force = _finger_box_contact_force_norms(env)
        lower_force = south_force if state.roll_drive_angle_rad > 0.0 else north_force
        if state.phase_step % 50 == 0:
            print(
                f"[flip] CLEAR_SUPPORT clearance={clearance:.3f} m, "
                f"required={required:.3f} m"
            )
        if state.phase_step >= tuning.clear_support_steps and support_clear:
            print(
                f"[flip] lower finger clear after {state.phase_step} steps: "
                f"clearance={clearance:.3f} m, required={required:.3f} m, "
                f"force={lower_force:.2f} N"
            )
            north_pos, north_quat = _controlled_frame_pose_w(env, "north_right_arm")
            south_pos, south_quat = _controlled_frame_pose_w(env, "south_right_arm")
            box = env.scene[state.box_name]
            belt_top_z = 0.890 + args_cli.conveyor_z_offset
            desired_top_z = belt_top_z + 2.0 * state.roll_tangent_half_extent_m + 0.010
            top_tangent = -(
                1.0 if state.roll_drive_angle_rad > 0.0 else -1.0
            ) * state.roll_face_normal_w_start.clone()
            top_tangent[:, 2] = 0.0
            top_tangent /= torch.linalg.vector_norm(
                top_tangent, dim=1, keepdim=True
            ).clamp_min(1.0e-6)
            state.north_push_pos = north_pos.clone()
            state.south_push_pos = south_pos.clone()
            state.north_push_quat = north_quat.clone()
            state.south_push_quat = south_quat.clone()
            if state.roll_drive_angle_rad > 0.0:
                top_point = _finger_reference_position_w(
                    env, "north_right_arm", state.north_contact_offset_b
                )
                set_down_z = max(
                    -0.140, min(0.0, desired_top_z - float(top_point[0, 2]))
                )
                state.north_push_pos[:, 2] += set_down_z
                target_top_z = desired_top_z
            else:
                top_point = _finger_reference_position_w(
                    env, "south_right_arm", state.south_contact_offset_b
                )
                set_down_z = max(
                    -0.140, min(0.0, desired_top_z - float(top_point[0, 2]))
                )
                state.south_push_pos[:, 2] += set_down_z
                # A tangential finishing stroke is only a timeout fallback.
                # Once barcode-up is verified, moving vertically avoids
                # rolling the cube back onto a side while setting it down.
                if not bool(barcode_is_up):
                    state.south_push_pos += 0.100 * top_tangent
                target_top_z = desired_top_z
            print(
                f"[flip] support clear; upper-only set-down: "
                f"top_z={float(top_point[0, 2]):.3f}, target_z={target_top_z:.3f}, "
                f"stroke={set_down_z:.3f} m"
            )
            set_phase(state, Phase.SET_DOWN)
    elif state.phase == Phase.RETRACT_CONTACT:
        north_pos, north_quat = _controlled_frame_pose_w(env, "north_right_arm")
        south_pos, south_quat = _controlled_frame_pose_w(env, "south_right_arm")
        box = env.scene[state.box_name]
        _, spec = _box_spec(box)
        center = _box_center_w(box, spec)
        belt_top_z = 0.890 + args_cli.conveyor_z_offset
        bottom_z = float(center[0, 2] - _support_extent(spec, box.data.root_quat_w, 2))
        linear_speed = float(torch.linalg.vector_norm(box.data.root_lin_vel_w[0]).item())
        angular_speed = float(torch.linalg.vector_norm(box.data.root_ang_vel_w[0]).item())
        box_on_belt = bottom_z <= belt_top_z + 0.025
        box_settled = linear_speed < 0.12 and angular_speed < 0.35
        if state.yaw_top_down:
            # 12-frame 고정 대기만 사용하면 상승 중간에 다음 phase가 시작되어
            # target이 낮아진다. 실제 55 mm 이탈 pose에 도달했는지 확인한다.
            if (
                state.phase_step < 20
                or pos_error >= 0.040
                or not box_on_belt
            ):
                return
        elif state.phase_step < 12 or not (
            box_on_belt and (box_settled or state.phase_step >= 60)
        ):
            return
        if state.yaw_top_down:
            # Pads are physically clear of the top face. First translate to
            # the measured startup/home positions while preserving each
            # currently reachable top-down wrist quaternion. Only at that safe
            # outside/above-rail point do we unwind orientation. Combining the
            # 0.55 m translation and 60--90 degree wrist turn in one DLS target
            # made the south arm select an unreachable redundant branch.
            state.north_retreat_pos = state.north_home_pos.clone()
            state.south_retreat_pos = state.south_home_pos.clone()
            state.north_retreat_quat = north_quat.clone()
            state.south_retreat_quat = south_quat.clone()
            state.yaw_exit_stage = 2
            state.stable_steps = 0
            _set_arm_ik_damping(env, 0.04)
            if _scripted_clamp_enabled():
                # The industrial stems have already lifted clear of the
                # parcel, but their visual/collision plates can catch the
                # steel rail during the reverse Cartesian exit. Disable only
                # this empty-space transit; real top contact above and real
                # L-face contact below both keep collision enabled.
                _set_attached_pad_collision(env, False)
            print(
                "[flip] top-down pads clear of box; translating to the "
                "outside startup positions before wrist-orientation unwind"
            )
            set_phase(state, Phase.REPLAN_INSIDE)
            return
        clear_z = tuning.rail_top_z_m + args_cli.conveyor_z_offset + 0.245
        state.north_retreat_pos = north_pos.clone()
        state.south_retreat_pos = south_pos.clone()
        state.north_retreat_pos[:, 1] = torch.maximum(
            state.north_retreat_pos[:, 1],
            torch.full((1,), tuning.rail_inner_safe_y_m, device=env.device),
        )
        state.south_retreat_pos[:, 1] = torch.minimum(
            state.south_retreat_pos[:, 1],
            torch.full((1,), -tuning.rail_inner_safe_y_m, device=env.device),
        )
        state.north_retreat_pos[:, 2] = torch.clamp_min(
            state.north_retreat_pos[:, 2], clear_z
        )
        state.south_retreat_pos[:, 2] = torch.clamp_min(
            state.south_retreat_pos[:, 2], clear_z
        )
        state.north_retreat_quat = north_quat.clone()
        state.south_retreat_quat = south_quat.clone()
        print(
            f"[flip] both fingertips clear; raising above rail to z={clear_z:.3f} m"
        )
        set_phase(state, Phase.RETREAT_UP)
    elif state.phase == Phase.SET_DOWN and state.phase_step >= 8 and (
        (
            state.roll_drive_angle_rad > 0.0
            and (pos_error < 0.030 or state.phase_step >= 60)
        )
        or (
            state.roll_drive_angle_rad < 0.0
            and (
                _barcode_score(env.scene[state.box_name])
                > math.cos(math.radians(tuning.barcode_tolerance_deg))
                or pos_error < 0.025
                or state.phase_step >= 120
            )
        )
    ):
            print(
                f"[flip] upper-only set-down complete after {state.phase_step} steps: "
                f"position_error={pos_error:.3f} m"
            )
            _print_box_status(env, state)
            north_pos, north_quat = _controlled_frame_pose_w(env, "north_right_arm")
            south_pos, south_quat = _controlled_frame_pose_w(env, "south_right_arm")
            state.north_push_pos = north_pos.clone()
            state.south_push_pos = south_pos.clone()
            state.north_push_quat = north_quat.clone()
            state.south_push_quat = south_quat.clone()
            tool_z = torch.tensor(
                [[0.0, 0.0, 1.0]], dtype=torch.float32, device=env.device
            )
            top_quat = north_quat if state.roll_drive_angle_rad > 0.0 else south_quat
            top_outward = -math_utils.quat_apply(top_quat, tool_z)
            top_outward[:, 2] = 0.0
            top_outward /= torch.linalg.vector_norm(
                top_outward, dim=1, keepdim=True
            ).clamp_min(1.0e-6)
            if state.roll_drive_angle_rad > 0.0:
                state.north_push_pos += 0.120 * top_outward
            else:
                state.south_push_pos += 0.120 * top_outward
            print(
                "[flip] clearing upper closed fingers along contact normal: "
                f"direction={tuple(round(float(v), 3) for v in top_outward[0])}"
            )
            set_phase(state, Phase.CLEAR_TOP)
    elif state.phase == Phase.CLEAR_TOP and state.phase_step >= 8 and (
        pos_error < 0.025 or state.phase_step >= 60
    ):
            print(
                f"[flip] upper fingers clear after {state.phase_step} steps: "
                f"position_error={pos_error:.3f} m"
            )
            north_pos, north_quat = _controlled_frame_pose_w(env, "north_right_arm")
            south_pos, south_quat = _controlled_frame_pose_w(env, "south_right_arm")
            clear_z = tuning.rail_top_z_m + args_cli.conveyor_z_offset + 0.245
            state.north_retreat_pos = north_pos.clone()
            state.south_retreat_pos = south_pos.clone()
            state.north_retreat_pos[:, 2] = torch.clamp_min(state.north_retreat_pos[:, 2], clear_z)
            state.south_retreat_pos[:, 2] = torch.clamp_min(state.south_retreat_pos[:, 2], clear_z)
            state.north_retreat_quat = north_quat.clone()
            state.south_retreat_quat = south_quat.clone()
            set_phase(state, Phase.RETREAT_UP)
    elif (
        state.phase == Phase.RETREAT_UP
        and state.yaw_top_down
        and state.yaw_exit_stage == 0
    ):
        if state.phase_step >= 120 and pos_error < 0.050 and rot_error < 0.120:
            north_pos, north_quat = _controlled_frame_pose_w(
                env, "north_right_arm"
            )
            south_pos, south_quat = _controlled_frame_pose_w(
                env, "south_right_arm"
            )
            state.north_pregrasp_pos = north_pos.clone()
            state.south_pregrasp_pos = south_pos.clone()
            state.north_contact_quat = north_quat.clone()
            state.south_contact_quat = south_quat.clone()
            state.north_retreat_pos = state.north_inside_high_pos.clone()
            state.south_retreat_pos = state.south_inside_high_pos.clone()
            state.north_retreat_quat = state.north_rail_quat.clone()
            state.south_retreat_quat = state.south_rail_quat.clone()
            state.yaw_entry_waypoints.reverse()
            state.yaw_exit_waypoint_index = 0
            state.yaw_exit_stage = 1
            state.phase_step = 0
            state.transition_blend_phase = None
            print(
                "[flip] in-plane pad yaw unwind complete; replaying "
                f"{len(state.yaw_entry_waypoints)} measured entry waypoints in reverse"
            )
        return
    elif (
        state.phase == Phase.RETREAT_UP
        and state.yaw_top_down
        and state.yaw_exit_stage == 1
    ):
        if not state.yaw_entry_waypoints:
            print("[flip] no measured top-down entry waypoints are available")
            set_phase(state, Phase.FAILED)
            return
        if pos_error < 0.035 and rot_error < 0.120:
            state.yaw_exit_waypoint_index += 1
            if state.yaw_exit_waypoint_index >= len(state.yaw_entry_waypoints):
                _set_arm_ik_damping(env, 0.01)
                print(
                    "[flip] measured top-down entry path replay complete; "
                    "restored DLS damping=0.01 and replanning local-X clamp"
                )
                state.stable_steps = 0
                set_phase(state, Phase.REPLAN_INSIDE)
                return
            state.phase_step = 0
            state.transition_blend_phase = None
            if state.yaw_exit_waypoint_index % 10 == 0:
                print(
                    "[flip] top-down reverse replay: "
                    f"waypoint={state.yaw_exit_waypoint_index + 1}/"
                    f"{len(state.yaw_entry_waypoints)}"
                )
            return
        if state.phase_step >= 180:
            print(
                "[flip] top-down reverse waypoint timed out: "
                f"index={state.yaw_exit_waypoint_index + 1}/"
                f"{len(state.yaw_entry_waypoints)}, "
                f"position_error={pos_error:.3f} m, "
                f"rotation_error={rot_error:.3f} rad"
            )
            set_phase(state, Phase.FAILED)
        return
    elif state.phase == Phase.RETREAT_UP and (
        not state.yaw_top_down
        and _arms_safely_above_rail(env, tuning)
        and (
            pos_error
            < (0.100 if getattr(args_cli, "pad_mode", False) else 0.060)
            or (
                getattr(args_cli, "pad_mode", False)
                and state.manipulation_kind == "yaw"
                and state.phase_step >= 20
            )
        )
    ):
        if state.grasp_intermediate_replan:
            # 바코드-down episode의 첫 90도는 최종 성공이 아니라 두 번째
            # 90도를 위한 중간 착지다. 이때 두 pad는 이미 box에서 완전히
            # 떨어졌고 두 wrist도 rail 위의 안전 높이까지 올라왔다. 여기서
            # 접촉 때의 90도 wrist twist를 그대로 유지하면 전역 yaw 일부에서
            # 다음 clamp quaternion으로 들어가는 DLS가 잘못된 redundant branch에
            # 고정된다. 반대로 current position에서 startup position까지 0.6 m와
            # orientation을 동시에 강제하는 옛 경로도 같은 문제가 있었다.
            #
            # 위치와 orientation을 동시에 약 0.6 m 떨어진 startup pose로
            # 강제하면 redundant IK가 잘못된 branch를 고를 수 있다. 먼저 현재
            # reachable wrist orientation을 유지한 채 startup translation으로
            # 이동하고(stage 0), REPLAN_INSIDE에서 그 위치에 도달한 다음에만
            # startup orientation을 푼다(stage 1). box/robot pose를 write하거나
            # teleport하지 않는다.
            north_current_pos, north_current_quat = _controlled_frame_pose_w(
                env, "north_right_arm"
            )
            south_current_pos, south_current_quat = _controlled_frame_pose_w(
                env, "south_right_arm"
            )
            # Return to the exact measured CROSS_RAIL frames, not the distant
            # startup/home pose and not the post-release twisted frames. This is
            # the known reachable inverse of the first descent and gives the
            # second clamp planner a stable redundant-IK branch.
            state.north_retreat_pos = (
                state.north_inside_high_pos.clone()
                if state.north_inside_high_pos is not None
                else north_current_pos.clone()
            )
            state.south_retreat_pos = (
                state.south_inside_high_pos.clone()
                if state.south_inside_high_pos is not None
                else south_current_pos.clone()
            )
            state.north_retreat_quat = (
                state.north_rail_quat.clone()
                if state.north_rail_quat is not None
                else north_current_quat.clone()
            )
            state.south_retreat_quat = (
                state.south_rail_quat.clone()
                if state.south_rail_quat is not None
                else south_current_quat.clone()
            )
            state.intermediate_home_stage = 2
            state.stable_steps = 0
            print(
                "[flip] intermediate quarter turn complete; "
                "replaying the measured CROSS_RAIL frames before replanning"
            )
            set_phase(state, Phase.REPLAN_INSIDE)
            return
        if state.manipulation_kind == "yaw":
            # The one-shot yaw already leaves local-X close to world Y.  Stay
            # above the rail and replan from the measured box pose instead of
            # asking Cartesian IK to recover an exact redundant home branch.
            state.stable_steps = 0
            print("[flip] yaw complete; replanning local-X clamp above the rail")
            set_phase(state, Phase.REPLAN_INSIDE)
            return
        # Do not pull all the way back to the robot base centerline (|y|=0.70),
        # where this wrist orientation is close to an IK limit.  |y|=0.63 is
        # already outside the |y|=0.575 steel rail and remains reachable.
        retreat_y = tuning.rail_outer_y_m - 0.06
        # CLEAR_SUPPORT may move one wrist far in X to escape the cube.  Once
        # both wrists are above the steel, recenter X before moving outward so
        # the final waypoint stays comfortably inside the Franka workspace.
        if state.manipulation_kind.startswith("roll"):
            state.north_retreat_pos[:, 0] = _episode_station_x(env)
            state.south_retreat_pos[:, 0] = _episode_station_x(env)
        state.north_retreat_pos[:, 1] = retreat_y
        state.south_retreat_pos[:, 1] = -retreat_y
        set_phase(state, Phase.RETREAT_OUT)
    elif state.phase == Phase.REPLAN_INSIDE:
        box = env.scene[state.box_name]
        if state.yaw_top_down and state.yaw_exit_stage == 2:
            if state.phase_step >= 20 and pos_error < 0.050:
                state.north_retreat_quat = state.north_home_quat.clone()
                state.south_retreat_quat = state.south_home_quat.clone()
                state.yaw_exit_stage = 3
                state.phase_step = 0
                state.transition_blend_phase = None
                print(
                    "[flip] top-down exit translation complete; unwinding "
                    "wrist orientation at the outside startup positions"
                )
            elif state.phase_step >= 800:
                print(
                    "[flip] top-down exit translation timed out: "
                    f"position_error={pos_error:.3f} m"
                )
                set_phase(state, Phase.FAILED)
            return
        if state.yaw_top_down and state.yaw_exit_stage == 3:
            if (
                state.phase_step >= 20
                and pos_error < 0.050
                and rot_error < 0.100
            ):
                _set_arm_ik_damping(env, 0.01)
                if _scripted_clamp_enabled():
                    _set_attached_pad_collision(env, True)
                # Keep the episode-latched task_contact_face_axis/sign; only
                # the temporary top-down motion flag is cleared.
                state.yaw_top_down = False
                state.stable_steps = 0
                _, spec = _box_spec(box)
                if _plan_next_manipulation(env, state, spec, tuning):
                    print(
                        "[flip] top-down exit complete; starting the latched "
                        "L-face clamp from the canonical startup branch"
                    )
                    set_phase(state, Phase.CROSS_RAIL)
                else:
                    set_phase(state, Phase.VERIFY)
            elif state.phase_step >= 800:
                print(
                    "[flip] top-down wrist unwind timed out: "
                    f"position_error={pos_error:.3f} m, "
                    f"rotation_error={rot_error:.3f} rad"
                )
                set_phase(state, Phase.FAILED)
            return
        linear_speed = float(torch.linalg.vector_norm(box.data.root_lin_vel_w[0]).item())
        angular_speed = float(torch.linalg.vector_norm(box.data.root_ang_vel_w[0]).item())
        if linear_speed < tuning.settle_speed_m_s and angular_speed < tuning.settle_angular_speed_rad_s:
            state.stable_steps += 1
        else:
            state.stable_steps = 0
        # Yaw-only replan은 wrist 자세를 바꾸지 않으므로 기존처럼 짧게 box
        # settle만 확인하면 된다. 반면 barcode-down의 중간 replan은 첫 90도
        # 뒤에 남은 wrist twist를 현재 above-rail 위치에서 startup orientation으로
        # 풀어야 한다. 이 경우 40-step fallback으로 planner를 일찍 호출하지 않고
        # 두 arm의 Cartesian position과 orientation 도달을 모두 명시적으로 기다린다.
        if (
            state.grasp_intermediate_replan
            and state.intermediate_home_stage == 0
            and pos_error < 0.030
        ):
            # Translation을 먼저 끝낸 뒤 같은 reachable home position에서
            # orientation만 복귀한다. 같은 Phase를 유지하되 entry blend를
            # 다시 capture해 quaternion command가 한 frame에 튀지 않게 한다.
            state.north_retreat_quat = state.north_home_quat.clone()
            state.south_retreat_quat = state.south_home_quat.clone()
            state.intermediate_home_stage = 1
            state.phase_step = 0
            state.transition_blend_phase = None
            print(
                "[flip] INTERMEDIATE_HOME translation complete; "
                "unwinding wrists at the startup position"
            )
            return
        if (
            state.grasp_intermediate_replan
            and state.intermediate_home_stage == 1
            and state.phase_step >= 100
            and pos_error > 0.060
        ):
            # Some global yaw branches cannot rotate both redundant wrists to
            # the startup quaternion while holding the same Cartesian point.
            # The characteristic failure is an immediate translation error
            # above 6 cm (normal branches remain around 5--6 mm), followed by
            # the IK walking one arm hundreds of millimetres away.  Rebase on
            # the measured, already box-clear hand frames and command only a
            # vertical rail-safe correction.  The next clamp planner then uses
            # these reachable quaternions as its entry frames.
            north_pos, north_quat = _controlled_frame_pose_w(
                env, "north_right_arm"
            )
            south_pos, south_quat = _controlled_frame_pose_w(
                env, "south_right_arm"
            )
            clear_z = (
                tuning.rail_top_z_m
                + args_cli.conveyor_z_offset
                + 0.245
            )
            state.north_retreat_pos = north_pos.clone()
            state.south_retreat_pos = south_pos.clone()
            state.north_retreat_pos[:, 2] = torch.clamp_min(
                state.north_retreat_pos[:, 2], clear_z
            )
            state.south_retreat_pos[:, 2] = torch.clamp_min(
                state.south_retreat_pos[:, 2], clear_z
            )
            state.north_retreat_quat = north_quat.clone()
            state.south_retreat_quat = south_quat.clone()
            state.intermediate_home_stage = 2
            state.phase_step = 0
            state.transition_blend_phase = None
            print(
                "[flip] INTERMEDIATE_HOME redundant-IK recovery: "
                "rebased measured wrist frames and raising only to rail-safe height"
            )
            return
        intermediate_home_ready = (
            state.intermediate_home_stage in {1, 2}
            and pos_error
            < (0.060 if state.intermediate_home_stage == 2 else 0.030)
            and rot_error < 0.080
        )
        intermediate_safe_replan = (
            state.grasp_intermediate_replan
            and state.intermediate_home_stage == 1
            and state.phase_step >= 120
            and _arms_safely_above_rail(env, tuning)
        )
        replan_ready = (
            state.stable_steps >= 4
            and (
                not state.grasp_intermediate_replan
                or intermediate_home_ready
                or intermediate_safe_replan
            )
        )
        yaw_fallback_ready = (
            not state.grasp_intermediate_replan
            and state.phase_step >= 40
        )
        if state.phase_step % 100 == 0 and state.grasp_intermediate_replan:
            print(
                "[flip] INTERMEDIATE_HOME "
                f"stage={state.intermediate_home_stage}, "
                f"position_error={pos_error:.3f} m, "
                f"rotation_error={rot_error:.3f} rad, "
                f"box_stable={state.stable_steps}"
            )
        if state.phase_step >= 20 and (replan_ready or yaw_fallback_ready):
            if intermediate_safe_replan and not intermediate_home_ready:
                print(
                    "[flip] INTERMEDIATE_HOME accepted by physical above-rail "
                    f"fallback after {state.phase_step} steps: "
                    f"position_error={pos_error:.3f} m, "
                    f"rotation_error={rot_error:.3f} rad"
                )
            _, spec = _box_spec(box)
            if _plan_next_manipulation(env, state, spec, tuning):
                print("[flip] safe replan complete: starting the next physical clamp")
                set_phase(state, Phase.CROSS_RAIL)
            else:
                set_phase(state, Phase.VERIFY)
        elif state.grasp_intermediate_replan and state.phase_step >= 2500:
            print(
                "[flip] intermediate startup-pose return timed out: "
                f"position_error={pos_error:.3f} m, "
                f"rotation_error={rot_error:.3f} rad"
            )
            set_phase(state, Phase.FAILED)
    elif state.phase == Phase.RETREAT_OUT and (
        (
            state.manipulation_kind == "yaw"
            and pos_error < 0.060
        )
        or (
            state.manipulation_kind != "yaw"
            and (
                pos_error < 0.060
                or (
                    state.phase_step >= 50
                    and _arms_safely_outside_rail(env, tuning)
                )
                or (
                    # 일부 전역 yaw에서는 redundant Cartesian IK가 한 wrist를
                    # steel rail 외곽보다 약 1 cm 안쪽에서 멈추지만, 두 physical
                    # pad는 이미 rail/box 위로 완전히 올라와 있다. Flip과 release가
                    # 끝난 뒤에도 exact lateral park pose만 1,500 step 기다리다가
                    # 성공 episode를 버리지 않는다. 정상 lateral retreat에는 먼저
                    # 기회를 주고, 200 step 뒤 active tool geometry가 안전 높이임을
                    # 다시 확인한 경우에만 conveyor 단계로 넘어간다.
                    state.phase_step >= 200
                    and _arms_safely_above_rail(env, tuning)
                )
            )
        )
    ):
        if pos_error >= 0.060:
            print(
                "[flip] RETREAT_OUT accepted by physical tool-clearance fallback "
                f"after {state.phase_step} steps: position_error={pos_error:.3f} m"
            )
        state.stable_steps = 0
        set_phase(state, Phase.POST_SETTLE)
    elif state.phase == Phase.POST_SETTLE:
        box = env.scene[state.box_name]
        _, spec = _box_spec(box)
        center_x = float(_box_center_w(box, spec)[0, 0])
        if state.belt_repositioning:
            if center_x <= _episode_station_x(env):
                _set_conveyor_speed(env, 0.0)
                state.belt_stopped = True
                state.belt_repositioning = False
                state.stable_steps = 0
                box.write_root_velocity_to_sim(torch.zeros((1, 6), device=box.device))
                print(f"[flip] conveyor reposition complete: center_x={center_x:.3f} m")
            else:
                # Runtime USD surface-velocity edits are not re-consumed by
                # this PhysX conveyor after it has been stopped.  Preserve the
                # same non-teleporting transport semantics by imposing only the
                # belt-axis velocity while collisions and angular dynamics stay
                # active.
                belt_velocity = box.data.root_vel_w.clone()
                belt_velocity[:, 0] = -args_cli.belt_speed_m_s
                box.write_root_velocity_to_sim(belt_velocity)
            return
        linear_speed = float(torch.linalg.vector_norm(box.data.root_lin_vel_w[0]).item())
        angular_speed = float(torch.linalg.vector_norm(box.data.root_ang_vel_w[0]).item())
        if linear_speed < tuning.settle_speed_m_s and angular_speed < tuning.settle_angular_speed_rad_s:
            state.stable_steps += 1
        else:
            state.stable_steps = 0
        if state.stable_steps >= tuning.settle_steps:
            score = _barcode_score(box)
            _print_box_status(env, state)
            print(
                f"[flip] post-settle: barcode_score={score:+.4f}, "
                f"attempts={state.manipulation_attempts}, roll_attempts={state.roll_attempts}"
            )
            if score > math.cos(math.radians(tuning.barcode_tolerance_deg)):
                set_phase(state, Phase.VERIFY)
            elif state.manipulation_attempts >= tuning.max_manipulation_attempts:
                print("[flip] manipulation attempt limit reached")
                set_phase(state, Phase.VERIFY)
            else:
                yaw_angle, _ = _choose_yaw_plan(box, spec, tuning)
                yaw_aligned = abs(yaw_angle) <= math.radians(tuning.yaw_tolerance_deg)
                if yaw_aligned and center_x > _episode_station_x(env) + 0.015:
                    state.belt_repositioning = True
                    state.belt_stopped = False
                    state.stable_steps = 0
                    _set_conveyor_speed(env, -args_cli.belt_speed_m_s)
                    print(
                        f"[flip] conveyor reposition: center_x={center_x:.3f} -> "
                        f"{_episode_station_x(env):.3f} m before roll"
                    )
                else:
                    _prepare_or_fail = _plan_next_manipulation(env, state, spec, tuning)
                    set_phase(state, Phase.APPROACH if _prepare_or_fail else Phase.VERIFY)
    elif state.phase == Phase.VERIFY:
        box = env.scene[state.box_name]
        score = _barcode_score(box)
        threshold = math.cos(math.radians(tuning.barcode_tolerance_deg))
        print(f"[flip] verification score={score:+.4f}, required>{threshold:.4f}")
        if score > threshold:
            if state.manipulation_attempts == 0 and args_cli.debug_button_only:
                # 물리 button 위치/joint/IK만 빠르게 검증하는 비공개 smoke 경로다.
                # 실제 dataset 수집에서는 이 flag를 쓰지 않으며 barcode-up은 아래
                # 정상 branch처럼 arm/button no-op이어야 한다.
                print("[flip-button] DEBUG ONLY: bypassing flip to test south button")
                _set_conveyor_speed(env, 0.0)
                state.belt_stopped = True
                _prepare_completion_button_targets(env, state)
                set_phase(state, Phase.BUTTON_APPROACH)
                return
            if state.manipulation_attempts == 0:
                # Barcode-up input은 기존 task contract대로 어떤 arm motion도 하지
                # 않는다. Button은 실제 flip을 수행한 episode의 완료 확인 동작이다.
                print(
                    "[flip] barcode was already up at spawn; no flip and no button press required"
                )
                set_phase(state, Phase.DONE)
                return
            # 플립 직후 자세에서 바로 가까운 button으로 이동한다. 장식 frame과
            # pedestal은 visual-only이고 빨간 spring cap만 충돌하므로, box 조작
            # 경로를 가로막지 않으면서 불필요한 home-return 동작도 dataset에
            # 추가하지 않는다.
            _set_conveyor_speed(env, 0.0)
            state.belt_stopped = True
            if args_cli.completion_vlm_endpoint:
                set_phase(state, Phase.VLM_VERIFY)
            else:
                _prepare_completion_button_targets(env, state)
                set_phase(state, Phase.BUTTON_APPROACH)
        else:
            set_phase(state, Phase.FAILED)
    elif state.phase == Phase.VLM_VERIFY:
        if state.phase_step % 50 != 10:
            return
        from isaaclab_tasks.manager_based.vla.groot.FlipBoxes_v2.external_vlm_planner import ExternalVlmPlannerClient
        client = ExternalVlmPlannerClient(args_cli.completion_vlm_endpoint,
            timeout_s=args_cli.face_vlm_timeout_s,
            bearer_token=os.environ.get(args_cli.face_vlm_token_env) or None)
        images = _coordinator_camera_images(env)
        state.completion_vlm_requests += 1
        event_root = Path("logs/flipboxes_v2/vlm_completion") / str(time.time_ns())
        event_root.mkdir(parents=True, exist_ok=False)
        state.completion_vlm_event_paths.append(str(event_root))
        import cv2
        for camera, rgb in images.items():
            cv2.imwrite(str(event_root / f"{camera}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        try:
            result = client.plan_completion(images)
            if state.staged_memory is not None:
                state.staged_memory.accept_completion(result, image_frame=state.task_frame)
        except Exception as exc:
            result = {"error": f"{type(exc).__name__}: {exc}"}
        state.completion_vlm_result = result
        (event_root / "response.json").write_text(json.dumps(result, indent=2) + "\n")
        print("[flip-vlm-completion] " + json.dumps(result, sort_keys=True), flush=True)
        if result.get("task_complete") is True:
            print("[flip-vlm-completion] south: press the button; north: hold current pose")
            _prepare_completion_button_targets(env, state)
            set_phase(state, Phase.BUTTON_APPROACH)
        elif state.completion_vlm_requests >= 3:
            print("[flip-vlm-completion] no visual approval; button was not commanded")
            set_phase(state, Phase.FAILED)
    elif state.phase == Phase.VLM_REPLAN:
        if state.phase_step % 50 != 10:
            return
        from isaaclab_tasks.manager_based.vla.groot.FlipBoxes_v2.external_vlm_planner import ExternalVlmPlannerClient
        import cv2
        images = _coordinator_camera_images(env)
        event_root = Path("logs/flipboxes_v2/vlm_reveal") / str(time.time_ns())
        event_root.mkdir(parents=True, exist_ok=False)
        state.reveal_vlm_event_paths.append(str(event_root))
        for camera, rgb in images.items():
            cv2.imwrite(str(event_root / f"{camera}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        state.reveal_vlm_requests += 1
        result = None
        try:
            client = ExternalVlmPlannerClient(args_cli.completion_vlm_endpoint,
                timeout_s=args_cli.face_vlm_timeout_s,
                bearer_token=os.environ.get(args_cli.face_vlm_token_env) or None)
            result = client.plan_approach({name: cv2.resize(rgb, (224, 224)) for name, rgb in images.items()})
            if result["barcode_status"] != "side_visible":
                raise ValueError("Reveal needs a visible side barcode before L-face regrasp")
            labels = result["visible_face_labels"]
            targets = {a: result["targets"][a]["target_key"] for a in ("north", "south")}
            # Teacher geometry converts the VLM's visible keys into Cartesian
            # contact frames; it never replaces a wrong VLM prediction.
            geometry = _oracle_face_assignment_dict(env, source="post_reveal_teacher_geometry")
            by_key = {f["visual_key"]: (face_id, f) for face_id, f in geometry["faces"].items()}
            if any(by_key[key][1]["semantic_label"] != "L" for key in targets.values()):
                raise ValueError("Fresh VLM selected a non-L face; regrasp was not commanded")
            state.staged_memory.accept_visible_plan(labels, targets, image_frame=state.task_frame)
            physical_face, face = by_key[targets["north"]]
            normal = face["local_normal"]
            state.task_contact_face_axis = max(range(3), key=lambda i: abs(normal[i]))
            state.task_north_face_sign = float(normal[state.task_contact_face_axis])
            state.task_barcode_status = "side_visible"
            state.grasp_face_assignment = geometry
            for agent, key in targets.items():
                face_id, selected = by_key[key]
                target = state.grasp_face_assignment["targets"][agent]
                target.update(target_face_id=face_id, target_visual_key=key,
                              target_world_normal=selected["world_normal"],
                              target_world_center=selected["world_center"],
                              distance_m=geometry["agent_face_distances_m"][agent][face_id])
            state.grasp_face_assignment["assignment_cost_m"] = sum(
                t["distance_m"] for t in state.grasp_face_assignment["targets"].values())
            state.communication_memory = DualAgentMemoryBank()
            state.communication_ready_arrival_steps.clear()
            state.communication_first_ready_agent = None
            state.communication_approach_steps_by_agent.clear()
            state.communication_ready_hold_poses.clear()
            state.measured_teacher_clamp = None
            state.physical_controller = None
            state.physical_last_measurement = None
            state.grasp_align_complete = False
            state.grasp_align_goal_quat = None
            state.grasp_align_goal_center = None
            _, spec = _box_spec(env.scene[state.box_name])
            if not _plan_next_manipulation(env, state, spec, tuning):
                raise ValueError("Reveal unexpectedly reached final pose without the required L regrasp")
            # Re-approach from the actual released pose. The same physical pair
            # can become the L pair after reveal; no home detour is required.
            for agent in ("north", "south"):
                pos, quat = _controlled_frame_pose_w(env, f"{agent}_right_arm")
                setattr(state, f"{agent}_inside_high_pos", pos.detach().clone())
                setattr(state, f"{agent}_rail_quat", quat.detach().clone())
            _set_attached_pad_collision(env, True)
            (event_root / "response.json").write_text(json.dumps(result, indent=2) + "\n")
            print("[flip-vlm-reveal] new grasp READY=00: " + json.dumps(state.staged_memory.snapshot()), flush=True)
            set_phase(state, Phase.DESCEND)
        except Exception as exc:
            (event_root / "response.json").write_text(json.dumps({"error": str(exc), "response": result}, indent=2) + "\n")
            print(f"[flip-vlm-reveal] {type(exc).__name__}: {exc}", flush=True)
            if state.reveal_vlm_requests >= 3:
                set_phase(state, Phase.FAILED)
    elif state.phase == Phase.BUTTON_APPROACH:
        if state.phase_step % 50 == 0:
            print(
                f"[flip-button] approach position_error={pos_error:.3f} m, "
                f"rotation_error={rot_error:.3f} rad"
            )
        # 긴 pad를 수직으로 세운 자세의 DLS steady-state 오차가 약 3.6 cm다.
        # 접근점은 cap보다 8 cm 위이므로 4.5 cm 허용에서도 접촉 전 clearance가
        # 남는다. 실제 성공은 이 target tolerance가 아니라 joint 10 mm travel이다.
        # Assisted pad는 flip 직후의 reachable quaternion을 그대로 유지한다.
        # Cartesian DLS가 button까지 큰 translation을 수행하는 동안 redundant
        # wrist branch에서 약 0.4 rad 잔차를 남길 수 있지만, 8 cm 수직 clearance와
        # 실제 spring-joint travel gate가 있으므로 이 잔차가 성공을 위조하지 않는다.
        # 목표 도달 판정만 완화하고 최종 성공은 여전히 cap의 10 mm 물리 이동이다.
        button_rotation_tolerance = 0.50 if (_scripted_clamp_enabled() or args_cli.physical_contact_align) else 0.20
        if (
            state.phase_step >= 20
            and pos_error < 0.045
            and rot_error < button_rotation_tolerance
        ):
            state.stable_steps = 0
            if _scripted_clamp_enabled():
                # GRASP_RELEASE_ESCAPE에서 box를 건드리지 않도록 pad collider를
                # 꺼 둔 채 button 위까지 이동했다. 이제 parcel과 충분히 떨어진
                # 위치에서 south collider만 다시 켜 실제 red cap contact를 만든다.
                _set_attached_pad_collision(env, True, ("south_right_arm",))
            print("[flip-button] south pad is above the red completion button")
            set_phase(state, Phase.BUTTON_PRESS)
    elif state.phase == Phase.BUTTON_PRESS:
        depth = float(flip_button_press_depth(env)[0, 0].item())
        state.button_max_press_depth_m = max(state.button_max_press_depth_m, depth)
        if depth >= FLIP_BUTTON_PUSH_DEPTH_M:
            state.stable_steps += 1
        else:
            state.stable_steps = 0
        if state.phase_step % 20 == 0:
            print(
                f"[flip-button] pressing: depth={depth:.4f} m, "
                f"required={FLIP_BUTTON_PUSH_DEPTH_M:.4f} m, "
                f"stable={state.stable_steps}/3"
            )
        if state.stable_steps >= 3:
            box = env.scene[state.box_name]
            score = _barcode_score(box)
            threshold = math.cos(math.radians(tuning.barcode_tolerance_deg))
            if (state.button_north_max_error_m > 0.003
                    or state.button_north_max_rotation_rad > math.radians(3.0)
                    or state.button_north_max_joint_error_rad > math.radians(0.5)):
                print(f"[flip-button] north hold violated: position={state.button_north_max_error_m:.5f} m, "
                      f"rotation={math.degrees(state.button_north_max_rotation_rad):.3f} deg, "
                      f"joint={math.degrees(state.button_north_max_joint_error_rad):.3f} deg")
                set_phase(state, Phase.FAILED)
            elif score <= threshold:
                print(
                    "[flip-button] button was pressed but barcode-up orientation was lost: "
                    f"score={score:+.4f}, required>{threshold:.4f}"
                )
                set_phase(state, Phase.FAILED)
            else:
                print(
                    "[flip-button] south physically pressed the completion button: "
                    f"depth={depth:.4f} m, barcode_score={score:+.4f}"
                    f", north_hold_error={state.button_north_max_error_m:.5f} m"
                    f", north_joint_error={math.degrees(state.button_north_max_joint_error_rad):.4f} deg"
                )
                if state.staged_memory is not None and args_cli.completion_vlm_endpoint:
                    state.staged_memory.mark_button_pressed(depth_m=depth,
                                                           north_hold_error_m=state.button_north_max_error_m)
                    print("[flip-task-memory] " + json.dumps(state.staged_memory.snapshot()), flush=True)
                set_phase(state, Phase.DONE)
    elif state.phase == Phase.BELT_EXIT:
        box = env.scene[state.box_name]
        _, spec = _box_spec(box)
        center_x = float(_box_center_w(box, spec)[0, 0])
        exit_x = _episode_station_x(env) - args_cli.belt_exit_distance_m
        if not state.belt_stopped:
            if center_x <= exit_x:
                _set_conveyor_speed(env, 0.0)
                state.belt_stopped = True
                state.stable_steps = 0
                velocity = box.data.root_vel_w.clone()
                velocity[:, 0] = 0.0
                box.write_root_velocity_to_sim(velocity)
                print(
                    f"[flip] conveyor exit reached: center_x={center_x:.3f}, "
                    f"target<={exit_x:.3f} m"
                )
            else:
                _drive_active_box_with_conveyor(env, -args_cli.belt_speed_m_s)
            return

        linear_speed = float(torch.linalg.vector_norm(box.data.root_lin_vel_w[0]).item())
        angular_speed = float(torch.linalg.vector_norm(box.data.root_ang_vel_w[0]).item())
        if linear_speed < tuning.settle_speed_m_s and angular_speed < tuning.settle_angular_speed_rad_s:
            state.stable_steps += 1
        else:
            state.stable_steps = 0
        if state.stable_steps >= tuning.settle_steps:
            score = _barcode_score(box)
            threshold = math.cos(math.radians(tuning.barcode_tolerance_deg))
            if score > threshold:
                print(
                    f"[flip] conveyor cycle complete: entry={args_cli.belt_entry_distance_m:.3f} m, "
                    f"exit={args_cli.belt_exit_distance_m:.3f} m, barcode_score={score:+.4f}"
                )
                set_phase(state, Phase.DONE)
            else:
                print(
                    f"[flip] barcode orientation was lost during conveyor exit: "
                    f"score={score:+.4f}, required>{threshold:.4f}"
                )
                set_phase(state, Phase.FAILED)

    motion_phases = {
        Phase.APPROACH,
        Phase.ALIGN,
        Phase.CROSS_RAIL,
        Phase.DESCEND,
        Phase.CONTACT,
        Phase.LIFT,
        Phase.GRASP_CLOSE,
        Phase.GRASP_ALIGN,
        Phase.GRASP_LIFT,
        Phase.GRASP_FLIP,
        Phase.GRASP_RELEASE,
        Phase.GRASP_RELEASE_ESCAPE,
        Phase.YAW_PUSH,
        Phase.ROLL_PUSH,
        Phase.RETRACT_CONTACT,
        Phase.SECURE_TOP,
        Phase.CLEAR_SUPPORT,
        Phase.SET_DOWN,
        Phase.CLEAR_TOP,
        Phase.RETREAT_UP,
        Phase.REPLAN_INSIDE,
        Phase.RETREAT_OUT,
        Phase.BUTTON_APPROACH,
        Phase.BUTTON_PRESS,
    }
    # 대부분의 Cartesian phase는 1,500-step 공통 안전 제한을 쓴다. 다만
    # physical pad GRASP_FLIP은 위의 phase 전용 판정이 local-X face clamp에
    # 2,000 step, local-Y face clamp에 2,200 step을 의도적으로 허용한다.
    # Barcode-down의 첫 intermediate quarter turn은 full-yaw 조건에서 정적
    # 마찰 경계를 넘는 데 최대 3,600 step을 별도로 허용한다. 이 상한은
    # 실제 두 pad 접촉이 유지되고 measured orientation이 개선되는 어려운 yaw
    # branch의 안전 여유이며, 90도 side-plane 조건에 도달하면 즉시 끝난다.
    # 공통 제한을 그대로 먼저 적용하면 phase 전용 timeout에 절대 도달하지
    # 못하고, barcode score가 계속 증가하는 정상 회전을 1,500 step에서
    # 잘라낸다. 성공 tolerance는 바꾸지 않고 이 phase에만 기존의 더 긴
    # 물리 접촉 시간을 사용한다.
    motion_timeout_steps = tuning.max_motion_steps
    if state.phase == Phase.BUTTON_PRESS and (_scripted_clamp_enabled() or args_cli.physical_contact_align):
        # The physical cap was still moving monotonically (7.5 mm at step
        # 1,500) in a valid post-flip wrist branch. Give the Cartesian press
        # enough time to reach the unchanged 10 mm joint-travel success gate.
        motion_timeout_steps = 2500
    if state.phase == Phase.REPLAN_INSIDE and state.grasp_intermediate_replan:
        motion_timeout_steps = 2500
    if state.phase == Phase.GRASP_FLIP and getattr(args_cli, "pad_mode", False):
        motion_timeout_steps = (
            3600
            if state.grasp_intermediate_replan
            else (
                2800
                if state.grasp_two_stage_episode
                else (2200 if state.pad_contact_face_axis == 1 else 2000)
            )
        )
    if state.phase in motion_phases and state.phase_step > motion_timeout_steps:
        print(f"[flip] {state.phase.name} timed out")
        _print_motion_status(env, state, tuning)
        set_phase(state, Phase.FAILED)


def _print_box_status(env, state: FlipState) -> None:
    name = state.box_name or _active_box_name(env)
    if name is None:
        print("[flip] no active box")
        return
    box = env.scene[name]
    asset_name, spec = _box_spec(box)
    center = _box_center_w(box, spec)[0]
    normal = _barcode_normal_w(box)[0]
    print(
        f"[flip] {name}/{asset_name}: center={tuple(round(float(v), 4) for v in center)}, "
        f"barcode_normal={tuple(round(float(v), 4) for v in normal)}, score={float(normal[2]):+.4f}"
    )


DATA_CAMERA_NAMES = (
    "north_wrist_camera",
    "south_wrist_camera",
    "north_rear_camera",
    "south_rear_camera",
)
# VLA agent용 세-view 입력과 분리된 coordinator 전용 고정 camera다. 일반 pinhole
# camera 하나는 convex box의 최대 세 면만 볼 수 있으므로, 상자 중심의 네 대각선
# 상부에서 본 네 RGB의 합집합으로 world bottom을 제외한 다섯 면을 모두 덮는다.
COORDINATOR_CAMERA_NAMES = (
    "vlm_northeast_camera",
    "vlm_northwest_camera",
    "vlm_southeast_camera",
    "vlm_southwest_camera",
)
ALL_CAMERA_NAMES = DATA_CAMERA_NAMES + COORDINATOR_CAMERA_NAMES
DATA_CAMERA_FEATURES = {
    "north_wrist_camera": "north_wrist_rgb",
    "south_wrist_camera": "south_wrist_rgb",
    "north_rear_camera": "north_rear_rgb",
    "south_rear_camera": "south_rear_rgb",
}


def _configure_data_cameras(env_cfg) -> None:
    """VLA용 네 camera와 다섯 box 면을 덮는 coordinator용 네 camera를 주입한다."""

    if args_cli.camera_width <= 0 or args_cli.camera_height <= 0:
        raise ValueError("--camera_width and --camera_height must be greater than zero.")

    # Physics/controller always run at 50 Hz. During demonstration collection
    # the saved image/action rows may intentionally be subsampled with
    # ``--demo_record_every``; update the cameras on exactly that same clock so
    # an expensive eight-camera render is not repeated for frames that can
    # never enter the dataset. Policy/evaluation mode keeps every-step updates.
    camera_update_period_s = (
        0.02 * args_cli.demo_record_every
        if args_cli.demo_output_dir is not None
        else 0.0
    )

    def wrist_camera(prim_path: str, lateral_offset_m: float) -> CameraCfg:
        # The optical +Z axis follows panda_hand +Z toward the yellow pad.  A
        # lateral mount outside the 75 mm pad silhouette lets the camera see
        # the contacted face instead of looking into the back of the pad.
        #
        # ``_fingertip_quaternion_for_direction`` builds both hand frames from
        # the same world-up reference, so panda_hand local +X points up in the
        # world for the north and the south arm alike.  The base mirror is not
        # reflected here: a negative lateral offset would hang the camera below
        # the wrist and fill the frame with conveyor steel.  Keep both offsets
        # positive so the two wrist streams share one viewpoint convention.
        return CameraCfg(
            prim_path=prim_path,
            update_period=camera_update_period_s,
            height=args_cli.camera_height,
            width=args_cli.camera_width,
            # VLA observations use RGB only. Depth is rendered on the four
            # coordinator cameras below solely for face-visibility labels;
            # requesting it on every wrist/rear frame doubled unnecessary
            # render work during the bounded physical-episode collection.
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=18.0,
                focus_distance=400.0,
                horizontal_aperture=20.955,
                clipping_range=(0.03, 2.5),
            ),
            offset=CameraCfg.OffsetCfg(
                pos=(lateral_offset_m, 0.0, 0.085),
                rot=(1.0, 0.0, 0.0, 0.0),
                convention="ros",
            ),
            update_latest_camera_pose=True,
        )

    env_cfg.scene.north_wrist_camera = wrist_camera(
        "{ENV_REGEX_NS}/RobotNorthRight/panda_hand/NorthWristDataCamera",
        +0.055,
    )
    env_cfg.scene.south_wrist_camera = wrist_camera(
        "{ENV_REGEX_NS}/RobotSouthRight/panda_hand/SouthWristDataCamera",
        +0.055,
    )

    def rear_camera(
        prim_path: str,
        pos: tuple[float, float, float],
        rot: tuple[float, float, float, float],
    ) -> CameraCfg:
        # These two cameras are mirrored three-quarter views from behind each
        # robot.  Raising and offsetting them slightly along -X prevents the
        # near robot from hiding the box while retaining the robot itself,
        # both arms, and the conveyor in the overview frame.  With the
        # "world" camera convention, local +X is forward and +Z is up.
        return CameraCfg(
            prim_path=prim_path,
            update_period=camera_update_period_s,
            height=args_cli.camera_height,
            width=args_cli.camera_width,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=18.0,
                focus_distance=400.0,
                horizontal_aperture=20.955,
                clipping_range=(0.10, 10.0),
            ),
            offset=CameraCfg.OffsetCfg(
                pos=pos,
                rot=rot,
                convention="world",
            ),
            update_latest_camera_pose=True,
        )

    # Both cameras look at the shared manipulation volume near
    # (-1.70, 0.00, 0.92).  The -X offset keeps the box beside, rather than
    # directly behind, the foreground robot in each image.
    env_cfg.scene.north_rear_camera = rear_camera(
        "{ENV_REGEX_NS}/NorthRearDataCamera",
        (-3.70, +2.70, 2.25),
        (0.877280, +0.084278, 0.167310, -0.441909),
    )
    env_cfg.scene.south_rear_camera = rear_camera(
        "{ENV_REGEX_NS}/SouthRearDataCamera",
        (-3.70, -2.70, 2.25),
        (0.877280, -0.084278, 0.167310, +0.441909),
    )

    def coordinator_camera(
        prim_path: str,
        pos: tuple[float, float, float],
        rot: tuple[float, float, float, float],
    ) -> CameraCfg:
        # 네 camera 모두 station center (-1.70, 0.00, 0.92)를 본다. local +X가
        # forward인 Isaac ``world`` convention quaternion이며, 높은 대각선 view라
        # 한 view마다 top+두 side를 보고 반대편 view와 합쳐 side 네 면을 모두 본다.
        return CameraCfg(
            prim_path=prim_path,
            update_period=camera_update_period_s,
            height=args_cli.camera_height,
            width=args_cli.camera_width,
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=45.0,
                focus_distance=400.0,
                horizontal_aperture=20.955,
                clipping_range=(0.10, 10.0),
            ),
            offset=CameraCfg.OffsetCfg(pos=pos, rot=rot, convention="world"),
            update_latest_camera_pose=True,
        )

    env_cfg.scene.vlm_northeast_camera = coordinator_camera(
        "{ENV_REGEX_NS}/VlmNortheastCamera",
        (-0.35, +1.65, 2.80),
        (0.40057586, +0.31947769, +0.15139381, -0.84531231),
    )
    env_cfg.scene.vlm_northwest_camera = coordinator_camera(
        "{ENV_REGEX_NS}/VlmNorthwestCamera",
        (-3.05, +1.65, 2.80),
        (0.84531231, +0.15139381, +0.31947769, -0.40057586),
    )
    env_cfg.scene.vlm_southeast_camera = coordinator_camera(
        "{ENV_REGEX_NS}/VlmSoutheastCamera",
        (-0.35, -1.65, 2.80),
        (0.40057586, -0.31947769, +0.15139381, +0.84531231),
    )
    env_cfg.scene.vlm_southwest_camera = coordinator_camera(
        "{ENV_REGEX_NS}/VlmSouthwestCamera",
        (-3.05, -1.65, 2.80),
        (0.84531231, -0.15139381, +0.31947769, +0.40057586),
    )
    env_cfg.num_rerenders_on_reset = max(env_cfg.num_rerenders_on_reset, 3)
    print(
        "[flip] data cameras configured: "
        f"vla={DATA_CAMERA_NAMES}, coordinator={COORDINATOR_CAMERA_NAMES}, "
        f"resolution={args_cli.camera_width}x{args_cli.camera_height}, "
        f"update_period={camera_update_period_s:.3f}s, "
        "outputs=(vla:rgb, coordinator:rgb+distance_to_image_plane)"
    )


def _report_data_cameras(env) -> None:
    """Print the instantiated camera tensors available to a data recorder."""

    for name in ALL_CAMERA_NAMES:
        camera = env.scene[name]
        outputs = {
            key: tuple(value.shape)
            for key, value in camera.data.output.items()
        }
        print(f"[flip] camera ready: {name}, tensors={outputs}")


def _flatten_policy_observation(obs) -> torch.Tensor:
    """Return the single-environment policy vector without changing its ordering."""

    if isinstance(obs, tuple):
        obs = obs[0]
    value = obs["policy"] if isinstance(obs, dict) and "policy" in obs else obs
    if isinstance(value, dict):
        value = torch.cat([item.reshape(item.shape[0], -1) for item in value.values()], dim=-1)
    return value[0].detach().cpu().float().reshape(-1)


def _camera_rgb(env, camera_name: str) -> np.ndarray:
    image = env.scene[camera_name].data.output["rgb"][0].detach().cpu().numpy()
    image = np.asarray(image[..., :3])
    if image.dtype != np.uint8:
        if image.max(initial=0.0) <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(image)


def _coordinator_camera_images(env) -> dict[str, np.ndarray]:
    """VLM 전용 네 고정 camera의 같은 simulation frame RGB를 반환한다."""

    return {name: _camera_rgb(env, name) for name in COORDINATOR_CAMERA_NAMES}


def _camera_face_labels(env, assignment: dict, box, spec: BoxSpec) -> dict:
    """현재 box/camera pose로 polygon과 depth-verified RGB 가시성을 만든다.

    단순 front-facing polygon은 robot/link가 box를 가려도 보인다고 판정한다. 각
    polygon pixel ray와 실제 face plane의 예상 optical-Z를 계산하고 camera depth와
    맞는 pixel 비율을 추가해, VLM 입력 RGB에 그 physical face가 실제로 드러났는지
    별도로 기록한다.
    """

    calibrations = {}
    for camera_name in COORDINATOR_CAMERA_NAMES:
        camera = env.scene[camera_name]
        height, width = camera.data.image_shape
        calibrations[camera_name] = {
            "position_w": camera.data.pos_w[0].detach().cpu().numpy(),
            "quaternion_wxyz_ros": camera.data.quat_w_ros[0].detach().cpu().numpy(),
            "intrinsics": camera.data.intrinsic_matrices[0].detach().cpu().numpy(),
            "image_width": int(width),
            "image_height": int(height),
        }
    labels = project_face_assignment_to_cameras(
        assignment=assignment,
        box_center_w=_box_center_w(box, spec)[0].detach().cpu().numpy(),
        box_quaternion_wxyz=box.data.root_quat_w[0].detach().cpu().numpy(),
        half_extents_b=spec.half_extents_b,
        cameras=calibrations,
    )
    box_center = _box_center_w(box, spec)[0].detach().cpu().numpy()
    box_rotation = quaternion_wxyz_to_matrix(
        box.data.root_quat_w[0].detach().cpu().numpy()
    )
    half_extents = np.asarray(spec.half_extents_b, dtype=np.float64)
    # 45 mm camera가 약 2.8 m 떨어져 있으므로 2% 상대 tolerance는 5 cm가 넘어
    # pre-contact pad까지 face로 오인한다. 0.5%(약 1.4 cm)와 12 mm absolute
    # tolerance만 허용하고, 작은 틈이 아니라 polygon의 25% 이상을 요구한다.
    absolute_depth_tolerance_m = 0.012
    relative_depth_tolerance = 0.005
    minimum_pixels = 64
    minimum_fraction = 0.25
    for camera_name, camera_labels in labels.items():
        camera = env.scene[camera_name]
        depth = camera.data.output["distance_to_image_plane"][0].detach().cpu().numpy()
        depth = np.asarray(depth, dtype=np.float64).squeeze()
        height = int(camera_labels["image_height"])
        width = int(camera_labels["image_width"])
        if depth.shape != (height, width):
            raise RuntimeError(
                f"{camera_name} depth shape {depth.shape} != RGB label shape {(height, width)}"
            )
        camera_position = np.asarray(camera_labels["position_w"], dtype=np.float64)
        for face_id, face in camera_labels["faces"].items():
            polygon = np.asarray(face["clipped_polygon_uv"], dtype=np.float64)
            depth_report = {
                "depth_occlusion_checked": False,
                "geometric_polygon_pixel_count": 0,
                "depth_visible_pixel_count": 0,
                "depth_visible_pixel_fraction": 0.0,
                "visible_in_rgb": False,
            }
            if bool(face["visible_in_camera"]) and polygon.shape[0] >= 3:
                local_normal = np.asarray(
                    assignment["faces"][face_id]["local_normal"], dtype=np.float64
                )
                axis = int(np.argmax(np.abs(local_normal)))
                world_normal = box_rotation @ local_normal
                face_center = box_center + box_rotation @ (
                    local_normal * half_extents[axis]
                )
                depth_report = verify_polygon_depth_visibility(
                    polygon_uv=polygon,
                    depth_image=depth,
                    intrinsics=camera_labels["intrinsics"],
                    camera_position_w=camera_position,
                    camera_quaternion_wxyz_ros=camera_labels["quaternion_wxyz_ros"],
                    face_center_w=face_center,
                    face_normal_w=world_normal,
                    absolute_tolerance_m=absolute_depth_tolerance_m,
                    relative_tolerance=relative_depth_tolerance,
                    minimum_visible_pixel_count=minimum_pixels,
                    minimum_visible_pixel_fraction=minimum_fraction,
                )
            face.update(depth_report)
    return labels


def _oracle_face_assignment_dict(env, *, source: str) -> dict:
    """안정된 현재 scene pose에서 공통 v2 face-assignment JSON을 만든다."""

    box_name = _active_box_name(env)
    if box_name is None:
        raise RuntimeError("Cannot assign FlipBoxes faces without an active box")
    box = env.scene[box_name]
    _, spec = _box_spec(box)
    center = _box_center_w(box, spec)[0].detach().cpu().numpy()
    quaternion = box.data.root_quat_w[0].detach().cpu().numpy()
    # Hidden-barcode reveal minimizes motion from the current wrists. Visible
    # L-face allocation retains the station convention. The selected physical
    # pair is latched for this grasp and is never recomputed while approaching.
    agent_positions = {
        agent: (_controlled_frame_pose_w(env, f"{agent}_right_arm")[0][0]
                if args_cli.contact_align_before_flip and _barcode_score(box) < -0.9
                else env.scene[f"robot_{agent}_right"].data.root_pos_w[0])
        .detach()
        .cpu()
        .numpy()
        for agent in ("north", "south")
    }
    return assign_task_faces(
        box_center_w=center,
        box_quaternion_wxyz=quaternion,
        half_extents_b=spec.half_extents_b,
        agent_reference_positions_w=agent_positions,
        source=source,
    ).as_dict()


def _external_face_plan_audit(expected: dict, predicted: dict) -> dict:
    """외부 VLM 결과를 oracle과 비교하되 policy 입력/동작에는 사용하지 않는다.

    이 함수의 반환값은 held-out 평가 log에만 기록한다. ``predicted``는 이미 네 RGB로
    생성된 뒤이며, ``expected``를 coordinator request나 VLA instruction에 섞지 않는다.
    따라서 external-VLM 방식의 독립성을 보존하면서 label과 최소거리 일대일 배정의
    정확도를 trial별로 증명할 수 있다.
    """

    expected_labels = {
        face["visual_key"]: face["semantic_label"]
        for face in expected["faces"].values()
        if bool(face["image_label_enabled"])
    }
    expected_targets = {
        agent: target["target_visual_key"]
        for agent, target in expected["targets"].items()
    }
    predicted_targets = {
        agent: target["target_key"]
        for agent, target in predicted["targets"].items()
    }
    status_match = (
        predicted["barcode_status"] == expected["barcode_status"]
        and bool(predicted["requires_flip"]) == bool(expected["requires_flip"])
    )
    label_match = predicted["visible_face_labels"] == expected_labels
    target_match = predicted_targets == expected_targets
    return {
        "assignment_match": bool(status_match and label_match and target_match),
        "status_match": bool(status_match),
        "label_match": bool(label_match),
        "target_match": bool(target_match),
        "expected_barcode_status": expected["barcode_status"],
        "predicted_barcode_status": predicted["barcode_status"],
        "expected_labels": expected_labels,
        "predicted_labels": predicted["visible_face_labels"],
        "expected_targets": expected_targets,
        "predicted_targets": predicted_targets,
        # 이것은 simulator ground truth가 아니라 Qwen이 네 입력 영상을 각각 읽고
        # 반환한 원래 approach semantic evidence다. Held-out 감사가 실제 VLM 출력의
        # 카메라별 근거를 보존·검증할 수 있도록 그대로 기록한다.
        "predicted_barcode_evidence_by_camera": predicted.get(
            "barcode_evidence_by_camera"
        ),
    }


def _log_policy_language(
    *, source: str, event: str, memory: np.ndarray, instructions: dict[str, str]
) -> None:
    """Preserve the exact per-agent language selected for the next GR00T request.

    This is evaluation provenance only: it neither edits the language nor gates an arm
    action.  A single JSON record lets the offline completion audit prove that the two
    agents received their distinct approach targets and that flip language was activated
    only after the shared READY memory reached ``(1,1)``.
    """

    if source not in {"oracle", "external_vlm"}:
        raise ValueError(f"Unsupported policy-language source: {source!r}")
    if event not in {"approach", "flip"}:
        raise ValueError(f"Unsupported policy-language event: {event!r}")
    if set(instructions) != {"north", "south"}:
        raise ValueError("Policy language must contain exactly north and south")
    memory_values = np.asarray(memory, dtype=np.float32).reshape(-1)
    if memory_values.shape != (2,):
        raise ValueError(f"READY memory must have shape (2,), got {memory_values.shape}")
    payload = {
        "source": source,
        "event": event,
        "memory": [int(value >= 0.5) for value in memory_values],
        "instructions": {
            agent: str(instructions[agent]).strip() for agent in ("north", "south")
        },
    }
    if any(not text for text in payload["instructions"].values()):
        raise ValueError("Policy language instructions must not be empty")
    print(
        "[flip-policy-language] "
        + json.dumps(payload, sort_keys=True, separators=(",", ":")),
        flush=True,
    )


_CONTACT_OR_LATER_PHASES = {
    Phase.CONTACT,
    Phase.LIFT,
    Phase.GRASP_CLOSE,
    Phase.GRASP_ALIGN,
    Phase.GRASP_LIFT,
    Phase.GRASP_FLIP,
    Phase.GRASP_RELEASE,
    Phase.GRASP_RELEASE_ESCAPE,
    Phase.YAW_PUSH,
    Phase.ROLL_PUSH,
    Phase.RELEASE,
    Phase.RETRACT_CONTACT,
    Phase.SECURE_TOP,
    Phase.CLEAR_SUPPORT,
    Phase.SET_DOWN,
    Phase.CLEAR_TOP,
    Phase.RETREAT_UP,
    Phase.REPLAN_INSIDE,
    Phase.RETREAT_OUT,
    Phase.POST_SETTLE,
    Phase.VERIFY,
    Phase.VLM_VERIFY,
    Phase.VLM_REPLAN,
    Phase.BUTTON_APPROACH,
    Phase.BUTTON_PRESS,
    Phase.DONE,
}


def _teacher_ready_tokens(
    env,
    state: FlipState,
    tuning: Tuning,
    pos_error: float,
    rot_error: float,
) -> np.ndarray:
    """현재 frame에서 각 teacher agent가 publish할 READY action label을 계산한다.

    ALIGN 중에는 각 end-effector가 자기 pre-contact pose에 개별적으로 도착했는지를
    본다. 한 agent가 먼저 도착하면 그 agent만 1이고, global teacher는 원래처럼
    나머지 agent가 도착할 때까지 같은 pre-contact target을 유지한다. contact 이후
    phase에서는 수치 tolerance의 한 frame 흔들림으로 token label이 꺼지지 않게 둘 다
    1을 유지한다. 실제 latch는 env.step 뒤 memory bank에 반영하므로 현재 observation에
    자신의 미래 token이 미리 들어가는 label leakage가 없다.
    """

    if not state.communication_teacher_enabled:
        return np.zeros(2, dtype=np.float32)
    # 처음부터 barcode가 위인 episode는 SETTLE 직후 VERIFY를 한 frame 거친 뒤
    # DONE이 된다. VERIFY가 일반적으로 contact 이후 phase라는 이유만으로 여기서
    # READY=[1,1]을 내보내면, 실제로 어느 arm도 접근하지 않은 no-op 영상에 가짜
    # READY label이 붙는다. manipulation attempt가 한 번도 없었던 VERIFY/DONE은
    # 명시적인 no-op terminal 경로이므로 bank와 action token을 끝까지 00으로 둔다.
    if (
        state.manipulation_attempts == 0
        and state.phase in {Phase.VERIFY, Phase.DONE}
    ):
        return np.zeros(2, dtype=np.float32)
    # Hard-yaw episode의 top-down prealignment 역시 실제 contact를 만든다. 이 경우
    # 첫 DESCEND target이 곧 yaw-align용 no-contact pose이며, 여기서 자연 도착한
    # READY를 latch해야 다음 CONTACT/YAW_PUSH가 반드시 memory=11 뒤에 놓인다.
    # yaw가 끝난 뒤 재접근할 때는 이미 latch된 bank가 그대로 유지된다.
    if state.phase in _CONTACT_OR_LATER_PHASES:
        return np.ones(2, dtype=np.float32)
    if state.phase == Phase.DESCEND and getattr(args_cli, "pad_mode", False):
        memory = state.communication_memory.observation()
        tokens = memory.copy()
        arrivals_this_step: list[str] = []
        for agent_index, agent in enumerate(("north", "south")):
            if memory[agent_index] >= 0.5:
                continue
            current, current_quat = _controlled_frame_pose_w(env, f"{agent}_right_arm")
            target = getattr(state, f"{agent}_descent_pos")
            distance = float(torch.linalg.vector_norm(current - target).item())
            exact_ready = distance <= COMMUNICATION_READY_POSITION_TOLERANCE_M
            if args_cli.contact_align_before_flip:
                target_quat = getattr(state, f"{agent}_pregrasp_quat")
                if args_cli.free_pad_approach_twist:
                    axis = torch.tensor([[0., 0., 1.]], device=env.device)
                    current_normal = math_utils.quat_apply(current_quat, axis)
                    target_normal = math_utils.quat_apply(target_quat, axis)
                    orientation_error = math.acos(float(torch.sum(current_normal * target_normal).clamp(-1., 1.)))
                else:
                    orientation_error = _box_orientation_error_rad(current_quat, target_quat)
                exact_ready = exact_ready and orientation_error <= math.radians(10)
            planned_steps = state.communication_approach_steps_by_agent.get(
                agent, int(args_cli.pad_approach_steps)
            )
            # Differential IK can settle at a collision-free pre-contact pose
            # 4--8 cm from the nominal Cartesian point for EAST/WEST or local-Z
            # targets. That pose is still outside the box; ALIGN/GRASP_CLOSE
            # subsequently requires real bilateral force. After the nominal
            # equal-speed path plus a settling window, latch the measured
            # feasible pose instead of deadlocking READY forever. This is not
            # a contact or success shortcut.
            feasible_ready = (
                not args_cli.contact_align_before_flip
                and
                state.phase_step >= planned_steps + 170
                and distance <= 0.080
            )
            if not (exact_ready or feasible_ready):
                continue
            tokens[agent_index] = 1.0
            arrivals_this_step.append(agent)
            state.communication_ready_arrival_steps[agent] = state.phase_step
            state.communication_ready_hold_poses[f"{agent}_right_arm"] = (
                current.detach().clone(), current_quat.detach().clone())
            # 먼저 도착한 arm은 실제 도착 pose를 유지한다. 다른 arm의 target이나
            # timing은 전혀 바꾸지 않으며, 그 arm은 자기 equal-speed trajectory를
            # 계속 수행한다.
            setattr(state, f"{agent}_descent_pos", current.detach().clone())
            print(
                f"[flip-communication] {agent} reached pre-contact naturally at "
                f"step={state.phase_step}, distance={distance:.4f} m, "
                f"mode={'exact' if exact_ready else 'feasible_steady_state'}; "
                "READY=1 and hold",
                flush=True,
            )
        if len(arrivals_this_step) == 1 and state.communication_first_ready_agent is None:
            state.communication_first_ready_agent = arrivals_this_step[0]
        elif len(arrivals_this_step) == 2:
            # 같은 simulation step에 00->11이면 의미 있는 first-arriver가 없다.
            # 반복문의 north-first 순서를 물리 도착 순서로 잘못 기록하지 않는다.
            state.communication_first_ready_agent = None
        return tokens
    if state.phase != Phase.ALIGN:
        return np.zeros(2, dtype=np.float32)
    targets = {
        "north": state.north_pregrasp_pos,
        "south": state.south_pregrasp_pos,
    }
    tokens = []
    for agent in ("north", "south"):
        target = targets[agent]
        if target is None:
            tokens.append(0.0)
            continue
        current, _ = _controlled_frame_pose_w(env, f"{agent}_right_arm")
        distance = float(torch.linalg.vector_norm(current - target).item())
        tokens.append(float(distance <= 0.025))
    candidate = np.asarray(tokens, dtype=np.float32)
    memory = state.communication_memory.observation()
    # 거의 대칭인 geometry에서는 두 bit가 같은 frame에 1이 될 수 있다. 이를
    # 인위적으로 stagger하지 않는다. 비대칭 episode만 실제 10/01 구간을 만든다.
    candidate = np.maximum(candidate, memory)
    newly_ready = [
        agent
        for index, agent in enumerate(("north", "south"))
        if memory[index] < 0.5 and candidate[index] >= 0.5
    ]
    for agent in newly_ready:
        state.communication_ready_arrival_steps[agent] = state.phase_step
    if len(newly_ready) == 1 and state.communication_first_ready_agent is None:
        state.communication_first_ready_agent = newly_ready[0]
    return candidate


class PolicyVideoRecorder:
    """학습 데이터와 분리된 VLA inference 전용 4-camera MP4 recorder.

    ``FlipDemoRecorder``를 재사용하면 inference frame이 새 demonstration으로
    오인될 수 있고 PT/action metadata까지 생성된다. 이 recorder는 화면 확인만을
    위해 RGB MP4 네 개만 만들며 raw dataset 경로에는 아무것도 쓰지 않는다.

    OpenCV는 BGR을 받으므로 Isaac camera의 RGB를 기록 직전에 변환한다. 실행 중
    중단되더라도 ``close()``가 정상 호출되면 ``*.tmp.mp4``를 닫은 뒤 최종 이름으로
    바꿔, 덜 닫힌 파일을 완성본으로 오인하지 않게 한다.
    """

    def __init__(self, output_dir: Path, *, backend: str):
        self.output_dir = output_dir.expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.backend = backend
        self.writers: dict[str, cv2.VideoWriter] = {}
        self.tmp_paths: dict[str, Path] = {}
        self.final_paths: dict[str, Path] = {}
        self.coordinator_events: list[dict] = []
        self.frame_count = 0

    def _open(self, env) -> None:
        fourcc = cv2.VideoWriter_fourcc(*args_cli.policy_video_codec)
        for camera_name in DATA_CAMERA_NAMES:
            image = _camera_rgb(env, camera_name)
            height, width = image.shape[:2]
            final_path = self.output_dir / f"{self.backend}.{camera_name}.mp4"
            tmp_path = self.output_dir / f"{self.backend}.{camera_name}.tmp.mp4"
            writer = cv2.VideoWriter(
                str(tmp_path),
                fourcc,
                float(args_cli.policy_video_fps),
                (width, height),
            )
            if not writer.isOpened():
                raise RuntimeError(
                    f"OpenCV could not open {tmp_path} with codec "
                    f"{args_cli.policy_video_codec!r}."
                )
            self.writers[camera_name] = writer
            self.tmp_paths[camera_name] = tmp_path
            self.final_paths[camera_name] = final_path

    def record(self, env) -> None:
        if not self.writers:
            self._open(env)
        for camera_name, writer in self.writers.items():
            rgb = _camera_rgb(env, camera_name)
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        self.frame_count += 1

    def record_coordinator_event_images(
        self,
        images: dict[str, np.ndarray],
        *,
        event: str,
        step: int,
    ) -> None:
        """외부 coordinator에 넘기는 정확한 네 RGB를 evaluation 증거로 저장한다.

        VLM request와 별도로 camera를 다시 읽지 않고, caller가 HTTP client에 넘길
        바로 그 ``images`` 객체를 저장한다. 따라서 manifest의 SHA-256은 실제
        유일한 ``plan_approach`` 입력과 동일한 byte 배열을 가리킨다.
        """

        if event != "plan_approach":
            raise ValueError(f"Unknown coordinator image event: {event!r}")
        if set(images) != set(COORDINATOR_CAMERA_NAMES):
            raise ValueError(
                "Coordinator event must contain exactly four dedicated cameras: "
                f"actual={tuple(images)}, expected={COORDINATOR_CAMERA_NAMES}"
            )
        if any(record["event"] == event for record in self.coordinator_events):
            raise RuntimeError(f"Coordinator event {event!r} was recorded more than once")

        image_records = []
        for camera_name in COORDINATOR_CAMERA_NAMES:
            rgb = np.asarray(images[camera_name])
            if rgb.shape != (args_cli.camera_height, args_cli.camera_width, 3):
                raise ValueError(
                    f"{camera_name} event RGB shape={rgb.shape}, expected="
                    f"{(args_cli.camera_height, args_cli.camera_width, 3)}"
                )
            if rgb.dtype != np.uint8 or not rgb.flags.c_contiguous:
                rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
            filename = f"{self.backend}.{event}.step_{step:05d}.{camera_name}.png"
            final_path = self.output_dir / filename
            temporary_path = self.output_dir / f"{filename}.tmp.png"
            if final_path.exists() or temporary_path.exists():
                raise FileExistsError(final_path)
            if not cv2.imwrite(
                str(temporary_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            ):
                raise RuntimeError(f"OpenCV could not write {temporary_path}")
            temporary_path.replace(final_path)
            image_records.append(
                {
                    "camera": camera_name,
                    "file": filename,
                    "shape": list(rgb.shape),
                    "dtype": str(rgb.dtype),
                    "sha256_rgb_bytes": hashlib.sha256(rgb.tobytes()).hexdigest(),
                    "sha256_png_file": hashlib.sha256(final_path.read_bytes()).hexdigest(),
                }
            )
        self.coordinator_events.append(
            {"event": event, "step": int(step), "images": image_records}
        )

    def close(self) -> None:
        for writer in self.writers.values():
            writer.release()
        self.writers = {}
        for camera_name, tmp_path in self.tmp_paths.items():
            if not tmp_path.is_file():
                raise RuntimeError(f"Missing inference video: {tmp_path}")
            tmp_path.replace(self.final_paths[camera_name])
        if self.final_paths:
            print(
                f"[flip-video] saved backend={self.backend}, frames={self.frame_count}, "
                f"directory={self.output_dir}",
                flush=True,
            )
        if self.coordinator_events:
            manifest = {
                "schema": "flipboxes_coordinator_event_images_v1",
                "backend": self.backend,
                "camera_order": list(COORDINATOR_CAMERA_NAMES),
                "resolution": [args_cli.camera_height, args_cli.camera_width],
                "events": self.coordinator_events,
            }
            final_manifest = self.output_dir / "coordinator_event_images.json"
            temporary_manifest = self.output_dir / "coordinator_event_images.json.tmp"
            temporary_manifest.write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )
            temporary_manifest.replace(final_manifest)
            print(
                f"[flip-video] saved coordinator event images: {final_manifest}",
                flush=True,
            )


def _arm_only_action(action: torch.Tensor, slices: dict[str, slice]) -> torch.Tensor:
    """Store only the two learned 6-DoF Cartesian commands; pad grippers are fixed closed."""

    return torch.cat(
        (
            action[0, slices["north_right_arm"]],
            action[0, slices["south_right_arm"]],
        ),
        dim=0,
    ).detach().cpu().float()


def _policy_action_to_env(
    policy_action: np.ndarray,
    env,
    slices: dict[str, slice],
) -> torch.Tensor:
    policy_action = np.asarray(policy_action, dtype=np.float32).reshape(-1)
    if policy_action.size != 12:
        raise ValueError(f"FlipBoxes policy must output 12 arm values, got {policy_action.size}.")
    if args_cli.action_clamp is not None:
        policy_action = np.clip(policy_action, -args_cli.action_clamp, args_cli.action_clamp)
    action = torch.zeros((1, env.action_manager.total_action_dim), dtype=torch.float32, device=env.device)
    action[:, slices["north_right_arm"]] = torch.as_tensor(policy_action[:6], device=env.device)
    action[:, slices["south_right_arm"]] = torch.as_tensor(policy_action[6:12], device=env.device)
    action[:, slices["north_right_gripper"]] = -1.0
    action[:, slices["south_right_gripper"]] = -1.0
    return action


class RawDemoReplayPolicy:
    """기록된 12D Cartesian action을 순서대로 재생하는 계약 검증용 policy.

    이 모드는 학습 모델이 아니다. 같은 seed와 같은 환경에서 raw demonstration의
    action만 재생했을 때 물체가 같은 방식으로 움직이는지 확인한다. 재생도 실패하면
    VLA가 아니라 recorder 시점, action slice, controller 또는 환경 재현성부터
    고쳐야 한다. 재생은 성공하지만 VLA만 실패하면 behavior-cloning의 covariate
    shift나 관측 표현을 조사해야 한다.
    """

    def __init__(self, demo_path: Path):
        self.demo_path = demo_path.expanduser().resolve()
        if not self.demo_path.is_file():
            raise FileNotFoundError(f"Raw demonstration not found: {self.demo_path}")
        payload = torch.load(self.demo_path, map_location="cpu", weights_only=False)
        steps = payload.get("steps")
        if not isinstance(steps, list) or not steps:
            raise ValueError(f"Raw demonstration has no recorded steps: {self.demo_path}")
        actions = [np.asarray(step.get("action"), dtype=np.float32).reshape(-1) for step in steps]
        bad = [index for index, action in enumerate(actions) if action.shape != (12,)]
        if bad:
            raise ValueError(
                f"Raw demonstration contains non-12D action at frame {bad[0]}: "
                f"shape={actions[bad[0]].shape}"
            )
        self.actions = np.stack(actions)
        if not np.isfinite(self.actions).all():
            raise ValueError(f"Raw demonstration contains NaN/Inf action: {self.demo_path}")
        self.index = 0

    def select_action(self, observation: dict) -> np.ndarray:
        del observation  # replay는 관측을 쓰지 않고 기록된 순서를 그대로 검증한다.
        if self.index >= len(self.actions):
            raise RuntimeError(
                f"Raw demonstration exhausted after {len(self.actions)} actions; "
                "set --max_steps to at most that frame count."
            )
        action = self.actions[self.index].copy()
        self.index += 1
        return action

    def clear_action_queue(self) -> None:
        """VLA와 같은 runner interface를 제공하되 replay에는 queue가 없다."""

    def reset(self) -> None:
        self.index = 0

    def close(self) -> None:
        """Network/GPU resource가 없으므로 정리할 내용이 없다."""


class FlipDemoRecorder:
    """Incremental raw recorder: compact tensors in PT, camera streams in MP4."""

    def __init__(self, output_dir: Path, slices: dict[str, slice]):
        self.output_dir = output_dir.expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        existing_ids = []
        for path in self.output_dir.glob("flip_demo_*.pt"):
            try:
                existing_ids.append(int(path.stem.rsplit("_", maxsplit=1)[1]))
            except (IndexError, ValueError):
                pass
        if args_cli.demo_id_start is None:
            self.next_demo_id = max(existing_ids, default=-1) + 1
        else:
            # 병렬 collector는 각자 겹치지 않는 ID range를 명시한다. 다른 shard의
            # 더 큰 ID 때문에 이 range를 건너뛰면 process끼리 같은 번호에서 다시
            # 충돌하므로, 지정한 시작값부터 실제로 비어 있는 첫 번호를 찾는다.
            occupied_ids = set(existing_ids)
            self.next_demo_id = args_cli.demo_id_start
            while self.next_demo_id in occupied_ids:
                self.next_demo_id += 1
        self.slices = slices
        self.steps: list[dict] = []
        self.writers: dict[str, cv2.VideoWriter] = {}
        self.tmp_video_paths: dict[str, Path] = {}
        self.video_paths: dict[str, Path] = {}
        self.demo_id = -1
        self.episode_seed = -1
        self.recorded_frames = 0
        # SETTLE 완료 후의 box pose와 실제 두 end-effector 위치에서 한 번 계산한다.
        # WAIT_BOX 중의 움직이는/기울어진 transient pose를 image ground truth로
        # 고정하지 않기 위해 episode 시작 시에는 비워 둔다.
        self.face_assignment_oracle: dict | None = None
        self.face_projection_events_recorded: set[str] = set()

    def start_episode(self, episode_seed: int) -> None:
        if self.writers:
            raise RuntimeError("Cannot start a demo while video writers are still open.")
        self.demo_id = self.next_demo_id
        self.next_demo_id += 1
        self.episode_seed = int(episode_seed)
        self.steps = []
        self.recorded_frames = 0
        self.tmp_video_paths = {}
        self.video_paths = {}
        self.face_assignment_oracle = None
        self.face_projection_events_recorded = set()
        print(f"[flip-data] recording demo_id={self.demo_id}, seed={self.episode_seed}")

    def _ensure_face_assignment(self, env) -> dict:
        """안정된 box pose에서 episode별 R/L과 두 agent의 L면을 계산한다."""

        if self.face_assignment_oracle is not None:
            return self.face_assignment_oracle
        self.face_assignment_oracle = _oracle_face_assignment_dict(
            env,
            source="oracle_sim_pose_after_settle",
        )
        semantics = self.face_assignment_oracle["face_semantics"]
        targets = self.face_assignment_oracle["targets"]
        target_text = (
            "no-op"
            if not self.face_assignment_oracle["requires_flip"]
            else ", ".join(
                f"{agent}->{targets[agent]['target_visual_key']}"
                for agent in ("north", "south")
            )
        )
        print(
            "[flip-face-oracle] "
            f"barcode={self.face_assignment_oracle['barcode_status']}, "
            f"R={semantics['R']}, L={semantics['L']}, targets={target_text}",
            flush=True,
        )
        return self.face_assignment_oracle

    def _open_video_writers(self, env) -> None:
        fourcc = cv2.VideoWriter_fourcc(*args_cli.demo_video_codec)
        for camera_name in DATA_CAMERA_NAMES:
            image = _camera_rgb(env, camera_name)
            height, width = image.shape[:2]
            final_path = self.output_dir / f"flip_demo_{self.demo_id:06d}.{camera_name}.mp4"
            tmp_path = self.output_dir / f"flip_demo_{self.demo_id:06d}.{camera_name}.tmp.mp4"
            writer = cv2.VideoWriter(
                str(tmp_path),
                fourcc,
                float(args_cli.demo_video_fps),
                (width, height),
            )
            if not writer.isOpened():
                raise RuntimeError(
                    f"OpenCV could not open {tmp_path} with codec {args_cli.demo_video_codec!r}."
                )
            self.writers[camera_name] = writer
            self.tmp_video_paths[camera_name] = tmp_path
            self.video_paths[camera_name] = final_path

    def record(
        self,
        env,
        obs,
        action: torch.Tensor,
        phase: Phase,
        phase_step: int,
        env_step: int,
        *,
        memory_bank: np.ndarray,
        ready_tokens: np.ndarray,
        settle_face_label_ready: bool,
        run_state: FlipState | None = None,
    ) -> None:
        """한 teacher timestep의 감각·arm action·통신 action을 함께 저장한다.

        ``memory_bank``는 현재 action을 선택하기 *전* 두 agent가 관측한
        ``[north_READY, south_READY]``이고, ``ready_tokens``는 바로 이 timestep에
        두 agent가 출력할 communication action이다. caller는 ``env.step`` 뒤에
        token을 bank에 latch하므로 미래 READY가 현재 observation으로 새는 것을
        방지한다.
        """

        memory_bank = np.asarray(memory_bank, dtype=np.float32).reshape(-1)
        ready_tokens = np.asarray(ready_tokens, dtype=np.float32).reshape(-1)
        if memory_bank.shape != (2,) or ready_tokens.shape != (2,):
            raise ValueError(
                "FlipBoxes communication vectors must both have shape (2,): "
                f"memory={memory_bank.shape}, action={ready_tokens.shape}"
            )
        if not np.isfinite(memory_bank).all() or not np.isfinite(ready_tokens).all():
            raise ValueError("FlipBoxes communication vectors contain NaN or Inf")
        if not self.writers:
            self._open_video_writers(env)
        box_name = _active_box_name(env)
        box_state = None
        box_center = None
        barcode_normal = None
        if box_name is not None:
            box = env.scene[box_name]
            _, spec = _box_spec(box)
            box_state = box.data.root_state_w[0].detach().cpu().float()
            box_center = _box_center_w(box, spec)[0].detach().cpu().float()
            barcode_normal = _barcode_normal_w(box)[0].detach().cpu().float()
        face_assignment = None
        # WAIT_BOX/SETTLE 영상도 그대로 보존하되, label 기준 pose는 SETTLE이 끝난
        # 뒤 첫 motion frame에서 잡는다. 이후 모든 step은 동일 episode label을 참조한다.
        if phase not in {Phase.WAIT_BOX, Phase.SETTLE} or settle_face_label_ready:
            face_assignment = self._ensure_face_assignment(env)
            if run_state is not None and run_state.grasp_face_assignment is not None:
                face_assignment = run_state.grasp_face_assignment
        target_face_ids = None
        target_visual_keys = None
        agent_instructions = None
        if face_assignment is not None:
            target_face_ids = {
                agent: value["target_face_id"]
                for agent, value in face_assignment["targets"].items()
            }
            target_visual_keys = {
                agent: value["target_visual_key"]
                for agent, value in face_assignment["targets"].items()
            }
            agent_instructions = {
                agent: value["instructions"]
                for agent, value in face_assignment["targets"].items()
            }
        projection_event = None
        if face_assignment is not None and "approach" not in self.face_projection_events_recorded:
            projection_event = "approach"
        camera_face_labels = None
        coordinator_camera_images = None
        if projection_event is not None and box_name is not None:
            box = env.scene[box_name]
            _, spec = _box_spec(box)
            camera_face_labels = _camera_face_labels(env, face_assignment, box, spec)
            # VLM 전용 camera는 full episode MP4를 만들지 않는다. coordinator가 쓰는
            # 유일한 approach 대표 frame만 uint8로 PT에 넣어 저장공간을 제한한다.
            coordinator_camera_images = {
                name: torch.from_numpy(image.copy())
                for name, image in _coordinator_camera_images(env).items()
            }
            self.face_projection_events_recorded.add(projection_event)
        staged_memory = None if run_state is None else run_state.staged_memory
        staged_camera_event = None
        staged_visual_truth = None
        if staged_memory is not None:
            if phase in {Phase.APPROACH, Phase.DESCEND}:
                staged_camera_event = f"grasp_{staged_memory.grasp_id}_approach"
            elif phase == Phase.GRASP_ALIGN and phase_step >= 350:
                staged_camera_event = f"grasp_{staged_memory.grasp_id}_carried"
            elif phase == Phase.GRASP_FLIP and phase_step >= 550:
                staged_camera_event = f"grasp_{staged_memory.grasp_id}_rotated"
            elif phase in {Phase.VLM_REPLAN, Phase.VLM_VERIFY}:
                staged_camera_event = f"grasp_{staged_memory.grasp_id}_{phase.name.lower()}"
            if staged_camera_event in self.face_projection_events_recorded:
                staged_camera_event = None
            if staged_camera_event is not None:
                # These are current-frame training labels, not the latched face
                # assignment from before the first flip. Force RGB and depth
                # to the same acquisition before projecting the current box.
                for name in COORDINATOR_CAMERA_NAMES:
                    env.scene[name].update(0.0, force_recompute=True)
                coordinator_camera_images = {name: torch.from_numpy(rgb.copy())
                                             for name, rgb in _coordinator_camera_images(env).items()}
                current_assignment = _oracle_face_assignment_dict(env, source="staged_training_label_only")
                current_labels = _camera_face_labels(env, current_assignment, box, spec)
                from isaaclab_tasks.manager_based.vla.groot.FlipBoxes_v2.completion_training_geometry import (
                    obb_separation_margin, measured_completion_label,
                )
                current_center = _box_center_w(box, spec)[0].detach().cpu().numpy()
                current_rotation = math_utils.matrix_from_quat(box.data.root_quat_w)[0].detach().cpu().numpy()
                pad_gaps = {}
                for agent in ("north", "south"):
                    hand_pos, hand_quat = _controlled_frame_pose_w(env, f"{agent}_right_arm")
                    pad_rotation = math_utils.matrix_from_quat(hand_quat)[0].detach().cpu().numpy()
                    pad_center = hand_pos[0].detach().cpu().numpy() + pad_rotation @ np.array([0., 0., PAD_CENTER_OFFSET_M])
                    pad_gaps[agent] = obb_separation_margin(
                        current_center, current_rotation, spec.half_extents_b,
                        pad_center, pad_rotation, np.asarray(PAD_SIZE_M) / 2)
                measurements = {
                    "barcode_score": float(_barcode_score(box)),
                    "bottom_gap_m": float(current_center[2] - _support_extent(spec, box.data.root_quat_w, 2)
                                          - (0.890 + args_cli.conveyor_z_offset)),
                    "linear_speed_m_s": float(torch.linalg.vector_norm(box.data.root_lin_vel_w[0]).item()),
                    "angular_speed_rad_s": float(torch.linalg.vector_norm(box.data.root_ang_vel_w[0]).item()),
                    "pad_gaps_m": pad_gaps,
                    "pad_forces_n": dict(zip(("north", "south"), _pad_box_contact_force_norms(env))),
                }
                staged_visual_truth = {
                    "source": "simulator_training_label_only",
                    "face_assignment": current_assignment,
                    "image_face_ground_truth": current_labels,
                    "completion_measurements": measurements,
                    "completion": measured_completion_label(**measurements),
                }
                self.face_projection_events_recorded.add(staged_camera_event)
        pad_contact_forces = (
            _pad_box_contact_force_norms(env)
            if getattr(args_cli, "pad_mode", False)
            else (0.0, 0.0)
        )
        controlled_positions = {
            agent: _controlled_frame_pose_w(env, f"{agent}_right_arm")[0][0]
            .detach()
            .cpu()
            .float()
            for agent in ("north", "south")
        }
        self.steps.append(
            {
                "frame_index": self.recorded_frames,
                "env_step": int(env_step),
                "phase": phase.name.lower(),
                "phase_step": int(phase_step),
                "staged_task_memory": None if staged_memory is None else staged_memory.snapshot(),
                "staged_instruction_by_agent": None if staged_memory is None else staged_memory.motion_instructions(),
                "staged_coordinator_event": staged_camera_event,
                "staged_visual_ground_truth": staged_visual_truth,
                "obs_policy": _flatten_policy_observation(obs),
                "action": _arm_only_action(action, self.slices),
                # Agent별 converter는 같은 2D 공유 memory를 observation 뒤에 붙이고,
                # 자기 index의 READY token 한 개를 action 뒤에 붙인다.
                "communication_memory_bank": torch.from_numpy(memory_bank.copy()),
                "communication_ready_tokens": torch.from_numpy(ready_tokens.copy()),
                "full_action": action[0].detach().cpu().float(),
                "box_root_state_w": box_state,
                "box_center_w": box_center,
                "barcode_normal_w": barcode_normal,
                "barcode_status": (
                    None if face_assignment is None else face_assignment["barcode_status"]
                ),
                "requires_flip": (
                    None if face_assignment is None else face_assignment["requires_flip"]
                ),
                "agent_target_face_ids": target_face_ids,
                "agent_target_visual_keys": target_visual_keys,
                "agent_instructions": agent_instructions,
                # 네 RGB 파일은 그대로 두고, coordinator VLM의 최초 대표 frame에만
                # physical face의 camera별 amodal/clipped polygon ground truth를 붙인다.
                "camera_face_labels_event": projection_event,
                "camera_face_labels": camera_face_labels,
                "coordinator_camera_images": coordinator_camera_images,
                # contact sensor는 label 감사 전용이다. VLA observation/state feature로
                # 변환하지 않으며 memory가 11 전인 frame에서 힘이 검출되면 audit 실패다.
                "pad_box_contact_forces_n": torch.tensor(
                    pad_contact_forces, dtype=torch.float32
                ),
                # 감사 전용 world position이다. 모델 state에는 넣지 않는다. 첫 READY
                # arm은 정지하고 peer arm은 마지막 접근을 실제로 수행했는지 검증한다.
                "agent_controlled_positions_w": controlled_positions,
            }
        )
        for camera_name, writer in self.writers.items():
            rgb = _camera_rgb(env, camera_name)
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        self.recorded_frames += 1

    def finish_episode(
        self,
        env,
        status: str,
        env_steps: int,
        terminal_phase: Phase,
        run_state: FlipState,
    ) -> Path:
        for writer in self.writers.values():
            writer.release()
        self.writers = {}
        for camera_name, tmp_path in self.tmp_video_paths.items():
            if not tmp_path.exists():
                raise RuntimeError(f"Missing recorded video: {tmp_path}")
            tmp_path.replace(self.video_paths[camera_name])

        box_name = _active_box_name(env)
        final_barcode_score = float("nan")
        if box_name is not None:
            final_barcode_score = float(_barcode_score(env.scene[box_name]))
        face_assignment = self._ensure_face_assignment(env)
        metadata = {
            "physics_mode": "force_controlled_contact" if args_cli.physical_contact_align else (
                "legacy_box_pose_assistance" if _scripted_clamp_enabled() else "contact_driven"),
            "physical_last_measurement": run_state.physical_last_measurement,
            "pad_contact_parameters": {
                "static_friction": PAD_STATIC_FRICTION,
                "dynamic_friction": PAD_DYNAMIC_FRICTION,
                "torsional_patch_radius_m": PAD_TORSIONAL_PATCH_RADIUS_M,
                "min_torsional_patch_radius_m": PAD_MIN_TORSIONAL_PATCH_RADIUS_M,
                "force_target_n": args_cli.physical_force_target_n,
                "continuous_attitude_feedback": args_cli.physical_continuous_attitude_feedback,
                "separate_normal_action": args_cli.physical_separate_normal_action,
                "initial_contact_height_m": args_cli.physical_contact_height_m,
                "final_contact_height_m": args_cli.physical_landing_contact_height_m,
                "material_calibrated": False,
            },
            "staged_task_memory_at_terminal": (None if run_state.staged_memory is None
                                                else run_state.staged_memory.snapshot()),
            "reveal_vlm_event_paths": list(run_state.reveal_vlm_event_paths),
            "status": status,
            "task": args_cli.task,
            "contact_tool": "pad" if getattr(args_cli, "pad_mode", False) else args_cli.contact_tool,
            "seed": self.episode_seed,
            "created_unix_time": time.time(),
            "num_steps": len(self.steps),
            "environment_steps": int(env_steps),
            "record_every": int(args_cli.demo_record_every),
            "fps": int(args_cli.demo_video_fps),
            "camera_width": int(args_cli.camera_width),
            "camera_height": int(args_cli.camera_height),
            "camera_names": list(DATA_CAMERA_NAMES),
            "coordinator_camera_names": list(COORDINATOR_CAMERA_NAMES),
            "videos": {name: path.name for name, path in self.video_paths.items()},
            "terminal_phase": terminal_phase.name.lower(),
            "final_barcode_score": final_barcode_score,
            "spawn": dict(getattr(env, "_flip_spawn_record", {})),
            "conveyor_cycle": {
                "station_x_m": _episode_station_x(env),
                "spawn_at_station": bool(args_cli.spawn_at_station),
                "entry_distance_m": (
                    0.0 if args_cli.spawn_at_station else float(args_cli.belt_entry_distance_m)
                ),
                "exit_distance_m": 0.0,
                "speed_m_s": float(args_cli.belt_speed_m_s),
                "direction_world_axis": "negative_x",
                "success_requires_outbound_exit": False,
            },
            "completion_button": {
                "vlm_approval_required": bool(args_cli.completion_vlm_endpoint),
                "vlm_response": run_state.completion_vlm_result,
                "vlm_event_paths": list(run_state.completion_vlm_event_paths),
                "hold_agent": "north" if face_assignment["requires_flip"] else None,
                "north_max_position_error_m": run_state.button_north_max_error_m,
                "north_max_rotation_rad": run_state.button_north_max_rotation_rad,
                "north_max_joint_error_rad": run_state.button_north_max_joint_error_rad,
                "required_after_physical_flip": bool(
                    face_assignment["requires_flip"]
                ),
                "pressing_agent": (
                    "south" if face_assignment["requires_flip"] else None
                ),
                "required_press_depth_m": float(FLIP_BUTTON_PUSH_DEPTH_M),
                "measured_press_depth_m_at_terminal": float(
                    flip_button_press_depth(env)[0, 0].item()
                ),
                "success_requires_button_press": bool(
                    face_assignment["requires_flip"]
                ),
            },
            # VLM 방식은 RGB에서 이 JSON을 예측하고, oracle 방식은 simulator가
            # 동일 JSON을 직접 제공한다. barcode-up이면 requires_flip=false이고
            # targets가 비어 있어 두 VLA가 no-op임을 명시한다.
            "face_assignment_oracle": face_assignment,
            "communication_schema": {
                "memory_bank_order": ["north_READY", "south_READY"],
                "ready_action_order": ["north_publish_READY", "south_publish_READY"],
                "latching": True,
                "publish_timing": "after_env_step",
                # READY는 policy가 학습하는 action/observation이다. controller 쪽에서
                # both_ready를 검사해 arm action을 막는 hard gate는 두지 않는다.
                "runtime_contact_gate": False,
                "image_face_projection": {
                    "schema": "flipboxes_camera_face_labels_v3",
                    "visual_face_keys": ["NORTH", "SOUTH", "EAST", "WEST", "TOP"],
                    "events": ["approach", "flip"],
                    "polygon_kind": "amodal_and_image_clipped",
                    "excluded_face": "current_world_bottom",
                    "camera_set": "dedicated_four_diagonal_overhead_views",
                    "camera_names": list(COORDINATOR_CAMERA_NAMES),
                    "rgb_visibility": "face-plane expected depth versus rendered camera depth",
                    "absolute_depth_tolerance_m": 0.012,
                    "relative_depth_tolerance": 0.005,
                    "minimum_depth_visible_pixel_count": 64,
                    "minimum_depth_visible_pixel_fraction": 0.25,
                },
                "early_contact_audit": {
                    "source": "north/south pad-to-box contact sensors",
                    "force_threshold_n": COMMUNICATION_EARLY_CONTACT_FORCE_N,
                    "allowed_only_when_memory": [1, 1],
                    "runtime_action_gate": False,
                },
                "arrival_timing": {
                    "mode": "emergent_equal_cartesian_speed",
                    "barcode_class_preassignment": False,
                    "forced_token_delay_frames": 0,
                    "forced_precontact_offset_m": 0.0,
                    "ready_position_tolerance_m": (
                        COMMUNICATION_READY_POSITION_TOLERANCE_M
                    ),
                    "approach_steps_by_agent": dict(
                        run_state.communication_approach_steps_by_agent
                    ),
                    "ready_arrival_steps": dict(
                        run_state.communication_ready_arrival_steps
                    ),
                    "observed_first_ready_agent": (
                        run_state.communication_first_ready_agent
                    ),
                    "model_observation_feature": False,
                },
            },
        }
        output_path = self.output_dir / f"flip_demo_{self.demo_id:06d}.pt"
        tmp_output_path = output_path.with_suffix(".pt.tmp")
        torch.save({"metadata": metadata, "steps": self.steps}, tmp_output_path)
        tmp_output_path.replace(output_path)
        print(
            f"[flip-data] saved {output_path.name}: status={status}, frames={len(self.steps)}, "
            f"env_steps={env_steps}, barcode_score={final_barcode_score:+.4f}"
        )
        self.steps = []
        self.tmp_video_paths = {}
        self.video_paths = {}
        self.face_assignment_oracle = None
        self.face_projection_events_recorded = set()
        return output_path

    def discard_episode(self, *, status: str, env_steps: int) -> None:
        """실패/timeout attempt의 영상과 step buffer를 dataset에 남기지 않는다.

        success-only 수집에서는 최종 dataset 개수를 "시도 횟수"가 아니라 공식
        teacher 성공 episode 수로 맞춘다. 실패 MP4/PT를 저장했다가 converter에서
        거르는 방식은 원본 폴더의 episode 수와 용량을 불필요하게 늘리므로, 아직
        임시 이름인 MP4를 writer 종료 후 바로 삭제한다.
        """

        for writer in self.writers.values():
            writer.release()
        self.writers = {}
        for path in self.tmp_video_paths.values():
            if path.exists():
                path.unlink()
        print(
            f"[flip-data] discarded demo_id={self.demo_id}: status={status}, "
            f"frames={len(self.steps)}, env_steps={env_steps}",
            flush=True,
        )
        self.steps = []
        self.tmp_video_paths = {}
        self.video_paths = {}
        self.face_assignment_oracle = None
        self.face_projection_events_recorded = set()

    def abort(self) -> None:
        for writer in self.writers.values():
            writer.release()
        self.writers = {}
        for path in self.tmp_video_paths.values():
            if path.exists():
                path.unlink()


def main() -> None:
    if args_cli.demo_output_dir is not None and not args_cli.demo_dry_run and _scripted_clamp_enabled():
        raise ValueError(
            "Legacy box-pose assistance cannot produce physical training demonstrations. "
            "Use a dry run for archive diagnostics; physical collection requires contact-driven control."
        )
    if (
        args_cli.demo_output_dir is not None
        and args_cli.demo_success_only
        and not args_cli.demo_dry_run
    ):
        # 확장 task의 최종 성공 demonstration은 사용자 요청 상한 50개를
        # 코드에서도 강제한다.
        # 실패 attempt는 아래 discard 경로로 파일이 남지 않으므로 여기서는 기존
        # PT 중 metadata.status == success만 센다.
        output_dir = args_cli.demo_output_dir.expanduser().resolve()
        existing_successes = 0
        existing_paths = sorted(output_dir.glob("flip_demo_*.pt")) if output_dir.is_dir() else []
        for path in existing_paths:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if payload.get("metadata", {}).get("status") == "success":
                existing_successes += 1
        requested_total = existing_successes + args_cli.num_demos
        if requested_total > 50:
            raise ValueError(
                "Success-only collection would exceed the 50-demo limit: "
                f"existing={existing_successes}, requested={args_cli.num_demos}."
            )
        print(
            f"[flip-data] success-only target: existing={existing_successes}, "
            f"new={args_cli.num_demos}, final={requested_total}, "
            f"max_attempts={args_cli.demo_max_attempts}",
            flush=True,
        )
    if args_cli.enable_cameras:
        # This task intentionally runs CPU PhysX with Fabric disabled.  The
        # rendering kit otherwise leaves /physics/updateToUsd disabled, which
        # makes RTX cameras see a rigid body's authored spawn transform while
        # the policy state sees its current PhysX transform.  Synchronize poses
        # only when camera tensors are requested; this does not change physics.
        carb.settings.get_settings().set_bool("/physics/updateToUsd", True)
        print("[flip] camera rendering: PhysX-to-USD transform sync enabled")
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1, use_fabric=False)
    if args_cli.enable_cameras:
        _configure_data_cameras(env_cfg)
    north_robot_pos = env_cfg.scene.robot_north_right.init_state.pos
    south_robot_pos = env_cfg.scene.robot_south_right.init_state.pos
    env_cfg.scene.robot_north_right.init_state.pos = (
        north_robot_pos[0] if args_cli.north_robot_x is None else args_cli.north_robot_x,
        args_cli.robot_y,
        north_robot_pos[2],
    )
    env_cfg.scene.robot_south_right.init_state.pos = (
        south_robot_pos[0] if args_cli.south_robot_x is None else args_cli.south_robot_x,
        -args_cli.robot_y,
        south_robot_pos[2],
    )
    # A diagnostic base override must move its physical pedestal as one rigid
    # station. Leaving the 0.65 m pedestal at the authored pose can put the
    # shifted fixed-base articulation through its edge and freeze the first IK
    # waypoint before the parcel is even approached.
    north_pedestal_pos = env_cfg.scene.pedestal_north_right.init_state.pos
    south_pedestal_pos = env_cfg.scene.pedestal_south_right.init_state.pos
    env_cfg.scene.pedestal_north_right.init_state.pos = (
        env_cfg.scene.robot_north_right.init_state.pos[0],
        args_cli.robot_y,
        north_pedestal_pos[2],
    )
    env_cfg.scene.pedestal_south_right.init_state.pos = (
        env_cfg.scene.robot_south_right.init_state.pos[0],
        -args_cli.robot_y,
        south_pedestal_pos[2],
    )
    conveyor_pos = env_cfg.scene.conveyor_visual.init_state.pos
    env_cfg.scene.conveyor_visual.init_state.pos = (
        conveyor_pos[0],
        conveyor_pos[1],
        conveyor_pos[2] + args_cli.conveyor_z_offset,
    )
    # 실제 지지용 moving surface도 visual conveyor와 정확히 같은 Z offset을
    # 적용해야 한다. 한쪽만 내리면 box spawn 높이와 collision top이 달라진다.
    moving_belt_pos = env_cfg.scene.moving_belt_surface.init_state.pos
    env_cfg.scene.moving_belt_surface.init_state.pos = (
        moving_belt_pos[0],
        moving_belt_pos[1],
        moving_belt_pos[2] + args_cli.conveyor_z_offset,
    )
    # This runner owns reset hotkeys and runs only the first pooled box.
    env_cfg.events.setup_keyboard_reset = None
    env_cfg.events.process_keyboard_reset = None
    env_cfg.events.update_dynamic_belt_cubes = None
    # ``apply_belt_surface_velocity``는 physics startup 뒤 procedural belt의
    # contact surface API를 한 번 더 적용한다. runtime gate는
    # _set_conveyor_speed()가 visual/procedural surface를 함께 갱신한다.
    # Pad mode uses one yellow collision child on each panda_hand.  Do not
    # instantiate the obsolete detached rigid-pad proxies: they were invisible
    # to rendering/contacts after their runtime kinematic toggle and caused the
    # visual tool to disagree with the physical tool.
    if getattr(args_cli, "pad_mode", False):
        env_cfg.scene.pad_north = None
        env_cfg.scene.pad_south = None
    # PushT pucks are kinematic rigid bodies.  Isaac Lab's generic scene reset
    # tries to write dynamic velocities to every RigidObject, which produces
    # harmless but noisy PhysX "Body must be non-kinematic" errors for these
    # unused pucks.  Do not instantiate them in grasp/finger modes.
    if args_cli.contact_tool != "pusher" or getattr(args_cli, "pad_mode", False):
        env_cfg.scene.pusher_north = None
        env_cfg.scene.pusher_south = None

    from isaaclab_tasks.manager_based.manipulation.FlipBoxes_v2.joint_hold_action import JointHoldIKAction
    env_cfg.actions.north_right_arm.class_type = JointHoldIKAction
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    pad_tools = None
    if getattr(args_cli, "pad_mode", False):
        _spawn_yellow_flip_pads(env)
        _set_attached_pad_collision(env, True)
    pusher_tools = (
        _spawn_pusher_tools(env)
        if args_cli.contact_tool == "pusher" and not getattr(args_cli, "pad_mode", False)
        else None
    )
    if pusher_tools is not None:
        _set_pusher_collision(env, False)
        _set_stock_finger_collision(env, False)
    # 환경 생성 과정에서도 torch RNG를 사용하므로, 파일 맨 위에서 ``--seed``를
    # 한 번 적용하는 것만으로는 실제 box spawn 난수가 그 seed의 첫 표본이 되지
    # 않는다. 반면 dataset 수집 경로는 여기에서 ``--demo_seed``를 다시 적용해
    # 왔다. 그 결과 같은 숫자 seed를 evaluation에 넣어도 수집 당시 yaw/X/Y pose가
    # 재현되지 않았고, 특히 학습 seed replay를 held-out rollout과 구분할 수 없었다.
    #
    # env를 모두 구성한 뒤, 첫 env.reset 직전에 두 실행 경로의 episode seed를 같은
    # 위치에서 다시 적용한다. 이후 _place_active_box_on_belt()가 소비하는 yaw/X/Y
    # 난수열은 환경 생성 중 우연히 소비된 난수와 분리된다. 같은 seed가 같은 pose를
    # 뜻하려면 두 실행이 같은 episode/reset 순서여야 한다. 여러 attempt 뒤 수집된
    # 과거 episode는 seed 숫자만으로 exact replay라고 부르지 않고 PT의 실제 pose를
    # 별도로 비교해야 한다.
    episode_spawn_seed = (
        int(args_cli.demo_seed)
        if args_cli.demo_output_dir is not None
        else (None if args_cli.seed is None else int(args_cli.seed))
    )
    if episode_spawn_seed is not None:
        torch.manual_seed(episode_spawn_seed)
        print(
            f"[flip] episode spawn RNG reset immediately before env.reset: "
            f"seed={episode_spawn_seed}",
            flush=True,
        )
    _restore_physical_box_guard(env)
    env.reset()
    _configure_grasp_hold(env)
    if getattr(args_cli, "pad_mode", False):
        # The closed white fingers are visual followers in pad mode.  Disable
        # their colliders and hide the unused jaws so every box force comes
        # from the visible stem-mounted yellow pads, while all arm/rail
        # collisions remain enabled.
        _set_stock_finger_collision(env, False)
        _set_stock_finger_visibility(env, False)
    if pusher_tools is not None:
        # Articulation collision children are materialized during reset.
        _set_stock_finger_collision(env, False)
    if args_cli.enable_cameras:
        _report_data_cameras(env)
    capture_viewport = None
    capture_index = 0
    if args_cli.capture_dir is not None:
        if RUN_HEADLESS:
            raise ValueError("--capture_dir requires GUI mode; omit --headless for viewport rendering.")
        if args_cli.capture_every <= 0:
            raise ValueError("--capture_every must be greater than zero.")
        args_cli.capture_dir.mkdir(parents=True, exist_ok=True)
        # Focus the camera on the right-hand conveyor station and both arms.
        env.sim.set_camera_view(
            eye=[-3.7, -3.1, 2.15],
            target=[args_cli.station_x, 0.0, 0.90],
        )
        from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file

        capture_viewport = (get_active_viewport(), capture_viewport_to_file)

    def capture_frame(tag: str) -> None:
        nonlocal capture_index
        if capture_viewport is None:
            return
        viewport, capture_fn = capture_viewport
        output_path = args_cli.capture_dir / f"frame_{capture_index:05d}_{tag}.png"
        capture_fn(viewport, file_path=str(output_path))
        capture_index += 1
    slices = _action_slices(env)
    if args_cli.bounded_ik:
        from isaaclab_tasks.manager_based.manipulation.FlipBoxes_v2.bounded_ik import BoundedDifferentialIKController
        for arm_name in ARM_TERMS:
            term = env.action_manager.get_term(arm_name)
            robot = env.scene[term.cfg.asset_name]
            term._ik_controller = BoundedDifferentialIKController(
                term.cfg.controller, env.num_envs, env.device,
                robot.data.soft_joint_pos_limits[:, term._joint_ids],
            )
        print("[flip] bounded Cartesian IK enabled for teacher and policy action decoding")
    tuning = Tuning()
    if not 0.0 < args_cli.robot_speed_scale <= 6.0:
        raise ValueError("--robot_speed_scale must be in the interval (0, 6].")
    tuning.max_pos_step_m = min(
        0.055, tuning.max_pos_step_m * args_cli.robot_speed_scale
    )
    tuning.max_rot_step_rad = min(
        0.250, tuning.max_rot_step_rad * args_cli.robot_speed_scale
    )
    if args_cli.inspect_conveyor:
        _print_conveyor_colliders(env)
        _print_gripper_geometry(env)
    print("[flip] homing arms", flush=True)
    _home_arms_before_box(env, slices, tuning)
    print("[flip] arms homed", flush=True)
    # Match the real conveyor gate exactly.  The previous debug-only 50 mm
    # overshoot placed the cube beyond the configured station and needlessly
    # pushed the north arm toward its X-workspace limit on repeated yaw steps.
    initial_center_x = (
        args_cli.station_x
        if args_cli.spawn_at_station
        else args_cli.station_x + args_cli.belt_entry_distance_m
    )
    print("[flip] placing active box", flush=True)
    _place_active_box_on_belt(env, initial_center_x)
    _set_conveyor_speed(
        env, 0.0 if args_cli.spawn_at_station else -args_cli.belt_speed_m_s
    )
    print("[flip] active box placed", flush=True)
    if (
        args_cli.policy_path is not None
        or args_cli.replay_demo_path is not None
        or args_cli.dual_vla_backend is not None
    ):
        # teacher FSM은 WAIT_BOX 단계에서 conveyor gate를 닫지만 policy 경로는
        # FSM을 전혀 실행하지 않는다. 따라서 첫 episode에서도 reset 경로와 똑같이
        # belt를 즉시 정지해야 학습 때의 station pose가 유지된다. 이 처리가 없으면
        # box가 0.15 m/s로 계속 흘러가서 VLA가 보지 못한 환경에서 제어하게 된다.
        _set_conveyor_speed(env, 0.0)
        print("[flip-policy] conveyor stopped at the deployment station", flush=True)
    if pad_tools is not None:
        _update_pad_tools(env, pad_tools)
    if pusher_tools is not None:
        _update_pusher_tools(env, pusher_tools)
    if args_cli.inspect_conveyor:
        _print_box_colliders(env)
    def new_run_state() -> FlipState:
        north_home_pos, north_home_quat = _controlled_frame_pose_w(env, "north_right_arm")
        south_home_pos, south_home_quat = _controlled_frame_pose_w(env, "south_right_arm")
        north_root = env.scene["robot_north_right"].data.root_pos_w[0]
        south_root = env.scene["robot_south_right"].data.root_pos_w[0]
        run_state = FlipState(
            communication_teacher_enabled=bool(args_cli.contact_align_before_flip),
            start_requested=not args_cli.wait_for_start or args_cli.auto_start or RUN_HEADLESS,
            north_home_pos=north_home_pos.clone(),
            south_home_pos=south_home_pos.clone(),
            north_home_quat=north_home_quat.clone(),
            south_home_quat=south_home_quat.clone(),
        )
        print(
            "[flip] startup poses recorded: "
            f"north={tuple(round(float(v), 3) for v in north_home_pos[0])}, "
            f"south={tuple(round(float(v), 3) for v in south_home_pos[0])}; "
            f"robot_roots=(north={tuple(round(float(v), 3) for v in north_root)}, "
            f"south={tuple(round(float(v), 3) for v in south_root)})"
        )
        return run_state

    state = new_run_state()
    if args_cli.enable_cameras:
        env.sim.render()
    current_obs = env.observation_manager.compute(update_history=True)

    recorder = None
    collected_demos = 0
    attempted_demos = 0
    collection_success_hold = 0
    episode_index = 0
    episode_step = 0
    if args_cli.demo_output_dir is not None:
        recorder = FlipDemoRecorder(args_cli.demo_output_dir, slices)
        recorder.start_episode(args_cli.demo_seed)
        # Dry-run도 실제 수집과 똑같은 READY/memory gate를 실행해야 한다.
        # 차이는 RGB/PT를 쓰지 않는 것뿐이며, communication을 끄면 접근 성공을
        # 검증하면서 정작 00->10/01->11 인과 경로는 전혀 시험하지 않게 된다.
        state.communication_teacher_enabled = True

    policy = None
    policy_success_hold = 0
    policy_communication_violation = False
    last_policy_memory = None
    if args_cli.policy_path is not None:
        imitation_dir = Path(__file__).resolve().parents[2] / "imitation_learning" / "lde_imitation"
        if str(imitation_dir) not in sys.path:
            sys.path.insert(0, str(imitation_dir))
        from policies import LeRobotPolicy

        policy = LeRobotPolicy(
            policy_path=str(args_cli.policy_path.expanduser().resolve()),
            dataset_root=str(args_cli.dataset_root.expanduser().resolve()),
            device=args_cli.policy_device,
            task_description="flip the box so the barcode face points upward",
        )
        policy.reset()
        print(
            f"[flip-policy] loaded={args_cli.policy_path}, dataset={args_cli.dataset_root}, "
            f"device={args_cli.policy_device}"
        )
    elif args_cli.replay_demo_path is not None:
        policy = RawDemoReplayPolicy(args_cli.replay_demo_path)
        policy.reset()
        print(
            f"[flip-replay] loaded={policy.demo_path}, actions={len(policy.actions)}; "
            "raw 12D arm commands will be replayed without a learned model"
        )
    elif args_cli.dual_vla_backend == "groot":
        if args_cli.ready_communication:
            from isaaclab_tasks.manager_based.vla.groot.FlipBoxes_v2.dual_groot_communication_policy import (
                DualGrootCommunicationPolicy as GrootPolicyClass,
            )
        else:
            from isaaclab_tasks.manager_based.vla.groot.FlipBoxes_v2.dual_groot_policy import (
                DualGrootPolicy as GrootPolicyClass,
            )

        policy = GrootPolicyClass(
            north_host=args_cli.north_vla_host,
            north_port=args_cli.north_vla_port,
            south_host=args_cli.south_vla_host,
            south_port=args_cli.south_vla_port,
            action_horizon=args_cli.vla_action_horizon,
            action_execution_mode=args_cli.groot_action_execution_mode,
            policy_seed=args_cli.vla_policy_seed,
            **(
                {
                    "ready_threshold": args_cli.ready_threshold,
                    "ready_confirmation_replans": args_cli.ready_confirmation_replans,
                }
                if args_cli.ready_communication
                else {}
            ),
        )
        print(
            f"[flip-policy] dual GR00T north={args_cli.north_vla_host}:{args_cli.north_vla_port} "
            f"south={args_cli.south_vla_host}:{args_cli.south_vla_port} "
            f"horizon={args_cli.vla_action_horizon}, "
            f"action_execution_mode={args_cli.groot_action_execution_mode}, "
            f"ready_communication={args_cli.ready_communication}, "
            f"ready_threshold={args_cli.ready_threshold:.3f}, "
            f"ready_confirmation_replans={args_cli.ready_confirmation_replans}, "
            f"face_assignment={args_cli.face_assignment_mode}"
        )
    elif args_cli.dual_vla_backend == "pi05":
        from isaaclab_tasks.manager_based.vla.pi.pi05.FlipBoxes_v2.dual_pi05_policy import (
            DualPi05Policy,
        )

        policy = DualPi05Policy(
            north_host=args_cli.north_vla_host,
            north_port=args_cli.north_vla_port,
            south_host=args_cli.south_vla_host,
            south_port=args_cli.south_vla_port,
            action_horizon=args_cli.vla_action_horizon,
            policy_seed=args_cli.vla_policy_seed,
        )
        policy.reset()
        print(
            f"[flip-policy] dual PI0.5 north={args_cli.north_vla_host}:{args_cli.north_vla_port} "
            f"south={args_cli.south_vla_host}:{args_cli.south_vla_port} "
            f"horizon={args_cli.vla_action_horizon}"
        )
    policy_magnetic_clamp = (
        PolicyMagneticClampState()
        if policy is not None
        and args_cli.ready_communication
        and _scripted_clamp_enabled()
        else None
    )
    face_vlm_planner = None
    if args_cli.face_assignment_mode == "external_vlm":
        from isaaclab_tasks.manager_based.vla.groot.FlipBoxes_v2.external_vlm_planner import (
            ExternalVlmPlannerClient,
            canonical_flip_response,
        )

        # token 값은 log나 command line에 노출하지 않는다. 환경 변수가 비어 있으면
        # 인증이 필요 없는 endpoint로 간주한다.
        face_vlm_planner = ExternalVlmPlannerClient(
            args_cli.face_vlm_endpoint,
            timeout_s=args_cli.face_vlm_timeout_s,
            bearer_token=os.environ.get(args_cli.face_vlm_token_env) or None,
        )

    # Oracle/external VLM은 물체가 settle된 첫 inference 직전에 접근 계획을 만든다.
    # external mode도 Qwen은 이 plan_approach 한 번만 호출한다. barcode 상태와 두
    # target은 이미 검증된 approach plan에 있으므로, memory=(1,1) 이후 flip 문장은
    # 같은 semantics에서 deterministic하게 compile한다.
    policy_face_plan_configured = args_cli.face_assignment_mode == "fixed"
    policy_requires_flip = True
    external_approach_plan = None
    external_flip_configured = False
    policy_language_events_logged: set[str] = set()
    policy_video_recorder = None
    if args_cli.policy_video_dir is not None:
        backend_name = args_cli.dual_vla_backend or "lerobot"
        policy_video_recorder = PolicyVideoRecorder(
            args_cli.policy_video_dir,
            backend=backend_name,
        )
        # reset 직후 initial pose도 한 frame 남겨 영상의 시작 조건을 명확히 한다.
        policy_video_recorder.record(env)
    reset_requested = False
    status_requested = False

    def request_start() -> None:
        state.start_requested = True

    def request_reset() -> None:
        nonlocal reset_requested
        reset_requested = True

    def request_status() -> None:
        nonlocal status_requested
        status_requested = True

    hotkeys = KeyboardHotkeys(
        {"O": request_start, "R": request_reset, "RESET": request_reset, "M": request_status},
        enabled=not RUN_HEADLESS,
    )
    print("[flip] Auto-start is ON (use --wait_for_start for manual O start); R reset, M status")
    print("[flip] Barcode convention: standalone mesh local +Y must align with world +Z")
    print(
        f"[flip] runner: headless={RUN_HEADLESS}, max_steps={args_cli.max_steps}, "
        f"auto_start={not args_cli.wait_for_start}, "
        f"robot_speed_scale={args_cli.robot_speed_scale:.2f}, "
        f"contact_tool={'pad' if getattr(args_cli, 'pad_mode', False) else args_cli.contact_tool}, "
        f"robot_base_xy=(north=({env_cfg.scene.robot_north_right.init_state.pos[0]:+.2f},"
        f"{args_cli.robot_y:+.2f}), south=({env_cfg.scene.robot_south_right.init_state.pos[0]:+.2f},"
        f"{-args_cli.robot_y:+.2f})), conveyor_z_offset={args_cli.conveyor_z_offset:+.2f}, "
        f"seed={args_cli.seed}"
    )

    step_count = 0
    if args_cli.inspect_conveyor:
        print(
            f"[flip-loop-debug] pre_loop_is_running={simulation_app.is_running()} "
            f"app_is_running={simulation_app.app.is_running()} "
            f"is_exiting={simulation_app.is_exiting()}",
            flush=True,
        )
    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                if reset_requested:
                    _restore_physical_box_guard(env)
                    env.reset()
                    _configure_grasp_hold(env)
                    if getattr(args_cli, "pad_mode", False):
                        _set_attached_pad_collision(env, True)
                        _set_stock_finger_collision(env, False)
                        _set_stock_finger_visibility(env, False)
                    _home_arms_before_box(env, slices, tuning)
                    initial_center_x = (
                        args_cli.station_x
                        if args_cli.spawn_at_station
                        else args_cli.station_x + args_cli.belt_entry_distance_m
                    )
                    _place_active_box_on_belt(env, initial_center_x)
                    if pad_tools is not None:
                        _update_pad_tools(env, pad_tools)
                    if pusher_tools is not None:
                        _update_pusher_tools(env, pusher_tools)
                    _set_conveyor_speed(
                        env, 0.0 if args_cli.spawn_at_station else -args_cli.belt_speed_m_s
                    )
                    state = new_run_state()
                    state.communication_teacher_enabled = (
                        recorder is not None or args_cli.contact_align_before_flip
                    )
                    if args_cli.enable_cameras:
                        env.sim.render()
                    current_obs = env.observation_manager.compute(update_history=True)
                    if policy is not None:
                        policy.reset()
                        policy_success_hold = 0
                    if policy_magnetic_clamp is not None:
                        policy_magnetic_clamp = PolicyMagneticClampState()
                    policy_communication_violation = False
                    last_policy_memory = None
                    policy_face_plan_configured = args_cli.face_assignment_mode == "fixed"
                    policy_requires_flip = True
                    external_approach_plan = None
                    external_flip_configured = False
                    policy_language_events_logged.clear()
                    reset_requested = False
                    step_count = 0
                    episode_step = 0
                    print("[flip] reset complete")

                if status_requested:
                    _print_box_status(env, state)
                    status_requested = False

                if policy is not None:
                    if args_cli.replan_every_step:
                        policy.clear_action_queue()
                    policy_observation = {
                        "observation.state": _flatten_policy_observation(current_obs).numpy(),
                    }
                    policy_memory_before_action = (
                        policy.communication_memory.observation()
                        if args_cli.ready_communication
                        else None
                    )
                    for camera_name, feature_name in DATA_CAMERA_FEATURES.items():
                        policy_observation[f"observation.images.{feature_name}"] = _camera_rgb(env, camera_name)
                    # 성공 raw demonstration 네 개는 모두 wait_box 1 step과 settle
                    # 60 step 동안 arm action이 정확히 0이고, frame 61부터 접근한다.
                    # VLA를 reset 직후 호출하면 diffusion이 이 짧은 정지 구간을
                    # 건너뛰어 초기 자세부터 궤적을 벗어날 수 있다. 따라서 배포도
                    # 동일한 61-step 물리 안정화 구간을 거친다. GR00T adapter에는
                    # 이때의 실제 joint state도 전달해 t-4/t history를 채운다.
                    vla_warmup = (
                        args_cli.dual_vla_backend is not None
                        and step_count < args_cli.vla_warmup_steps
                    )
                    if not vla_warmup and not policy_face_plan_configured:
                        if args_cli.face_assignment_mode == "oracle":
                            face_plan = _oracle_face_assignment_dict(
                                env, source="oracle_sim_pose_at_deploy_after_warmup"
                            )
                            policy_requires_flip = bool(face_plan["requires_flip"])
                            if policy_requires_flip:
                                approach_instructions = {
                                    agent: face_plan["targets"][agent]["instructions"]["approach"]
                                    for agent in ("north", "south")
                                }
                                flip_instructions = {
                                    agent: face_plan["targets"][agent]["instructions"]["flip"]
                                    for agent in ("north", "south")
                                }
                            else:
                                no_op_instructions = {
                                    agent: (
                                        f"{agent.capitalize()} robot: the barcode face is already "
                                        "pointing upward. Do not approach or contact the box; hold "
                                        "the current pose."
                                    )
                                    for agent in ("north", "south")
                                }
                                approach_instructions = no_op_instructions
                                flip_instructions = no_op_instructions
                            policy.set_two_stage_task_instructions(
                                approach=approach_instructions,
                                flip=flip_instructions,
                            )
                            target_summary = (
                                "no-op"
                                if not policy_requires_flip
                                else ", ".join(
                                    f"{agent}->{face_plan['targets'][agent]['target_visual_key']}"
                                    for agent in ("north", "south")
                                )
                            )
                            print(
                                "[flip-policy-face-plan] "
                                f"source=oracle, barcode={face_plan['barcode_status']}, "
                                f"R={face_plan['face_semantics']['R']}, "
                                f"L={face_plan['face_semantics']['L']}, "
                                f"targets={target_summary}",
                                flush=True,
                            )
                        else:
                            # 별도 VLM은 simulator pose를 받지 않는다. 네 RGB만으로 첫
                            # 접근 문장을 만들며, 이 시점에는 flip 문장을 요청하지 않는다.
                            # Coordinator는 VLA의 wrist/rear 입력을 재사용하지 않는다.
                            # 상자 다섯 면 coverage를 위해 설치한 고정 대각선 camera 네
                            # 장만 받으며 simulator pose/oracle metadata는 받지 않는다.
                            external_images = _coordinator_camera_images(env)
                            if policy_video_recorder is not None:
                                policy_video_recorder.record_coordinator_event_images(
                                    external_images,
                                    event="plan_approach",
                                    step=step_count,
                                )
                            external_approach_plan = face_vlm_planner.plan_approach(
                                external_images
                            )
                            if args_cli.audit_external_face_plan:
                                # 평가 정답은 VLM 응답이 완성된 뒤 별도로 계산하며,
                                # coordinator request/VLA instruction/action에는 절대
                                # 전달하지 않는다. 이 log만 evaluator가 읽는다.
                                external_oracle = _oracle_face_assignment_dict(
                                    env,
                                    source="oracle_eval_only_after_external_vlm_response",
                                )
                                external_audit = _external_face_plan_audit(
                                    external_oracle, external_approach_plan
                                )
                                print(
                                    "[flip-policy-face-audit] "
                                    + json.dumps(
                                        external_audit,
                                        sort_keys=True,
                                        separators=(",", ":"),
                                    ),
                                    flush=True,
                                )
                            policy_requires_flip = bool(
                                external_approach_plan["requires_flip"]
                            )
                            approach_instructions = external_approach_plan["instructions"]
                            policy.set_approach_task_instructions(
                                approach_instructions
                            )
                            if not policy_requires_flip:
                                policy.set_flip_task_instructions(
                                    external_approach_plan["instructions"]
                                )
                                external_flip_configured = True
                            target_summary = (
                                "no-op"
                                if not policy_requires_flip
                                else ", ".join(
                                    f"{agent}->{external_approach_plan['targets'][agent]['target_key']}"
                                    for agent in ("north", "south")
                                )
                            )
                            print(
                                "[flip-policy-face-plan] "
                                f"source=external_vlm, "
                                f"barcode={external_approach_plan['barcode_status']}, "
                                f"targets={target_summary}",
                                flush=True,
                            )
                        _log_policy_language(
                            source=args_cli.face_assignment_mode,
                            event="approach",
                            memory=policy.communication_memory.observation(),
                            instructions=approach_instructions,
                        )
                        policy_language_events_logged.add("approach")
                        policy_face_plan_configured = True
                    # READY head가 두 agent 모두 1을 publish한 다음 loop에서 flip
                    # language를 활성화한다. Qwen을 다시 호출하거나 새 RGB를 찍지
                    # 않는다. validated approach plan의 barcode_status/target만으로
                    # canonical flip 문장이 완전히 결정되기 때문이다.
                    if (
                        not vla_warmup
                        and policy_requires_flip
                        and face_vlm_planner is not None
                        and policy.communication_memory.both_ready
                        and not external_flip_configured
                    ):
                        flip_response = canonical_flip_response(external_approach_plan)
                        flip_instructions = flip_response["instructions"]
                        policy.set_flip_task_instructions(flip_instructions)
                        external_flip_configured = True
                        print(
                            "[flip-policy-face-plan] source=deterministic_compiler "
                            "event=activate_flip "
                            "memory=(1,1)",
                            flush=True,
                        )
                    if (
                        not vla_warmup
                        and args_cli.ready_communication
                        and policy_requires_flip
                        and policy.communication_memory.both_ready
                        and "flip" not in policy_language_events_logged
                    ):
                        if policy.flip_task_instructions is None:
                            raise RuntimeError(
                                "READY memory reached (1,1) before flip language was configured"
                            )
                        _log_policy_language(
                            source=args_cli.face_assignment_mode,
                            event="flip",
                            memory=policy.communication_memory.observation(),
                            instructions=policy.flip_task_instructions,
                        )
                        policy_language_events_logged.add("flip")
                    if vla_warmup:
                        observe = getattr(policy, "observe", None)
                        if observe is not None:
                            observe(policy_observation)
                        learned_action = np.zeros(12, dtype=np.float32)
                    else:
                        learned_action = policy.select_action(policy_observation)
                        if not policy_requires_flip:
                            # barcode-up도 runner가 zero action을 대신 넣지 않는다.
                            # hold language를 받은 두 VLA가 실제로 반환한 12D action을
                            # 그대로 env에 보내고, evaluator가 호출 횟수와 norm을 남긴다.
                            print(
                                "[flip-policy-no-op-vla] "
                                f"step={step_count}, "
                                f"action_norm={float(np.linalg.norm(learned_action)):.6f}",
                                flush=True,
                            )
                    action = _policy_action_to_env(learned_action, env, slices)
                    # Agent별 command가 실제 로봇 motion으로 이어지는지 구분하기 위해
                    # env.step 직전의 proprioception과 IK control-frame pose를 잡아 둔다.
                    # 기존 aggregate 12D norm만으로는 north만 움직이고 south가 멈춰도
                    # 전체 action이 정상처럼 보일 수 있으므로 진단에는 사용할 수 없다.
                    policy_diag_before = None
                    if args_cli.log_action_stats and args_cli.dual_vla_backend is not None:
                        state_before = np.asarray(
                            policy_observation["observation.state"], dtype=np.float32
                        ).reshape(-1)
                        if state_before.shape != (32,):
                            raise RuntimeError(
                                "Dual-VLA diagnostic expected the raw 32D policy observation, "
                                f"got {state_before.shape}"
                            )
                        pose_before = {
                            agent: tuple(
                                value.clone()
                                for value in _controlled_frame_pose_w(
                                    env, f"{agent}_right_arm"
                                )
                            )
                            for agent in ("north", "south")
                        }
                        policy_diag_before = (state_before, pose_before)
                    if args_cli.log_action_stats and step_count % 20 == 0:
                        print(
                            f"[flip-policy] step={step_count}, "
                            f"min={float(np.min(learned_action)):+.3f}, "
                            f"max={float(np.max(learned_action)):+.3f}, "
                            f"norm={float(np.linalg.norm(learned_action)):.3f}"
                        )
                    if pad_tools is not None:
                        _update_pad_tools(env, pad_tools)
                    step_output = env.step(action)
                    current_obs = step_output[0]
                    if args_cli.ready_communication:
                        # READY probability와 arm action은 observation_t에서 함께
                        # 예측하지만 token은 action_t가 실제 실행된 뒤에만 latch한다.
                        policy.commit_ready_outputs()
                        policy_memory = policy.communication_memory.observation()
                        if (
                            last_policy_memory is None
                            or not np.array_equal(policy_memory, last_policy_memory)
                        ):
                            probabilities = np.asarray(
                                policy.last_ready_outputs, dtype=np.float32
                            ).tolist()
                            print(
                                "[flip-policy-memory] "
                                f"step={step_count}, memory={policy_memory.astype(int).tolist()}, "
                                f"ready_probability={[round(value, 4) for value in probabilities]}",
                                flush=True,
                            )
                            last_policy_memory = policy_memory.copy()
                    if policy_diag_before is not None:
                        state_before, pose_before = policy_diag_before
                        state_after = (
                            _flatten_policy_observation(current_obs)
                            .numpy()
                            .astype(np.float32, copy=False)
                        )
                        agent_layout = {
                            "north": (slice(0, 9), slice(0, 6)),
                            "south": (slice(9, 18), slice(6, 12)),
                        }
                        for agent, (state_slice, action_slice) in agent_layout.items():
                            agent_action = learned_action[action_slice]
                            pos_before, quat_before = pose_before[agent]
                            pos_after, quat_after = _controlled_frame_pose_w(
                                env, f"{agent}_right_arm"
                            )
                            ee_delta_pos = float(
                                torch.linalg.vector_norm(pos_after - pos_before).item()
                            )
                            quat_dot = torch.abs(
                                torch.sum(quat_before[0] * quat_after[0])
                            ).clamp(max=1.0)
                            ee_delta_rot = 2.0 * math.acos(float(quat_dot.item()))
                            joint_delta = float(
                                np.linalg.norm(
                                    state_after[state_slice] - state_before[state_slice]
                                )
                            )

                            arm_term = env.action_manager.get_term(f"{agent}_right_arm")
                            robot = env.scene[arm_term.cfg.asset_name]
                            arm_joint_pos = robot.data.joint_pos[0, arm_term._joint_ids]
                            arm_joint_vel = robot.data.joint_vel[0, arm_term._joint_ids]
                            soft_limits = getattr(robot.data, "soft_joint_pos_limits", None)
                            if soft_limits is None:
                                joint_limit_margin = float("nan")
                            else:
                                limits = soft_limits[0, arm_term._joint_ids]
                                joint_limit_margin = float(
                                    torch.minimum(
                                        arm_joint_pos - limits[:, 0],
                                        limits[:, 1] - arm_joint_pos,
                                    )
                                    .min()
                                    .item()
                                )
                            action_values = ",".join(
                                f"{float(value):+.6f}" for value in agent_action
                            )
                            ee_position = ",".join(
                                f"{float(value):+.5f}" for value in pos_after[0]
                            )
                            print(
                                f"[flip-agent-diag] step={step_count} agent={agent} "
                                f"warmup={int(vla_warmup)} action=[{action_values}] "
                                f"cmd_xyz={float(np.linalg.norm(agent_action[:3])):.6f} "
                                f"cmd_rot={float(np.linalg.norm(agent_action[3:])):.6f} "
                                f"joint_delta={joint_delta:.8f} "
                                f"joint_vel={float(torch.linalg.vector_norm(arm_joint_vel)):.6f} "
                                f"ee_delta_pos={ee_delta_pos:.8f} "
                                f"ee_delta_rot={ee_delta_rot:.8f} "
                                f"joint_limit_margin={joint_limit_margin:.6f} "
                                f"ee_pos=[{ee_position}]",
                                flush=True,
                            )
                    if pad_tools is not None:
                        _update_pad_tools(env, pad_tools)
                    if pusher_tools is not None:
                        _update_pusher_tools(env, pusher_tools)

                    if policy_magnetic_clamp is not None:
                        _update_policy_magnetic_clamp(
                            env,
                            policy_magnetic_clamp,
                            memory=policy.communication_memory.observation(),
                            requires_flip=policy_requires_flip,
                            barcode_tolerance_deg=tuning.barcode_tolerance_deg,
                        )

                    if args_cli.ready_communication and getattr(args_cli, "pad_mode", False):
                        north_force, south_force = _pad_box_contact_force_norms(env)
                        if (
                            not np.all(policy_memory_before_action >= 0.5)
                            and max(north_force, south_force)
                            >= COMMUNICATION_EARLY_CONTACT_FORCE_N
                        ):
                            if not policy_communication_violation:
                                print(
                                    f"{COMMUNICATION_VIOLATION_MARKER} "
                                    f"step={step_count}, "
                                    "memory_before_action="
                                    f"{policy_memory_before_action.astype(int).tolist()}, "
                                    f"pad_forces_n=({north_force:.3f},{south_force:.3f}), "
                                    f"threshold_n={COMMUNICATION_EARLY_CONTACT_FORCE_N:.3f}",
                                    flush=True,
                                )
                            policy_communication_violation = True

                    # env.step 이후의 실제 camera frame을 저장한다. 이 코드는 MP4만
                    # 쓰며 observation/action PT나 LeRobot episode를 만들지 않는다.
                    if (
                        policy_video_recorder is not None
                        and step_count % args_cli.policy_video_every == 0
                    ):
                        policy_video_recorder.record(env)

                    box_name = _active_box_name(env)
                    if box_name is not None:
                        box = env.scene[box_name]
                        barcode_score = float(_barcode_score(box))
                        linear_speed = float(torch.linalg.norm(box.data.root_state_w[0, 7:10]))
                        angular_speed = float(torch.linalg.norm(box.data.root_state_w[0, 10:13]))
                        stable_up = barcode_score > math.cos(math.radians(tuning.barcode_tolerance_deg))
                        stable_up = stable_up and linear_speed < 0.06 and angular_speed < 0.15
                        button_depth = float(
                            flip_button_press_depth(env)[0, 0].item()
                        )
                        button_complete = (
                            not policy_requires_flip
                            or button_depth >= FLIP_BUTTON_PUSH_DEPTH_M
                        )
                        # barcode-up no-op episode는 warmup 도중 이미 안정 조건을
                        # 만족할 수 있다. Face plan을 만들기 전에 SUCCESS로 끝나면
                        # oracle/Qwen 판단 자체가 실행되지 않은 채 평가될 수 있으므로,
                        # plan 설정과 61-step warmup이 끝난 뒤부터만 hold를 누적한다.
                        policy_success_armed = policy_face_plan_configured and not vla_warmup
                        policy_success_hold = (
                            policy_success_hold + 1
                            if policy_success_armed and stable_up and button_complete
                            else 0
                        )
                        if step_count % 50 == 0:
                            box_center = _box_center_w(box, _box_spec(box)[1])[0]
                            if getattr(args_cli, "pad_mode", False):
                                diagnostic_forces = _pad_box_contact_force_norms(env)
                            else:
                                diagnostic_forces = (float("nan"), float("nan"))
                            print(
                                "[flip-policy-physical] "
                                f"step={step_count}, "
                                f"box_center=[{','.join(f'{float(value):+.5f}' for value in box_center)}], "
                                f"pad_forces_n=({diagnostic_forces[0]:.4f},"
                                f"{diagnostic_forces[1]:.4f}), "
                                f"barcode_score={barcode_score:+.6f}, "
                                f"button_depth_m={button_depth:.5f}",
                                flush=True,
                            )
                            print(
                                f"[flip-policy] barcode_score={barcode_score:+.4f}, "
                                f"speed=({linear_speed:.3f} m/s, {angular_speed:.3f} rad/s), "
                                f"button_complete={button_complete}, "
                                f"success_hold={policy_success_hold}/{tuning.settle_steps}"
                            )
                        if policy_success_hold >= tuning.settle_steps:
                            if policy_communication_violation:
                                print(
                                    "[flip-policy] TASK_SUCCESS_BUT_COMMUNICATION_VIOLATION "
                                    f"at step={step_count}, barcode_score={barcode_score:+.4f}",
                                    flush=True,
                                )
                            else:
                                print(
                                    f"[flip-policy] SUCCESS at step={step_count}, "
                                    f"barcode_score={barcode_score:+.4f}, "
                                    f"button_depth_m={button_depth:.4f}"
                                )
                            break
                    step_count += 1
                    if capture_viewport is not None and step_count % args_cli.capture_every == 0:
                        capture_frame("policy")
                else:
                    if state.phase == Phase.IDLE and state.start_requested and not args_cli.monitor_only:
                        state.start_requested = False
                        set_phase(state, Phase.WAIT_BOX)

                    phase_before_step = state.phase
                    raw_targets = _phase_targets(env, state, tuning)
                    if state.phase == Phase.DESCEND and args_cli.contact_align_before_flip:
                        raw_targets.update(state.communication_ready_hold_poses)
                    targets = _blend_phase_entry_targets(
                        env, state, raw_targets
                    )
                    # In grasp mode the fingers open for approach, close around the
                    # selected layout, stay closed during lift/flip, then open after
                    # the box returns to the belt.  The default clamp layout is a
                    # data-generation primitive, so the box pose is guided by
                    # _drive_scripted_demo_box(); --contact_driven_clamp disables it.
                    action, _, _ = _make_action(
                        env, slices, tuning, targets, phase=state.phase
                    )
                    # Progress/timeout checks must use the actual phase goal,
                    # not the nearby intermediate blend sample.  This keeps
                    # smooth command transitions from being mistaken for an
                    # immediately completed waypoint.
                    _, pos_error, rot_error = _make_action(
                        env,
                        slices,
                        tuning,
                        raw_targets,
                        phase=state.phase,
                    )
                    # 두 policy가 이 step의 action을 선택할 때 본 공유 memory와,
                    # teacher가 같은 step에 출력할 READY action을 분리한다. READY는
                    # env.step 뒤에만 latch하여 (memory_t, action_t) 인과관계를 지킨다.
                    communication_memory_before = state.communication_memory.observation()
                    communication_ready_tokens = _teacher_ready_tokens(
                        env, state, tuning, pos_error, rot_error
                    )
                    if (
                        recorder is not None
                        and not args_cli.demo_dry_run
                        and phase_before_step not in {Phase.IDLE, Phase.DONE, Phase.FAILED}
                        and episode_step % args_cli.demo_record_every == 0
                    ):
                        recorder.record(
                            env,
                            current_obs,
                            action,
                            phase_before_step,
                            state.phase_step,
                            episode_step,
                            memory_bank=communication_memory_before,
                            ready_tokens=communication_ready_tokens,
                            # _advance_state는 env.step 뒤 phase_step을 증가시켜
                            # SETTLE->APPROACH/DONE으로 바꾼다. 따라서 전환 직전 RGB에
                            # 초기 face polygon을 붙이려면 현재 pre-step에서 한 frame
                            # 일찍 안정 조건을 확인해야 한다.
                            settle_face_label_ready=(
                                phase_before_step == Phase.SETTLE
                                and state.phase_step >= 59
                                and state.stable_steps >= tuning.settle_steps - 1
                            ),
                            run_state=state,
                        )
                    if pad_tools is not None:
                        _update_pad_tools(env, pad_tools)
                    if pusher_tools is not None:
                        _update_pusher_tools(env, pusher_tools)
                    step_output = env.step(action)
                    current_obs = step_output[0]
                    if args_cli.inspect_conveyor and step_count < 20:
                        active_name = _active_box_name(env)
                        if active_name is not None:
                            active_box = env.scene[active_name]
                            _, debug_spec = _box_spec(active_box)
                            debug_center = _box_center_w(active_box, debug_spec)
                            print(
                                "[flip-box-physics] "
                                f"step={step_count} "
                                f"root={tuple(round(float(v), 4) for v in active_box.data.root_pos_w[0])} "
                                f"center={tuple(round(float(v), 4) for v in debug_center[0])} "
                                f"linvel={tuple(round(float(v), 4) for v in active_box.data.root_lin_vel_w[0])}",
                                flush=True,
                            )
                    # READY output은 한 번 1이 되면 episode 동안 유지되는 shared bank에
                    # 들어간다. 여기서는 상태만 저장하며 arm action을 변경하지 않는다.
                    for agent_index, agent in enumerate(("north", "south")):
                        state.communication_memory.publish_ready(
                            agent, communication_ready_tokens[agent_index]
                        )
                        if state.staged_memory is not None:
                            state.staged_memory.publish_ready(agent, communication_ready_tokens[agent_index],
                                                              grasp_id=state.staged_memory.grasp_id)
                    _drive_scripted_demo_box(env, state)
                    if pad_tools is not None:
                        _update_pad_tools(env, pad_tools)
                    if pusher_tools is not None:
                        _update_pusher_tools(env, pusher_tools)

                    # Dataset filtering과 learned-policy 평가가 완전히 같은 task 성공
                    # 정의를 사용한다: barcode local +Y가 world +Z를 향하고, box의
                    # 선속도/각속도가 임계값 아래인 상태가 15 step 연속 유지되어야
                    # 한다. Teacher FSM phase나 home-return 성공 여부는 보지 않는다.
                    if recorder is not None and args_cli.demo_success_only:
                        active_box_name = _active_box_name(env)
                        if active_box_name is None:
                            collection_success_hold = 0
                        else:
                            active_box = env.scene[active_box_name]
                            barcode_score = float(_barcode_score(active_box))
                            linear_speed = float(
                                torch.linalg.vector_norm(active_box.data.root_lin_vel_w[0]).item()
                            )
                            angular_speed = float(
                                torch.linalg.vector_norm(active_box.data.root_ang_vel_w[0]).item()
                            )
                            stable_up = barcode_score > math.cos(
                                math.radians(tuning.barcode_tolerance_deg)
                            )
                            stable_up = (
                                stable_up
                                and linear_speed < tuning.settle_speed_m_s
                                and angular_speed < tuning.settle_angular_speed_rad_s
                            )
                            collection_success_hold = (
                                collection_success_hold + 1 if stable_up else 0
                            )

                    if capture_viewport is not None and step_count % args_cli.capture_every == 0:
                        capture_frame(state.phase.name.lower())

                    if args_cli.monitor_only:
                        if step_count % 100 == 0:
                            _print_box_status(env, state)
                    elif state.phase not in {Phase.IDLE, Phase.DONE, Phase.FAILED}:
                        _advance_state(env, state, tuning, pos_error, rot_error)
                        if state.phase_step > 0 and state.phase_step % 100 == 0:
                            print(
                                f"[flip] {state.phase.name} step={state.phase_step}, "
                                f"position_error={pos_error:.3f} m, rotation_error={rot_error:.3f} rad"
                            )

                    step_count += 1
                    episode_step += 1
                    collection_timeout = (
                        recorder is not None and episode_step >= args_cli.demo_max_steps_per_episode
                    )
                    # Flip-required episode는 barcode-up만으로 끝나지 않는다. South가
                    # spring-loaded red button을 실제 10 mm 누른 뒤 DONE이어야 한다.
                    # 처음부터 barcode-up인 no-op episode만 arm/button motion 없이 DONE이다.
                    if recorder is not None and (
                        state.phase in {Phase.DONE, Phase.FAILED}
                        or collection_timeout
                    ):
                        status = "success" if state.phase == Phase.DONE else (
                            "timeout" if collection_timeout else "failed"
                        )
                        attempted_demos += 1
                        if args_cli.demo_dry_run:
                            recorder.discard_episode(status=status, env_steps=episode_step)
                            if status == "success":
                                collected_demos += 1
                                print(
                                    f"[flip-data] dry-run success seed={recorder.episode_seed}, "
                                    f"accepted={collected_demos}/{args_cli.num_demos}",
                                    flush=True,
                                )
                        elif args_cli.demo_success_only and status != "success":
                            recorder.discard_episode(status=status, env_steps=episode_step)
                        else:
                            recorder.finish_episode(
                                env,
                                status,
                                episode_step,
                                state.phase,
                                state,
                            )
                            collected_demos += 1
                        if collected_demos >= args_cli.num_demos:
                            print(
                                f"[flip-data] collection complete: accepted={collected_demos}/"
                                f"{args_cli.num_demos}, attempts={attempted_demos}"
                            )
                            break
                        if args_cli.demo_success_only and attempted_demos >= args_cli.demo_max_attempts:
                            raise RuntimeError(
                                "Success-only collection exhausted --demo_max_attempts: "
                                f"accepted={collected_demos}/{args_cli.num_demos}, "
                                f"attempts={attempted_demos}."
                            )

                        episode_index += 1
                        episode_seed = args_cli.demo_seed + episode_index
                        torch.manual_seed(episode_seed)
                        _restore_physical_box_guard(env)
                        env.reset()
                        _configure_grasp_hold(env)
                        if getattr(args_cli, "pad_mode", False):
                            _set_attached_pad_collision(env, True)
                            _set_stock_finger_collision(env, False)
                            _set_stock_finger_visibility(env, False)
                        _home_arms_before_box(env, slices, tuning)
                        _place_active_box_on_belt(env, initial_center_x)
                        if pad_tools is not None:
                            _update_pad_tools(env, pad_tools)
                        if pusher_tools is not None:
                            _update_pusher_tools(env, pusher_tools)
                        _set_conveyor_speed(
                            env,
                            0.0 if args_cli.spawn_at_station else -args_cli.belt_speed_m_s,
                        )
                        state = new_run_state()
                        state.communication_teacher_enabled = True
                        if args_cli.enable_cameras:
                            env.sim.render()
                        current_obs = env.observation_manager.compute(update_history=True)
                        episode_step = 0
                        collection_success_hold = 0
                        recorder.start_episode(episode_seed)
                        continue

                    if RUN_HEADLESS and recorder is None and state.phase in {Phase.DONE, Phase.FAILED}:
                        break
                if args_cli.max_steps is not None and step_count >= args_cli.max_steps:
                    break
        if capture_viewport is not None:
            # Let the last asynchronous viewport capture finish before Kit exits.
            for _ in range(12):
                simulation_app.app.update()
            capture_frame("final")
            for _ in range(12):
                simulation_app.app.update()
    except BaseException as exc:
        print(f"[flip] loop aborted by {type(exc).__name__}: {exc!r}")
        raise
    finally:
        if recorder is not None:
            recorder.abort()
        if policy_video_recorder is not None:
            policy_video_recorder.close()
        if policy is not None and hasattr(policy, "close"):
            policy.close()
        print(
            f"[flip] stopped at env_step={step_count}, phase={state.phase.name}, phase_step={state.phase_step}, "
            f"kit_running={simulation_app.app.is_running()}, exiting={simulation_app.is_exiting()}, "
            f"stage_valid={simulation_app.context.get_stage() is not None}",
            flush=True,
        )
        hotkeys.close()
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
