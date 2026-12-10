#!/usr/bin/env python3
"""Run explicit yaw/random-position cases, optionally collecting successful demos.

Each case records commands, source identity, process identity, complete logs,
and observed terminal evidence. Failures are not automatically called exclusions.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


def summarize(log: str, mode: str, *, physical: bool = True) -> dict:
    phases = re.findall(r"stopped at env_step=(\d+), phase=(\w+)", log)
    approvals = []
    for raw in re.findall(r"\[flip-vlm-completion\] (\{[^\n]+\})", log):
        approvals.append(json.loads(raw))
    button = re.findall(r"south physically pressed.*?depth=([\d.]+) m.*?north_hold_error=([\d.]+) m, north_joint_error=([\d.]+) deg", log)
    memories = [json.loads(raw) for raw in re.findall(r"\[flip-task-memory\] (\{[^\n]+\})", log)]
    evidence = {
        "terminal_phase": phases[-1][1] if phases else None,
        "environment_steps": int(phases[-1][0]) if phases else None,
        "completion_response": approvals[-1] if approvals else None,
        "final_task_memory": memories[-1] if memories else None,
        "reveal_regrasp_observed": "new grasp READY=00" in log,
        "button_depth_m": float(button[-1][0]) if button else None,
        "north_hold_error_m": float(button[-1][1]) if button else None,
        "north_joint_error_deg": float(button[-1][2]) if button else None,
    }
    completed = re.findall(r"\[flip-physical\] measured stage complete: (\w+)", log)
    supported = "[flip-physical] belt-supported motion: align -> flip -> settle; no free-air lift" in log
    stages = ("align", "flip", "land") if supported else ("lift", "align", "flip", "land")
    expected = list(stages) * (2 if mode == "down" else 1)
    evidence["motion_profile"] = "belt_supported" if supported else "airborne_lift"
    evidence["physical_stages"] = completed
    evidence["box_write_guard_active"] = "[flip-physical] box pose/velocity write guard enabled" in log
    evidence["physical_separations"] = log.count("[flip-physical] measured landing and bilateral separation verified")
    evidence["physical_execution_verified"] = bool(
        physical and evidence["box_write_guard_active"] and completed == expected
        and evidence["physical_separations"] == (2 if mode == "down" else 1)
        and "attempted a box pose/velocity write" not in log
        and "belt support lost" not in log
        and "cannot disable pad collision" not in log)
    # Partial progress is separate from task success. In down episodes the
    # first flip reveals the barcode; only the second grasp can finish it.
    prefix = 0
    for observed, required in zip(completed, expected):
        if observed != required:
            break
        prefix += 1
    valid_physics = (physical and evidence["box_write_guard_active"]
                     and "attempted a box pose/velocity write" not in log
                     and "cannot disable pad collision" not in log)
    grasp_names = ("reveal", "final") if mode == "down" else ("final",)
    evidence["stage_completion"] = {
        f"{grasp}_{stage}": bool(valid_physics and prefix >= len(stages) * index + offset + 1)
        for index, grasp in enumerate(grasp_names)
        for offset, stage in enumerate(stages)
    }
    transitions = re.findall(r"\[flip\] -> (\w+)", log)
    evidence["last_active_phase"] = next(
        (phase for phase in reversed(transitions) if phase not in {"DONE", "FAILED"}), None)
    evidence["failure_details"] = [line for line in log.splitlines() if any(
        marker in line for marker in ("contact point drift exceeded", "stage timeout",
                                      "failed: bilateral contact", "pad clamp failed:",
                                      "loop aborted by", "attempted a box pose/velocity write"))]
    evidence["passed"] = bool(
        evidence["terminal_phase"] == "DONE" and approvals and approvals[-1].get("task_complete") is True
        and button and float(button[-1][0]) >= .010 and float(button[-1][1]) <= .003
        and float(button[-1][2]) <= .5 and memories and memories[-1]["phase"] == "done"
        and (mode != "down" or (evidence["reveal_regrasp_observed"] and memories[-1]["grasp_id"] >= 1))
        and (not physical or evidence["physical_execution_verified"]))
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--yaw_deg", type=float, nargs="+", required=True)
    parser.add_argument("--barcode_modes", nargs="+", choices=("side", "down"), default=["side", "down"])
    parser.add_argument("--x_jitter_m", type=float, default=.04)
    parser.add_argument("--y_jitter_m", type=float, default=.05)
    parser.add_argument("--seed", type=int, default=93000)
    parser.add_argument("--timeout_s", type=float, default=1200)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--legacy_assisted", action="store_true", help="Explicitly reproduce assisted baselines, never physical successes")
    parser.add_argument("--pad_static_friction", type=float, default=1.2)
    parser.add_argument("--pad_dynamic_friction", type=float, default=1.)
    parser.add_argument("--force_target_n", type=float, default=8.)
    parser.add_argument("--bounded_ik", action="store_true")
    parser.add_argument("--recorded_com_action_decoder", action="store_true")
    parser.add_argument("--belt_supported_motion", action="store_true")
    parser.add_argument("--collect_successes", action="store_true",
                        help="Record each physical attempt at full rate; retain only completed successes.")
    parser.add_argument("--physical_separate_normal_action", action="store_true")
    parser.add_argument("--physical_continuous_attitude_feedback", action="store_true")
    parser.add_argument("--physical_relaxation_limit_m", type=float, default=0.)
    parser.add_argument("--physical_reveal_direction", type=int, choices=(-1, 1), default=-1)
    parser.add_argument("--wrist_roll_deg", type=float, nargs=2, default=None,
                        help="One fixed north/south roll pair for every case; omitted uses the runner selector.")
    parser.add_argument("--terminal_wrist_roll_deg", type=float, nargs=2, default=None,
                        help="Derive initial wrist rolls from common landing rolls and the planned box turn.")
    args = parser.parse_args()
    if args.recorded_com_action_decoder and (not args.bounded_ik or args.legacy_assisted):
        parser.error("Recorded COM decoding requires physical bounded IK")
    if args.collect_successes and args.legacy_assisted:
        parser.error("New training collection requires physical contact control")
    if args.belt_supported_motion and args.legacy_assisted:
        parser.error("Belt-supported motion requires physical contact control")
    if min(args.x_jitter_m, args.y_jitter_m) < 0 or args.timeout_s <= 0:
        parser.error("Invalid jitter or timeout")
    if not math.isfinite(args.physical_relaxation_limit_m) or not 0 <= args.physical_relaxation_limit_m <= .012:
        parser.error("Physical relaxation must be finite and between 0 and .012 m")
    if args.wrist_roll_deg and not all(math.isfinite(v) for v in args.wrist_roll_deg):
        parser.error("Wrist rolls must be finite")
    if args.terminal_wrist_roll_deg is not None and (
        args.legacy_assisted or args.wrist_roll_deg is not None
        or not all(math.isfinite(v) for v in args.terminal_wrist_roll_deg)
    ):
        parser.error("Terminal wrist rolls require physical contact and no fixed initial rolls")
    if args.legacy_assisted and (args.physical_separate_normal_action or args.physical_continuous_attitude_feedback
                                or args.physical_relaxation_limit_m or args.physical_reveal_direction != -1):
        parser.error("Physical feedback options cannot be combined with assisted replay")
    root = Path(__file__).resolve().parents[7]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "report.json"
    if report_path.exists():
        parser.error("Use a fresh output directory so previous trials remain reviewable")
    runner = root / "scripts/environments/state_machine/flip_boxes_ik.py"
    manipulation = root / "source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/FlipBoxes_v2"
    tracked = [runner, Path(__file__), Path(__file__).with_name("staged_coordination.py"),
               Path(__file__).with_name("completion_training_geometry.py")]
    tracked += [manipulation / name for name in ("face_reasoning.py", "force_grasp_controller.py",
                                                "hybrid_factory_env_cfg.py", "joint_hold_action.py", "bounded_ik.py",
                                                "physical_grasp_geometry.py", "pad_cartesian_action.py", "jacobian_frames.py")]
    identity = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in tracked}
    report = {"schema": "flipboxes_staged_expert_pose_grid_v2", "status": "running", "driver_pid": os.getpid(),
              "source_sha256": identity, "trained_policy": False, "pad_attachment_assistance": args.legacy_assisted,
              "contact_parameters": {"static_friction": args.pad_static_friction, "dynamic_friction": args.pad_dynamic_friction,
                                     "force_target_n": args.force_target_n, "material_calibrated": False,
                                     "separate_normal_action": args.physical_separate_normal_action,
                                     "continuous_attitude_feedback": args.physical_continuous_attitude_feedback,
                                     "normal_relaxation_limit_m": args.physical_relaxation_limit_m,
                                     "reveal_direction": args.physical_reveal_direction,
                                     "terminal_wrist_roll_deg": args.terminal_wrist_roll_deg,
                                     "fixed_wrist_roll_deg": args.wrist_roll_deg},
              "jacobian_reference": "recorded_com" if args.recorded_com_action_decoder else "link_origin",
              "collect_successes": args.collect_successes, "accepted_training_demos": [],
              "belt_supported_motion": args.belt_supported_motion,
              "training_demos_written": 0, "automatically_excluded_poses": [], "cases": []}
    report["planned_cases"] = [
        {"mode": mode, "requested_yaw_deg": yaw, "seed": args.seed + index}
        for index, (mode, yaw) in enumerate((m, y) for m in args.barcode_modes for y in args.yaw_deg)]

    def save():
        temporary = report_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(report_path)

    process = None

    def stop_owned_child(signum, _frame):
        # A terminated grid must not leave its Isaac process running. Signals
        # are masked only while Popen publishes the child handle below.
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            except ProcessLookupError:
                pass
        report["status"] = "interrupted"
        if report["cases"] and report["cases"][-1]["status"] == "running":
            report["cases"][-1]["status"] = "interrupted"
        save()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop_owned_child)
    signal.signal(signal.SIGINT, stop_owned_child)
    save()
    for mode in args.barcode_modes:
        for yaw in args.yaw_deg:
            current = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in tracked}
            if current != identity:
                report["status"] = "stopped_source_changed"
                save()
                raise RuntimeError("Task source changed during the grid; do not pool mixed implementations")
            index = len(report["cases"])
            case_dir = output / f"case_{index:03d}_{mode}_{yaw:g}"
            case_dir.mkdir()
            log_path = case_dir / "simulation.log"
            command = [sys.executable, "-u", str(runner), "--headless", "--enable_cameras",
                       "--camera_width", "640", "--camera_height", "480", "--device", "cpu",
                       "--contact_tool", "pad", "--contact_align_before_flip", "--completion_vlm_endpoint", args.endpoint,
                       "--spawn_at_station", "--spawn_barcode_mode", mode, "--spawn_yaw_deg", str(yaw),
                       "--spawn_x_jitter_m", str(args.x_jitter_m), "--spawn_y_jitter_m", str(args.y_jitter_m),
                       "--kinematics_report", str(case_dir / "kinematics.json"),
                       "--demo_output_dir", str(case_dir / ("raw" if args.collect_successes else "dry_run")), "--demo_success_only",
                       "--demo_record_every", "1" if args.collect_successes else "10", "--num_demos", "1", "--demo_max_attempts", "1",
                       "--demo_max_steps_per_episode", "11000", "--demo_seed", str(args.seed + index)]
            if not args.collect_successes:
                command.append("--demo_dry_run")
            if args.recorded_com_action_decoder:
                command.append("--recorded_com_action_decoder")
            if args.belt_supported_motion:
                command.append("--physical_belt_supported_motion")
            command += ["--pad_static_friction", str(args.pad_static_friction),
                        "--pad_dynamic_friction", str(args.pad_dynamic_friction),
                        "--physical_force_target_n", str(args.force_target_n)]
            if not args.legacy_assisted:
                command += ["--physical_contact_align", "--physical_relaxation_limit_m", str(args.physical_relaxation_limit_m),
                            "--physical_reveal_direction", str(args.physical_reveal_direction)]
            if args.wrist_roll_deg is not None:
                command += ["--debug_clamp_roll_deg", *map(str, args.wrist_roll_deg)]
            if args.terminal_wrist_roll_deg is not None:
                command += ["--physical_terminal_wrist_roll_deg", *map(str, args.terminal_wrist_roll_deg)]
            if args.bounded_ik:
                command.append("--bounded_ik")
            if args.physical_separate_normal_action:
                command.append("--physical_separate_normal_action")
            if args.physical_continuous_attitude_feedback:
                command.append("--physical_continuous_attitude_feedback")
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                               OPENBLAS_NUM_THREADS="1")
            case = {"mode": mode, "requested_yaw_deg": yaw, "seed": args.seed + index, "command": command,
                    "log": str(log_path), "status": "running", "started_at_unix": time.time()}
            report["cases"].append(case)
            with log_path.open("w") as log:
                old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
                try:
                    process = subprocess.Popen(command, cwd=root, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                               start_new_session=True)
                finally:
                    signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
                case["child_pid"] = process.pid
                save()
                print(json.dumps({"started": index, "mode": mode, "yaw": yaw, "pid": process.pid}), flush=True)
                try:
                    return_code = process.wait(timeout=args.timeout_s)
                    case["status"] = "finished"
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    return_code = process.wait()
                    case["status"] = "timeout"
            case["return_code"] = return_code
            case["elapsed_s"] = time.time() - case["started_at_unix"]
            case.update(summarize(log_path.read_text(errors="replace"), mode, physical=not args.legacy_assisted))
            kinematics = case_dir / "kinematics.json"
            if kinematics.exists():
                case["spawn"] = json.loads(kinematics.read_text())["spawn"]
            spawn = case.get("spawn", {})
            case["task_contract_passed"] = case["passed"]
            case["physical_task_passed"] = case["passed"] and case["physical_execution_verified"]
            case["position_randomization_valid"] = (
                spawn.get("yaw_sampling") == "fixed_support_face_yaw"
                and spawn.get("position_randomization_enabled") is True
                and spawn.get("position_jitter_bounds_m") == {"x": args.x_jitter_m, "y": args.y_jitter_m}
                and abs(spawn.get("station_x_offset_m", float("inf"))) <= args.x_jitter_m + 1e-7
                and abs(spawn.get("spawn_center_y_m", float("inf"))) <= args.y_jitter_m + 1e-7)
            case["passed"] = case["passed"] and case["position_randomization_valid"]
            if args.collect_successes:
                recorded = sorted((case_dir / "raw").glob("flip_demo_*.pt"))
                case["recorded_demos"] = [str(path) for path in recorded]
                # An independently checked terminal log must agree with the
                # recorder before a file is advertised as training input.
                if bool(recorded) != bool(case["passed"]) or len(recorded) > 1:
                    report["status"] = "stopped_collection_evidence_mismatch"
                    save()
                    raise RuntimeError("Recorded demos and physical completion evidence disagree")
                report["accepted_training_demos"].extend(case["recorded_demos"])
                report["training_demos_written"] = len(report["accepted_training_demos"])
            save()
            print(json.dumps({k: case.get(k) for k in ("mode", "requested_yaw_deg", "passed", "terminal_phase", "elapsed_s")}), flush=True)
    report["status"] = "finished"
    report["passed"] = sum(case["passed"] for case in report["cases"])
    report["total"] = len(report["cases"])
    save()


if __name__ == "__main__":
    main()
