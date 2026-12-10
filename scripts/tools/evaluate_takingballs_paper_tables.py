#!/usr/bin/env python3
"""Run the frozen TakingBalls 2x2 paper evaluation with learned policies."""
from __future__ import annotations

from mavla_paths import resolve_path as _mavla_path

import argparse
import fcntl
import hashlib
import json
import os
import signal
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from urllib.request import urlopen


REPO = Path(__file__).resolve().parents[2]
GROOT = REPO / "source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/groot"
PI = REPO / "source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/pi/pi05"
CONDITIONS = (
    "reference_memory_off", "vlm_memory_off",
    "reference_memory_on", "vlm_memory_on",
)
AGENTS = ("north", "south")
MAX_ATTEMPTS = 3
ENVIRONMENT_GPU_MAX_USED_MIB = 80_000


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True))
    temporary.replace(path)


def port_ready(port):
    with socket.socket() as stream:
        return stream.connect_ex(("127.0.0.1", port)) == 0


def spawn(command, log_path, *, cwd, env=None):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("a")
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log,
                               stderr=subprocess.STDOUT, start_new_session=True)
    process._takingballs_log = log
    return process


def wait_port(process, port, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if port_ready(port):
            return
        if process.poll() is not None:
            raise RuntimeError(f"server exited before port {port} became ready")
        time.sleep(.5)
    raise TimeoutError(f"server readiness timeout on port {port}")


def stop(process):
    if process is None:
        return
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    process._takingballs_log.close()


def instruction(plan):
    return (f"빨간 공은 north로 옮겨서 {plan['keep']['red']}개만 남기고, "
            f"파란 공은 south로 옮겨서 {plan['keep']['blue']}개만 남겨줘.")


def gpu_used_mib(index):
    output = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    values = {int(row.split(",")[0]): int(row.split(",")[1])
              for row in output.splitlines() if row.strip()}
    return values[index]


def strict_success(result, expected_plan):
    inventory = result.get("inventory", {})
    expected = {
        "source": {"red": expected_plan["keep"]["red"],
                   "blue": expected_plan["keep"]["blue"]},
        "north": {"red": expected_plan["remove"]["red"], "blue": 0},
        "south": {"red": 0, "blue": expected_plan["remove"]["blue"]},
    }
    counts = {place: {color: len(inventory.get(place, {}).get(color, []))
                      for color in ("red", "blue")} for place in expected}
    return bool(
        result.get("success") is True
        and result.get("plan") == expected_plan
        and counts == expected
        and result.get("unclassified_balls") == []
        and result.get("memory") == [0, 0, 1, 1]
        and result.get("button_pressed") is True
        and float(result.get("max_interarm_force_n", 1.0)) <= 1e-6
        and float(result.get("max_south_joint_motion_during_button_rad", 1.0)) <= .02
    )


def qwen_semantic_failure(audit_lines):
    return any(not row.get("validated", False) and "attempts" in row.get("error", "")
               for row in audit_lines)


def audit_slice(path, offset):
    if not path.exists():
        return []
    with path.open() as stream:
        stream.seek(offset)
        return [json.loads(line) for line in stream if line.strip()]


def audit_offset(path):
    return path.stat().st_size if path.exists() else 0


def inspect_action_trace(path, memory_off):
    required = {"vla_raw_proposal", "decoded_cartesian_gripper_signal_command",
                "supervisor_selected_cartesian_gripper_command",
                "actuator_applied_command", "reason_codes", "policy_memory"}
    records = 0
    fields_ok = True
    memory_ok = True
    instruction_hashes = {a: set() for a in AGENTS}
    with Path(path).open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            records += 1
            fields_ok = fields_ok and required <= set(row)
            if memory_off:
                memory_ok = memory_ok and row.get("policy_memory") == [0, 0, 0, 0]
            for agent, value in row.get("instruction_sha256", {}).items():
                if agent in instruction_hashes:
                    instruction_hashes[agent].add(value)
    return {"records": records, "four_action_stages_present": records > 0 and fields_ok,
            "memory_mask_correct": records > 0 and memory_ok,
            "instruction_variant_count": {a: len(v) for a, v in instruction_hashes.items()}}


def base_invalid_summary(backbone, condition, case, episode_id, reason):
    return {
        "schema": "takingballs_episode_summary_v1", "task": "TakingBalls_CenterStop",
        "version": "final", "backbone": backbone, "condition": condition,
        "seed": case["seed"], "episode_id": episode_id, "checkpoint_hashes": {},
        "full_task_success": False, "last_completed_milestone": {"milestone": "none", "agents": []},
        "terminal_phase": None, "failure_category": "infrastructure/invalid",
        "failure_reason": reason, "responsible_agent": None,
        "simulated_steps": 0, "physics_steps": 0, "control_steps": 0, "simulated_time_s": 0.0,
        "control_time_s": 0.0, "motor_override_count": 0,
        "signal_rejection_count": 0, "early_signal_count": 0,
        "wrong_signal_count": 0, "stale_signal_count": 0,
        "valid_for_table": False, "invalid_reason": reason,
    }


def write_semantic_plan_failure(path, backbone, condition, case, episode_id,
                                checkpoint_hashes, audit_rows):
    path.mkdir(parents=True, exist_ok=True)
    (path / "dependency_events.jsonl").write_text("")
    (path / "action_stages.jsonl").write_text("")
    summary = base_invalid_summary(backbone, condition, case, episode_id,
                                   "qwen_plan_output_invalid_after_internal_retries")
    summary.update(
        checkpoint_hashes=checkpoint_hashes,
        failure_category="perception/planning",
        failure_reason="qwen_plan_output_invalid_after_internal_retries",
        valid_for_table=True, invalid_reason=None,
        coordinator_backend="qwen_vlm",
        memory_observation="off" if condition.endswith("memory_off") else "on",
        qwen_audit=audit_rows,
    )
    atomic(path / "episode_summary.json", summary)
    return summary


class Evaluation:
    def __init__(self, root, backbones):
        self.root = root
        self.contract = read(root / "task_eval_contract.json")
        self.backbones = backbones
        self.children = []
        self.server_logs = root / "server_logs"
        self.oracle_audit = root / "reference_coordinator_audit.jsonl"
        self.qwen_audit = root / "qwen_coordinator_audit.jsonl"
        self.ports = {"north": 6720, "south": 6721, "oracle": 6722, "qwen": 6723}

    def freeze_manifest(self):
        cases = self.contract["heldout_cases"]
        order = {}
        for index, case in enumerate(cases):
            shift = index % len(CONDITIONS)
            order[str(case["seed"])] = list(CONDITIONS[shift:] + CONDITIONS[:shift])
        value = {
            "schema": "takingballs_evaluation_manifest_v1",
            "task": self.contract["task"], "environment_version": self.contract["environment_version"],
            "contract_sha256": hashlib.sha256((self.root / "task_eval_contract.json").read_bytes()).hexdigest(),
            "backbones": list(self.backbones), "conditions": list(CONDITIONS),
            "condition_contract": {
                "reference_memory_off": {"coordinator": "deterministic_parser_and_physical_completion_gate", "policy_memory_visible": False},
                "vlm_memory_off": {"coordinator": "Qwen/Qwen2.5-VL-3B-Instruct", "policy_memory_visible": False},
                "reference_memory_on": {"coordinator": "deterministic_parser_and_physical_completion_gate", "policy_memory_visible": True},
                "vlm_memory_on": {"coordinator": "Qwen/Qwen2.5-VL-3B-Instruct", "policy_memory_visible": True},
            },
            "rollouts_per_cell": 20, "heldout_cases": cases,
            "within_seed_condition_order": order,
            "same_seed_camera_timeout_controller_and_scorer": True,
            "invalid_retry_limit": MAX_ATTEMPTS,
            "pilot_training_seed_results_included": False,
            "teacher_or_synthetic_results_included": False,
            "evaluation_compute": self.contract["evaluation_compute"],
        }
        encoded = json.dumps(value, indent=2, sort_keys=True) + "\n"
        path = self.root / "evaluation_manifest.json"
        if path.exists() and path.read_text() != encoded:
            raise RuntimeError("refusing to change frozen evaluation_manifest.json")
        path.write_text(encoded)

    def start_coordinators(self):
        base_env = dict(os.environ, HF_HUB_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1",
                        OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
        for port in self.ports.values():
            if port_ready(port):
                raise RuntimeError(f"paper evaluation port already occupied: {port}")
        oracle = spawn([
            sys.executable, "-u", str(REPO / "scripts/tools/serve_takingballs_oracle_coordinator.py"),
            "--port", str(self.ports["oracle"]), "--audit", str(self.oracle_audit),
        ], self.server_logs / "reference.log", cwd=REPO, env=base_env)
        self.children.append(oracle)
        wait_port(oracle, self.ports["oracle"], 30)
        qwen = spawn([
            str(Path(_mavla_path('isaac_python', ''))), "-u", "-m", "TakingBalls.serve_vlm",
            "--gpu", str(self.contract["evaluation_compute"]["coordinator_gpu"]),
            "--port", str(self.ports["qwen"]),
            "--model", self.contract["vlm_checkpoint"]["absolute_path"],
            "--audit", str(self.qwen_audit),
        ], self.server_logs / "qwen.log", cwd=GROOT,
            env=dict(base_env, PYTHONPATH=os.pathsep.join((str(GROOT), str(GROOT / "TakingBalls")))))
        self.children.append(qwen)
        wait_port(qwen, self.ports["qwen"], 600)
        metadata = json.load(urlopen(f"http://127.0.0.1:{self.ports['qwen']}", timeout=5))
        if Path(metadata.get("model", "")).resolve() != Path(self.contract["vlm_checkpoint"]["absolute_path"]).resolve():
            raise RuntimeError(f"Qwen checkpoint mismatch: {metadata}")

    def start_policy_servers(self, backbone):
        records = self.contract["vla_checkpoints"][backbone]
        base_env = dict(os.environ, HF_HUB_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1",
                        OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
        server_gpus = self.contract["evaluation_compute"][f"{backbone}_policy_gpus"]
        processes = []
        for agent in AGENTS:
            checkpoint = records[agent]["absolute_path"]
            if backbone == "groot":
                command = [
                    str(Path(_mavla_path('groot_python', ''))), "-u",
                    str(GROOT / "serve_groot_official.py"), "--checkpoint", checkpoint,
                    "--data_config", "TakingBalls.pure_official_flow_data_config:TakingBallsPureOfficialFlowDataConfig",
                    "--agent", agent, "--gpu", str(server_gpus[agent]),
                    "--port", str(self.ports[agent]), "--cpu_threads", "4",
                    "--inference_noise_mode", "fresh",
                ]
                cwd, env = GROOT, base_env
            else:
                command = [
                    str(Path(_mavla_path('pi_python', ''))), "-u",
                    str(REPO / "scripts/tools/serve_takingballs_pi05_pure_official_flow_checkpoint.py"),
                    "--training_run", str(REPO / "takingballs_runs/centerstop_cartesian_rotvec_final/pi05_pure_official_flow_final/train"),
                    "--checkpoint", checkpoint, "--agent", agent,
                    "--port", str(self.ports[agent]),
                ]
                cwd = PI
                env = dict(base_env, CUDA_VISIBLE_DEVICES=str(server_gpus[agent]),
                           XLA_PYTHON_CLIENT_MEM_FRACTION=".18",
                           XLA_PYTHON_CLIENT_PREALLOCATE="false")
            server = spawn(command, self.server_logs / f"{backbone}_{agent}.log", cwd=cwd, env=env)
            self.children.append(server)
            processes.append(server)
            wait_port(server, self.ports[agent], 600)
        return processes

    def run_attempt(self, backbone, condition, case, attempt):
        destination = self.root / "runs" / backbone / condition / str(case["seed"])
        log_path = destination.parent / f"{case['seed']}.attempt-{attempt}.log"
        if destination.exists():
            invalid_root = self.root / "invalid_attempts" / backbone / condition
            invalid_root.mkdir(parents=True, exist_ok=True)
            archive = invalid_root / f"{case['seed']}.preexisting-{time.time_ns()}"
            shutil.move(str(destination), str(archive))
        episode_id = f"{backbone}:{condition}:{case['seed']}"
        coordinator = "qwen_vlm" if condition.startswith("vlm") else "deterministic_oracle"
        endpoint_key = "qwen" if coordinator == "qwen_vlm" else "oracle"
        audit_path = self.qwen_audit if coordinator == "qwen_vlm" else self.oracle_audit
        offset = audit_offset(audit_path)
        checkpoint_records = self.contract["vla_checkpoints"][backbone]
        wrapper = ("taking_balls_groot_paper_instrumented.py" if backbone == "groot"
                   else "taking_balls_pi05_paper_instrumented.py")
        command = [
            str(Path(_mavla_path('isaac_python', ''))), "-u",
            str(REPO / "scripts/environments/state_machine" / wrapper),
            "--headless", "--device", "cpu", "--seed", str(case["seed"]),
            "--action_horizon", "4", "--max_steps", "6000",
            "--north_port", str(self.ports["north"]), "--south_port", str(self.ports["south"]),
            "--vlm_endpoint", f"http://127.0.0.1:{self.ports[endpoint_key]}",
            "--completion_vlm_endpoint", f"http://127.0.0.1:{self.ports[endpoint_key]}",
            "--coordinator_backend", coordinator, "--instruction", instruction(case["plan"]),
            "--output", str(destination),
            "--north_checkpoint", checkpoint_records["north"]["absolute_path"],
            "--south_checkpoint", checkpoint_records["south"]["absolute_path"],
            "--paper_instrumentation", "--paper_episode_id", episode_id,
            "--paper_backbone", backbone, "--paper_condition", condition,
        ]
        if condition.endswith("memory_off"):
            command.append("--memory_bank_off")
        environment_gpu = int(self.contract["evaluation_compute"]["environment_gpu"])
        while gpu_used_mib(environment_gpu) > ENVIRONMENT_GPU_MAX_USED_MIB:
            self.update_status("waiting_for_environment_gpu_headroom", backbone=backbone,
                               condition=condition, seed=case["seed"],
                               environment_gpu=environment_gpu,
                               environment_gpu_used_mib=gpu_used_mib(environment_gpu),
                               environment_gpu_launch_limit_mib=ENVIRONMENT_GPU_MAX_USED_MIB)
            time.sleep(60)
        process = spawn(command, log_path, cwd=REPO,
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(environment_gpu),
                                 HF_HUB_OFFLINE="1",
                                 NO_ALBUMENTATIONS_UPDATE="1", OMP_NUM_THREADS="4",
                                 OPENBLAS_NUM_THREADS="4"))
        try:
            try:
                code = process.wait(timeout=self.contract["timeout"]["wall_seconds_per_attempt"])
                wall_timeout = False
            except subprocess.TimeoutExpired:
                wall_timeout = True
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL); process.wait()
            process._takingballs_log.close()
            audit_rows = audit_slice(audit_path, offset)
            summary_path = destination / "episode_summary.json"
            result_path = destination / "result.json"
            checkpoint_hashes = checkpoint_records
            if coordinator == "qwen_vlm" and not summary_path.exists() and qwen_semantic_failure(audit_rows):
                summary = write_semantic_plan_failure(destination, backbone, condition, case,
                                                      episode_id, checkpoint_hashes, audit_rows)
                return True, summary
            if wall_timeout:
                reason = "episode_wall_timeout"
            elif not result_path.exists() or not summary_path.exists():
                reason = f"missing_result_or_summary_exit_{code}"
            else:
                result = read(result_path)
                summary = read(summary_path)
                invalid_reasons = []
                if result.get("controller") != backbone or result.get("policy_backend") != backbone:
                    invalid_reasons.append("learned_backend_mismatch")
                if result.get("low_level_arm_controller") != "TCPJacobianAction":
                    invalid_reasons.append("controller_changed")
                if result.get("runtime_high_level_ik") is not False:
                    invalid_reasons.append("runtime_high_level_ik_changed")
                expected_paths = {a: checkpoint_records[a]["absolute_path"] for a in AGENTS}
                actual_paths = result.get("policy_checkpoints") or {}
                normalized_actual = {
                    a: str(Path(actual_paths[a]).resolve()) if actual_paths.get(a) else None
                    for a in AGENTS
                }
                path_pair_attested = False
                attestation_path = Path(_mavla_path('isaaclab', 'takingballs_runs/centerstop_cartesian_rotvec_final/a100_groot_path_independent_attestation_validation_20260916.json'))
                if backbone == "groot" and attestation_path.is_file():
                    attestation = read(attestation_path)
                    agents = attestation.get("agents") or {}
                    path_pair_attested = all(
                        agents.get(a, {}).get("validated") is True
                        and normalized_actual.get(a) == agents[a].get("remote_checkpoint")
                        and expected_paths.get(a) == agents[a].get("local_checkpoint")
                        and bool(agents[a].get("manifest_sha256"))
                        and agents[a].get("manifest_sha256") == agents[a].get("metadata_manifest_sha256")
                        for a in AGENTS
                    )
                if normalized_actual != expected_paths and not path_pair_attested:
                    invalid_reasons.append("checkpoint_mismatch")
                if result.get("coordinator_backend") != coordinator:
                    invalid_reasons.append("coordinator_mismatch_or_fallback")
                if str(result.get("failure") or "").startswith("runtime_error"):
                    invalid_reasons.append("runtime_error")
                if not (destination / "action_stages.jsonl").is_file() or not (destination / "dependency_events.jsonl").is_file():
                    invalid_reasons.append("instrumentation_missing")
                    trace_checks = None
                else:
                    trace_checks = inspect_action_trace(
                        destination / "action_stages.jsonl", condition.endswith("memory_off")
                    )
                    if not trace_checks["four_action_stages_present"]:
                        invalid_reasons.append("action_stage_trace_invalid")
                    if not trace_checks["memory_mask_correct"]:
                        invalid_reasons.append("memory_mask_trace_invalid")
                if coordinator == "qwen_vlm" and any(row.get("model") != self.contract["vlm_checkpoint"]["absolute_path"] for row in audit_rows):
                    invalid_reasons.append("vlm_checkpoint_mismatch")
                if not audit_rows:
                    invalid_reasons.append("coordinator_audit_missing")
                summary["checkpoint_hashes"] = checkpoint_hashes
                summary["coordinator_audit_records"] = len(audit_rows)
                summary["instrumentation_checks"] = trace_checks
                summary["coordinator_backend"] = coordinator
                summary["memory_observation"] = "off" if condition.endswith("memory_off") else "on"
                summary["full_task_success"] = strict_success(result, case["plan"])
                if result.get("plan") != case["plan"] and not invalid_reasons:
                    summary.update(full_task_success=False, failure_category="perception/planning",
                                   failure_reason="coordinator_plan_mismatch", responsible_agent="coordinator")
                if invalid_reasons:
                    summary.update(valid_for_table=False, invalid_reason=";".join(invalid_reasons),
                                   failure_category="infrastructure/invalid")
                else:
                    summary.update(valid_for_table=True, invalid_reason=None)
                atomic(summary_path, summary)
                return not invalid_reasons, summary
            summary = base_invalid_summary(backbone, condition, case, episode_id, reason)
            summary["checkpoint_hashes"] = checkpoint_hashes
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "dependency_events.jsonl").touch()
            atomic(summary_path, summary)
            return False, summary
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL); process.wait()
            if not process._takingballs_log.closed:
                process._takingballs_log.close()

    def update_status(self, state, **extra):
        atomic(self.root / "status.json", {"schema": "takingballs_paper_table_status_v1",
                                           "state": state, "time": time.time(),
                                           "values_estimated": False, **extra})

    def aggregate(self):
        subprocess.run([sys.executable, str(REPO / "scripts/tools/aggregate_takingballs_paper_tables.py"),
                        "--root", str(self.root)], check=True, cwd=REPO)

    def run(self):
        self.freeze_manifest()
        self.aggregate()
        self.start_coordinators()
        cases = self.contract["heldout_cases"]
        for backbone in self.backbones:
            policy_servers = self.start_policy_servers(backbone)
            try:
                for case_index, case in enumerate(cases):
                    shift = case_index % len(CONDITIONS)
                    for condition in CONDITIONS[shift:] + CONDITIONS[:shift]:
                        destination = self.root / "runs" / backbone / condition / str(case["seed"])
                        if destination.joinpath("episode_summary.json").is_file():
                            old = read(destination / "episode_summary.json")
                            if old.get("valid_for_table") is True:
                                continue
                        valid = False
                        for attempt in range(1, MAX_ATTEMPTS + 1):
                            self.update_status("evaluating", backbone=backbone, condition=condition,
                                               seed=case["seed"], attempt=attempt)
                            valid, summary = self.run_attempt(backbone, condition, case, attempt)
                            if valid:
                                break
                            invalid_root = self.root / "invalid_attempts" / backbone / condition
                            invalid_root.mkdir(parents=True, exist_ok=True)
                            archive = invalid_root / f"{case['seed']}.attempt-{attempt}"
                            if archive.exists():
                                shutil.rmtree(archive)
                            shutil.move(str(destination), str(archive))
                        if not valid:
                            destination.mkdir(parents=True, exist_ok=True)
                            summary = base_invalid_summary(backbone, condition, case,
                                f"{backbone}:{condition}:{case['seed']}", "invalid_after_three_attempts")
                            summary["checkpoint_hashes"] = self.contract["vla_checkpoints"][backbone]
                            (destination / "dependency_events.jsonl").write_text("")
                            atomic(destination / "episode_summary.json", summary)
                        self.aggregate()
            finally:
                for process in reversed(policy_servers):
                    stop(process)
                    self.children.remove(process)
        self.aggregate()
        final_status = read(self.root / "status.json")
        if final_status["state"] == "complete":
            self.update_status("complete", table2="TABLE2.md", table3="TABLE3.md")

    def close(self):
        for process in reversed(self.children):
            stop(process)
        self.children.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbone", action="append", choices=("groot", "pi05"))
    parser.add_argument("--lock", type=Path, default=Path("/tmp/takingballs_paper_gpu2.lock"))
    args = parser.parse_args()
    backbones = tuple(args.backbone or ("groot", "pi05"))
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with args.lock.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        evaluation = Evaluation(root, backbones)
        try:
            evaluation.run()
        except Exception as exc:
            evaluation.update_status("incomplete", fatal_error=repr(exc))
            raise
        finally:
            evaluation.close()


if __name__ == "__main__":
    main()
