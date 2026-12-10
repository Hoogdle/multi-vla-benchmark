"""Evaluate GR00T direct joint actions under the no-runtime-IK contract.

VLM task/button instructions and explicit safety verification remain. Access and
done requests originate in the learned policy; no visual-done override is used.
"""

from mavla_paths import resolve_path as _mavla_path
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from evaluate_groot import instruction, TaskPlan, source_snapshot, verdict


def learned_verdict(result, case):
    contract = result.get("learned_execution_contract", {})
    expected = {"runtime_ik": False, "scripted_grasp": False, "rgbd_motor_assistance": False,
                "visual_done_override": False, "learned_access_and_done": True,
                "outside_shared_region_motion_allowed": True,
                "motor_source": "groot_direct_joint_and_gripper"}
    if any(type(contract.get(k)) is not type(v) or contract.get(k) != v for k, v in expected.items()):
        return "missing or incompatible learned-only execution contract"
    return verdict(result, case)


def verify_variant_sources(repo, expected):
    actual = source_snapshot(repo)
    for path in (repo/"scripts/environments/state_machine/taking_balls_groot.py", Path(__file__).resolve(), Path(__file__).resolve().parent/"learned_execution_contract.py"):
        actual[str(path.relative_to(repo))] = hashlib.sha256(path.read_bytes()).hexdigest()
    changed = sorted(key for key in actual.keys() | expected.keys() if actual.get(key) != expected.get(key))
    if changed:
        raise RuntimeError(f"evaluation source changed: {changed}")


def validated_development_spec(args, root):
    indices = args.diagnostic_indices
    if not indices or len(indices) != len(set(indices)) or any(not 0 <= index < 50 for index in indices):
        raise ValueError("development indices must be unique in 0..49")
    full = (args.training_run/"training_complete.json").is_file()
    if full and (args.training_run/"diagnostic_complete.json").is_file():
        raise ValueError("ambiguous full and diagnostic training markers")
    command = [sys.executable, str(root/"evaluate_groot.py"), "--training_run", str(args.training_run),
        "--output", str(args.output), "--seed_base", str(args.seed_base), "--repetitions", "1",
        "--max_steps", str(args.max_steps), "--sim_gpu", str(args.sim_gpu), "--policy_gpu", str(args.policy_gpu),
        "--north_port", str(args.north_port), "--south_port", str(args.south_port), "--dry_run"]
    if not full:
        command += ["--diagnostic_indices", *map(str, indices)]
    # Full markers must pass the original full-coverage/data/checkpoint gates.
    # This is a dry-run preflight only; actual trials remain development cases.
    spec = json.loads(subprocess.check_output(command, text=True))
    cases = {case["case"]: case for case in spec["cases"]}
    if any(index not in cases for index in indices):
        raise ValueError("preflight omitted a requested development case")
    spec["cases"] = [cases[index] for index in indices]
    spec["preflight_training_marker"] = "training_complete.json" if full else "diagnostic_complete.json"
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training_run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostic_indices", type=int, nargs="+", required=True)
    parser.add_argument("--seed_base", type=int, default=530000)
    parser.add_argument("--max_steps", type=int, default=8000)
    parser.add_argument("--sim_gpu", type=int, choices=(0, 3, 4), default=4)
    parser.add_argument("--policy_gpu", type=int, choices=(0, 3, 4), default=4)
    parser.add_argument("--north_port", type=int, default=5620)
    parser.add_argument("--south_port", type=int, default=5621)
    parser.add_argument("--inference_noise_mode", choices=("fresh", "fixed_per_episode"), default="fresh")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    # Derive the repository from the known scripts location, avoiding a cwd assumption.
    repo = next(parent for parent in root.parents if (parent/"scripts/environments/state_machine").is_dir())
    spec = validated_development_spec(args, root)
    if spec["policy_representation"] != "absolute_joint_10hz":
        raise ValueError("learned-only execution requires absolute joint checkpoints")
    wrapper = repo/"scripts/environments/state_machine/taking_balls_groot.py"
    spec["source_sha256"][str(wrapper.relative_to(repo))] = hashlib.sha256(wrapper.read_bytes()).hexdigest()
    spec["source_sha256"][str(Path(__file__).resolve().relative_to(repo))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    contract_source = root/"learned_execution_contract.py"
    spec["source_sha256"][str(contract_source.relative_to(repo))] = hashlib.sha256(contract_source.read_bytes()).hexdigest()
    spec.setdefault("purpose", "learned_only_motor_diagnostic")
    spec["coordination_variant"] = "groot_direct_joint_learned_communication"
    spec["inference_noise_mode"] = args.inference_noise_mode
    spec.setdefault("comparison_limitations", "Development diagnostic, not a held-out success estimate. Runtime IK and scripted grasping forbidden; learned communication is subject to explicit safety/physical verification.")
    if args.dry_run:
        print(json.dumps(spec, indent=2)); return
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"evaluation_spec.json").write_text(json.dumps(spec, indent=2))
    (args.output/"owner.json").write_text(json.dumps({"pid": os.getpid(), "start_ticks":
        Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()[19]}, indent=2))
    sys.path.insert(0, str(root.parent))
    from official_inference_client import OfficialGrootClient
    processes, logs, results = [], [], []
    sim = None
    try:
        for agent, port in zip(("north", "south"), (args.north_port, args.south_port)):
            with socket.socket() as check:
                check.bind(("127.0.0.1", port))
            log = (args.output/f"{agent}_server.log").open("w")
            logs.append(log)
            command = [str(Path(_mavla_path('groot_python', ''))), str(root.parent/"serve_groot_official.py"),
                "--checkpoint", spec["training"]["checkpoints"][agent], "--data_config", "TakingBalls.data_config:TakingBallsJointDataConfig",
                "--gpu", str(args.policy_gpu), "--port", str(port), "--cpu_threads", "4",
                "--inference_noise_mode", args.inference_noise_mode]
            process = subprocess.Popen(command, cwd=root.parent,
                env=dict(os.environ, HF_HUB_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1"), stdout=log, stderr=subprocess.STDOUT)
            processes.append(process)
            (args.output/f"{agent}_server.json").write_text(json.dumps({"pid": process.pid, "command": command}, indent=2))
            deadline = time.monotonic()+180
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"{agent} policy server exited before readiness")
                client = OfficialGrootClient(port=port, timeout_ms=1000)
                try:
                    ready = client.ping()
                finally:
                    client.close()
                if ready:
                    break
                time.sleep(1)
            else:
                raise TimeoutError(f"{agent} policy startup timed out")
        for case in spec["cases"]:
            verify_variant_sources(repo, spec["source_sha256"])
            if any(process.poll() is not None for process in processes):
                raise RuntimeError("owned policy server ended")
            episode = args.output/f"case_{case['case']:03d}"
            command = [sys.executable, "-u", str(wrapper), "--headless", "--device", "cpu", "--controller", "groot",
                "--policy_representation", "absolute_joint_10hz", "--north_port", str(args.north_port),
                "--south_port", str(args.south_port), "--seed", str(case["seed"]), "--action_horizon", "4",
                "--vlm_endpoint", spec["vlm_endpoint"], "--completion_vlm_endpoint", spec["completion_vlm_endpoint"],
                "--instruction", instruction(TaskPlan.from_dict(case["plan"])), "--record",
                "--max_steps", str(args.max_steps), "--output", str(episode)]
            record = {"case": case, "command": command, "start_time": time.time(), "source_sha256": spec["source_sha256"]}
            path = args.output/f"case_{case['case']:03d}.attempt.json"
            with (args.output/f"case_{case['case']:03d}.log").open("w") as log:
                sim = subprocess.Popen(command, cwd=repo, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.sim_gpu)),
                                       stdout=log, stderr=subprocess.STDOUT)
                record["pid"] = sim.pid
                path.write_text(json.dumps(record, indent=2))
                record["returncode"] = sim.wait()
                sim = None
            result_path = episode/"result.json"
            result = json.loads(result_path.read_text()) if result_path.exists() else {}
            reason = learned_verdict(result, case)
            if result.get("policy_representation") != "absolute_joint_10hz":
                reason = "unexpected motor representation"
            verify_variant_sources(repo, spec["source_sha256"])
            record.update(result=result, reason=reason, passed=reason is None and record["returncode"] == 0, end_time=time.time())
            path.write_text(json.dumps(record, indent=2))
            results.append(record)
            (args.output/"summary.json").write_text(json.dumps({"purpose": spec["purpose"], "prescribed_cases": len(spec["cases"]),
                "completed_cases": len(results), "passed": sum(row["passed"] for row in results), "retries": 0, "results": results}, indent=2))
            print(json.dumps({"case": case["case"], "passed": record["passed"], "reason": reason}), flush=True)
    except Exception as error:
        (args.output/"evaluation_error.json").write_text(json.dumps({"error": repr(error)}, indent=2))
        raise
    finally:
        if sim is not None and sim.poll() is None:
            sim.terminate()
            try:
                sim.wait(timeout=30)
            except subprocess.TimeoutExpired:
                sim.kill()
                sim.wait()
        for process in processes:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        for log in logs:
            log.close()


if __name__ == "__main__":
    main()
