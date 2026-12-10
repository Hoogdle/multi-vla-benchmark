"""Bounded warmstart on the available physical episode, followed by four fixed rollouts."""

from mavla_paths import resolve_path as _mavla_path
from pathlib import Path
import json
import os
import subprocess
import sys
import traceback

TASK = Path(__file__).resolve().parent
ROOT = TASK.parent
OUT = TASK / "artifacts/physical_staged50/groot_pilot_v146"
PYTHON = Path(_mavla_path('groot_python', ''))
ISAAC = Path(_mavla_path('isaac_python', ''))
CASES = [(97146, "side", -70), (97147, "side", 20), (97148, "down", -160), (97149, "down", 110)]
STEPS = 500
APPROACH_ENDPOINT = "http://127.0.0.1:18894"
EVALUATION_NAME = "evaluation_retry_v147"
RESULTS_NAME = "staged_evaluation_results.json"
RECORDED_PROFILE = False
BELT_SUPPORTED_PROFILE = False
DIRECT_FLIP_PROFILE = False
MEMORY_BANK_ENABLED = True
MAX_EVAL_STEPS = 6500
TRIAL_TIMEOUT_SECONDS = 1800


def run(command, name):
    (OUT / "status.json").write_text(json.dumps({"stage": name, "pid": os.getpid(), "command": list(map(str, command))}, indent=2))
    with (OUT / f"{name}.log").open("w") as log:
        subprocess.run(list(map(str, command)), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def evaluate(*, checkpoint_root=None):
    from . import evaluate_quality40 as evaluation
    evaluation._spawn_mode_schedule = lambda requested, count: [case[1] for case in CASES]
    staged_results = (json.loads((OUT / RESULTS_NAME).read_text())
                      if "--finish_fourth" in sys.argv else [])
    original = evaluation.runner_command
    def runner(spec, **kwargs):
        _, mode, yaw = next(case for case in CASES if case[0] == kwargs["seed"])
        kwargs["spawn_barcode_mode"] = mode
        command = original(spec, **kwargs) + [
            "--staged_vlm_policy", "--contact_align_before_flip", "--physical_contact_align",
            "--completion_vlm_endpoint", "http://127.0.0.1:18893", "--spawn_at_station",
            "--spawn_yaw_deg", str(yaw), "--spawn_x_jitter_m", ".04", "--spawn_y_jitter_m", ".05",
            "--pad_static_friction", "1.2", "--pad_dynamic_friction", "1.0",
            "--staged_contact_timeout_steps", "1500",
        ]
        if RECORDED_PROFILE:
            command.extend(["--physical_training_camera_profile", "--recorded_com_action_decoder", "--bounded_ik"])
        if BELT_SUPPORTED_PROFILE:
            command.append("--physical_belt_supported_motion")
        if not MEMORY_BANK_ENABLED:
            command.append('--memory_bank_off')
        if DIRECT_FLIP_PROFILE:
            command.extend(["--staged_direct_flip", "--reference_pad_geometry"])
            command[command.index('--spawn_x_jitter_m') + 1] = '.025'
            command[command.index('--spawn_y_jitter_m') + 1] = '.02'
        return command
    evaluation.runner_command = runner
    original_trial = evaluation.run_trial
    def trial(spec, **kwargs):
        _, mode, yaw = next(case for case in CASES if case[0] == kwargs["seed"])
        kwargs["spawn_barcode_mode"] = mode
        result = original_trial(spec, **kwargs)
        result["fixed_yaw_deg"] = yaw
        result["legacy_evaluator_result"] = result["result"]
        log = Path(result["log"]).read_text(errors="replace")
        records = [json.loads(line.split("[flip-policy-staged] ", 1)[1])
                   for line in log.splitlines() if "[flip-policy-staged] {" in line]
        terminal = records[-1] if records else {}
        events = {item["event"] for item in terminal.get("milestones", [])}
        required = {"bilateral_contact", "align", "final_flip", "land", "land_and_separate", "button"}
        if DIRECT_FLIP_PROFILE:
            required.remove('align')
        if DIRECT_FLIP_PROFILE or not BELT_SUPPORTED_PROFILE:
            required.add("lift")
        expected_profile = ("direct_flip" if DIRECT_FLIP_PROFILE else
                            "belt_supported" if BELT_SUPPORTED_PROFILE else "airborne")
        if mode == "down":
            required.add("reveal_turn")
        if mode == "up":
            required = {"button"}
        memory = terminal.get("memory", {})
        up_unmanipulated = mode != "up" or (memory.get("grasp_id") == -1
            and not events.intersection({"bilateral_contact", "lift", "reveal_turn", "final_flip"}))
        complete = ("[flip-policy] STAGED_SUCCESS with fresh VLM approval" in log
                    and required <= events and memory.get("phase") == "done"
                    and up_unmanipulated
                    and terminal.get("motion_profile", "airborne") == expected_profile
                    and memory.get("completion_approved") is True
                    and terminal.get('shared_ready_memory_enabled', True) == MEMORY_BANK_ENABLED
                    and evaluation.COMMUNICATION_VIOLATION_MARKER not in log)
        failure = terminal.get("vlm_event") or {}
        error = failure.get("error", "")
        if result["exit_code"] == 0:
            result["result"] = "success" if complete else "failure"
        elif any(message in error for message in (
                "Measured grasp", "Measured pad", "Measured final grasp", "Measured completion", "Reveal plan contradicts",
                "Box began flipping", "Learned grasp contact drift", "Box was released",
                "North violated", "no VLM completion approval", "Staged approach timed out",
                "Belt-supported policy lost")):
            result["result"] = "failure"
        if evaluation.COMMUNICATION_VIOLATION_MARKER in log:
            result["result"] = "communication_violation"
        result["staged_evidence"] = terminal
        staged_results.append({"seed": kwargs["seed"], "mode": mode, "yaw_deg": yaw,
                               "vlm_enabled": True, "memory_bank_enabled": MEMORY_BANK_ENABLED,
                               "result": result["result"], "error": error,
                               "milestones": terminal.get("milestones", []),
                               "completion_approved": memory.get("completion_approved", False)})
        (OUT / RESULTS_NAME).write_text(json.dumps(staged_results, indent=2))
        return result
    evaluation.run_trial = trial
    sys.argv = [sys.argv[0], "--backend", "groot", "--gpu", "0",
                "--north_port", "5816", "--south_port", "5817",
                "--groot_checkpoint_root", str(checkpoint_root or OUT / "train"), "--checkpoint_step", str(STEPS),
                "--ready_communication", "--face_assignment_mode", "external_vlm",
                "--face_vlm_endpoint", APPROACH_ENDPOINT, "--episodes", str(len(CASES)),
                "--seeds", *[str(case[0]) for case in CASES], "--max_steps", str(MAX_EVAL_STEPS),
                "--trial_timeout_seconds", str(TRIAL_TIMEOUT_SECONDS), "--keep_failure_videos",
                "--output_root", str(OUT / EVALUATION_NAME)]
    evaluation.main()


def main():
    global APPROACH_ENDPOINT, EVALUATION_NAME, RESULTS_NAME, CASES, RECORDED_PROFILE, MAX_EVAL_STEPS, TRIAL_TIMEOUT_SECONDS
    if "--finish_fourth" in sys.argv:
        EVALUATION_NAME = "evaluation_fourth_v149"
        CASES = [CASES[-1]]
    if "--consistency" in sys.argv:
        APPROACH_ENDPOINT = "http://127.0.0.1:18895"
        EVALUATION_NAME = "evaluation_consistency_v148"
        RESULTS_NAME = "staged_evaluation_results_v148.json"
    if "--recorded_profile" in sys.argv:
        APPROACH_ENDPOINT = "http://127.0.0.1:18895"
        EVALUATION_NAME = "evaluation_recorded_profile_v150"
        RESULTS_NAME = "staged_evaluation_results_v150.json"
        RECORDED_PROFILE = True
        MAX_EVAL_STEPS = 16000
        TRIAL_TIMEOUT_SECONDS = 7200
    if "--evaluate" in sys.argv:
        (OUT / "status.json").write_text(json.dumps({"stage": "evaluate", "pid": os.getpid(), "output": EVALUATION_NAME}))
        try:
            evaluate()
            from .summarize_physical_groot_comparisons import write_comparison
            write_comparison(OUT)
            (OUT / "status.json").write_text(json.dumps({"stage": "completed", "output": EVALUATION_NAME}))
        except BaseException:
            (OUT / "evaluation_retry_failure.txt").write_text(traceback.format_exc())
            (OUT / "status.json").write_text(json.dumps({"stage": "evaluation_failed", "output": EVALUATION_NAME}))
            raise
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "pilot_plan.json").exists():
        raise FileExistsError("Pilot already launched; do not overwrite")
    plan = {"new_physical_episodes": 1, "warmstart_legacy_episodes": 50,
            "steps_per_agent": STEPS, "batch_size": 16, "learning_rate": 1e-5,
            "gpu": 0, "agent_execution": "sequential", "evaluation_cases": CASES,
            "evaluation_max_steps": 6500, "new_data_collection": False,
            "scope": "small-data baseline; not a generalization or memory ablation claim",
            "controller_limit": "physical demonstration v37 predates the COM-to-link Jacobian correction"}
    (OUT / "pilot_plan.json").write_text(json.dumps(plan, indent=2))
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    try:
        manifest = json.loads((OUT / "datasets/lerobot_v3_dual/dual_agent_manifest.json").read_text())
        for agent in ("north", "south"):
            run([ISAAC, ROOT / "convert_lerobot_v3_to_groot_v2.py",
                 "--source", OUT / f"datasets/lerobot_v3_dual/{agent}",
                 "--output", OUT / f"datasets/groot_v2/{agent}",
                 "--modality_factory", "FlipBoxes_v2.communication_contract:groot_communication_modality",
                 "--tasks_from_source"], f"convert_{agent}")
        for agent in ("north", "south"):
            weight = manifest["communication_contract"]["ready_bce_sample_weights_by_agent"][agent]["positive"]
            run([PYTHON, ROOT / "train_groot_official.py",
                 "--dataset_root", OUT / f"datasets/groot_v2/{agent}",
                 "--output_dir", OUT / f"train/{agent}",
                 "--base_model_path", TASK / f"artifacts/natural_ready_button50/train_15epoch/{agent}/checkpoint-51900",
                 "--data_config", f"FlipBoxes_v2.communication_data_config:FlipBoxes{agent.title()}CommunicationDataConfig",
                 "--ready_head", "--ready_positive_sample_weight", str(weight),
                 "--gpu", "0", "--steps", str(STEPS), "--save_steps", str(STEPS),
                 "--batch_size", "16", "--num_workers", "2", "--learning_rate", "1e-5"], f"train_{agent}")
        run([ISAAC, "-m", "FlipBoxes_v2.run_physical_groot_pilot", "--evaluate"], "evaluate")
        (OUT / "status.json").write_text(json.dumps({"stage": "completed", "task_success_rate": "see evaluation/summary.tsv"}, indent=2))
    except BaseException:
        (OUT / "failure.txt").write_text(traceback.format_exc())
        (OUT / "status.json").write_text(json.dumps({"stage": "failed", "detail": str(OUT / "failure.txt")}, indent=2))
        raise


if __name__ == "__main__":
    main()
