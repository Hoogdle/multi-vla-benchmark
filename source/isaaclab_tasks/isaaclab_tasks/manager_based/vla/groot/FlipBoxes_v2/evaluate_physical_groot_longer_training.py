"""Prepare a fixed development evaluation; --run requires both finished models."""
import argparse
import json
import os
from pathlib import Path
import traceback

from . import run_physical_groot_pilot as pilot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / "artifacts/physical_staged50/groot_train15epoch_v151"
    plan = {
        "scope": "four reused development conditions; not an independent heldout evaluation",
        "checkpoint_root": str(root / "train"), "checkpoint_step": 5000,
        "cases": pilot.CASES, "x_jitter_m": .04, "y_jitter_m": .05,
        "contact_budget_steps": 1500, "episode_budget_steps": 16000,
        "wall_timeout_seconds_per_trial": 7200, "gpu": 0,
        "approach_endpoint": "http://127.0.0.1:18895", "completion_endpoint": "http://127.0.0.1:18893",
        "recorded_camera_and_bounded_com_profile": True,
        "measured_completion_guard": True, "north_joint_servo_hold_during_button": True,
        "comparison_note": "Both training duration and completion/button execution changed since v150; not a single-factor ablation",
        "output": str(root / "evaluation_v154"),
    }
    if not args.run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    training_state = json.loads((root / "status.json").read_text())
    if training_state.get("stage") != "completed" or training_state.get("completed_agents") != ["north", "south"]:
        raise RuntimeError("Both training jobs must finish before this evaluation can start")
    for agent in ("north", "south"):
        checkpoint = root / f"train/{agent}/checkpoint-5000"
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
        required = ["config.json", "experiment_cfg/metadata.json", *set(index["weight_map"].values())]
        if (state.get("global_step") != 5000 or not any(k.startswith("ready_head.") for k in index["weight_map"])
                or any(not (checkpoint / name).is_file() for name in required)):
            raise RuntimeError(f"Incomplete trained model: {checkpoint}")
    if Path(plan["output"]).exists():
        raise FileExistsError(plan["output"])
    with (root / "evaluation_plan_v154.json").open("x") as stream:
        json.dump(plan, stream, ensure_ascii=False, indent=2)
    pilot.OUT = root
    pilot.STEPS = 5000
    pilot.RECORDED_PROFILE = True
    pilot.APPROACH_ENDPOINT = plan["approach_endpoint"]
    pilot.EVALUATION_NAME = "evaluation_v154"
    pilot.RESULTS_NAME = "staged_evaluation_results_v154.json"
    pilot.MAX_EVAL_STEPS = plan["episode_budget_steps"]
    pilot.TRIAL_TIMEOUT_SECONDS = plan["wall_timeout_seconds_per_trial"]
    status = root / "evaluation_status_v154.json"
    status.write_text(json.dumps({"stage": "running", "pid": os.getpid()}))
    try:
        pilot.evaluate()
        rows = json.loads((root / pilot.RESULTS_NAME).read_text())
        if [r["seed"] for r in rows] != [case[0] for case in pilot.CASES]:
            raise RuntimeError("Not all four fixed conditions completed")
        summary = {"plan": plan, "completed": len(rows),
                   "successes": sum(r["result"] == "success" for r in rows), "rows": rows}
        (root / "evaluation_summary_v154.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        status.write_text(json.dumps({"stage": "completed", "completed": len(rows)}))
    except BaseException:
        (root / "evaluation_failure_v154.txt").write_text(traceback.format_exc())
        status.write_text(json.dumps({"stage": "failed"}))
        raise


if __name__ == "__main__":
    main()
