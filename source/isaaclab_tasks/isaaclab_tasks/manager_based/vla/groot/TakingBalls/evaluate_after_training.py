"""Wait for an identified training process, then run an explicit development evaluation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from finish_collection import start_ticks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training_run", type=Path, required=True)
    parser.add_argument("--training_owner", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--required_checks", nargs="+", type=Path, required=True)
    parser.add_argument("--diagnostic_indices", nargs="+", type=int, default=[48,36,37,25])
    parser.add_argument("--north_port", type=int, default=5576)
    parser.add_argument("--south_port", type=int, default=5577)
    parser.add_argument("--sim_gpu", type=int, choices=(0,4), default=0)
    parser.add_argument("--policy_gpu", type=int, choices=(0,4), default=4)
    parser.add_argument("--visual_done", action="store_true",
                        help="Separate VLM-assisted done diagnostic; accepts a full-matrix training marker too")
    args = parser.parse_args()
    if args.status.exists() or args.output.exists():
        raise FileExistsError("evaluation status/output already exists")
    owner = json.loads(args.training_owner.read_text())
    def status(stage, **data):
        record = {"stage":stage,"pid":os.getpid(),"time":time.time(),"training_owner":owner,**data}
        tmp=args.status.with_suffix(".tmp"); tmp.write_text(json.dumps(record,indent=2)); tmp.replace(args.status)
    try:
        status("waiting_for_training")
        while True:
            try:
                if start_ticks(owner["pid"]) != owner["start_ticks"]:
                    break
            except FileNotFoundError:
                break
            time.sleep(10)
        marker = args.training_run/"diagnostic_complete.json"
        if args.visual_done and (args.training_run/"training_complete.json").is_file():
            marker = args.training_run/"training_complete.json"
        if not marker.is_file():
            raise RuntimeError("training ended without both complete diagnostic checkpoints")
        checks = {}
        for path in args.required_checks:
            check = json.loads(path.read_text())
            if check.get("passed") is not True:
                raise RuntimeError(f"required pre-evaluation check failed: {path}")
            checks[str(path.resolve())] = check
        root = Path(__file__).resolve().parent
        evaluator = "evaluate_visual_done.py" if args.visual_done else "evaluate_groot.py"
        command = [sys.executable,str(root/evaluator),"--training_run",str(args.training_run.resolve()),
            "--output",str(args.output.resolve()),"--diagnostic_indices",*map(str,args.diagnostic_indices),
            "--seed_base","530000","--max_steps","8000",
            "--sim_gpu",str(args.sim_gpu),"--policy_gpu",str(args.policy_gpu),
            "--north_port",str(args.north_port),"--south_port",str(args.south_port)]
        if not args.visual_done:
            command += ["--repetitions", "1"]
        status("evaluating",command=command,checks=checks,training_marker=str(marker.resolve()),
               coordination_variant="groot_motor_with_vlm_done_publication" if args.visual_done else None)
        result = subprocess.run(command,cwd=root)
        status("evaluation_process_ended",returncode=result.returncode,
               summary=str((args.output/"summary.json").resolve()))
    except Exception as exc:
        status("failed",error=repr(exc))
        raise


if __name__ == "__main__":
    main()
