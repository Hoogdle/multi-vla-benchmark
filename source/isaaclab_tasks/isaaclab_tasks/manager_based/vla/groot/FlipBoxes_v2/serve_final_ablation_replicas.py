"""Wait for final training and serve two inference replicas per policy pair.

The replicas reuse the final checkpoints in place. They do not copy checkpoints,
change training, or allocate GPUs before all four training jobs finish.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from official_inference_client import OfficialGrootClient

from .a100_paths import BASE, GPU_ASSIGNMENTS, configure, inside
from .serve_paired_epoch import prepare
from .train_a100_groot import write_json


PORTS = {
    ("groot", 0): (61160, 61161),
    ("groot", 1): (61162, 61163),
    ("pi05", 0): (61260, 61261),
    ("pi05", 1): (61262, 61263),
}


def wait_for_final(run, *, epoch, deadline):
    run = inside(run)
    while time.monotonic() < deadline:
        states = []
        for agent in ("north", "south"):
            path = run / f"{agent}_status.json"
            states.append(json.loads(path.read_text()) if path.is_file() else {})
        if all(s.get("stage") == "completed" and s.get("completed_epochs", 0) >= epoch
               for s in states):
            return
        if any(s.get("stage") == "failed" for s in states):
            raise RuntimeError(f"Training failed before final serving: {states}")
        time.sleep(60)
    raise TimeoutError("Final checkpoints did not become available before the serving deadline")


def public_command(command):
    command = list(command)
    if "--host" in command:
        command[command.index("--host") + 1] = "127.0.0.1"
    else:
        command.extend(["--host", "127.0.0.1"])
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groot_run", type=Path, required=True)
    parser.add_argument("--pi05_run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epoch", type=int, default=15)
    parser.add_argument("--wait_hours", type=float, default=40)
    args = parser.parse_args()
    configure()
    output = inside(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "status.json", {"stage": "waiting_for_final_training"})
    deadline = time.monotonic() + args.wait_hours * 3600
    wait_for_final(args.groot_run, epoch=args.epoch, deadline=deadline)
    wait_for_final(args.pi05_run, epoch=args.epoch, deadline=deadline)

    plans = {}
    for backend, run in (("groot", args.groot_run), ("pi05", args.pi05_run)):
        for replica in range(2):
            plan = prepare(run, backend, args.epoch, PORTS[(backend, replica)])
            plans[f"{backend}_{replica}"] = plan
    write_json(output / "server_matrix.json", plans)

    processes, handles, servers = [], [], []
    try:
        for replica_name, plan in plans.items():
            replica_dir = output / replica_name
            replica_dir.mkdir()
            for agent, command in plan["commands"].items():
                command = public_command(command)
                log = (replica_dir / f"{agent}.log").open("x")
                handles.append(log)
                env = dict(os.environ,
                    PYTHONPATH=str(Path(__file__).resolve().parents[1]) + ":" +
                               str(BASE / "Isaac-GR00T") + ":" +
                               str(Path(__file__).resolve().parents[3]),
                    PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
                child = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[3],
                    env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                processes.append(child)
                servers.append((replica_name, agent, plan["agents"][agent], child))
                write_json(replica_dir / f"{agent}_owner.json",
                           {"pid": child.pid, "command": command})

        metadata = {}
        for replica_name, agent, expected, child in servers:
            client = OfficialGrootClient(port=expected["port"], timeout_ms=1000)
            try:
                load_deadline = time.monotonic() + 1800
                while time.monotonic() < load_deadline:
                    if child.poll() is not None:
                        raise RuntimeError(f"{replica_name}/{agent} exited during model load")
                    if client.ping():
                        break
                    time.sleep(5)
                else:
                    raise TimeoutError(f"{replica_name}/{agent} did not load within 30 minutes")
                actual = client.call("get_metadata")
                if (actual.get("backend") != replica_name.rsplit("_", 1)[0]
                        or actual.get("agent") != agent
                        or actual.get("checkpoint") != expected["checkpoint"]):
                    raise RuntimeError(f"Wrong model behind {replica_name}/{agent}: {actual}")
                metadata[f"{replica_name}_{agent}"] = actual
            finally:
                client.close()
        write_json(output / "status.json", {"stage": "serving", "servers": metadata,
            "pid": os.getpid(), "stop_file": str(output / "stop_after_final_ablation")})
        while not (output / "stop_after_final_ablation").exists():
            failed = [f"{name}/{agent}" for name, agent, _, p in servers if p.poll() is not None]
            if failed:
                raise RuntimeError(f"Final ablation server exited early: {failed}")
            time.sleep(30)
        write_json(output / "status.json", {"stage": "completed", "servers": metadata})
    except BaseException as exc:
        write_json(output / "status.json", {"stage": "failed",
            "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        for child in processes:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
        for handle in handles:
            handle.close()


if __name__ == "__main__":
    main()
