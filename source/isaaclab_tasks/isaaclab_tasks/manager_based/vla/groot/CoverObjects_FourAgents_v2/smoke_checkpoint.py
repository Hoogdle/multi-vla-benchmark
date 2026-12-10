"""One official-runtime inference in an isolated server venv; no serving socket.

Default input is a real first frame from the 40-episode manifest. Synthetic input
requires --input synthetic and is explicitly labelled as a load smoke only.
"""
import argparse
from contextlib import ExitStack
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from . import paths
from .checkpoint_validation import (build_binding, load_observation, make_receipt,
                                    observation_request, verify_saved_receipt)
from .task_contract import AGENTS

PI_PYTHON = paths.PI_PYTHON


def transport_harness(request, results):
    """Replace transport alone: keep the real loader, policy and preprocessing."""
    class OneInferenceTransport:
        def __init__(self, policy, **kwargs):
            self.policy = policy
            self.endpoints = {}

        def register_endpoint(self, name, handler, **kwargs):
            self.endpoints[name] = handler

        def run(self):
            if results:
                raise RuntimeError("Smoke attempted more than one inference")
            results.append(self.endpoints.get("get_action", self.policy.get_action)(request))

        def serve_forever(self):
            if results:
                raise RuntimeError("Smoke attempted more than one inference")
            results.append(self.policy.infer(request))
    return OneInferenceTransport


def infer_groot(args, binding, request):
    # Reuse the complete official server loader, data config and noise wrapper.
    # Replace its transport BEFORE the main() import; no socket constructor runs.
    from gr00t.eval import robot
    entry = Path(__file__).resolve().parent.parent / "serve_groot_official.py"
    spec = importlib.util.spec_from_file_location("coverobjects_smoke_official_groot", entry)
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    options = argparse.Namespace(checkpoint=Path(binding["checkpoint"]),
        data_config="CoverObjects_FourAgents_v2.data_config:CoverObjectsDataConfig",
        embodiment_tag="new_embodiment", official_repo=paths.GROOT_REPO,
        host="127.0.0.1", port=0, gpu=str(args.gpu), denoising_steps=4,
        seed=args.seed, inference_noise_mode="fresh", cpu_threads=4, ready_head=False)
    results = []
    with patch.object(robot, "RobotInferenceServer", transport_harness(request, results)), \
            patch.object(server, "parse_args", return_value=options):
        server.main()
    if len(results) != 1:
        raise RuntimeError("Official GR00T entrypoint did not run exactly one inference")
    return results[0]


def cached_openpi_asset(url, *, force_download=False, **kwargs):
    """Resolve the official OpenPI cache layout without downloads/invalidation."""
    from urllib.parse import urlparse
    parsed = urlparse(str(url))
    if force_download:
        raise RuntimeError("Smoke validation forbids model downloads")
    path = (Path(os.environ["OPENPI_DATA_HOME"]) / parsed.netloc / parsed.path.strip("/")
            if parsed.scheme else Path(url))
    path = paths.artifact_path(path)
    if not path.exists():
        raise FileNotFoundError(f"Required offline OpenPI asset is not cached: {url}")
    return path


def infer_pi(args, binding, request):
    from openpi.serving import websocket_policy_server
    from openpi.shared import download
    # This function is called from the PI package's entrypoint. Import that
    # package's existing serve.py, never the GR00T module with the same name.
    from importlib import import_module
    server = import_module("CoverObjects_FourAgents_v2.serve")
    results = []
    with ExitStack() as stack:
        stack.enter_context(patch.object(websocket_policy_server, "WebsocketPolicyServer",
                                         transport_harness(request, results)))
        stack.enter_context(patch.object(download, "maybe_download", cached_openpi_asset))
        stack.enter_context(patch.object(sys, "argv", ["coverobjects-pi-smoke", "--agent", args.agent,
            "--output", str(args.training_output), "--port", "0", "--gpu", str(args.gpu)]))
        server.main()
    if len(results) != 1:
        raise RuntimeError("PI entrypoint did not run exactly one inference")
    return results[0]


def main(backend="groot"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", required=True, choices=AGENTS)
    parser.add_argument("--training-output", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--gpu", required=True, type=int, choices=paths.ALLOWED_GPUS)
    parser.add_argument("--input", choices=("dataset", "synthetic"), default="dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    paths.require_server()
    for key in ("training_output", "dataset", "result"):
        setattr(args, key, paths.artifact_path(getattr(args, key)))
    if args.result.exists() or not args.result.is_relative_to(paths.RUN_ROOT / "evaluations"):
        raise ValueError("Use a fresh result path below server evaluations")
    if args.timeout_seconds <= 0 or args.seed < 0:
        raise ValueError("Positive timeout and nonnegative seed required")
    paths.configure_caches()
    python = paths.GROOT_PYTHON if backend == "groot" else PI_PYTHON
    groot_root = Path(__file__).resolve().parent.parent
    package_root = groot_root if backend == "groot" else groot_root.parent / "pi/pi05"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1",
        XLA_PYTHON_CLIENT_PREALLOCATE="false", PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join((str(package_root), str(paths.GROOT_REPO)
                                  if backend == "groot" else str(paths.OPENPI_REPO / "src"))),
        COVEROBJECTS_SMOKE_CHILD=backend)
    if not args._worker:
        subprocess.run([str(python), "-m", "CoverObjects_FourAgents_v2.smoke_checkpoint",
                        *sys.argv[1:], "--_worker"], env=env, cwd=paths.SERVER_REPO,
                       stdin=subprocess.DEVNULL, check=True, timeout=args.timeout_seconds)
        verify_saved_receipt(args.result, backend=backend, agent=args.agent,
                             training_output=args.training_output, dataset=args.dataset)
        print(json.dumps(dict(result=str(args.result), passed=True, task_success_measured=False)))
        return
    if (os.environ.get("COVEROBJECTS_SMOKE_CHILD") != backend
            or Path(sys.prefix).resolve() != python.parent.parent.resolve()
            or os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.gpu)):
        raise RuntimeError("Smoke worker must run in its isolated official runtime environment")
    # Set all offline flags before importing either policy framework.
    os.environ.update(env)
    args.result.parent.mkdir(parents=True, exist_ok=True)
    before = None
    try:
        state, images, prompt, input_info, files = load_observation(
            args.dataset, args.agent, synthetic=args.input == "synthetic")
        options = dict(backend=backend, agent=args.agent, training_output=args.training_output,
                       dataset=args.dataset, input_files=files)
        before = build_binding(**options)
        request = observation_request(state, images, prompt, backend, seed=args.seed)
        response = (infer_groot if backend == "groot" else infer_pi)(args, before, request)
        receipt = make_receipt(before=before, after=build_binding(**options),
                               response=response, input_info=input_info, gpu=args.gpu)
    except Exception as error:
        with args.result.open("x") as stream:
            json.dump(dict(passed=False, task_success_measured=False, backend=backend,
                           agent=args.agent, binding=before, error=f"{type(error).__name__}: {error}"),
                      stream, indent=2, allow_nan=False)
        raise
    with args.result.open("x") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
