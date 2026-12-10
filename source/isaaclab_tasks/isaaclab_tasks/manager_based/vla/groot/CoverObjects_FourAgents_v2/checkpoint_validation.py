"""Server-only checkpoint provenance and one-inference receipts, never task success.

Receipts are content-bound diagnostics, not cryptographic attestations. The caller
must still check scheduled training completion and run physical evaluation.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from . import paths
from .dataset_contract import validate_manifest
from .task_contract import AGENTS, ACTION_DIM, ACTION_HORIZON, STATE_DIM

SCHEMA = "coverobjects-checkpoint-smoke-v1"


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_identity(path):
    path = paths.artifact_path(path)
    before = path.stat()
    digest = file_digest(path)
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError(f"File changed while hashing: {path}")
    return dict(path=str(path), bytes=after.st_size, sha256=digest)


def checkpoint_files(checkpoint, agent_root):
    """Follow the official relative symlink bundle, only inside this agent root."""
    checkpoint, agent_root = Path(checkpoint), Path(agent_root).resolve()
    result = {}

    def walk(directory, ancestors):
        resolved = paths.artifact_path(directory)
        if not resolved.is_relative_to(agent_root) or resolved in ancestors:
            raise ValueError("Checkpoint symlink escapes its agent or forms a cycle")
        for entry in sorted(directory.iterdir()):
            target = paths.artifact_path(entry)
            if not target.is_relative_to(agent_root):
                raise ValueError("Checkpoint payload escapes its agent")
            if entry.is_dir():
                walk(entry, ancestors | {resolved})
            elif entry.is_file():
                result[str(entry.relative_to(checkpoint))] = file_identity(entry)
            else:
                raise ValueError(f"Unsupported checkpoint entry: {entry}")

    walk(checkpoint, set())
    if not result:
        raise ValueError("Empty checkpoint")
    return result


def build_binding(*, backend, agent, training_output, dataset, input_files=()):
    """Freshly hash payload, runtime config/stats, training record and manifest."""
    if backend not in ("groot", "pi05") or agent not in AGENTS:
        raise ValueError("Unknown policy identity")
    output, dataset = paths.artifact_path(training_output), paths.artifact_path(dataset)
    manifest = validate_manifest(json.loads((dataset / "manifest.json").read_text()))
    manifest_hash = file_digest(dataset / "manifest.json")
    audit = json.loads((dataset / "audit.json").read_text())
    if audit.get("passed") is not True or audit.get("manifest_sha256") != manifest_hash:
        raise ValueError("Stale dataset manifest/audit")
    record_path = output / ("training_complete.json" if backend == "groot"
                            else f"{agent}_training_complete.json")
    record = json.loads(record_path.read_text())
    if record.get("dataset_manifest_sha256") != manifest_hash:
        raise ValueError("Checkpoint training dataset mismatch")
    if backend == "groot":
        checkpoint = paths.artifact_path(record["checkpoints"][agent])
    else:
        if record.get("completed") is not True or record.get("agent") != agent:
            raise ValueError("Missing matching PI training completion")
        checkpoint = paths.artifact_path(record["checkpoint"])
    if not checkpoint.is_relative_to(output / agent):
        raise ValueError("Checkpoint belongs to another agent/run")
    files = checkpoint_files(checkpoint, output / agent)
    if backend == "groot":
        if not {"config.json", "experiment_cfg/metadata.json"}.issubset(files):
            raise ValueError("Missing GR00T config/normalization metadata")
        index = checkpoint / "model.safetensors.index.json"
        shards = (set(json.loads(index.read_text())["weight_map"].values()) if index.is_file()
                  else {"model.safetensors"})
        if (not shards or any(Path(name).is_absolute() or ".." in Path(name).parts
                              or name not in files or not files[name]["bytes"] for name in shards)):
            raise ValueError("Missing GR00T payload")
    elif (not any(name.startswith("params/") and row["bytes"] for name, row in files.items())
          or not any(name.startswith("assets/") and name.endswith("norm_stats.json")
                     and row["bytes"] for name, row in files.items())):
        raise ValueError("Missing PI parameters/normalization stats")
    groot = Path(__file__).resolve().parent
    pi = groot.parents[1] / "pi/pi05"
    runtime = ([groot.parent / "serve_groot_official.py", groot / "data_config.py"]
               if backend == "groot" else [pi / "serve_pi05.py", *[
                   pi / paths.TASK / name for name in
                   ("serve.py", "policy.py", "base_config.py", "shared.py", "smoke_checkpoint.py")]])
    runtime += [Path(__file__), groot / "smoke_checkpoint.py", groot / "task_contract.py"]
    return dict(backend=backend, agent=agent, checkpoint=str(checkpoint), training_output=str(output),
                dataset=str(dataset), dataset_manifest_sha256=manifest_hash,
                dataset_audit=file_identity(dataset / "audit.json"),
                training_record=file_identity(record_path), checkpoint_files=files,
                runtime_files={str(p): file_digest(p) for p in runtime},
                input_files={str(paths.artifact_path(p)): file_identity(p) for p in input_files},
                dataset_first_episode={k: manifest["episodes"][0].get(k)
                                       for k in ("episode_id", "source_sha256", "source")},
                ee_episode_count=len(manifest["episodes"]))


def validate_actions(response, backend):
    if backend == "groot":
        parts = [("cartesian_translation", 3), ("cartesian_rotation", 3),
                 ("gripper", 1), ("ready", 1), ("clear", 1), ("done", 1)]
        values = [np.asarray(response[f"action.{key}"], dtype=np.float32) for key, _ in parts]
        if any(value.shape != (ACTION_HORIZON, width)
               for value, (_, width) in zip(values, parts)):
            raise ValueError("GR00T modality shape mismatch")
        action = np.concatenate(values, axis=-1)
    elif backend == "pi05":
        action = np.asarray(response["actions"], dtype=np.float32)
    else:
        raise ValueError("Unknown backend")
    if action.shape != (ACTION_HORIZON, ACTION_DIM) or not np.isfinite(action).all():
        raise ValueError(f"Policy must produce finite ({ACTION_HORIZON}, {ACTION_DIM}) actions; no fallback")
    return action


def make_receipt(*, before, after, response, input_info, gpu):
    if before != after:
        raise ValueError("Checkpoint, input or dataset changed during inference")
    if gpu not in (0, 4):
        raise ValueError("Only GPU 0/4 is permitted")
    action = validate_actions(response, before["backend"])
    if input_info.get("kind") not in ("dataset-first-frame", "synthetic-load-smoke"):
        raise ValueError("Explicit smoke input provenance required")
    validate_input_binding(input_info, before)
    receipt = dict(schema=SCHEMA, passed=True, scope="checkpoint-load-and-one-inference",
                   inference_calls=1, task_success_measured=False, runtime_ik=True,
                   gpu=gpu, binding=before, binding_sha256=digest_json(before),
                   input=input_info, actions=action.tolist(), action_shape=list(action.shape),
                   action_sha256=hashlib.sha256(action.tobytes()).hexdigest())
    return receipt | {"receipt_sha256": digest_json(receipt)}


def validate_input_binding(info, binding):
    actual = {key: value["sha256"] for key, value in binding["input_files"].items()}
    if actual != info.get("files_sha256", {}):
        raise ValueError("Inference input changed before checkpoint snapshot")
    if info["kind"] == "dataset-first-frame":
        expected = binding["dataset_first_episode"]
        if not actual or any(info.get(k) != expected.get(k)
                             for k in ("episode_id", "source_sha256", "source")):
            raise ValueError("Input does not identify the dataset's first episode")
    elif actual:
        raise ValueError("Synthetic smoke must not claim dataset input files")


def validate_receipt(receipt, expected_binding):
    """Pure verification, usable by a CPU parent with freshly rebuilt binding."""
    unsigned = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    if receipt.get("receipt_sha256") != digest_json(unsigned):
        raise ValueError("Smoke receipt content changed")
    if (receipt.get("schema") != SCHEMA or receipt.get("passed") is not True
            or receipt.get("scope") != "checkpoint-load-and-one-inference"
            or receipt.get("inference_calls") != 1 or receipt.get("gpu") not in (0, 4)
            or receipt.get("task_success_measured") is not False
            or receipt.get("runtime_ik") is not True
            or receipt.get("binding") != expected_binding
            or receipt.get("binding_sha256") != digest_json(expected_binding)
            or receipt.get("input", {}).get("kind") not in
               ("dataset-first-frame", "synthetic-load-smoke")):
        raise ValueError("Smoke receipt contract or provenance mismatch")
    validate_input_binding(receipt["input"], expected_binding)
    action = validate_actions({"actions": receipt["actions"]}, "pi05")
    if (receipt.get("action_shape") != [ACTION_HORIZON, ACTION_DIM]
            or receipt.get("action_sha256") != hashlib.sha256(action.tobytes()).hexdigest()):
        raise ValueError("Smoke action digest mismatch")
    return receipt


def verify_saved_receipt(path, *, backend, agent, training_output, dataset):
    """Rehash current weights/config/stats/input before accepting a saved receipt."""
    receipt = json.loads(paths.artifact_path(path).read_text())
    binding = build_binding(backend=backend, agent=agent, training_output=training_output,
                            dataset=dataset, input_files=receipt["binding"]["input_files"])
    return validate_receipt(receipt, binding)


def load_observation(dataset, agent, *, synthetic=False):
    """Read frame zero of one manifest episode; no dataset/model writes."""
    dataset = paths.artifact_path(dataset)
    files = []
    if synthetic:
        state = np.zeros(STATE_DIM, dtype=np.float32)
        images = {key: np.zeros((224, 224, 3), dtype=np.uint8)
                  for key in ("own_wrist", "external_north", "external_south")}
        prompt = f"Synthetic checkpoint load smoke for {agent}; no physical task evaluation."
        info = dict(kind="synthetic-load-smoke", reason="Explicit --input synthetic")
    else:
        import av
        manifest = validate_manifest(json.loads((dataset / "manifest.json").read_text()))
        episode = manifest["episodes"][0]
        source = paths.artifact_path(episode["source"])
        def source_file(name):
            path = paths.artifact_path(source / name)
            if not path.is_relative_to(source):
                raise ValueError("Raw input symlink escapes its episode")
            return path
        metadata_path = source_file("episode.json")
        metadata_bytes = metadata_path.read_bytes()
        meta = json.loads(metadata_bytes)
        hashes = meta["files_sha256"]
        # Match the converter's raw file inventory digest exactly.
        source_hash = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
        if (source_hash != episode["source_sha256"] or meta["source_sha256"] != source_hash
                or meta["episode_id"] != episode["episode_id"] or meta.get("success") is not True):
            raise ValueError("Raw input is not the dataset's verified episode")
        files.append(metadata_path)
        frames = source_file("frames.jsonl")
        if file_digest(frames) != hashes["frames.jsonl"]:
            raise ValueError("Raw observation checksum mismatch")
        files.append(frames)
        with frames.open() as stream:
            sample = json.loads(next(stream))
        if sample["frame"] != 0 or sample["timestamp"] != 0:
            raise ValueError("Expected synchronized episode first frame")
        state = np.asarray(sample["agents"][agent]["state"], dtype=np.float32)
        prompt = sample["agents"][agent]["instruction"]
        images = {}
        for key in ("own_wrist", "external_north", "external_south"):
            filename = f"{agent}_wrist.mp4" if key == "own_wrist" else key + ".mp4"
            video = source_file(filename)
            if file_digest(video) != hashes[filename]:
                raise ValueError("Raw input video checksum mismatch")
            files.append(video)
            with av.open(str(video)) as container:
                frame = next(container.decode(video=0))
                if frame.time is None or abs(frame.time) > .002:
                    raise ValueError("Input video/action timestamp mismatch")
                images[key] = frame.reformat(width=224, height=224, format="rgb24").to_ndarray()
        info = dict(kind="dataset-first-frame", episode_id=episode["episode_id"],
                    source=str(source), source_sha256=source_hash, frame=0,
                    files_sha256={str(metadata_path): hashlib.sha256(metadata_bytes).hexdigest(),
                                  **{str(p): hashes[p.name] for p in files if p != metadata_path}})
    if state.shape != (STATE_DIM,) or not np.isfinite(state).all() or not isinstance(prompt, str) or not prompt:
        raise ValueError("Invalid policy input state/prompt")
    info["state_sha256"] = hashlib.sha256(state.tobytes()).hexdigest()
    info["rgb_sha256"] = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in images.items()}
    info["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
    return state, images, prompt, info, files


def observation_request(state, images, prompt, backend, *, seed=42):
    if backend == "groot":
        states = np.stack((state, state))  # Causal first-frame history padding.
        return {"state.arm_joints": states[:, :7], "state.gripper_joints": states[:, 7:9],
                "state.shared_memory": states[:, 9:],
                "annotation.human.action.task_description": [prompt],
                **{"video." + k: v[None] for k, v in images.items()}}
    if backend != "pi05":
        raise ValueError("Unknown backend")
    return {"observation/state": state, "prompt": prompt, "__policy_seed__": np.int64(seed),
            "__policy_call_index__": np.int64(0), **{"observation/" + k: v for k, v in images.items()}}
