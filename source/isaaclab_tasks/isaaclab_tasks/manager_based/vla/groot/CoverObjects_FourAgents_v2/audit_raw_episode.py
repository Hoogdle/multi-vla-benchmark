"""Audit one complete server-side demonstration before dataset aggregation."""
import argparse
import hashlib
import json
import math

from .paths import artifact_path, require_server
from .task_contract import (AGENTS, NATIVE_EE_RAW_ACTION_DIM, RAW_ACTION_DIM, FPS,
                            MEMORY_DIM, PHASES, SCHEMA, STATE_DIM, MemoryBank)
from .convert_dataset import file_hash
from .ee_delta import EE_ACTION_SCALE, MAX_ROTATION_STEP_RAD, MAX_TRANSLATION_STEP_M


def audit_episode(source):
    require_server()
    import av
    import numpy as np
    source = artifact_path(source)
    metadata_path = source / "episode.json"
    metadata_hash = file_hash(metadata_path)
    meta = json.loads(metadata_path.read_text())
    result = meta.get("result", {})
    native_ee = meta.get("action_representation") == "relative_ee_cartesian_axis_angle_10hz"
    expected_action_dim = NATIVE_EE_RAW_ACTION_DIM if native_ee else RAW_ACTION_DIM
    gripper_index = 6 if native_ee else 7
    communication_start = gripper_index + 1
    if native_ee and (meta.get("action_label_source") != "executed_relative_ee_command"
                      or meta.get("joint_label_source") is not None):
        raise ValueError("Native EE recording is missing executed-action provenance")
    if meta.get("schema") != SCHEMA or meta.get("fps") != FPS or meta.get("object_attachment") is not False:
        raise ValueError("Unsupported raw episode contract")
    # The first recorder version used scale=1.0 before serializing this field.
    # Every explicit non-1.0 recording remains rejected.
    if result.get("object_scale", 1.0) != 1.0:
        raise ValueError("The final experiment accepts only the original object scale")
    if any(value is not True for value in (meta.get("success"), meta.get("dispatch_verified"),
            result.get("task_success_measured"), result.get("button_pressed"), result.get("assembly_verified"))):
        raise ValueError("Only full button-and-dispatch successes can pass this audit")
    if not (result.get("max_button_depth_m", 0.) >= .01
            and result.get("containment_violation_m", math.inf) < .00025
            and result.get("height_error_m", math.inf) < .018
            and result.get("upright_alignment", -1.) > math.cos(math.radians(5.))
            and result.get("max_nonfinger_contact_n", math.inf) <= 20.
            and result.get("max_inactive_joint_error_rad", math.inf) <= .04):
        raise ValueError("Physical success or inactive-team limits are not satisfied")
    approved = {d["phase"] for d in result.get("qwen_decisions", []) if d["decision"]["decision"] == "approve"}
    if not {"inspect", "verify_object", "verify_cover"}.issubset(approved):
        raise ValueError("The three actual Qwen boundary approvals are required")
    inspection_images = {}
    for entry in result.get("qwen_decisions",[]):
        references = (entry.get("coordinator_audit") or {}).get("object_references")
        configured_references = result.get("qwen_object_references")
        if references:
            if (entry["phase"] != "inspect" or references.get("manifest") != configured_references
                    or references.get("manifest_sha256") != result.get("qwen_object_references_sha256")):
                raise ValueError("Object references are missing their initial-inspection configuration")
            from .object_references import verify_recorded_reference_audit
            verify_recorded_reference_audit(references,episode_id=meta["episode_id"])
        elif configured_references and entry["phase"] == "inspect":
            raise ValueError("Configured object reference provenance was not recorded")
        pictures = dict(entry.get("inspection_images",{}))
        if entry.get("inspection_image"):
            pictures.setdefault("object",entry["inspection_image"])
        for role in ("object","cover"):
            if result.get(f"{role}_inspection") and entry["phase"] == "inspect":
                if role not in pictures:
                    raise ValueError(f"Missing {role} closeup observation for Qwen initial inspection")
                inputs = (entry.get("coordinator_audit") or {}).get("visual_inputs",{})
                if inputs.get(role,{}).get("camera") != f"{role}_inspection":
                    raise ValueError(f"Qwen did not inspect the recorded {role} closeup camera")
        if result.get("assembly_inspection") and entry["phase"]=="verify_cover":
            inputs = (entry.get("coordinator_audit") or {}).get("visual_inputs",{})
            view = inputs.get("assembly",{})
            history = [d for d in result.get("qwen_decisions",[]) if d["phase"]=="verify_object"
                       and d["decision"]["decision"]=="approve" and d["frame"]==view.get("history_frame")]
            if ("assembly" not in pictures or view.get("camera")!="assembly_inspection"
                    or len(history)!=1 or "assembly" not in history[0].get("inspection_images",{})):
                raise ValueError("Final closeup is missing its recorded current/history evidence")
        for picture in pictures.values():
            if file_hash(artifact_path(picture["path"])) != picture["sha256"]:
                raise ValueError("Changed Qwen closeup observation")
            inspection_images[str(artifact_path(picture["path"]))] = picture["sha256"]
    cameras = [*(f"{a}_wrist" for a in AGENTS), "external_north", "external_south"]
    hashes = meta.get("files_sha256", {})
    if not {"frames.jsonl", *(f"{camera}.mp4" for camera in cameras)}.issubset(hashes):
        raise ValueError("Missing synchronized recording files")
    if hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != meta.get("source_sha256"):
        raise ValueError("Source digest mismatch")
    for relative, digest in hashes.items():
        path = artifact_path(source / relative)
        if not path.is_relative_to(source) or file_hash(path) != digest:
            raise ValueError(f"Changed recording file: {relative}")
    rows = [json.loads(line) for line in (source / "frames.jsonl").read_text().splitlines()]
    if not rows or len(rows) != meta.get("frames"):
        raise ValueError("Raw frame count mismatch")
    phases = set()
    for index, row in enumerate(rows):
        phase = row["phase"]
        phases.add(phase)
        oracle = MemoryBank(enabled=True, phase=phase).instructions()
        if row["frame"] != index or abs(row["timestamp"]-index/FPS) > 1e-6:
            raise ValueError("Nonuniform timestamps")
        if index and row["control_step"]-rows[index-1]["control_step"] != 5:
            raise ValueError("Nonuniform control interval")
        memory = np.asarray(row["memory"], dtype=float)
        if memory.shape != (MEMORY_DIM,) or not np.isin(memory, [0., 1.]).all():
            raise ValueError("Invalid binary memory")
        if phase not in PHASES or not np.array_equal(memory[:len(PHASES)], [float(phase == p) for p in PHASES]):
            raise ValueError("Memory phase does not match the recorded phase")
        if row["stage_id"] != PHASES.index(phase):
            raise ValueError("Unexpected protocol stage sequence")
        if index and row["stage_id"]-rows[index-1]["stage_id"] not in (0, 1):
            raise ValueError("Skipped or reversed protocol stage")
        for agent in AGENTS:
            state = np.asarray(row["agents"][agent]["state"], dtype=float)
            action = np.asarray(row["agents"][agent]["action"], dtype=float)
            velocity = row["agents"][agent].get("joint_velocity")
            if velocity is not None:
                velocity = np.asarray(velocity, dtype=float)
                if velocity.shape != (9,) or not np.isfinite(velocity).all():
                    raise ValueError("Invalid replay auxiliary joint velocity")
            recorded_instruction = row["agents"][agent].get("instruction")
            allowed_instructions = {oracle[agent]}
            # All 48 frozen demonstrations predate this editorial sentence
            # change.  Preserve their actual deterministic oracle label.
            if phase == "cover_assembly" and agent in ("north_left", "north_right"):
                allowed_instructions.add(oracle[agent].replace(
                    "Release and retreat. Publish CLEAR/DONE.",
                    "Release, retreat and publish CLEAR/DONE."))
            if recorded_instruction not in allowed_instructions:
                raise ValueError(
                    f"Non-oracle instruction label for {agent} at frame {index}"
                )
            if state.shape != (STATE_DIM,) or action.shape != (expected_action_dim,) or not np.isfinite(np.r_[state, action]).all():
                raise ValueError("Invalid numeric policy sample")
            if (not np.array_equal(state[9:], memory)
                    or not np.isin(action[communication_start:], [0., 1.]).all()
                    or action[gripper_index] not in (-1., 1.)):
                raise ValueError("Mismatched memory or nonbinary communication/gripper action")
            if native_ee:
                translation_norm = np.linalg.norm(action[:3] * EE_ACTION_SCALE)
                rotation_norm = np.linalg.norm(action[3:6] * EE_ACTION_SCALE)
                if (translation_norm > MAX_TRANSLATION_STEP_M + 1e-6
                        or rotation_norm > MAX_ROTATION_STEP_RAD + 1e-6):
                    raise ValueError("Native EE action exceeds the runtime norm limits")
    if not set(PHASES[:-1]).issubset(phases):
        raise ValueError("Incomplete task phase coverage")
    videos = {}
    for camera in cameras:
        count = 0
        with av.open(str(source / f"{camera}.mp4")) as container:
            for index, frame in enumerate(container.decode(video=0)):
                if frame.time is None or abs(frame.time-index/FPS) > .002:
                    raise ValueError(f"Video PTS mismatch: {camera}")
                pixels = frame.to_ndarray(format="rgb24")
                if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8:
                    raise ValueError(f"Invalid decoded RGB: {camera}")
                count += 1
        if count != len(rows):
            raise ValueError(f"Video/action frame count mismatch: {camera}")
        videos[camera] = count
    if (file_hash(metadata_path) != metadata_hash or any(file_hash(source / f) != h for f, h in hashes.items())
            or any(file_hash(artifact_path(path)) != digest for path,digest in inspection_images.items())):
        raise ValueError("Recording changed during its audit")
    return dict(passed=True, source=str(source), source_sha256=meta["source_sha256"],
                metadata_sha256=metadata_hash, shape=meta["shape"], spawn_seed=meta["spawn_seed"],
                episode_id=meta["episode_id"], frames=len(rows), videos=videos,inspection_images=inspection_images,
                action_representation=meta.get("action_representation"),
                action_label_source=meta.get("action_label_source"),
                instruction_label_source=(meta.get("instruction_label_source")
                    or "verified_exact_simulator_oracle_phase_instruction"),
                phases=sorted(phases), approved_boundaries=sorted(approved),
                scope="single full raw episode; does not establish 40-train/8-validation readiness")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = artifact_path(args.output)
    if output.exists():
        raise FileExistsError(output)
    report = audit_episode(args.source)
    with output.open("x") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
