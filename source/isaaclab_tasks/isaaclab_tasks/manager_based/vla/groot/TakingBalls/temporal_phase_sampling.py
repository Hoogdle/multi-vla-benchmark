"""Original phase weighting aligned to each temporal dataset episode offset."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from temporal_sampling import episode_offset

CRITICAL_PHASES = ("descend", "grasp", "lift")


def sampling_weights(phases, critical_fraction=.5):
    if not 0 <= critical_fraction <= 1 or not phases:
        raise ValueError("nonempty phases and a fraction in [0, 1] are required")
    labels = np.asarray(phases)
    weights = np.full(len(labels), (1-critical_fraction)/len(labels), dtype=np.float64)
    for phase in CRITICAL_PHASES:
        selected = labels == phase
        if not selected.any():
            raise ValueError(f"missing training phase: {phase}")
        weights[selected] += critical_fraction / len(CRITICAL_PHASES) / selected.sum()
    return weights


def dataset_weights(dataset_path, all_steps, critical_fraction=.5):
    path = Path(dataset_path)
    agent = path.name
    manifest_path = path.parent/"manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if not manifest.get("temporal_sampling"):
        raise ValueError("temporal phase sampler requires explicit offsets")
    if (agent not in {"north", "south"} or manifest.get("representation") != "absolute_joint_10hz"
            or manifest.get("sample_stride") != 5):
        raise ValueError("phase sampling requires a TakingBalls 10Hz joint dataset")
    phases = {}
    for index, source in enumerate(manifest["source_episodes"]):
        source = Path(source)
        result = json.loads((source/"result.json").read_text())
        if result.get("success") is not True or result.get("controller") != "physical_ik_expert":
            raise ValueError(f"not a successful physical demonstration: {source}")
        samples = json.loads((source/"samples.json").read_text())
        offset = episode_offset(manifest, agent, index)
        phases[index] = [sample["phase"][agent] for sample in samples[offset::5]]
    indices = [(int(episode), int(frame)) for episode, frame in all_steps]
    if (len(indices) != sum(map(len, phases.values())) or len(set(indices)) != len(indices)
            or any(e not in phases or not 0 <= f < len(phases[e]) for e, f in indices)):
        raise ValueError("official dataset indices do not match recorded 10Hz phases")
    labels = [phases[e][f] for e, f in indices]
    weights = sampling_weights(labels, critical_fraction)
    report = {"name": "phase_sampling_temporal", "agent": agent, "critical_fraction": critical_fraction,
              "critical_phases": list(CRITICAL_PHASES), "frames": len(indices),
              "phase_frames": dict(Counter(labels)),
              "phase_probability": {p: float(weights[np.asarray(labels) == p].sum()) for p in set(labels)},
              "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              "episode_offsets": manifest["temporal_sampling"]["offsets"][agent],
              "observation_or_target_modified": False, "inference_enabled": False}
    return weights, report
