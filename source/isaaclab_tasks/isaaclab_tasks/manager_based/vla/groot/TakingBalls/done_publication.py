"""Training-only pending-publication augmentation of verified completed holds.

This is synthetic communication state, not a new physical demonstration.
Robot targets, video, peer memory, language, and task outcomes are unchanged.
"""
import numpy as np


def pending_done_observation(data, own_index, probability=.5, rng=None):
    if own_index not in (0, 1) or not 0 <= probability <= 1:
        raise ValueError("invalid agent or augmentation probability")
    required = ("state.shared_memory", "state.arm_joints", "action.joint_position",
                "action.done_candidate", "action.access_request", "annotation.human.action.task_description")
    if any(key not in data for key in required):
        return data
    memory = np.asarray(data["state.shared_memory"])
    joints = np.asarray(data["state.arm_joints"])
    targets = np.asarray(data["action.joint_position"])
    done = np.asarray(data["action.done_candidate"])
    access = np.asarray(data["action.access_request"])
    language = np.asarray(data["annotation.human.action.task_description"]).reshape(-1)
    prefix = ("North" if own_index == 0 else "South")+" robot: move exactly "
    if (memory.ndim != 2 or memory.shape[1] != 4 or joints.ndim != 2 or joints.shape[1] != 7
            or targets.ndim != 2 or targets.shape[1] != 7 or not len(memory) or not len(joints)
            or not len(targets) or not len(language) or not str(language[0]).startswith(prefix)):
        return data
    # Only an already verified completion, with no entry/transport/button
    # trajectory anywhere in the target horizon, may have its own ack withheld.
    if (memory[-1, own_index] != 0 or memory[-1, 2+own_index] != 1
            or not done.size or not access.size or not np.all(done == 1) or not np.all(access == 0)
            or not np.isfinite(joints).all() or not np.isfinite(targets).all()
            or np.max(np.abs(targets-joints[-1])) > .02):
        return data
    rng = np.random if rng is None else rng
    if rng.random() >= probability:
        return data
    result = dict(data)
    result["state.shared_memory"] = memory.copy()
    result["state.shared_memory"][:, 2+own_index] = 0
    return result
