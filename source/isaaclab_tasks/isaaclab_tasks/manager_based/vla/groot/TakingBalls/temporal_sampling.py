"""Training-only 50 Hz to 10 Hz sampling with an explicit episode offset."""


def frame_indices(length, offset=0):
    if type(length) is not int or length <= 0 or type(offset) is not int or not 0 <= offset < 5:
        raise ValueError("positive frame count and integer offset0..4 required")
    indices = list(range(offset, length, 5))
    if not indices:
        raise ValueError("offset removes every observation")
    return indices


def choose_access_offset(states, actions):
    if len(states) != len(actions) or len(states) < 5:
        raise ValueError("aligned original 50 Hz state/action arrays required")
    # Cartesian source: own joints9 + memory4, motor6 + gripper + access + done.
    positive = [sum(s[9:11]) == 0 and a[7] >= .5 for s, a in zip(states, actions)]
    scores = [sum(positive[o::5]) for o in range(5)]
    return max(range(5), key=lambda o: scores[o]), scores


def episode_offset(manifest, agent, index):
    sampling = manifest.get("temporal_sampling")
    if sampling is None:
        return 0
    if (sampling.get("strategy") != "per_episode_access_preserving_offset"
            or sampling.get("source_fps") != 50 or sampling.get("target_fps") != 10
            or set(sampling.get("offsets", {})) != {"north", "south"}):
        raise ValueError("invalid temporal sampling declaration")
    offsets = sampling["offsets"][agent]
    if len(offsets) != len(manifest["source_episodes"]):
        raise ValueError("temporal offsets do not cover the physical demonstrations")
    value = offsets[index]
    if type(value) is not int or not 0 <= value < 5:
        raise ValueError("invalid episode offset")
    return value
