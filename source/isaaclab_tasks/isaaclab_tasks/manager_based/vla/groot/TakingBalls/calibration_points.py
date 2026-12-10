"""Select diagnostic observations on the dataset's recorded sampling grid."""
from TakingBalls.temporal_sampling import episode_offset, frame_indices


def select_points(manifest, agent, episode, samples, policy_seeds, include_access_transitions):
    source_frames = frame_indices(len(samples), episode_offset(manifest, agent, episode))
    frames = [samples[i] for i in source_frames]
    points = []
    for phase in ("home", "request", "above", "descend", "grasp", "lift", "withdraw", "button_above", "button_press"):
        matching = [i for i, sample in enumerate(frames) if sample["phase"][agent] == phase]
        if matching:
            selected = {matching[len(matching)//2]}
            if phase == "button_above":
                selected |= {matching[0], matching[-1]}
            points.extend((frame, phase, seed) for frame in sorted(selected) for seed in policy_seeds)
    if include_access_transitions:
        own_bit = 0 if agent == "north" else 1
        for frame in range(1, len(frames)):
            before, after = frames[frame-1]["memory"][own_bit], frames[frame]["memory"][own_bit]
            if before != after:
                transition = "access_granted" if after else "access_released"
                for delta in (-1, 0, 1, 4):
                    selected = frame+delta
                    if 0 <= selected < len(frames):
                        points.extend((selected, f"{transition}:{delta:+d}", seed) for seed in policy_seeds)
    return points
