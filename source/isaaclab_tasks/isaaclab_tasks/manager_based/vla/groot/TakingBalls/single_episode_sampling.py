"""Training-only selection for a same-demonstration memorization diagnostic."""


def selected_indices(all_steps, episode_index):
    if type(episode_index) is not int or episode_index < 0:
        raise ValueError('episode index must be a nonnegative integer')
    selected = [i for i, (episode, _) in enumerate(all_steps) if int(episode) == episode_index]
    frames = [int(all_steps[i][1]) for i in selected]
    if not selected or sorted(frames) != list(range(len(frames))):
        raise ValueError('selected episode must contain each frame exactly once')
    return selected
