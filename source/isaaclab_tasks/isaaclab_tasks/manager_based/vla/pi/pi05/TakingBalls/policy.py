"""Preserve the recorded 13D observation and 10D absolute joint action."""
import dataclasses
import numpy as np
from openpi import transforms


def rgb(value):
    value = np.asarray(value)
    if np.issubdtype(value.dtype, np.floating):
        value = np.clip(value * 255, 0, 255).astype(np.uint8)
    if value.shape == (3, 224, 224):
        value = value.transpose(1, 2, 0)
    if value.shape != (224, 224, 3) or value.dtype != np.uint8:
        raise ValueError(f'Expected 224x224 RGB: {value.shape}/{value.dtype}')
    return value


@dataclasses.dataclass(frozen=True)
class Inputs(transforms.DataTransformFn):
    def __call__(self, data):
        state = np.asarray(data['observation/state'], dtype=np.float32)
        if state.shape != (13,):
            raise ValueError('Expected own joints 9D plus shared memory 4D')
        slots = {'base_0_rgb': 'external_north', 'left_wrist_0_rgb': 'own_wrist',
                 'right_wrist_0_rgb': 'external_south'}
        result = dict(state=state, image={k: rgb(data[f'observation/{v}']) for k, v in slots.items()},
                      image_mask={k: np.True_ for k in slots}, prompt=data['prompt'])
        if 'actions' in data:
            actions = np.asarray(data['actions'], dtype=np.float32)
            if actions.shape[-1] != 10:
                raise ValueError('Expected q7 + gripper + access + done')
            result['actions'] = actions
        return result


@dataclasses.dataclass(frozen=True)
class Outputs(transforms.DataTransformFn):
    def __call__(self, data):
        return {'actions': np.asarray(data['actions'], dtype=np.float32)[..., :10]}
