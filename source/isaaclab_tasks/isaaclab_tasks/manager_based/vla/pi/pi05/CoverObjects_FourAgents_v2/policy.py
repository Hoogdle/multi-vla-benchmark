"""PI0.5 maps the identical 26D state / 10D relative-EE-and-message contract."""
import dataclasses
import numpy as np
from openpi import transforms
from .shared import task_contract as task


def rgb(value):
    value = np.asarray(value)
    if np.issubdtype(value.dtype, np.floating):
        value = np.clip(value * 255, 0, 255).astype(np.uint8)
    if value.shape == (3, 224, 224):
        value = value.transpose(1, 2, 0)
    if value.shape != (224, 224, 3) or value.dtype != np.uint8:
        raise ValueError("Expected 224x224 RGB")
    return value


@dataclasses.dataclass(frozen=True)
class Inputs(transforms.DataTransformFn):
    def __call__(self, data):
        state = np.asarray(data["observation/state"], dtype=np.float32)
        if state.shape != (task.STATE_DIM,) or not np.isfinite(state).all():
            raise ValueError("CoverObjects proprioception/memory mismatch")
        slots = {"base_0_rgb": "external_north", "left_wrist_0_rgb": "own_wrist",
                 "right_wrist_0_rgb": "external_south"}
        result = dict(state=state, image={k: rgb(data[f"observation/{v}"]) for k, v in slots.items()},
                      image_mask={k: np.True_ for k in slots}, prompt=data["prompt"])
        if "actions" in data:
            stored = np.asarray(data["actions"], dtype=np.float32)
            if stored.shape[-1] != task.TRAINING_ACTION_DIM or not np.isfinite(stored).all():
                raise ValueError("Expected runtime action plus training-only phase guard")
            guard = stored[..., -1]
            result["actions"] = stored[..., :task.ACTION_DIM]
            result["action_phase_mask"] = guard == guard[..., :1]
        return result


@dataclasses.dataclass(frozen=True)
class Outputs(transforms.DataTransformFn):
    def __call__(self, data):
        return {"actions": np.asarray(data["actions"], dtype=np.float32)[..., :task.ACTION_DIM]}
