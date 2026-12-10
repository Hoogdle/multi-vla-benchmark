import dataclasses
import numpy as np
from openpi import transforms


def _rgb(value):
    value = np.asarray(value)
    if np.issubdtype(value.dtype, np.floating):
        value = np.clip(value * 255, 0, 255).astype(np.uint8)
    if value.shape == (3, 224, 224):
        value = value.transpose(1, 2, 0)
    if value.shape != (224, 224, 3) or value.dtype != np.uint8:
        raise ValueError(f"expected 224x224 uint8 RGB, got {value.shape}/{value.dtype}")
    return value


@dataclasses.dataclass(frozen=True)
class Inputs(transforms.DataTransformFn):
    def __call__(self, data):
        state = np.asarray(data["observation/state"], dtype=np.float32)
        if state.shape != (13,):
            raise ValueError(f"expected 13D state, got {state.shape}")
        slots = {
            "base_0_rgb": "external_north",
            "left_wrist_0_rgb": "own_wrist",
            "right_wrist_0_rgb": "external_south",
        }
        result = {
            "state": state,
            "image": {key: _rgb(data[f"observation/{value}"]) for key, value in slots.items()},
            "image_mask": {key: np.True_ for key in slots},
            "prompt": data["prompt"],
        }
        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.shape[-1] != 10:
                raise ValueError("expected 9 policy labels plus one training-only stage guard")
            # The tenth value is dataset provenance only.  Dropping it here
            # restores the official PI0.5 flow objective over the same nine
            # policy action channels used by the earlier motion run.
            result["actions"] = actions[..., :9]
        return result


@dataclasses.dataclass(frozen=True)
class Outputs(transforms.DataTransformFn):
    def __call__(self, data):
        # Stage guard is never returned by the runtime policy.
        return {"actions": np.asarray(data["actions"], dtype=np.float32)[..., :9]}
