"""Runtime Chair VLM client and image-free OFF baselines."""

from __future__ import annotations

import base64
from io import BytesIO
import json
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from .task_contract import AGENTS, BUTTON_AGENT, SOCKET_FOR_AGENT, SOCKETS
from .vlm_contract import (
    DEFAULT_CAMERA_CONTRACT,
    assignment_request,
    completion_request,
    validate_assignment,
    validate_completion,
)


VLM_OFF_ASSIGNMENT = {
    "schema": "chair_distance_rank_assignment_v2",
    "assignments": {
        "north_left": {
            "source_leg": "LEG_FARTHEST_FROM_CHAIR",
            "target_socket": "SOCKET_NORTH",
        },
        "south_left": {
            "source_leg": "LEG_CLOSEST_TO_CHAIR",
            "target_socket": "SOCKET_SOUTH_LEFT",
        },
        "south_right": {
            "source_leg": "LEG_MIDDLE_DISTANCE_FROM_CHAIR",
            "target_socket": "SOCKET_SOUTH_RIGHT",
        },
    },
}

# Frozen from the 40 physical training episodes, not from held-out evaluation:
# north_left farthest=16/40, south_left closest=19/40, south_right middle=15/40.
# The three independent per-agent modes form a bijection, so no oracle repair is
# needed.  This is the image-free Reference baseline used in the final table.
VLM_OFF_ASSIGNMENT_PROVENANCE = {
    "definition": "training_dataset_modal_no_vision_spatial_assignment",
    "physical_training_episodes": 40,
    "counts": {
        "north_left": {
            "LEG_FARTHEST_FROM_CHAIR": 16,
            "LEG_MIDDLE_DISTANCE_FROM_CHAIR": 14,
            "LEG_CLOSEST_TO_CHAIR": 10,
        },
        "south_left": {
            "LEG_CLOSEST_TO_CHAIR": 19,
            "LEG_MIDDLE_DISTANCE_FROM_CHAIR": 11,
            "LEG_FARTHEST_FROM_CHAIR": 10,
        },
        "south_right": {
            "LEG_MIDDLE_DISTANCE_FROM_CHAIR": 15,
            "LEG_FARTHEST_FROM_CHAIR": 14,
            "LEG_CLOSEST_TO_CHAIR": 11,
        },
    },
}


def vlm_off_completion_after_protocol_done() -> dict:
    """Image-free completion baseline; the independent physics gate still has veto power."""

    return {
        "schema": "chair_completion_v1",
        "socket_seated": dict.fromkeys(SOCKETS, True),
        "all_agents_clear": True,
        "task_complete": True,
        "button_agent": BUTTON_AGENT,
        "hold_agents": [agent for agent in AGENTS if agent != BUTTON_AGENT],
    }


def encode_png(image: np.ndarray) -> str:
    buffer = BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class ChairVlmClient:
    def __init__(
        self, endpoint: str = "http://127.0.0.1:18931/v1/chair",
        timeout: float = 120.0, camera_contract: str = DEFAULT_CAMERA_CONTRACT,
    ):
        self.endpoint = endpoint
        self.timeout = timeout
        self.camera_contract = camera_contract
        self.assignment_calls = 0
        self.completion_calls = 0

    def _post(self, payload: dict) -> dict:
        request = Request(
            self.endpoint,
            data=json.dumps(payload, separators=(",", ":")).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=self.timeout) as response:
            if response.status != 200:
                raise RuntimeError(f"Chair VLM returned HTTP {response.status}")
            return json.loads(response.read())

    def assign(self, images: dict[str, np.ndarray]) -> dict:
        self.assignment_calls += 1
        answer = self._post(assignment_request(
            {name: encode_png(image) for name, image in images.items()},
            image_encoding="png", camera_contract=self.camera_contract,
        ))
        return validate_assignment(answer)

    def completion(self, images: dict[str, np.ndarray]) -> dict:
        self.completion_calls += 1
        answer = self._post(completion_request(
            {name: encode_png(image) for name, image in images.items()},
            image_encoding="png", camera_contract=self.camera_contract,
        ))
        validate_completion(answer)
        return answer


validate_assignment(VLM_OFF_ASSIGNMENT)
validate_completion(vlm_off_completion_after_protocol_done())
