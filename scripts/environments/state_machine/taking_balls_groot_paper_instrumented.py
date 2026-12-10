"""Run the pure official-flow GR00T checkpoints in the relative-EE runtime."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
parser.add_argument("--north_checkpoint", type=Path, required=True)
parser.add_argument("--south_checkpoint", type=Path, required=True)
options, remaining = parser.parse_known_args()

repo = Path(__file__).resolve().parents[3]
groot = repo / "source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/groot"
checkpoints = {
    agent: str(getattr(options, f"{agent}_checkpoint").resolve())
    for agent in ("north", "south")
}
sys.path.insert(0, str(groot))
sys.argv[1:] = remaining + [
    "--controller", "groot",
    "--policy_representation", "cartesian",
    "--policy_backend_label", "groot",
    "--north_policy_checkpoint", checkpoints["north"],
    "--south_policy_checkpoint", checkpoints["south"],
]

import numpy as np
from official_inference_client import OfficialGrootClient
import TakingBalls.dual_policy as target


class PureOfficialFlowPolicy(target.DualTakingBallsPolicy):
    """Accept the nine native flow channels and adapt gripper probability."""

    @staticmethod
    def _connect(port, seed, expected_agent, _require_discrete_head,
                 require_causal_controls_head, expected_checkpoint):
        if require_causal_controls_head:
            raise ValueError("pure official-flow evaluation has no auxiliary head")
        client = OfficialGrootClient(port=port)
        try:
            if not client.ping():
                raise ConnectionError("TakingBalls GR00T server is unavailable")
            metadata = client.get_metadata()
            expected_checkpoint_path = Path(expected_checkpoint).resolve()
            server_checkpoint = str(metadata.get("checkpoint", ""))
            checkpoint_match = server_checkpoint == str(expected_checkpoint_path)
            if not checkpoint_match:
                attestation_path = expected_checkpoint_path / "_INFERENCE_MANIFEST_SHA256.json"
                if attestation_path.is_file():
                    attestation = json.loads(attestation_path.read_text())
                    files_valid = all(
                        (expected_checkpoint_path / item["path"]).is_file()
                        and (expected_checkpoint_path / item["path"]).stat().st_size == item["size"]
                        for item in attestation.get("files", [])
                    )
                    checkpoint_match = (
                        attestation.get("schema") == "takingballs_groot_inference_checkpoint_attestation_v1"
                        and attestation.get("agent") == expected_agent
                        and files_valid
                        and metadata.get("checkpoint_attestation_schema") == attestation.get("schema")
                        and metadata.get("checkpoint_manifest_sha256") == attestation.get("inference_manifest_sha256")
                    )
            expected = {
                "backend": "groot",
                "agent": expected_agent,
                "data_config": "TakingBalls.pure_official_flow_data_config:TakingBallsPureOfficialFlowDataConfig",
                "takingballs_discrete_head": False,
            }
            mismatch = {
                key: (value, metadata.get(key))
                for key, value in expected.items()
                if metadata.get(key) != value
            }
            if not checkpoint_match:
                mismatch["checkpoint_attestation"] = (
                    str(expected_checkpoint_path), server_checkpoint,
                    metadata.get("checkpoint_manifest_sha256"),
                )
            if mismatch:
                raise RuntimeError(f"invalid {expected_agent} pure-flow server: {mismatch}")
            client.set_policy_seed(seed)
            return client, metadata
        except Exception:
            client.close()
            raise

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.parts = [
            ("cartesian_translation", 3),
            ("cartesian_rotation", 3),
            ("gripper_target", 1),
            ("access_target", 1),
            ("done_target", 1),
        ]
        self.flow_gripper_closed = {agent: False for agent in ("north", "south")}

    def select_action(self, *args, **kwargs):
        result = super().select_action(*args, **kwargs)
        # Paper evaluation provenance: preserve the network's native nine flow
        # values before the causal gripper adapter turns probability into the
        # signed actuator command.  These copies never feed back into control.
        self.last_vla_raw_proposal = {
            agent: action.copy() for agent, action in result.items()
        }
        for agent, action in result.items():
            probability = float(action[6])
            if not np.isfinite(probability):
                raise ValueError(f"non-finite {agent} gripper prediction")
            if probability >= 0.55:
                self.flow_gripper_closed[agent] = True
            elif probability <= 0.45:
                self.flow_gripper_closed[agent] = False
            action[6] = -1.0 if self.flow_gripper_closed[agent] else 1.0
        self.last_decoded_proposal = {
            agent: action.copy() for agent, action in result.items()
        }
        return result


target.DualTakingBallsPolicy = PureOfficialFlowPolicy
import taking_balls_paper_runtime as runner


if __name__ == "__main__":
    try:
        runner.main()
    finally:
        runner.app.close()
