"""GR00T motor control with explicitly VLM-assisted done publication.

Separate diagnostic baseline. The original learned communication evaluation is
unchanged. No ball targeting, IK motor actions, or grasp corrections are added.
"""
import base64
import hashlib
import io
import json
from pathlib import Path
import traceback
from urllib.request import Request, urlopen

import taking_balls_ik as runner


def visual_counts_match(observed, expected):
    if not isinstance(observed, dict) or set(observed) != {"north", "south"}:
        return False
    for agent in ("north", "south"):
        counts = observed[agent]
        if not isinstance(counts, dict) or set(counts) != {"red", "blue"}:
            return False
        if any(type(value) is not int or not 0 <= value <= 5 for value in counts.values()):
            return False
    return observed == expected


def inspect_destinations(env):
    from PIL import Image
    images = {}
    for name in ("external_north", "external_south", "destination_north", "destination_south"):
        pixels = env.scene[name].data.output["rgb"][0, :, :, :3].cpu().numpy()
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="JPEG")
        data = buffer.getvalue()
        (runner.args.output/f"vlm_visual_done_{env.common_step_counter:06d}_{name}.jpg").write_bytes(data)
        images[name] = base64.b64encode(data).decode("ascii")
    # Independent perception receives images only: no task quota, memory or
    # simulator object coordinates. The existing server records its own audit.
    request = Request(runner.args.completion_vlm_endpoint,
        data=json.dumps({"event": "inspect_destinations", "images": images}).encode(),
        headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        return json.load(response)


class VisualDoneSupervisor(runner.JointLearnedSupervisor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.visual_done_agents = set()
        self.last_visual_done_check = -100
        self.interventions["visual_done_publications_requested"] = 0
        self.interventions["visual_done_access_suppression"] = 0

    def _prepare_prediction(self):
        inventory = super()._prepare_prediction()
        # Simulator verification gates a visual query, just as it gates the
        # existing final button query. It cannot produce a positive visual vote.
        eligible = (not self.failure and self.peer_hold_joints is None
                    and self.stable_steps >= 25 and self.memory.owner is None
                    and all(self.clear(agent) for agent in runner.AGENTS))
        if not eligible:
            self.visual_done_agents.clear()
            return inventory
        missing = {agent for agent in runner.AGENTS if not self.memory.done[agent]}
        if missing and not self.visual_done_agents and self.step-self.last_visual_done_check >= 100:
            self.last_visual_done_check = self.step
            observed = inspect_destinations(self.env)
            expected = {agent: {color: self.plan.remove(color) if self.plan.agent(color) == agent else 0
                               for color in ("red", "blue")} for agent in runner.AGENTS}
            matched = visual_counts_match(observed, expected)
            self.log("visual_done_observation", observed=observed, expected=expected, matched=matched)
            if matched:
                self.visual_done_agents = missing
                self.interventions["visual_done_publications_requested"] += len(missing)
        # The original joint supervisor holds these agents and still requires
        # quota, settled balls, whole-arm clearance and 15 slow steps before
        # actually publishing done. The final VLM button instruction is separate.
        self.pending_done.update(self.visual_done_agents & missing)
        return inventory

    def post_step(self):
        original = self.predictions
        pending = self.visual_done_agents & self.pending_done
        if pending:
            self.predictions = {agent: values.copy() for agent, values in original.items()}
            for agent in pending:
                if self.predictions[agent][self.access_index] >= .5:
                    self.interventions["visual_done_access_suppression"] += 1
                self.predictions[agent][self.access_index] = 0.0
        try:
            super().post_step()
        finally:
            # Preserve raw policy predictions in progress records.
            self.predictions = original


def main():
    if runner.args.controller != "groot" or runner.args.policy_representation != "absolute_joint_10hz":
        raise ValueError("visual-done variant requires GR00T absolute joint control")
    if not runner.args.vlm_endpoint or not runner.args.completion_vlm_endpoint:
        raise ValueError("actual instruction and four-view completion VLM endpoints required")
    if any((runner.args.diagnostic_bounded_ik, runner.args.diagnostic_corrected_tcp_ik,
            runner.args.collision_probe, runner.args.early_button_probe, runner.args.expert_completion)):
        raise ValueError("diagnostic physics/oracle flags are incompatible with this baseline")
    runner.JointLearnedSupervisor = VisualDoneSupervisor
    variant = {"name": "groot_motor_with_vlm_done_publication",
        "purpose": "development_coordination_ablation", "motor_controller": "groot",
        "done_publication": "learned_or_independent_visual_vote_then_physical_parking_check",
        "button_instruction": "separate_actual_vlm_plan_completion",
        "source": str(Path(__file__).resolve()),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "base_runner_sha256": hashlib.sha256(Path(runner.__file__).read_bytes()).hexdigest()}
    try:
        return runner.main()
    finally:
        if runner.args.output.exists():
            (runner.args.output/"coordination_variant.json").write_text(json.dumps(variant, indent=2))
            path = runner.args.output/"result.json"
            if path.exists():
                result = json.loads(path.read_text())
                result["coordination_variant"] = variant
                path.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        code = main()
    except Exception as error:
        if runner.args.output.exists():
            (runner.args.output/"startup_or_runtime_error.json").write_text(json.dumps(
                {"error": repr(error), "traceback": traceback.format_exc()}, indent=2))
        raise
    finally:
        runner.app.close()
    raise SystemExit(code)
