"""공식 GR00T N1.5 checkpoint를 ZMQ inference server로 제공한다.

이 파일은 반드시 ``groot_n15_official`` venv에서 실행한다. Isaac Lab evaluator는
``official_inference_client.py``로 localhost에 observation을 보내므로 서로 다른
Torch/Transformers dependency를 한 process에 섞지 않는다.
"""

from __future__ import annotations

from mavla_paths import resolve_path as _mavla_path

import argparse
import os
import random
from pathlib import Path


class InferenceNoiseController:
    """Keep fresh RNG streams by default; optionally reuse each episode's noise.

    This controls random sampling only. Every request still runs the model with
    its current observations; no actions or trajectories are cached/replayed.
    The ZMQ server dispatches requests serially within one process.
    """

    def __init__(self, get_action, reset_rng, seed, mode="fresh"):
        if mode not in {"fresh", "fixed_per_episode"}:
            raise ValueError("unsupported inference noise mode")
        self.get_model_action = get_action
        self.reset_rng = reset_rng
        self.mode = mode
        self.set_policy_seed({"seed": seed})

    def set_policy_seed(self, payload):
        self.seed = int(payload["seed"])
        self.reset_rng(self.seed)
        return {"status": "ok", "seed": self.seed}

    def get_action(self, observations):
        request_seed = observations.pop("__policy_seed__", None)
        request_index = observations.pop("__policy_call_index__", None)
        if (request_seed is None) != (request_index is None):
            raise ValueError("policy seed and call index must be provided together")
        if request_seed is not None:
            seed = int(request_seed)
            call_index = int(request_index)
            if call_index < 0:
                raise ValueError("policy call index must be non-negative")
            # Make stochastic diffusion reproducible per episode even when two
            # evaluation environments share this serial ZMQ server.
            derived_seed = (seed ^ ((call_index + 1) * 0x9E3779B9)) & 0xFFFFFFFF
            self.reset_rng(derived_seed)
        elif self.mode == "fixed_per_episode":
            self.reset_rng(self.seed)
        return self.get_model_action(observations)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--data_config",
        required=True,
        help="학습 때와 같은 task data config(module:Class).",
    )
    parser.add_argument("--embodiment_tag", default="new_embodiment")
    parser.add_argument(
        "--official_repo",
        type=Path,
        default=Path(_mavla_path('groot', '')),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--gpu", default="0")
    parser.add_argument(
        "--agent",
        choices=("north", "south", "north_left", "south_left", "south_right"),
        help="Explicit policy identity; required for Chair checkpoints.",
    )
    parser.add_argument("--denoising_steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inference_noise_mode", choices=("fresh", "fixed_per_episode"), default="fresh",
                        help="Reuse the episode seed before each model call, or advance the RNG as usual.")
    parser.add_argument("--cpu_threads", type=int, help="Optional CPU preprocessing thread limit on shared servers")
    parser.add_argument(
        "--ready_head",
        action="store_true",
        help="Load and serve the separate FlipBoxes binary READY head.",
    )
    parser.add_argument(
        "--desk_ready_head",
        action="store_true",
        help="Load and serve the Easy Desk READY head while retaining 7D EE+gripper motion.",
    )
    parser.add_argument(
        "--takingballs_discrete_head",
        action="store_true",
        help="Load TakingBalls gripper/access/done BCE heads and serve their probabilities.",
    )
    parser.add_argument(
        "--takingballs_causal_controls_head",
        action="store_true",
        help="Load the TakingBalls head trained with causal gripper/access/DONE targets.",
    )
    parser.add_argument(
        "--coverobjects_done_head",
        action="store_true",
        help="Load the CoverObjects causal DONE BCE head and override action.done.",
    )
    parser.add_argument(
        "--chair_discrete_head",
        action="store_true",
        help="Load the jointly trained Chair gripper/REQUEST/READY/DONE BCE head.",
    )
    parser.add_argument("--coverobjects_done_checkpoint", type=Path,
                        help="Compact DONE-head delta; defaults to --checkpoint for legacy full saves")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if sum(map(bool, (args.ready_head, args.desk_ready_head, args.takingballs_discrete_head,
                     args.takingballs_causal_controls_head,
                     args.coverobjects_done_head, args.chair_discrete_head))) > 1:
        raise ValueError("Only one task-specific binary head may be selected")
    checkpoint = args.checkpoint.resolve()
    if args.chair_discrete_head and args.agent not in {
        "north_left", "south_left", "south_right"
    }:
        raise ValueError("Chair inference requires an explicit three-agent --agent")
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(f"Official GR00T checkpoint config not found: {checkpoint}")
    if not (checkpoint / "experiment_cfg" / "metadata.json").is_file():
        raise FileNotFoundError(f"Checkpoint normalization metadata not found: {checkpoint}")

    # torch가 첫 CUDA context를 만들기 전에 process에 GPU0만 보이게 한다.
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["PYTHONPATH"] = str(args.official_repo.resolve())
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    if args.cpu_threads is not None:
        if args.cpu_threads <= 0:
            raise ValueError("cpu_threads must be positive")
        os.environ["OMP_NUM_THREADS"] = str(args.cpu_threads)
        os.environ["MKL_NUM_THREADS"] = str(args.cpu_threads)

    import numpy as np
    import torch
    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)
        torch.set_num_interop_threads(1)

    from gr00t.eval.robot import RobotInferenceServer
    from gr00t.experiment.data_config import load_data_config
    from gr00t.model.policy import Gr00tPolicy

    if args.ready_head:
        from FlipBoxes_v2.ready_head_model import (
            attach_ready_head,
            load_ready_head_weights,
        )
    if args.desk_ready_head:
        from PegInHole_Easy_Desk_v3.ready_head_model import (
            attach_ready_head as attach_desk_ready_head,
            load_ready_head_weights as load_desk_ready_head_weights,
        )
    if args.takingballs_discrete_head or args.takingballs_causal_controls_head:
        from TakingBalls.discrete_head_model import (
            attach_discrete_head,
            load_discrete_head_weights,
        )
    if args.coverobjects_done_head:
        from CoverObjects_FourAgents_v2.done_head_model import (
            attach_done_head,
            load_done_head_weights,
        )
    if args.chair_discrete_head:
        from PegInHole_Middle_Chair_v1.discrete_head_model import (
            load_discrete_head_weights as load_chair_discrete_head_weights,
        )

    # camera/state/action modality는 task마다 다르므로 checkpoint만 보고 추측하지
    # 않는다. fine-tuning 때 사용한 task config를 명시적으로 다시 load한다.
    data_config = load_data_config(args.data_config)
    class ReadyHeadGr00tPolicy(Gr00tPolicy):
        """공식 action unnormalize 결과에 binary-head 확률을 별도 key로 더한다."""

        def _load_model(self, model_path):
            super()._load_model(model_path)
            attach_ready_head(self.model)
            load_ready_head_weights(self.model, Path(model_path))
            self.model.to(device=self.device)

        def _get_action_from_normalized_input(self, normalized_input):
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                prediction = self.model.get_action(normalized_input)
            self._ready_probability = prediction["ready_probability"].float().cpu().numpy()
            return prediction["action_pred"].float()

        def get_action(self, observations):
            result = super().get_action(observations)
            # modality에는 dataset label을 읽기 위해 publish_ready가 있지만 diffusion
            # output의 7/8번째 channel은 mask=False다. READY는 별도 BCE head만 보내고
            # stage guard는 training loss 경계 표시이므로 runtime에 절대 노출하지 않는다.
            result.pop("action.publish_ready", None)
            result.pop("action.training_stage_guard", None)
            probability = np.asarray(self._ready_probability, dtype=np.float32).reshape(-1)
            result["ready_probability"] = probability
            return result

    class TakingBallsDiscreteGr00tPolicy(Gr00tPolicy):
        """Serve 6D Cartesian diffusion plus three learned binary probabilities."""

        def _load_model(self, model_path):
            super()._load_model(model_path)
            attach_discrete_head(
                self.model,
                mask_measured_gripper=not args.takingballs_causal_controls_head,
            )
            load_discrete_head_weights(self.model, Path(model_path))
            self.model.to(device=self.device)

        def _get_action_from_normalized_input(self, normalized_input):
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                prediction = self.model.get_action(normalized_input)
            self._discrete_probability = prediction["discrete_probability"].float().cpu().numpy()
            return prediction["action_pred"].float()

        def get_action(self, observations):
            result = super().get_action(observations)
            for key in ("action.gripper_target", "action.access_target", "action.done_target",
                        "action.training_stage_guard"):
                result.pop(key, None)
            probability = np.asarray(self._discrete_probability, dtype=np.float32).reshape(-1)
            if probability.shape != (3,):
                raise ValueError(f"expected three discrete probabilities, got {probability.shape}")
            result["discrete_probability"] = probability
            return result

    class DeskReadyHeadGr00tPolicy(Gr00tPolicy):
        """Serve Easy Desk 7D EE+gripper diffusion and current READY probability."""

        def _load_model(self, model_path):
            super()._load_model(model_path)
            attach_desk_ready_head(self.model)
            load_desk_ready_head_weights(self.model, Path(model_path))
            self.model.to(device=self.device)

        def _get_action_from_normalized_input(self, normalized_input):
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                prediction = self.model.get_action(normalized_input)
            self._desk_ready_probability = prediction["ready_probability"].float().cpu().numpy()
            return prediction["action_pred"].float()

        def get_action(self, observations):
            result = super().get_action(observations)
            result.pop("action.ready", None)
            result.pop("action.training_phase_guard", None)
            probability = np.asarray(self._desk_ready_probability, dtype=np.float32).reshape(-1)
            if probability.shape != (1,) or not np.isfinite(probability).all():
                raise ValueError(f"Expected one Easy Desk READY probability, got {probability}")
            result["ready_probability"] = probability
            return result

    class CoverObjectsDoneGr00tPolicy(Gr00tPolicy):
        """Serve the legacy 10D action while replacing DONE with causal BCE probability."""

        def _load_model(self, model_path):
            super()._load_model(model_path)
            attach_done_head(self.model)
            load_done_head_weights(
                self.model, args.coverobjects_done_checkpoint or Path(model_path))
            self.model.to(device=self.device)

        def _get_action_from_normalized_input(self, normalized_input):
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                prediction = self.model.get_action(normalized_input)
            self._done_probability = prediction["done_probability"].float().cpu().numpy()
            return prediction["action_pred"].float()

        def get_action(self, observations):
            result = super().get_action(observations)
            result.pop("action.training_phase_guard", None)
            probability = np.asarray(self._done_probability, dtype=np.float32).reshape(-1)
            if probability.shape != (1,) or not np.isfinite(probability).all():
                raise ValueError(f"expected one causal DONE probability, got {probability}")
            existing = np.asarray(result["action.done"], dtype=np.float32)
            if existing.shape != (16, 1):
                raise ValueError(f"expected action.done (16,1), got {existing.shape}")
            # The head classifies the current observation; it does not predict
            # 16 future labels. Runtime reads index zero only on a fresh replan.
            result["action.done"] = np.zeros_like(existing)
            result["action.done"][0, 0] = probability[0]
            return result

    class ChairDiscreteGr00tPolicy(Gr00tPolicy):
        """Serve 6D EE diffusion plus four jointly trained binary probabilities."""

        def _load_model(self, model_path):
            super()._load_model(model_path)
            load_chair_discrete_head_weights(self.model, Path(model_path))
            self.model.to(device=self.device)

        def _get_action_from_normalized_input(self, normalized_input):
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                prediction = self.model.get_action(normalized_input)
            self._chair_discrete_probability = (
                prediction["discrete_probability"].float().cpu().numpy()
            )
            return prediction["action_pred"].float()

        def get_action(self, observations):
            result = super().get_action(observations)
            for key in (
                "action.gripper", "action.request", "action.ready", "action.done",
                "action.training_phase_guard",
            ):
                result.pop(key, None)
            probability = np.asarray(
                self._chair_discrete_probability, dtype=np.float32
            ).reshape(-1)
            if probability.shape != (4,) or not np.isfinite(probability).all():
                raise ValueError(f"Expected four Chair binary probabilities, got {probability}")
            result["discrete_probability"] = probability
            return result

    policy_class = (DeskReadyHeadGr00tPolicy if args.desk_ready_head else
                    ReadyHeadGr00tPolicy if args.ready_head else
                    TakingBallsDiscreteGr00tPolicy
                    if (args.takingballs_discrete_head or args.takingballs_causal_controls_head) else
                    CoverObjectsDoneGr00tPolicy if args.coverobjects_done_head else Gr00tPolicy)
    if args.chair_discrete_head:
        policy_class = ChairDiscreteGr00tPolicy
    modality_transform = data_config.transform()
    # 학습용 data config에는 random crop/color jitter가 들어 있지만 inference에서는
    # 반드시 deterministic eval 경로(center crop, augmentation 비활성)를 사용한다.
    # 공식 Gr00tPolicy도 내부에서 eval()을 호출하나, task entrypoint에서 이 계약을
    # 명시해 upstream 구현 변경으로 배포 영상이 무작위로 흔들리는 것을 막는다.
    modality_transform.eval()
    policy = policy_class(
        model_path=str(checkpoint),
        modality_config=data_config.modality_config(),
        modality_transform=modality_transform,
        embodiment_tag=args.embodiment_tag,
        denoising_steps=args.denoising_steps,
    )

    def reset_rng(seed):
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    # Initialize after model loading, which may consume RNG state.
    noise = InferenceNoiseController(policy.get_action, reset_rng, args.seed, args.inference_noise_mode)

    class SeedableRobotInferenceServer(RobotInferenceServer):
        """Episode seed endpoint plus explicitly selected inference noise mode."""

        def __init__(self):
            super().__init__(policy, host=args.host, port=args.port)
            self.register_endpoint("set_policy_seed", noise.set_policy_seed)
            self.register_endpoint("get_action", noise.get_action)
            is_cartesian_ready = args.ready_head and "Joint" not in args.data_config
            is_desk_ready = bool(args.desk_ready_head)
            action_contract = ("relative_ee_cartesian6_plus_gripper_REQUEST_READY_DONE_BCE"
                               if args.chair_discrete_head else
                               "relative_ee_cartesian6_plus_gripper_access_done_BCE"
                               if (args.takingballs_discrete_head or args.takingballs_causal_controls_head) else
                               "relative_ee_cartesian9_plus_causal_DONE_BCE"
                               if args.coverobjects_done_head else
                               "relative_ee_cartesian6_plus_gripper_READY" if is_desk_ready else
                               "cartesian6_plus_READY" if is_cartesian_ready else "other")
            self.register_endpoint("get_metadata", lambda: {
                "backend": "groot",
                "agent": args.agent or (
                    "north" if "North" in args.data_config
                    else "south" if "South" in args.data_config
                    else None
                ),
                "checkpoint": str(checkpoint),
                "action": action_contract,
                "ik": bool(is_cartesian_ready),
                "gripper": "fixed_closed_outside_policy" if is_cartesian_ready else None,
                "takingballs_discrete_head": bool(
                    args.takingballs_discrete_head or args.takingballs_causal_controls_head
                ),
                "takingballs_causal_controls_head": args.takingballs_causal_controls_head,
                "takingballs_discrete_outputs": (["gripper_closed", "access_request", "done_candidate"]
                                                   if (args.takingballs_discrete_head
                                                       or args.takingballs_causal_controls_head) else None),
                "coverobjects_done_head": args.coverobjects_done_head,
                "chair_discrete_head": args.chair_discrete_head,
                "desk_ready_head": is_desk_ready,
                "chair_discrete_outputs": ([
                    "gripper_closed", "request_candidate", "ready_candidate", "done_candidate"
                ] if args.chair_discrete_head else None),
                "data_config": args.data_config,
                "denoising_steps": args.denoising_steps,
                "inference_noise_mode": args.inference_noise_mode,
                "policy_rng_mode": "episode_seed_and_call_index_v1",
            }, requires_input=False)
    print(
        f"OFFICIAL_GROOT_SERVER checkpoint={checkpoint} host={args.host} "
        f"port={args.port} visible_gpu={args.gpu} data_config={args.data_config} "
        f"inference_noise_mode={args.inference_noise_mode}",
        flush=True,
    )
    SeedableRobotInferenceServer().run()


if __name__ == "__main__":
    main()
