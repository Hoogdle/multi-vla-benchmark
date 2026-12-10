import dataclasses
import hashlib
import json
import math
from pathlib import Path
from openpi import transforms
from openpi.models import pi0_config
from openpi.training import config, optimizer, weight_loaders
from .policy import Inputs, Outputs

EPISODES = 40
FRAMES = 133838
BATCH_SIZE = 32
STEPS_PER_EPOCH = math.ceil(FRAMES / BATCH_SIZE)
EPOCHS = 15
TRAIN_STEPS = STEPS_PER_EPOCH * EPOCHS


def source_metadata(source):
    path = Path(source) / "manifest.json"
    manifest = json.loads(path.read_text())
    expected = {
        "schema": "takingballs_relative_ee_rotvec_final",
        "physical_episodes": EPISODES,
        "dataset_action_dim": 10,
        "policy_action_dim": 9,
        "diffusion_action_dim": 6,
        "control_hz": 50,
        "cross_phase_and_memory_loss_masking": True,
        "language_source": "ground_truth_TaskPlan.instruction",
        "vlm_outputs_in_training_language": False,
    }
    mismatch = {k: (v, manifest.get(k)) for k, v in expected.items() if manifest.get(k) != v}
    for agent in ("north", "south"):
        info = json.loads((Path(source) / agent / "meta/info.json").read_text())
        if (info["total_episodes"], info["total_frames"], info["fps"]) != (EPISODES, FRAMES, 50):
            mismatch[f"{agent}_counts"] = ((EPISODES, FRAMES, 50), (info["total_episodes"], info["total_frames"], info["fps"]))
    if mismatch:
        raise ValueError(f"clean dataset contract mismatch: {mismatch}")
    return manifest, hashlib.sha256(path.read_bytes()).hexdigest()


def dataset_repo_id(agent, source, prepared):
    _, checksum = source_metadata(source)
    key = hashlib.sha256((checksum + str(Path(prepared).resolve())).encode()).hexdigest()[:16]
    return f"isaaclab/takingballs_clean_final_pi05_{agent}_{key}"


@dataclasses.dataclass(frozen=True)
class DataConfig(config.DataConfigFactory):
    def create(self, assets_dirs, model_config):
        repack = transforms.RepackTransform({
            "observation/state": "observation.state",
            **{f"observation/{k}": f"observation.images.{k}" for k in ("own_wrist", "external_north", "external_south")},
            "actions": "action",
            "prompt": "prompt",
        })
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=transforms.Group(inputs=[repack]),
            data_transforms=transforms.Group(inputs=[Inputs()], outputs=[Outputs()]),
            model_transforms=config.ModelTransformFactory()(model_config),
            action_sequence_keys=("action",),
        )


def make_config(agent, source, prepared, training_run):
    manifest, checksum = source_metadata(source)
    repo = dataset_repo_id(agent, source, prepared)
    model = pi0_config.Pi0Config(
        pi05=True, action_dim=32, action_horizon=16, max_token_len=384,
        discrete_state_input=True, paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
    )
    return config.TrainConfig(
        name=f"pi05_takingballs_pure_official_flow_{agent}_lora",
        exp_name="clean40_pure_official_flow_from_base",
        model=model,
        data=DataConfig(repo_id=repo, base_config=config.DataConfig(prompt_from_task=True)),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        freeze_filter=model.get_freeze_filter(), ema_decay=None,
        optimizer=optimizer.AdamW(clip_gradient_norm=1.0),
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=1200, peak_lr=2.5e-5, decay_steps=TRAIN_STEPS, decay_lr=2.5e-6
        ),
        batch_size=BATCH_SIZE, num_workers=4, num_train_steps=TRAIN_STEPS,
        log_interval=100, save_interval=STEPS_PER_EPOCH, keep_period=STEPS_PER_EPOCH,
        wandb_enabled=False, seed=42 if agent == "north" else 43, fsdp_devices=1,
        assets_base_dir=str(Path(prepared).resolve() / agent / "assets"),
        checkpoint_base_dir=str(Path(training_run).resolve() / agent / "checkpoints"),
        policy_metadata={
            "task": "TakingBalls_CenterStop", "agent": agent,
            "training_origin": "pi05_base",
            "motion_objective": "unmodified_openpi_pi05_flow_loss",
            "auxiliary_loss": None,
            "action_space": "relative_ee_axis_angle_50hz", "policy_action_dim": 9,
            "dataset_action_dim": 10, "flow_action_dim": 9, "stage_guard_runtime_output": False,
            "state_dim": 13, "action_horizon": 16, "control_hz": 50,
            "source_manifest_sha256": checksum, "dataset_episodes": manifest["physical_episodes"],
            "runtime_ik": False, "runtime_high_level_ik": False,
            "low_level_controller": "TCPJacobianAction_DLS_for_learned_relative_EE_commands",
            "training_language": "ground_truth_TaskPlan.instruction",
            "vlm_outputs_in_training_language": False,
        },
    )
