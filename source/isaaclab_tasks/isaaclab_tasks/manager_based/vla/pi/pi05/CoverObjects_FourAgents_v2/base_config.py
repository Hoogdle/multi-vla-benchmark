"""Four task-specific PI0.5 LoRA configurations; server-owned caches and checkpoints."""
import dataclasses
from pathlib import Path
from openpi.models import pi0_config
from openpi.training import config, optimizer, weight_loaders
from openpi import transforms

from .shared import paths, task_contract as task
from .policy import Inputs, Outputs


def dataset_repo_id(agent, *, validation=False):
    if agent not in task.AGENTS:
        raise ValueError("Unknown CoverObjects agent")
    return f"isaaclab/coverobjects_four_{agent}_temporal_v2" + ("_validation" if validation else "")


@dataclasses.dataclass(frozen=True)
class DataConfig(config.DataConfigFactory):
    def create(self, assets_dirs, model_config):
        repack = transforms.RepackTransform({"observation/state": "observation.state",
            **{f"observation/{k}": f"observation.images.{k}" for k in task.CAMERAS},
            "actions": "action", "prompt": "prompt"})
        return dataclasses.replace(self.create_base_config(assets_dirs, model_config),
            repack_transforms=transforms.Group(inputs=[repack]),
            data_transforms=transforms.Group(inputs=[Inputs()], outputs=[Outputs()]),
            model_transforms=config.ModelTransformFactory()(model_config), action_sequence_keys=("action",))


def make_train_config(agent, *, output, steps=24000, batch_size=16):
    output = paths.artifact_path(output)
    if agent not in task.AGENTS or min(steps, batch_size) < 1:
        raise ValueError("Unknown agent or invalid training limits")
    model = pi0_config.Pi0Config(pi05=True, action_dim=32, action_horizon=task.ACTION_HORIZON,
        max_token_len=384, discrete_state_input=True, paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora")
    return config.TrainConfig(name=f"pi05_coverobjects_{agent}_lora", exp_name="four_agents",
        model=model, data=DataConfig(repo_id=dataset_repo_id(agent),
                                    base_config=config.DataConfig(prompt_from_task=True)),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        freeze_filter=model.get_freeze_filter(), ema_decay=None,
        optimizer=optimizer.AdamW(clip_gradient_norm=1.0),
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=min(1200, max(1, steps // 10)),
            peak_lr=2.5e-5, decay_steps=steps, decay_lr=2.5e-6),
        batch_size=batch_size, num_workers=4, num_train_steps=steps,
        log_interval=100, save_interval=steps, keep_period=steps, wandb_enabled=False,
        seed=42 + task.AGENTS.index(agent), fsdp_devices=1,
        assets_base_dir=str(output / agent / "assets"), checkpoint_base_dir=str(output / agent / "checkpoints"),
        policy_metadata=dict(task=paths.TASK, agent=agent, action_space="relative_ee_cartesian_axis_angle_10hz",
                             action_dim=task.ACTION_DIM, state_dim=task.STATE_DIM, runtime_ik=True))
