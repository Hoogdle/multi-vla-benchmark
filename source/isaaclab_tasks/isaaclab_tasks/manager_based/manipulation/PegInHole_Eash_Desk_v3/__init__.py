# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Gym registration for the portable six-Franka hybrid factory."""

import gymnasium as gym


gym.register(
    id="Isaac-Six-Franka-Hybrid-Factory-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.hybrid_factory_env_cfg:PegInHoleHybridFactoryEnvCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="PegInHole-Easy-Desk-Hybrid-Factory-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.hybrid_factory_env_cfg:PegInHoleEasyDeskHybridFactoryEnvCfg",
    },
    disable_env_checker=True,
)
