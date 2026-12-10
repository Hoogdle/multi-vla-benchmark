# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Gym registration for the medium-chair assembly task."""

import gymnasium as gym


gym.register(
    id="PegInHole-Medium-Chair-Hybrid-Factory-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.hybrid_factory_env_cfg:PegInHoleMediumChairHybridFactoryEnvCfg",
    },
    disable_env_checker=True,
)
