"""Execute two direct joint actions through normal Isaac terms per env step.

No inverse kinematics, target interpolation, slew filter or post-actuator target
override is used. Both commands pass through ActionManager.process_action and
the four ordinary joint/binary-gripper action terms.
"""
import torch


def install_pair_execution(env):
    if env.physics_dt != .01 or env.step_dt != .02 or env.cfg.decimation != 2:
        raise ValueError('Expected 100 Hz physics and 50 Hz environment observations')
    if getattr(env, '_physics100_execution', None) is not None:
        raise ValueError('Pair execution is already installed')
    manager = env.action_manager
    original_step, original_apply = env.step, manager.apply_action
    state = dict(pair=None, substep=0, steps=0, applied_commands=0,
                 maximum_actuator_command_error=0.)

    def apply_action():
        pair = state['pair']
        index = state['substep']
        if pair is None or index not in (0, 1):
            raise RuntimeError('Action application outside its two-command interval')
        if index == 1:
            manager.process_action(pair[:, 1])
        original_apply()
        for j, agent in enumerate(('north', 'south')):
            intended = pair[:, index, 8*j:8*j+8]
            robot = env.scene[f'robot_{agent}']
            fingers = torch.where(intended[:, 7:8] >= 0, .04, 0.).expand(-1, 2)
            expected = torch.cat((intended[:, :7], fingers), dim=1)
            error = float((robot.data.joint_pos_target-expected).abs().max())
            state['maximum_actuator_command_error'] = max(state['maximum_actuator_command_error'], error)
            if error != 0:
                raise RuntimeError(f'Normal action terms altered the {agent} command: {error}')
        state['substep'] += 1
        state['applied_commands'] += 1

    def step(action):
        if state['pair'] is not None:
            raise RuntimeError('Nested environment step')
        if action.shape == (env.num_envs, 16):
            # Initial rail arrival holds have no predicted second command.
            pair = action[:, None, :].expand(-1, 2, -1).clone()
        elif action.shape == (env.num_envs, 32):
            pair = action.reshape(env.num_envs, 2, 16).clone()
        else:
            raise ValueError(f'Expected two 16D motor actions, got {action.shape}')
        if not torch.isfinite(pair).all():
            raise ValueError('Nonfinite motor command')
        state['pair'], state['substep'] = pair, 0
        try:
            result = original_step(pair[:, 0])
            if state['substep'] != 2:
                raise RuntimeError('Physics command was dropped or duplicated')
            state['steps'] += 1
            return result
        finally:
            state['pair'] = None

    manager.apply_action, env.step = apply_action, step
    env._physics100_execution = state
    return state
