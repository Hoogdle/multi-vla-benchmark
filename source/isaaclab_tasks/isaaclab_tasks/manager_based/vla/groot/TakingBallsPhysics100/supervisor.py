"""Direct dense joint predictions with explicit access/done/button gates."""
import numpy as np
import torch


def supervisor_type(runner):
    class PhysicsSupervisor(runner.JointLearnedSupervisor):
        def __init__(self, env, plan, output):
            super().__init__(env, plan, output)
            self.valid_parked_age = {a:0 for a in runner.AGENTS}
            self.interventions['motor_guard_changed_pairs'] = 0
            self.maximum_guard_target_change_rad = 0.

        def hold_for_peer(self, agent):
            return False

        def act(self):
            from isaaclab_tasks.manager_based.vla.groot.TakingBalls.jacobian_utils import link_jacobians_world
            inventory = self._prepare_prediction()
            balls = self.balls()
            action = torch.zeros((2, 16), device=self.env.device)
            for index, agent in enumerate(runner.AGENTS):
                pair = np.asarray(self.policy.last_pair[agent], dtype=np.float32)
                if pair.shape != (2, 10) or not np.isfinite(pair).all():
                    raise ValueError('Expected two finite direct joint actions per robot')
                robot = self.env.scene[f'robot_{agent}']
                current = robot.data.joint_pos[0, :7]
                targets = torch.as_tensor(pair[:, :7].copy(), device=self.env.device)
                original = targets.clone()
                grip = torch.where(torch.as_tensor(pair[:, 7], device=self.env.device) >= 0, 1., -1.)
                # The original teacher issues actuator goals beyond joint
                # limits in some transport segments. Preserve those goals:
                # the same simulator joint constraints enforce physical
                # limits in teacher and learned execution alike.
                blocked = False
                if self.memory.owner != agent:
                    # Forward differential geometry only; no inverse Jacobian
                    # or IK solver generates or modifies the learned targets.
                    raw = link_jacobians_world(robot)
                    offset = 1 if robot.is_fixed_base else 0
                    hand = self.states[agent]['hand']
                    j = raw[hand-offset]
                    r = runner.quat_apply(robot.data.body_quat_w[:, hand],
                        torch.tensor([[0., 0., .107]], device=self.env.device))[0]
                    tcp_j = j[:3]+torch.cross(j[3:].T, r.expand(7, 3), dim=-1).T
                    sign = 1 if agent == 'north' else -1
                    y = sign*float(self.tcp(agent)[0][0, 1])
                    access_blocked = False
                    for target in targets:
                        delta = target-current
                        next_y = y+sign*float((tcp_j@delta)[1])
                        access_blocked |= (y >= .30 and next_y < .30) or (y < .30 and next_y < y-1e-5)
                        if self.memory.owner is not None:
                            positions = robot.data.body_pos_w[0, offset:]
                            signed = sign*positions[:, 1]
                            predicted = signed+sign*torch.einsum('bij,j->bi', raw[:, :3], delta)[:, 1]
                            access_blocked |= bool(torch.any(((signed >= .30)&(predicted < .30)) |
                                                              ((signed < .30)&(predicted < signed-1e-5))))
                    if access_blocked:
                        self.interventions['access_motion_blocks'] += 1
                        blocked = True
                color = self.plan.color(agent)
                other = 'blue' if color == 'red' else 'red'
                valid_done_request = (len(inventory[agent][color]) == self.plan.remove(color)
                    and not inventory[agent][other] and all(balls[n]['speed'] < .08 for n in inventory[agent][color])
                    and self.clear(agent) and self.memory.owner != agent)
                if valid_done_request and self.predictions[agent][self.done_index] >= .5:
                    self.pending_done.add(agent)
                if not valid_done_request:
                    self.pending_done.discard(agent)
                button_active = self.peer_hold_joints is not None
                done_hold = (self.memory.done[agent] or agent in self.pending_done) and not (button_active and agent == 'north')
                if blocked or done_hold:
                    targets[:] = self.joint_hold_targets.setdefault(agent, current.clone())
                    if done_hold:
                        grip[:] = self.last_gripper_commands[agent]
                        self.interventions['done_motion_blocks'] += 1
                else:
                    self.joint_hold_targets.pop(agent, None)
                if button_active and agent == 'south':
                    targets[:] = self.peer_hold_joints[:7]
                    grip[:] = self.last_gripper_commands[agent]
                    self.interventions['button_peer_hold'] += 1
                difference = float((targets-original).abs().max())
                if difference:
                    self.interventions['motor_guard_changed_pairs'] += 1
                    self.maximum_guard_target_change_rad = max(self.maximum_guard_target_change_rad, difference)
                self.last_gripper_commands[agent] = float(grip[-1])
                self.states[agent]['phase'] = ('groot_button' if button_active and agent == 'north'
                                               else 'groot_wait' if done_hold else 'groot_transfer')
                action[:, 8*index:8*index+7] = targets
                action[:, 8*index+7] = grip
            return action.reshape(1, 32), inventory

        def post_step(self):
            balls = self.balls()
            inventory, _ = self.inventory(balls)
            for agent in runner.AGENTS:
                color = self.plan.color(agent)
                other = 'blue' if color == 'red' else 'red'
                quota = len(inventory[agent][color]) == self.plan.remove(color) and not inventory[agent][other]
                settled = all(balls[n]['speed'] < .08 for n in inventory[agent][color])
                slow = float(self.env.scene[f'robot_{agent}'].data.joint_vel[0].abs().max()) < .03
                valid = quota and settled and slow and self.clear(agent) and self.memory.owner != agent
                previous = self.valid_parked_age[agent]
                self.valid_parked_age[agent] = previous+1 if valid else 0
                self.states[agent]['parked_steps'] = previous if valid else 0
            # Parent still requires the policy's request. Scene verification
            # alone cannot mark a robot done or generate button motion.
            super().post_step()
    return PhysicsSupervisor
