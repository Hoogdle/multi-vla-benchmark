"""TakingBalls: learned joint/gripper motor control, with no IK fallback.

RGB + own joints + shared memory + VLM language -> GR00T -> joint/gripper
targets. Access and done predictions are learned; the existing explicit safety
and physical verification gates remain. No visual-done or RGB-D helper is loaded.
"""
import hashlib
import json
from pathlib import Path
import sys

TASK = Path(__file__).resolve().parents[3] / 'source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/groot/TakingBalls'
sys.path.insert(0, str(TASK))
from learned_execution_contract import prepare_arguments, verify_action_terms, reject_expert_motion

arguments, verify_only = prepare_arguments(sys.argv[1:])
sys.argv[1:] = arguments
import taking_balls_ik as runner
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.envs.mdp.actions.binary_joint_actions import BinaryJointPositionAction


def verify_environment(env):
    return verify_action_terms(env.action_manager, JointPositionAction, BinaryJointPositionAction)


class LearnedOnlySupervisor(runner.JointLearnedSupervisor):
    def hold_for_peer(self, agent):
        # The shared-region gate still rejects inward motion without ownership.
        # Outside transport follows the learned commands, matching the teacher.
        return False

    def __init__(self, env, plan, output):
        terms = verify_environment(env)
        # Verification precedes connecting policy servers; never fall back to a teacher.
        super().__init__(env, plan, output)
        self.log('learned_only_motor_contract', action_terms=terms, runtime_ik=False,
                 grasp_assistance=False, done_publication='learned_with_physical_verification')


def main():
    runner.Expert.act = reject_expert_motion
    runner.JointLearnedSupervisor = LearnedOnlySupervisor
    contract = dict(runtime_ik=False, scripted_grasp=False, rgbd_motor_assistance=False,
                    motor_source='groot_direct_joint_and_gripper', teacher_demonstrations_allow_ik=True,
                    learned_access_and_done=True, explicit_safety_and_memory_gates=True,
                    visual_done_override=False, fully_differentiable_system=False,
                    outside_shared_region_motion_allowed=True,
                    source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in (Path(__file__), TASK/'learned_execution_contract.py', Path(runner.__file__))})
    if verify_only:
        # Initialize the real Isaac action manager without loading a model or executing a task.
        from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
        cfg = runner.TakingBallsCoordinatedEnvCfg()
        cfg.seed, cfg.coordinated_task, cfg.sim.device = runner.args.seed, True, runner.args.device
        for agent in runner.AGENTS:
            setattr(cfg.actions, f'{agent}_arm', JointPositionActionCfg(
                asset_name=f'robot_{agent}', joint_names=[f'panda_joint{i}' for i in range(1, 8)],
                preserve_order=True, scale=1., use_default_offset=False))
        env = runner.gym.make('TakingBalls-Hybrid-Factory-v0', cfg=cfg).unwrapped
        try:
            contract.update(action_terms=verify_environment(env), passed=True, task_success_measured=False)
            runner.args.output.mkdir(parents=True, exist_ok=False)
            (runner.args.output/'learned_execution_contract.json').write_text(json.dumps(contract, indent=2))
            print(json.dumps(contract), flush=True)
        finally:
            env.close()
        return 0
    try:
        return runner.main()
    finally:
        if runner.args.output.exists():
            (runner.args.output/'learned_execution_contract.json').write_text(json.dumps(contract, indent=2))
            path = runner.args.output/'result.json'
            if path.exists():
                result = json.loads(path.read_text())
                result['learned_execution_contract'] = contract
                path.write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    try:
        code = main()
    finally:
        runner.app.close()
    raise SystemExit(code)
