"""TakingBalls PI0.5 direct joint execution using the existing no-IK supervisor."""
import argparse
from functools import partial
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
VLA = REPO/'source/isaaclab_tasks/isaaclab_tasks/manager_based/vla'
PI = VLA/'pi/pi05'
parser = argparse.ArgumentParser(add_help=False,allow_abbrev=False)
parser.add_argument('--controller',default='pi05')
parser.add_argument('--north_checkpoint',type=Path,required=True)
parser.add_argument('--south_checkpoint',type=Path,required=True)
options, remaining = parser.parse_known_args()
if options.controller != 'pi05':
    raise ValueError('This entry point requires PI0.5 direct joint actions')
# The shared runner's legacy selector is named groot. Replace its policy factory
# before any environment step and record PI0.5 as the actual motor source.
sys.argv[1:] = remaining+['--controller','groot']
sys.path.insert(0,str(VLA/'groot'))
sys.path.append(str(PI))
import taking_balls_groot as shared
from TakingBalls import dual_policy as legacy_policy

path = PI/'TakingBalls/dual_policy.py'
spec = importlib.util.spec_from_file_location('takingballs_pi05_motor_policy',path)
pi_policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pi_policy)
checkpoints = {a:str(getattr(options,f'{a}_checkpoint').resolve()) for a in ('north','south')}
legacy_policy.DualTakingBallsPolicy = partial(pi_policy.DualTakingBallsPi05Policy,checkpoints=checkpoints)


class Pi05Supervisor(shared.LearnedOnlySupervisor):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.log('pi05_motor_backend',checkpoints=checkpoints,runtime_ik=False)


def main():
    runner = shared.runner
    runner.Expert.act = shared.reject_expert_motion
    runner.JointLearnedSupervisor = Pi05Supervisor
    paths = [Path(__file__),Path(shared.__file__),Path(runner.__file__),path,
             shared.TASK/'learned_execution_contract.py',PI/'pi05_inference_client.py']
    contract = dict(runtime_ik=False,scripted_grasp=False,rgbd_motor_assistance=False,
        motor_source='pi05_direct_joint_and_gripper',teacher_demonstrations_allow_ik=True,
        learned_access_and_done=True,explicit_safety_and_memory_gates=True,visual_done_override=False,
        fully_differentiable_system=False,outside_shared_region_motion_allowed=True,
        checkpoints=checkpoints,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    try:
        if shared.verify_only:
            # Reuse only the concrete action-manager inspection; no policy or teacher action executes.
            code = shared.main()
            verified=json.loads((runner.args.output/'learned_execution_contract.json').read_text())
            contract.update(action_terms=verified['action_terms'],passed=verified['passed'],task_success_measured=False)
            return code
        return runner.main()
    finally:
        if runner.args.output.exists():
            (runner.args.output/'learned_execution_contract.json').write_text(json.dumps(contract,indent=2))
            result_path=runner.args.output/'result.json'
            if result_path.exists():
                result=json.loads(result_path.read_text())
                result.update(controller='pi05',policy_backend='pi05',learned_execution_contract=contract)
                result_path.write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    try:
        code=main()
    finally:
        shared.runner.app.close()
    raise SystemExit(code)
