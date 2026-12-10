"""Run PI0.5 through the standard relative EE axis-angle TakingBalls controller."""
import argparse,hashlib,json,sys,time
from pathlib import Path

p=argparse.ArgumentParser(add_help=False,allow_abbrev=False);p.add_argument("--north_checkpoint",type=Path,required=True);p.add_argument("--south_checkpoint",type=Path,required=True)
p.add_argument("--evaluation_ready_file",type=Path);p.add_argument("--evaluation_start_gate",type=Path)
p.add_argument("--required_done_source",choices=("learned_pi05_binary_head","legacy_pi05_diffusion_action_channel"))
opt,remaining=p.parse_known_args();repo=Path(__file__).resolve().parents[3];vla=repo/"source/isaaclab_tasks/isaaclab_tasks/manager_based/vla"
sys.argv[1:]=remaining+["--controller","groot","--policy_representation","cartesian","--policy_backend_label","pi05"]
if opt.required_done_source is not None:sys.argv[1:]+=["--policy_done_source_label",opt.required_done_source]
sys.path[:0]=[str(vla/"groot"),str(vla/"pi/pi05")]
import TakingBalls.dual_policy as target
from TakingBallsCartesianRotvec.dual_policy import DualTakingBallsPi05RotvecPolicy
class PaperDualTakingBallsPi05RotvecPolicy(DualTakingBallsPi05RotvecPolicy):
    def select_action(self,*args,**kwargs):
        result=super().select_action(*args,**kwargs)
        raw_offset=self.offset-1
        self.last_vla_raw_proposal={a:self.chunk[a][raw_offset].copy() for a in ("north","south")}
        self.last_decoded_proposal={a:v.copy() for a,v in result.items()}
        return result
checkpoints={a:str(getattr(opt,f"{a}_checkpoint").resolve()) for a in ("north","south")}
if (opt.evaluation_ready_file is None)!=(opt.evaluation_start_gate is None):raise ValueError("Both evaluation gate paths are required")
def make_policy(north_port,south_port,**kwargs):
    expected_checkpoints=kwargs.pop("expected_checkpoints",None)
    if expected_checkpoints is not None and expected_checkpoints != checkpoints:
        raise ValueError(f"PI checkpoint contract mismatch: {expected_checkpoints} != {checkpoints}")
    policy=PaperDualTakingBallsPi05RotvecPolicy(north_port,south_port,checkpoints=checkpoints,
                                           required_done_source=opt.required_done_source,**kwargs)
    if opt.evaluation_ready_file is not None:
        opt.evaluation_ready_file.parent.mkdir(parents=True,exist_ok=True)
        opt.evaluation_ready_file.write_text("ready\n")
        deadline=time.monotonic()+300
        while not opt.evaluation_start_gate.is_file():
            if time.monotonic()>=deadline:raise TimeoutError("Timed out waiting for parallel evaluation start gate")
            time.sleep(.05)
    return policy
target.DualTakingBallsPolicy=make_policy
import taking_balls_paper_runtime as runner

if __name__=="__main__":
    try:runner.main()
    finally:runner.app.close()
