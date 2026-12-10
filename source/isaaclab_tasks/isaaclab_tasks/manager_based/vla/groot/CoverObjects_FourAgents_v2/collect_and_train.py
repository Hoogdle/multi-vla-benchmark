"""Server-only success collection, audited conversion, then four GR00T and four PI0.5 runs."""

from mavla_paths import resolve_path as _mavla_path
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

from .paths import RUN_ROOT, SERVER_REPO, ISAAC_PYTHON, GROOT_PYTHON, artifact_path, configure_caches
from .task_contract import AGENTS, SHAPES, TRAINING_SHAPES, DEMONSTRATIONS_PER_SHAPE

PI_PYTHON = Path(_mavla_path('pi_python', ''))


def process_identity(pid):
    path = Path(f"/proc/{pid}/stat")
    return {"pid":pid,"start_ticks":path.read_text().rsplit(")",1)[1].split()[19]}


class SimulationStartupGuard:
    """Serialize GPU allocation, retaining unfinished worker identities on failure."""

    def __init__(self, path, timeout=600.):
        self.path, self.timeout, self.stream = Path(path), timeout, None

    @staticmethod
    def has_frames(path):
        try:
            return Path(path).stat().st_size > 0
        except FileNotFoundError:
            return False

    def acquire(self, stop_requested):
        self.stream = self.path.open("a+")
        deadline = time.monotonic()+self.timeout
        try:
            while True:
                if stop_requested():
                    self.close()
                    return False
                try:
                    fcntl.flock(self.stream, fcntl.LOCK_EX|fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Timed out waiting for simulation startup lock; no worker started")
                    time.sleep(1)
            self.stream.seek(0)
            content = self.stream.read()
            if content:
                previous = json.loads(content)
                try:
                    status = Path(f"/proc/{previous['pid']}/stat").read_text().rsplit(")",1)[1].split()
                    live = status[19] == previous["start_ticks"] and status[0] not in ("Z", "X")
                except FileNotFoundError:
                    live = False
                if live and not self.has_frames(previous["frames"]):
                    raise RuntimeError("Previous simulation worker is still initializing; "
                                       "startup remains blocked until it records frames or exits: "+str(previous))
            return True
        except BaseException:
            self.close()
            raise

    def record(self, identity, frames):
        self.stream.seek(0)
        self.stream.truncate()
        json.dump(dict(identity, frames=str(frames)), self.stream)
        self.stream.flush()
        os.fsync(self.stream.fileno())

    def wait_until_initialized(self, worker, frames, observe_stop):
        deadline = time.monotonic()+self.timeout
        while worker.poll() is None and not self.has_frames(frames):
            # STOP is graceful: an already started episode is allowed to finish.
            observe_stop()
            if time.monotonic() >= deadline:
                raise TimeoutError("Simulation initialization timed out; worker was left running and "
                                   "its identity remains in the GPU startup lock to prevent overlapping starts")
            time.sleep(1)

    def close(self):
        if self.stream is not None:
            # Explicit unlock also releases the lock inherited by the Isaac child.
            fcntl.flock(self.stream, fcntl.LOCK_UN)
            self.stream.close()
            self.stream = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name",required=True)
    parser.add_argument("--gpu",type=int,choices=(0,4),default=0)
    parser.add_argument("--min-sim-free-mib",type=int,default=6000,help="Wait for this much free memory before each camera simulation")
    parser.add_argument("--serialize-sim-startup",action="store_true",
                        help="Serialize GPU allocation until the first recorded frame, then run simulations in parallel")
    parser.add_argument("--sim-thread-count",type=int,choices=(8,16,24,32),default=8,
                        help="CPU tasking threads per Isaac worker; choose 32 for four-way collection on a 192-thread host")
    parser.add_argument("--training-gpu",type=int,choices=(0,4),default=4)
    parser.add_argument("--seed",type=int,default=104729)
    parser.add_argument("--explicit-seeds",nargs="+",type=int,
                        help="Deterministic per-attempt seed list for one-shape collection")
    parser.add_argument("--stable-feed",action="store_true")
    parser.add_argument("--north-arm-stiffness",type=float,choices=(400.,1000.,2000.),default=400.)
    parser.add_argument("--episode-seconds",type=float,choices=(420.,600.,900.),default=600.,
                        help="Per-attempt simulation horizon; native EE parking needs the 600 s profile")
    parser.add_argument("--triangle-right-shoulder-margin",action="store_true")
    parser.add_argument("--triangle-tracked-approach",action="store_true")
    parser.add_argument("--triangle-left-tool-roll",action="store_true")
    parser.add_argument("--triangle-carry-yaw-deg",type=float,default=0.,
                        help="Optional physical cargo yaw after the loaded wrist turn; zero preserves the original path")
    parser.add_argument("--triangle-yaw-bounded-transfer",action="store_true",
                        help="Use coupled joint bounds on the loaded left arm only after the cargo yaw completes")
    parser.add_argument("--triangle-lift-settling",type=int,choices=(60,200),default=60)
    parser.add_argument("--triangle-left-bounded-lift",action="store_true")
    parser.add_argument("--triangle-left-bounded-transfer",action="store_true")
    parser.add_argument("--triangle-left-transfer-wrist-margin",action="store_true")
    parser.add_argument("--triangle-transfer-settling",type=int,choices=(60,120),default=60)
    parser.add_argument("--triangle-transfer-rotation-limit",type=float,choices=(.18,.30),default=.18)
    parser.add_argument("--triangle-early-left-wrist-turn",action="store_true")
    parser.add_argument("--triangle-early-turn-rotation-limit",type=float,choices=(.12,.18),default=.12)
    parser.add_argument("--triangle-left-carry-pitch",type=float,choices=(-35.,-30.,-25.,-20.,-10.,0.),default=-20.)
    parser.add_argument("--triangle-left-source-pitch",type=float,choices=(0.,30.,45.,60.),default=0.)
    parser.add_argument("--triangle-right-source-pitch",type=float,choices=(0.,30.,45.,60.),default=0.)
    parser.add_argument("--triangle-vertex-prism-contact",action="store_true")
    parser.add_argument("--triangle-release-bottom-z",type=float,choices=(.90,1.04),default=.90)
    parser.add_argument("--triangle-cover-reachability",action="store_true")
    parser.add_argument("--triangle-align-object-to-cover",action="store_true")
    parser.add_argument("--triangle-cover-grasp-height",type=float,choices=(.20,.27),default=.27)
    parser.add_argument("--triangle-cover-left-pitch-change",type=float,choices=(0.,-25.,-35.,-45.),default=0.)
    parser.add_argument("--triangle-cover-right-source-pitch",type=float,choices=(25.,45.,60.,75.),default=25.)
    parser.add_argument("--rectangle-source-align-regrasp",action="store_true",
                        help="Use supported rectangle alignment and regrasp with the 600 s teacher profile")
    parser.add_argument("--rectangle-corner-grasp",action="store_true")
    parser.add_argument("--rectangle-cover-wall-grasp",action="store_true")
    parser.add_argument("--cover-wall-top-depth",type=float,choices=(.015,.025),default=.025)
    parser.add_argument("--cylinder-left-wrist-margin",action="store_true")
    parser.add_argument("--cylinder-right-shoulder-margin",action="store_true")
    parser.add_argument("--cylinder-pose-feedback",action="store_true")
    parser.add_argument("--cylinder-right-carry-pitch",type=float,choices=(0.,15.,30.),default=0.)
    parser.add_argument("--cylinder-cover-left-reachability",action="store_true")
    parser.add_argument("--max-attempts-per-shape",type=int,default=100)
    parser.add_argument("--collect-only",action="store_true",help="Collect a subset for later audited aggregation; never convert or train")
    parser.add_argument("--native-ee-control", action="store_true",
                        help="Required: execute and record the learned runtime's 6D relative EE command")
    parser.add_argument("--shapes",nargs="+",choices=TRAINING_SHAPES,default=list(TRAINING_SHAPES))
    parser.add_argument("--successes-per-shape",type=int,default=DEMONSTRATIONS_PER_SHAPE)
    parser.add_argument("--episode-id-offset",type=int,default=1000000)
    parser.add_argument("--groot-epochs",type=int,default=10)
    parser.add_argument("--pi-steps",type=int,default=24000)
    parser.add_argument("--qwen-endpoint",default="http://127.0.0.1:18930/v1/chat/completions")
    parser.add_argument("--qwen-model",default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--qwen-handoff-endpoint")
    parser.add_argument("--qwen-handoff-model",default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--qwen-inspection-crops",action="store_true")
    parser.add_argument("--qwen-object-references",help="Fixed historical object-outline manifest; disabled by default")
    parser.add_argument("--qwen-object-references-sha256",help="Required immutable manifest SHA256")
    parser.add_argument("--qwen-object-endpoint")
    parser.add_argument("--qwen-object-model",default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--qwen-object-closeup",action="store_true")
    parser.add_argument("--qwen-object-view",choices=("supply","front"),default="supply")
    parser.add_argument("--qwen-cover-closeup",action="store_true")
    parser.add_argument("--qwen-cover-view",choices=("supply","front"),default="supply")
    parser.add_argument("--qwen-final-endpoint")
    parser.add_argument("--qwen-final-model",default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--qwen-final-reference")
    parser.add_argument("--qwen-assembly-closeup",action="store_true")
    args = parser.parse_args()
    if not args.native_ee_control:
        parser.error("Collection requires --native-ee-control; legacy joint recordings are not trainable")
    if args.min_sim_free_mib <= 0:
        parser.error("The simulation memory threshold must be positive")
    if len(set(args.shapes)) != len(args.shapes):
        parser.error("Do not repeat a shape")
    if args.explicit_seeds is not None:
        if len(args.shapes) != 1:
            parser.error("Explicit seeds require exactly one collection shape")
        if (len(args.explicit_seeds) != args.max_attempts_per_shape
                or len(set(args.explicit_seeds)) != len(args.explicit_seeds)
                or any(seed < 0 for seed in args.explicit_seeds)):
            parser.error("Explicit seeds must be unique, nonnegative, and match the attempt budget")
    if args.qwen_object_view == "front" and not args.qwen_object_closeup:
        parser.error("A front object view requires --qwen-object-closeup")
    if (args.triangle_tracked_approach or args.triangle_lift_settling!=60 or args.triangle_left_source_pitch or args.triangle_right_source_pitch
            or args.triangle_vertex_prism_contact
            or args.triangle_release_bottom_z!=.90 or args.triangle_cover_reachability
            or args.triangle_align_object_to_cover or args.triangle_cover_grasp_height!=.27
            or args.triangle_cover_left_pitch_change or args.triangle_cover_right_source_pitch!=25.) and "triangle" not in args.shapes:
        parser.error("Triangle teacher options require triangle in --shapes")
    if args.triangle_lift_settling!=60 and not (args.triangle_left_source_pitch or args.triangle_right_source_pitch):
        parser.error("Additional lift settling requires a pitched triangle source grasp")
    if args.triangle_left_bounded_lift and ("triangle" not in args.shapes or not args.triangle_left_source_pitch):
        parser.error("Bounded left lift requires a pitched left triangle source grasp")
    if args.triangle_early_left_wrist_turn and ("triangle" not in args.shapes
            or args.triangle_left_source_pitch!=30. or args.triangle_left_bounded_lift):
        parser.error("Early wrist turn requires a 30 degree left triangle source grasp and original joint solver")
    if args.triangle_early_turn_rotation_limit!=.12 and not args.triangle_early_left_wrist_turn:
        parser.error("Additional rotation compensation requires the early left wrist turn")
    if args.triangle_left_bounded_transfer and not args.triangle_early_left_wrist_turn:
        parser.error("Bounded transfer requires the early wrist turn; source lift solver stays unchanged")
    if args.triangle_left_transfer_wrist_margin and not args.triangle_left_bounded_transfer:
        parser.error("Transfer wrist margin requires the bounded post-lift trial")
    if args.triangle_transfer_settling!=60 and not args.triangle_left_bounded_transfer:
        parser.error("Additional transfer settling requires the bounded post-lift trial")
    if args.triangle_transfer_rotation_limit!=.18 and not args.triangle_left_bounded_transfer:
        parser.error("Additional transfer rotation budget requires the bounded post-lift trial")
    if args.triangle_left_carry_pitch!=-20. and "triangle" not in args.shapes:
        parser.error("Left carry pitch requires triangle in --shapes")
    if not -45. <= args.triangle_carry_yaw_deg <= 45.:
        parser.error("Triangle carry yaw must be finite and within [-45, 45] degrees")
    if args.triangle_carry_yaw_deg and "triangle" not in args.shapes:
        parser.error("Triangle carry yaw requires triangle in --shapes")
    if args.triangle_yaw_bounded_transfer and not args.triangle_carry_yaw_deg:
        parser.error("Post-yaw bounded transfer requires a nonzero triangle carry yaw")
    if args.triangle_left_carry_pitch < -20. and not args.triangle_early_left_wrist_turn:
        parser.error("Additional left carry pitch requires the early left wrist turn")
    if args.triangle_align_object_to_cover and args.triangle_release_bottom_z!=1.04:
        parser.error("Triangle object alignment requires the 1.04 m release pose")
    if args.triangle_vertex_prism_contact and not args.triangle_left_source_pitch:
        parser.error("Triangle prism contact requires a pitched left source grasp")
    if (args.triangle_cover_grasp_height!=.27 or args.triangle_cover_left_pitch_change
            or args.triangle_cover_right_source_pitch!=25.) and not args.triangle_cover_reachability:
        parser.error("Triangle cover height and pitch changes require --triangle-cover-reachability")
    if (args.rectangle_source_align_regrasp or args.rectangle_corner_grasp
            or args.rectangle_cover_wall_grasp) and "rectangle" not in args.shapes:
        parser.error("Rectangle teacher options require rectangle in --shapes")
    if args.rectangle_corner_grasp and args.rectangle_source_align_regrasp:
        parser.error("Choose corner grasp or supported face regrasp")
    if args.cover_wall_top_depth!=.025 and not args.rectangle_cover_wall_grasp:
        parser.error("Shallow cover depth requires rectangle cover wall grasp")
    if args.cylinder_right_carry_pitch and not args.cylinder_pose_feedback:
        parser.error("Cylinder wrist pitch requires --cylinder-pose-feedback")
    if (args.cylinder_left_wrist_margin or args.cylinder_right_shoulder_margin or args.cylinder_pose_feedback
            or args.cylinder_right_carry_pitch or args.cylinder_cover_left_reachability) and "cylinder" not in args.shapes:
        parser.error("Cylinder teacher options require cylinder in --shapes")
    if not 1 <= args.successes_per_shape <= DEMONSTRATIONS_PER_SHAPE or args.episode_id_offset < 0:
        parser.error(f"Use 1..{DEMONSTRATIONS_PER_SHAPE} successes per shape and a nonnegative episode ID offset")
    if not args.collect_only and (set(args.shapes)!=set(TRAINING_SHAPES) or args.successes_per_shape!=DEMONSTRATIONS_PER_SHAPE):
        parser.error(
            f"Training requires rectangle{DEMONSTRATIONS_PER_SHAPE} and "
            f"cylinder{DEMONSTRATIONS_PER_SHAPE}; subsets require --collect-only"
        )
    if args.qwen_inspection_crops and not args.qwen_handoff_endpoint:
        parser.error("Cropped inspection requires --qwen-handoff-endpoint")
    if args.qwen_object_endpoint and not args.qwen_inspection_crops:
        parser.error("The object-outline endpoint requires --qwen-inspection-crops")
    if bool(args.qwen_object_references) != bool(args.qwen_object_references_sha256):
        parser.error("Object references require both manifest path and pinned SHA256")
    if args.qwen_object_references and not (args.qwen_inspection_crops and args.qwen_handoff_endpoint
                                           and args.qwen_object_endpoint):
        parser.error("Object references require cropped inspection, handoff and object endpoints")
    if (args.qwen_object_closeup or args.qwen_cover_closeup) and not args.qwen_inspection_crops:
        parser.error("Closeup requires --qwen-inspection-crops")
    if args.qwen_cover_view=="front" and not args.qwen_cover_closeup:
        parser.error("Front cover view requires --qwen-cover-closeup")
    if bool(args.qwen_final_endpoint) != bool(args.qwen_final_reference):
        parser.error("Final Qwen endpoint and reference require each other")
    if args.qwen_final_endpoint and not args.qwen_handoff_endpoint:
        parser.error("Final visual reasoning requires the handoff endpoint")
    if args.qwen_assembly_closeup and not args.qwen_final_endpoint:
        parser.error("Assembly closeup requires final Qwen inspection")
    configure_caches()
    if args.qwen_final_reference:
        reference = artifact_path(args.qwen_final_reference)
        if not (reference/"episode.json").is_file():
            raise FileNotFoundError("Final Qwen reference must be an existing complete server raw episode")
    if not args.run_name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.run_name):
        raise ValueError("Run name must be a simple identifier")
    if args.max_attempts_per_shape < args.successes_per_shape:
        raise ValueError("Attempt budget cannot be less than the success target")
    logs = artifact_path(RUN_ROOT/"logs"/args.run_name)
    raw = artifact_path(RUN_ROOT/"datasets/raw"/args.run_name)
    evaluation = artifact_path(RUN_ROOT/"evaluations"/args.run_name)
    dataset = artifact_path(RUN_ROOT/"datasets/lerobot"/args.run_name)
    checkpoints = artifact_path(RUN_ROOT/"checkpoints"/args.run_name)
    if any(path.exists() for path in (logs,raw,evaluation,dataset,checkpoints)):
        raise FileExistsError("This pipeline requires a fresh run name; existing run files are preserved")
    health = args.qwen_endpoint.removesuffix("/v1/chat/completions")+"/health"
    # The shared vision endpoint queues health requests behind inference.
    with urllib.request.urlopen(health,timeout=60) as response:
        qwen = json.load(response)
    if qwen.get("task") != "CoverObjects_FourAgents_v2":
        raise ValueError("The Qwen endpoint is not the CoverObjects service")
    handoff_qwen = None
    if args.qwen_handoff_endpoint:
        health = args.qwen_handoff_endpoint.removesuffix("/v1/chat/completions")+"/health"
        with urllib.request.urlopen(health,timeout=60) as response:
            handoff_qwen = json.load(response)
        if handoff_qwen.get("task")!="CoverObjects_FourAgents_v2":
            raise ValueError("The handoff Qwen endpoint is not the CoverObjects service")
    object_qwen = None
    if args.qwen_object_endpoint:
        health = args.qwen_object_endpoint.removesuffix("/v1/chat/completions")+"/health"
        with urllib.request.urlopen(health,timeout=60) as response:
            object_qwen = json.load(response)
        if object_qwen.get("task")!="CoverObjects_FourAgents_v2":
            raise ValueError("The object Qwen endpoint is not the CoverObjects service")
    final_qwen = None
    if args.qwen_final_endpoint:
        health = args.qwen_final_endpoint.removesuffix("/v1/chat/completions")+"/health"
        with urllib.request.urlopen(health,timeout=60) as response:
            final_qwen = json.load(response)
        if final_qwen.get("task")!="CoverObjects_FourAgents_v2":
            raise ValueError("The final Qwen endpoint is not the CoverObjects service")
    logs.mkdir(parents=True)
    lock = (logs/"pipeline.lock").open("x")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    raw.mkdir(parents=True)
    evaluation.mkdir(parents=True)
    state = {"owner":process_identity(os.getpid()),"phase":"collecting","accepted":[],
             "failed_attempts":[],"qwen":qwen,"handoff_qwen":handoff_qwen,"object_qwen":object_qwen,"final_qwen":final_qwen,
             "configuration":vars(args),"completed":False}
    def save():
        temporary = logs/"progress.tmp"
        temporary.write_text(json.dumps(state,indent=2))
        temporary.replace(logs/"progress.json")
    def stop_requested():
        if not (logs/"STOP").exists():
            return False
        state.update(phase="collection_stopped",completed=False,training_started=False,
                     stop_reason="Operator STOP marker; the previous episode was allowed to finish")
        save()
        return True
    def wait_for_sim_memory():
        while True:
            if stop_requested():
                return False
            info = subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free",
                                            "--format=csv,noheader,nounits"],text=True)
            free = {int(row.split(",")[0]):int(row.split(",")[1]) for row in info.splitlines()}
            state["simulation_gpu_free_mib"] = free[args.gpu]
            if free[args.gpu] >= args.min_sim_free_mib:
                state["phase"] = "collecting"
                save()
                return True
            state["phase"] = "waiting_for_simulation_gpu"
            save()
            time.sleep(30)
    save()
    groot = SERVER_REPO/"source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/groot"
    pi = SERVER_REPO/"source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/pi/pi05"
    def run(command,name,*,package_root=groot,gpu=None,check=True,startup_frames=None):
        env = dict(os.environ,PYTHONPATH=str(package_root),PYTHONDONTWRITEBYTECODE="1",
                   XLA_PYTHON_CLIENT_PREALLOCATE="false")
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        guard = None
        try:
            if args.serialize_sim_startup and startup_frames is not None:
                guard = SimulationStartupGuard(artifact_path(RUN_ROOT/"logs"/f"simulation_gpu_{gpu}_startup.lock"))
                state["phase"] = "waiting_for_simulation_startup"
                save()
                if not guard.acquire(stop_requested) or not wait_for_sim_memory():
                    return None
            with (logs/f"{name}.log").open("x") as stream:
                worker = subprocess.Popen(list(map(str,command)),cwd=SERVER_REPO,env=env,
                                          stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                                          **({"pass_fds":(guard.stream.fileno(),)} if guard else {}))
                identity = process_identity(worker.pid)
                if guard:
                    # Inherited flock prevents a restart even if this parent dies
                    # between Popen and recording the child's process identity.
                    guard.record(identity,startup_frames)
                state["worker"] = identity|{"command":list(map(str,command)),"log":str(logs/f"{name}.log")}
                save()
                if guard:
                    def observe_stop():
                        if (logs/"STOP").exists() and not state.get("stop_after_current_episode"):
                            state["stop_after_current_episode"] = True
                            save()
                    guard.wait_until_initialized(worker,startup_frames,observe_stop)
                    guard.close()
        finally:
            if guard:
                guard.close()
        if worker is not None:
            code = worker.wait()
            state["worker"] = None
            state["last_exit_code"] = code
            save()
            if check and code:
                raise RuntimeError(f"{name} failed with exit code {code}; see its server log")
            return code
    try:
        for shape in args.shapes:
            shape_index = SHAPES.index(shape)
            count = 0
            for attempt in range(args.max_attempts_per_shape):
                if not wait_for_sim_memory():
                    return
                name = f"{shape}_{attempt:04d}"
                seed = (args.explicit_seeds[attempt] if args.explicit_seeds is not None
                        else args.seed+shape_index*1000003+attempt*1049)
                source,report = raw/name,evaluation/name
                state.update(current_shape=shape,current_attempt=attempt,current_seed=seed)
                save()
                code = run([ISAAC_PYTHON,SERVER_REPO/"scripts/environments/state_machine/cover_objects_teacher.py",
                    "--headless","--device","cpu","--enable_cameras","--mode","full","--shape",shape,"--seed",seed,
                    "--episode-id",args.episode_id_offset+shape_index*100000+attempt,"--output",report,"--raw-output",source,
                    "--native-ee-control",
                    f"--kit_args=--/plugins/carb.tasking.plugin/threadCount={args.sim_thread_count}",
                    "--qwen-endpoint",args.qwen_endpoint,"--qwen-model",args.qwen_model,
                    "--north-arm-stiffness",args.north_arm_stiffness,
                    "--episode-seconds",args.episode_seconds,
                    *(["--triangle-right-shoulder-margin"] if args.triangle_right_shoulder_margin else []),
                    *(["--triangle-tracked-approach"] if shape=="triangle" and args.triangle_tracked_approach else []),
                    *(["--triangle-left-tool-roll"] if shape=="triangle" and args.triangle_left_tool_roll else []),
                    *(["--triangle-carry-yaw-deg",args.triangle_carry_yaw_deg]
                      if shape=="triangle" and args.triangle_carry_yaw_deg else []),
                    *(["--triangle-yaw-bounded-transfer"]
                      if shape=="triangle" and args.triangle_yaw_bounded_transfer else []),
                    *(["--triangle-lift-settling",args.triangle_lift_settling]
                      if shape=="triangle" and args.triangle_lift_settling!=60 else []),
                    *(["--triangle-left-bounded-lift"]
                      if shape=="triangle" and args.triangle_left_bounded_lift else []),
                    *(["--triangle-left-bounded-transfer"]
                      if shape=="triangle" and args.triangle_left_bounded_transfer else []),
                    *(["--triangle-left-transfer-wrist-margin"]
                      if shape=="triangle" and args.triangle_left_transfer_wrist_margin else []),
                    *(["--triangle-transfer-settling",args.triangle_transfer_settling]
                      if shape=="triangle" and args.triangle_transfer_settling!=60 else []),
                    *(["--triangle-transfer-rotation-limit",args.triangle_transfer_rotation_limit]
                      if shape=="triangle" and args.triangle_transfer_rotation_limit!=.18 else []),
                    *(["--triangle-early-left-wrist-turn"]
                      if shape=="triangle" and args.triangle_early_left_wrist_turn else []),
                    *(["--triangle-early-turn-rotation-limit",args.triangle_early_turn_rotation_limit]
                      if shape=="triangle" and args.triangle_early_turn_rotation_limit!=.12 else []),
                    *(["--triangle-left-carry-pitch",args.triangle_left_carry_pitch]
                      if shape=="triangle" and args.triangle_left_carry_pitch!=-20. else []),
                    *(["--triangle-left-source-pitch",args.triangle_left_source_pitch]
                      if shape=="triangle" and args.triangle_left_source_pitch else []),
                    *(["--triangle-right-source-pitch",args.triangle_right_source_pitch]
                      if shape=="triangle" and args.triangle_right_source_pitch else []),
                    *(["--triangle-vertex-prism-contact"] if shape=="triangle" and args.triangle_vertex_prism_contact else []),
                    *(["--triangle-release-bottom-z",args.triangle_release_bottom_z]
                      if shape=="triangle" and args.triangle_release_bottom_z!=.90 else []),
                    *(["--triangle-cover-reachability"] if shape=="triangle" and args.triangle_cover_reachability else []),
                    *(["--triangle-align-object-to-cover","--episode-seconds","600"]
                      if shape=="triangle" and args.triangle_align_object_to_cover else []),
                    *(["--triangle-cover-grasp-height",args.triangle_cover_grasp_height]
                      if shape=="triangle" and args.triangle_cover_grasp_height!=.27 else []),
                    *(["--triangle-cover-left-pitch-change",args.triangle_cover_left_pitch_change]
                      if shape=="triangle" and args.triangle_cover_left_pitch_change else []),
                    *(["--triangle-cover-right-source-pitch",args.triangle_cover_right_source_pitch]
                      if shape=="triangle" and args.triangle_cover_right_source_pitch!=25. else []),
                    *(["--rectangle-source-align-regrasp","--rectangle-face-grasp",
                       "--rectangle-face-pose-feedback","--rectangle-grasp-force","15",
                       "--rectangle-left-base-margin","--rectangle-grasp-height",".20",
                       "--rectangle-right-source-pitch","60","--rectangle-carry-roll","-45",
                       "--rectangle-carry-align","30","--episode-seconds","600"]
                      if shape=="rectangle" and args.rectangle_source_align_regrasp else []),
                    *(["--rectangle-corner-grasp"] if shape=="rectangle" and args.rectangle_corner_grasp else []),
                    *(["--rectangle-cover-wall-grasp"] if shape=="rectangle" and args.rectangle_cover_wall_grasp else []),
                    *(["--cover-wall-top-depth",args.cover_wall_top_depth]
                      if shape=="rectangle" and args.rectangle_cover_wall_grasp else []),
                    *(["--episode-seconds","600"] if shape=="rectangle" and
                      (args.rectangle_corner_grasp or args.rectangle_cover_wall_grasp) else []),
                    *(["--cylinder-left-wrist-margin"] if shape=="cylinder" and args.cylinder_left_wrist_margin else []),
                    *(["--cylinder-right-shoulder-margin"] if shape=="cylinder" and args.cylinder_right_shoulder_margin else []),
                    *(["--cylinder-pose-feedback"] if shape=="cylinder" and args.cylinder_pose_feedback else []),
                    *(["--cylinder-right-carry-pitch",args.cylinder_right_carry_pitch]
                      if shape=="cylinder" and args.cylinder_right_carry_pitch else []),
                    *(["--cylinder-cover-left-reachability"]
                      if shape=="cylinder" and args.cylinder_cover_left_reachability else []),
                    *(["--qwen-handoff-endpoint",args.qwen_handoff_endpoint,"--qwen-handoff-model",args.qwen_handoff_model]
                      if args.qwen_handoff_endpoint else []),
                    *(["--qwen-inspection-crops"] if args.qwen_inspection_crops else []),
                    *(["--qwen-object-references",args.qwen_object_references,
                       "--qwen-object-references-sha256",args.qwen_object_references_sha256]
                      if args.qwen_object_references else []),
                    *(["--qwen-object-closeup"] if args.qwen_object_closeup else []),
                    *(["--qwen-object-view",args.qwen_object_view] if args.qwen_object_closeup else []),
                    *(["--qwen-cover-closeup"] if args.qwen_cover_closeup else []),
                    *(["--qwen-cover-view",args.qwen_cover_view] if args.qwen_cover_closeup else []),
                    *(["--qwen-object-endpoint",args.qwen_object_endpoint,"--qwen-object-model",args.qwen_object_model]
                      if args.qwen_object_endpoint else []),
                    *(["--qwen-final-endpoint",args.qwen_final_endpoint,"--qwen-final-model",args.qwen_final_model,
                       "--qwen-final-reference",args.qwen_final_reference] if args.qwen_final_endpoint else []),
                    *(["--qwen-assembly-closeup"] if args.qwen_assembly_closeup else []),
                    *(["--stable-feed"] if args.stable_feed else [])],name,gpu=args.gpu,check=False,
                    startup_frames=source/"frames.jsonl")
                if code is None:
                    return
                result = json.loads((report/"result.json").read_text()) if (report/"result.json").exists() else {}
                meta = json.loads((source/"episode.json").read_text()) if (source/"episode.json").exists() else {}
                candidate_success = (code==0 and result.get("success") is True and meta.get("success") is True
                                     and meta.get("dispatch_verified") is True
                                     and meta.get("action_representation") == "relative_ee_cartesian_axis_angle_10hz"
                                     and meta.get("action_label_source") == "executed_relative_ee_command")
                if candidate_success:
                    from .audit_raw_episode import audit_episode
                    try:
                        audit = audit_episode(source)
                    except Exception as error:
                        candidate_success = False
                        result["failure"] = f"Raw success audit failed: {error}"
                        audit = dict(passed=False,error=str(error),source=str(source))
                    (report/"raw_episode_audit.json").write_text(json.dumps(audit,indent=2))
                if candidate_success:
                    state["accepted"].append({"shape":shape,"source":str(source),"seed":seed,"source_sha256":meta["source_sha256"]})
                    count += 1
                else:
                    state["failed_attempts"].append({"shape":shape,"source":str(source),"seed":seed,
                                                     "failure":result.get("failure",f"exit {code}")})
                state["shape_counts"] = dict(Counter(row["shape"] for row in state["accepted"]))
                save()
                print(json.dumps({"phase":"collecting","shape_counts":state["shape_counts"],"failed":len(state["failed_attempts"])}),flush=True)
                if count==args.successes_per_shape:
                    break
            if count != args.successes_per_shape:
                raise RuntimeError(f"Only {count}/{args.successes_per_shape} verified {shape} episodes; no training was started")
        if stop_requested():
            return
        if args.collect_only:
            state.update(phase="complete",collection_complete=True,completed=True,
                         training_started=False,required_training_episodes=40)
            save()
            print(json.dumps({"phase":"collection_complete","shape_counts":state["shape_counts"],
                              "training_started":False,"required_training_episodes":40}),flush=True)
            return
        state["phase"] = "converting"
        save()
        run([PI_PYTHON,"-m","CoverObjects_FourAgents_v2.convert_dataset","--output",dataset,
             "--episodes",*[row["source"] for row in state["accepted"]]],"convert")
        state["phase"] = "preparing_pi"
        save()
        for agent in AGENTS:
            run([PI_PYTHON,"-m","CoverObjects_FourAgents_v2.prepare","--dataset",dataset,
                 "--output",checkpoints/"pi05","--agent",agent],f"prepare_{agent}",package_root=pi)
        def wait_for_memory():
            state["phase"] = "waiting_for_training_gpu"
            while True:
                info = subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free","--format=csv,noheader,nounits"],text=True)
                free = {int(row.split(",")[0]):int(row.split(",")[1]) for row in info.splitlines()}
                state["training_gpu_free_mib"] = free[args.training_gpu]
                save()
                if free[args.training_gpu] >= 85000:
                    return
                time.sleep(30)  # background pipeline; never terminate another job to obtain memory
        wait_for_memory()
        state["phase"] = "training_groot"
        save()
        run([GROOT_PYTHON,"-m","CoverObjects_FourAgents_v2.train","--dataset",dataset,
             "--output",checkpoints/"groot","--gpu",args.training_gpu,"--epochs",args.groot_epochs],"train_groot",gpu=args.training_gpu)
        for agent in AGENTS:
            wait_for_memory()
            state.update(phase="training_pi",training_agent=agent)
            save()
            run([PI_PYTHON,"-m","CoverObjects_FourAgents_v2.train","--dataset",dataset,
                 "--output",checkpoints/"pi05","--agent",agent,"--gpu",args.training_gpu,"--steps",args.pi_steps],
                f"train_pi_{agent}",package_root=pi,gpu=args.training_gpu)
        state.update(phase="complete",completed=True,dataset=str(dataset),checkpoints=str(checkpoints))
        save()
    except Exception as error:
        state.update(phase="failed",error=str(error),completed=False)
        save()
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
