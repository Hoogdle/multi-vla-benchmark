"""Server-only physical CoverObjects teacher development and collection entrypoint."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
GROOT = ROOT / "source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/groot"
sys.path.insert(0, str(GROOT))
from CoverObjects_FourAgents_v2.paths import require_server, artifact_path
require_server()
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--shape", choices=("rectangle", "cylinder", "triangle"), default="rectangle")
parser.add_argument("--object-scale",type=float,choices=(1.,.95),default=1.,
                    help="Rectangle size comparison; scales object and grasp height, keeps cover and mass")
parser.add_argument("--seed", type=int, default=104729)
parser.add_argument("--stable-feed",action="store_true",help="Initialize cargo near the supply belt at matching feed velocity")
parser.add_argument("--north-arm-stiffness",type=float,choices=(400.,1000.,2000.),default=400.,help="Diagnostic north-arm PD stiffness")
parser.add_argument("--output", required=True)
parser.add_argument("--mode", choices=("object_probe", "object_transfer", "cover_probe", "cover_side_probe", "cover_pose_probe", "button_probe", "assembly_probe", "full"), default="object_probe")
parser.add_argument("--raw-output", help="Fresh server-only raw episode directory; requires --mode full")
parser.add_argument("--native-ee-control", action="store_true",
                    help="Execute and record the same 6D relative EE action used by the learned runtime")
parser.add_argument("--episode-id",type=int,default=0)
parser.add_argument("--rectangle-face-grasp",action="store_true",help="Diagnostic opposing face-normal grasp for rotated rectangular objects")
parser.add_argument("--rectangle-corner-grasp",action="store_true",help="Close both grippers around opposite vertical rectangle corners")
parser.add_argument("--cover-wall-carry-probe",action="store_true",help="Diagnostic wall pinch, loaded wrist turn and central cover carry; no dataset")
parser.add_argument("--triangle-wall-pregrasp-pitch",type=float,choices=(0.,60.),default=0.,
                    help="Diagnostic: set the triangular wall carry wrist posture before closing the grippers")
parser.add_argument("--triangle-wall-balanced-grasp",action="store_true",
                    help="Diagnostic: choose wall pinches through the measured cover mass center")
parser.add_argument("--rectangle-cover-wall-grasp",action="store_true",help="Pinch cover walls and release after partial insertion for gravity seating")
parser.add_argument("--cover-wall-top-depth",type=float,choices=(0.,.015,.025),default=.025,
                    help="Wall pinch TCP depth below the cover top; shallow rectangle candidate uses symmetric 60-degree wrists")
parser.add_argument("--rectangle-face-pose-feedback",action="store_true",help="Diagnostic measured cargo feedback for the opposing rectangle face grasp")
parser.add_argument("--rectangle-grasp-force",type=float,choices=(10.,15.,20.,30.),default=10.,help="Diagnostic normal force per hand for rectangle pose feedback")
parser.add_argument("--rectangle-left-base-margin",action="store_true",help="Reserve left joint1 travel during rectangle pose feedback")
parser.add_argument("--rectangle-carry-roll",type=float,choices=(0.,-30.,-45.,-60.),default=0.,help="Diagnostic rotation of both rectangle grasps about their inward contact normals")
parser.add_argument("--rectangle-carry-align",type=float,choices=(0.,15.,30.,45.),default=0.,help="Maximum physical cargo yaw toward a world-X grasp axis after lift")
parser.add_argument("--rectangle-grasp-height",type=float,choices=(.15,.20,.25),default=.25,help="Rectangle face-grasp TCP height above the object bottom")
parser.add_argument("--rectangle-right-source-pitch",type=float,choices=(0.,45.,60.),default=0.,help="Raise the right wrist during rectangle approach, with a conservative main-frame IK check")
parser.add_argument("--rectangle-source-alignment-probe",action="store_true",help="Physically rotate the supported rectangle to the nearest world-axis orientation; diagnostic only")
parser.add_argument("--rectangle-source-align-regrasp",action="store_true",help="Align the supported rectangle, release and regrasp its world-X faces before full transfer")
parser.add_argument("--rectangle-open-regrasp",action="store_true",help="Use separated open fingertips on opposite faces after supported alignment")
parser.add_argument("--cylinder-left-wrist-margin",action="store_true",help="Diagnostic positive left joint5 branch with lift wrist margin for cylinders")
parser.add_argument("--cylinder-right-shoulder-margin",action="store_true",help="Diagnostic redundant right shoulder correction during cylinder carry")
parser.add_argument("--cylinder-pose-feedback",action="store_true",help="Diagnostic measured cargo pose and fingertip force feedback during cylinder transport")
parser.add_argument("--cylinder-right-carry-pitch",type=float,choices=(0.,15.,30.),default=0.,help="Diagnostic right wrist contact-preserving pitch after cylinder lift")
parser.add_argument("--cylinder-cover-left-reachability",action="store_true",help="Search steeper left cover grasp angles with elbow travel reserved")
parser.add_argument("--triangle-right-carry-pitch",type=float,choices=(0.,10.,20.),default=0.,help="Diagnostic post-lift right wrist adjustment in degrees")
parser.add_argument("--triangle-right-carry-roll",type=float,choices=(0.,15.,30.,45.),default=0.,help="Diagnostic right wrist roll about its contact during triangle carry")
parser.add_argument("--triangle-left-carry-pitch",type=float,choices=(-35.,-30.,-25.,-20.,-10.,0.),default=-20.,help="Diagnostic final left carry pitch relative to the horizontal source grasp")
parser.add_argument("--triangle-release-bottom-z",type=float,choices=(.90,1.04),default=.90,help="Triangle bottom height at physical release; 1.04 m allows about 15 cm of gravity settling onto the belt")
parser.add_argument("--triangle-right-shoulder-margin",action="store_true",help="Diagnostic redundant right-shoulder correction during triangle carry")
parser.add_argument("--triangle-right-vertex-roll",action="store_true",help="Diagnostic opposite wrist roll when the right hand grips a triangle vertex")
parser.add_argument("--triangle-left-tool-roll",action="store_true",help="Swap the left triangle grasp fingers by 180 degrees and preserve the physical carry rotation")
parser.add_argument("--triangle-carry-yaw-deg",type=float,default=0.,help="Rotate the loaded triangle about world Z before central transport, using a measured grasp recalibration")
parser.add_argument("--triangle-yaw-bounded-transfer",action="store_true",help="Apply coupled joint bounds to the loaded left arm after the physical cargo yaw finishes")
parser.add_argument("--triangle-tracked-approach",action="store_true",help="Diagnostic cargo-relative Cartesian approach segments for the triangle grasp")
parser.add_argument("--triangle-lift-settling",type=int,choices=(60,200),default=60,
                    help="Pitched-source lift settling iterations; position and rotation tolerances stay unchanged")
parser.add_argument("--triangle-left-bounded-transfer",action="store_true",
                    help="Use joint-constrained left TCP solving only after the completed early-turn source lift")
parser.add_argument("--triangle-left-transfer-wrist-margin",action="store_true",
                    help="Add projected wrist margin only during bounded post-lift left triangle carry")
parser.add_argument("--triangle-transfer-settling",type=int,choices=(60,120),default=60,
                    help="Post-lift bounded triangle carry iterations; source lift and pose gates stay unchanged")
parser.add_argument("--triangle-transfer-rotation-limit",type=float,choices=(.18,.30),default=.18,
                    help="Optional 0.30 rad common rotation/integral budget only after the bounded trial's source lift")
parser.add_argument("--triangle-left-bounded-lift",action="store_true",
                    help="Solve left joint limits jointly with the TCP task during the pitched triangle source lift")
parser.add_argument("--triangle-early-left-wrist-turn",action="store_true",
                    help="For the 30 degree left source grasp, reorient after 139 of 250 lift waypoints, then finish the lift")
parser.add_argument("--triangle-early-turn-rotation-limit",type=float,choices=(.12,.18),default=.12,
                    help="Rotation correction and integral budget from the early wrist turn onward; pose gates unchanged")
parser.add_argument("--triangle-cover-reachability",action="store_true",help="Screen left triangle-cover grasp and approach against shoulder/wrist self contact")
parser.add_argument("--triangle-align-object-to-cover",action="store_true",help="Rotate the held triangle at its low central release pose to match the supplied cover")
parser.add_argument("--triangle-cover-grasp-height",type=float,choices=(.20,.27),default=.27)
parser.add_argument("--triangle-cover-left-pitch-change",type=float,choices=(0.,-25.,-35.,-45.),default=0.)
parser.add_argument("--triangle-cover-right-source-pitch",type=float,choices=(25.,45.,60.,75.),default=25.)
parser.add_argument("--triangle-left-source-pitch",type=float,choices=(0.,30.,45.,60.),default=0.,help="Diagnostic downward source grasp pitch when the left hand holds the triangle vertex")
parser.add_argument("--triangle-right-source-pitch",type=float,choices=(0.,30.,45.,60.),default=0.,help="Pitch the right vertex grasp above the supply frame, then restore the carry angle after lift")
parser.add_argument("--triangle-vertex-contact-pivot",action="store_true",help="Use a stable measured center of contact load for the pitched left wrist")
parser.add_argument("--triangle-vertex-prism-contact",action="store_true",help="Recompute closed fingertip contacts on the actual triangle prism during wrist rotation")
parser.add_argument("--episode-seconds",type=float,default=420.,help="Simulation time budget including assembly retreat and button dispatch")
parser.add_argument("--qwen-endpoint",default="http://127.0.0.1:18930/v1/chat/completions")
parser.add_argument("--qwen-model",default="Qwen/Qwen2.5-VL-3B-Instruct")
parser.add_argument("--qwen-handoff-endpoint",help="Optional decomposed Qwen visual handoff endpoint")
parser.add_argument("--qwen-handoff-model",default="Qwen/Qwen2.5-VL-7B-Instruct")
parser.add_argument("--qwen-inspection-crops",action="store_true",help="Use independent visual outline checks at the handoff Qwen endpoint")
parser.add_argument("--qwen-object-endpoint",help="Optional dedicated Qwen object-outline model")
parser.add_argument("--qwen-object-model",default="Qwen/Qwen3-VL-8B-Instruct")
parser.add_argument("--qwen-object-closeup",action="store_true",help="Add a fixed closeup camera for initial Qwen object inspection only")
parser.add_argument("--qwen-object-view",choices=("supply","front"),default="supply",help="Fixed viewpoint for the optional object inspection camera")
parser.add_argument("--qwen-cover-closeup",action="store_true",help="Add a fixed closeup camera for initial Qwen cover inspection only")
parser.add_argument("--qwen-cover-view",choices=("supply","front"),default="supply",help="Fixed viewpoint for the optional cover inspection camera")
parser.add_argument("--qwen-final-endpoint",help="Optional example-based final assembly Qwen endpoint")
parser.add_argument("--qwen-final-model",default="Qwen/Qwen3-VL-8B-Instruct")
parser.add_argument("--qwen-final-reference",help="Audited complete server raw episode used only as labeled visual references")
parser.add_argument("--qwen-object-references",help="Opt-in historical initial-object outline reference manifest")
parser.add_argument("--qwen-object-references-sha256",help="Explicit immutable SHA256 of the object reference manifest")
parser.add_argument("--qwen-assembly-closeup",action="store_true",help="Add fixed center-assembly camera and same-episode handoff history to final Qwen inspection")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.qwen_object_view == "front" and not args.qwen_object_closeup:
    parser.error("A front object view requires --qwen-object-closeup")
if args.rectangle_corner_grasp and (args.shape!="rectangle" or args.rectangle_face_grasp
        or args.mode not in ("object_probe","object_transfer","full")):
    parser.error("Corner grasp requires rectangle object probe/transfer/full without face grasp")
if args.cover_wall_carry_probe and (args.shape not in ("rectangle","triangle") or args.mode != "cover_probe"):
    parser.error("Wall carry diagnostic requires rectangle or triangle cover_probe")
if args.triangle_wall_pregrasp_pitch and (args.shape!="triangle" or args.mode!="cover_probe"):
    parser.error("Triangle wall pregrasp pitch requires triangle cover_probe")
if args.triangle_wall_balanced_grasp and not (args.shape=="triangle" and args.mode=="cover_probe"
        and args.triangle_wall_pregrasp_pitch==60. and args.cover_wall_top_depth==0.):
    parser.error("Balanced wall grasp requires the rim-level 60-degree triangle diagnostic")
if args.rectangle_cover_wall_grasp and (args.shape != "rectangle" or args.mode not in ("full","assembly_probe")):
    parser.error("Rectangle cover wall grasp requires full or assembly_probe")
if args.cover_wall_top_depth == 0. and not (args.shape=="triangle" and args.mode=="cover_probe"
        and args.triangle_wall_pregrasp_pitch==60.):
    parser.error("Rim-level wall grasp requires the 60-degree triangle pregrasp diagnostic")
if args.cover_wall_top_depth == .015 and (args.shape != "rectangle" or not (
        args.mode=="cover_probe" or args.rectangle_cover_wall_grasp)):
    parser.error("Shallow wall grasp requires a rectangle wall probe or wall assembly")
if args.object_scale != 1. and (args.shape != "rectangle" or args.mode not in ("object_probe","object_transfer","full")):
    parser.error("The 5 percent size comparison requires a rectangle object probe, transfer, or full run")
if not 0 < args.episode_seconds <= 1800:
    parser.error("Episode duration must be in (0, 1800] seconds")
if args.rectangle_face_pose_feedback and (args.shape != "rectangle" or not args.rectangle_face_grasp):
    parser.error("Rectangle pose feedback requires rectangle shape and --rectangle-face-grasp")
if args.rectangle_grasp_force!=10. and not args.rectangle_face_pose_feedback:
    parser.error("Rectangle grasp force requires --rectangle-face-pose-feedback")
if args.rectangle_left_base_margin and not args.rectangle_face_pose_feedback:
    parser.error("Rectangle base margin requires --rectangle-face-pose-feedback")
if (args.rectangle_carry_roll or args.rectangle_carry_align) and not args.rectangle_face_pose_feedback:
    parser.error("Rectangle carry orientation requires --rectangle-face-pose-feedback")
if args.rectangle_grasp_height != .25 and (args.shape != "rectangle" or not args.rectangle_face_grasp):
    parser.error("Rectangle grasp height requires rectangle shape and --rectangle-face-grasp")
if args.rectangle_right_source_pitch and not args.rectangle_face_pose_feedback:
    parser.error("Rectangle source pitch requires --rectangle-face-pose-feedback")
if args.rectangle_source_alignment_probe and (not args.rectangle_face_pose_feedback or args.mode != "object_probe"):
    parser.error("Source alignment probe requires rectangle face pose feedback and --mode object_probe")
if args.rectangle_source_align_regrasp and (not args.rectangle_face_pose_feedback or args.mode not in ("full","object_transfer")):
    parser.error("Source alignment and regrasp require rectangle face pose feedback and full/transfer mode")
if args.rectangle_open_regrasp and not args.rectangle_source_align_regrasp:
    parser.error("Open regrasp requires supported rectangle alignment and regrasp")
if args.cylinder_right_carry_pitch and (args.shape != "cylinder" or not args.cylinder_pose_feedback):
    parser.error("Cylinder wrist pitch requires cylinder shape and --cylinder-pose-feedback")
if args.cylinder_cover_left_reachability and args.shape != "cylinder":
    parser.error("Cylinder cover reachability requires cylinder shape")
if args.triangle_tracked_approach and args.shape != "triangle":
    parser.error("Triangle tracked approach requires triangle shape")
if args.triangle_lift_settling!=60 and (args.shape!="triangle" or not (
        args.triangle_left_source_pitch or args.triangle_right_source_pitch)):
    parser.error("Additional lift settling requires a pitched triangle source grasp")
if args.triangle_left_bounded_lift and (args.shape!="triangle" or not args.triangle_left_source_pitch):
    parser.error("Bounded left lift requires a pitched left triangle source grasp")
if args.triangle_early_left_wrist_turn and (args.shape!="triangle" or args.triangle_left_source_pitch!=30.
        or args.triangle_left_bounded_lift or args.mode not in ("full","object_transfer")):
    parser.error("Early wrist turn requires a 30 degree left triangle source grasp, original joint solver and full/transfer mode")
if args.triangle_early_turn_rotation_limit!=.12 and not args.triangle_early_left_wrist_turn:
    parser.error("Additional rotation compensation requires the early left wrist turn")
if args.triangle_left_bounded_transfer and not args.triangle_early_left_wrist_turn:
    parser.error("Bounded transfer requires the early wrist turn and unchanged source lift solver")
if args.triangle_left_transfer_wrist_margin and not args.triangle_left_bounded_transfer:
    parser.error("Transfer wrist margin requires the bounded post-lift trial")
if args.triangle_transfer_settling!=60 and not args.triangle_left_bounded_transfer:
    parser.error("Additional transfer settling requires the bounded post-lift trial")
if args.triangle_transfer_rotation_limit!=.18 and not args.triangle_left_bounded_transfer:
    parser.error("Additional transfer rotation budget requires the bounded post-lift trial")
if args.triangle_left_carry_pitch < -20. and not args.triangle_early_left_wrist_turn:
    parser.error("Additional left carry pitch requires the early left wrist turn")
if args.triangle_cover_reachability and args.shape != "triangle":
    parser.error("Triangle cover reachability requires triangle shape")
if args.triangle_align_object_to_cover and (args.shape != "triangle" or args.triangle_release_bottom_z!=1.04):
    parser.error("Triangle object alignment requires triangle shape and the 1.04 m release pose")
if (args.triangle_cover_grasp_height!=.27 or args.triangle_cover_left_pitch_change
        or args.triangle_cover_right_source_pitch!=25.) and not args.triangle_cover_reachability:
    parser.error("Triangle cover height and pitch changes require --triangle-cover-reachability")
if args.triangle_left_source_pitch and args.shape != "triangle":
    parser.error("Triangle source pitch requires triangle shape")
if args.triangle_left_tool_roll and args.shape != "triangle":
    parser.error("Left triangle tool roll requires triangle shape")
if not -45. <= args.triangle_carry_yaw_deg <= 45.:
    parser.error("Triangle carry yaw must be finite and within [-45, 45] degrees")
if args.triangle_carry_yaw_deg and args.shape != "triangle":
    parser.error("Triangle carry yaw requires triangle shape")
if args.triangle_yaw_bounded_transfer and not args.triangle_carry_yaw_deg:
    parser.error("Post-yaw bounded transfer requires a nonzero triangle carry yaw")
if args.triangle_right_source_pitch and (args.shape!="triangle" or args.triangle_right_vertex_roll or args.triangle_right_carry_roll):
    parser.error("Right triangle source pitch requires triangle shape without right wrist roll")
if (args.triangle_right_carry_roll or args.triangle_left_carry_pitch != -20.) and args.shape != "triangle":
    parser.error("Triangle carry orientation requires triangle shape")
if args.triangle_release_bottom_z != .90 and args.shape != "triangle":
    parser.error("Triangle release height requires triangle shape")
if args.triangle_vertex_contact_pivot and not args.triangle_left_source_pitch:
    parser.error("Measured vertex pivot requires --triangle-left-source-pitch")
if args.triangle_vertex_prism_contact and (not args.triangle_left_source_pitch or args.triangle_vertex_contact_pivot):
    parser.error("Prism contact requires pitched source grasp and cannot be combined with measured vertex pivot")
if args.qwen_inspection_crops and not args.qwen_handoff_endpoint:
    parser.error("Cropped inspection requires --qwen-handoff-endpoint")
if args.qwen_assembly_closeup and (not args.enable_cameras or not args.qwen_final_endpoint):
    parser.error("Assembly closeup requires cameras and final Qwen inspection")
if args.qwen_object_endpoint and not args.qwen_inspection_crops:
    parser.error("The object-outline endpoint requires --qwen-inspection-crops")
if bool(args.qwen_object_references) != bool(args.qwen_object_references_sha256):
    parser.error("Object references require both manifest path and pinned SHA256")
if args.qwen_object_references and not (args.mode == "full" and args.qwen_inspection_crops
        and args.qwen_handoff_endpoint and args.qwen_object_endpoint):
    parser.error("Object references require full mode, cropped inspection, handoff and object endpoints")
if args.qwen_object_references:
    args.qwen_object_references = str(artifact_path(args.qwen_object_references))
if (args.qwen_object_closeup or args.qwen_cover_closeup) and (not args.qwen_inspection_crops or not args.enable_cameras):
    parser.error("Closeup requires cameras and --qwen-inspection-crops")
if args.qwen_cover_view=="front" and not args.qwen_cover_closeup:
    parser.error("Front cover view requires --qwen-cover-closeup")
if bool(args.qwen_final_endpoint) != bool(args.qwen_final_reference):
    parser.error("Final Qwen endpoint and reference must be supplied together")
if args.qwen_final_endpoint and not args.qwen_handoff_endpoint:
    parser.error("Example-based final inspection also requires the handoff Qwen endpoint")
if args.qwen_final_reference:
    args.qwen_final_reference = artifact_path(args.qwen_final_reference)
    if not (args.qwen_final_reference / "episode.json").is_file():
        parser.error("Final Qwen reference must be an existing server raw episode with episode.json")
args.output = artifact_path(args.output)
if args.output.exists():
    parser.error("Use a fresh teacher output directory")
if args.mode == "full" and not args.enable_cameras:
    parser.error("The full task requires actual camera observations for Qwen")
if args.raw_output:
    args.raw_output = artifact_path(args.raw_output)
    if args.mode != "full" or args.raw_output.exists():
        parser.error("Raw recording requires full mode and a fresh server directory")
if args.native_ee_control and (args.mode != "full" or not args.raw_output):
    parser.error("Native EE control requires full mode with a fresh --raw-output")
launcher = AppLauncher(args)
import carb
# Headless camera Kit otherwise leaves USD visuals at reset poses on CPU physics.
carb.settings.get_settings().set_bool("/physics/updateToUsd", True)


def main():
    import json
    import traceback
    import torch
    import gymnasium as gym
    import isaaclab_tasks
    from CoverObjects_FourAgents_v2.coordinated_env_cfg import make_env_cfg, position_external_cameras
    from CoverObjects_FourAgents_v2.physical_teacher import JointTeacher
    cfg = make_env_cfg(args.shape, args.seed, cameras=args.enable_cameras,episode_seconds=args.episode_seconds,
                       stable_feed=args.stable_feed,north_arm_stiffness=args.north_arm_stiffness,
                       object_inspection=args.qwen_object_closeup,cover_inspection=args.qwen_cover_closeup,
                       object_inspection_view=args.qwen_object_view,
                       cover_inspection_view=args.qwen_cover_view,object_scale=args.object_scale,
                       assembly_inspection=args.qwen_assembly_closeup)
    cfg.sim.device = args.device
    # Render at the policy/recorder rate (10 Hz); physics/control stay 100/50 Hz.
    cfg.sim.render_interval = 10
    env = gym.make("CoverObjectsFour-Hybrid-Factory-v0", cfg=cfg).unwrapped
    args.output.mkdir(parents=True)
    teacher = None
    result = dict(success=False, task_success_measured=False, shape=args.shape, seed=args.seed,
                  qwen_object_references=args.qwen_object_references,
                  qwen_object_references_sha256=args.qwen_object_references_sha256,
                  object_scale=args.object_scale,
                  mode=args.mode, runtime="physical_ik_teacher", object_attachment=False,stable_feed=args.stable_feed,
                  native_ee_control=args.native_ee_control,
                  north_arm_stiffness=args.north_arm_stiffness,episode_seconds=args.episode_seconds,
                  rectangle_face_grasp=args.rectangle_face_grasp,triangle_right_carry_pitch=args.triangle_right_carry_pitch,
                  rectangle_corner_grasp=args.rectangle_corner_grasp,
                  cover_wall_carry_probe=args.cover_wall_carry_probe,
                  triangle_wall_pregrasp_pitch=args.triangle_wall_pregrasp_pitch,
                  triangle_wall_balanced_grasp=args.triangle_wall_balanced_grasp,
                  triangle_lift_settling=args.triangle_lift_settling,
                  triangle_left_bounded_lift=args.triangle_left_bounded_lift,
                  triangle_left_bounded_transfer=args.triangle_left_bounded_transfer,
                  triangle_left_transfer_wrist_margin=args.triangle_left_transfer_wrist_margin,
                  triangle_transfer_settling=args.triangle_transfer_settling,
                  triangle_transfer_rotation_limit=args.triangle_transfer_rotation_limit,
                  triangle_early_left_wrist_turn=args.triangle_early_left_wrist_turn,
                  triangle_early_turn_rotation_limit=args.triangle_early_turn_rotation_limit,
                  rectangle_cover_wall_grasp=args.rectangle_cover_wall_grasp,
                  cover_wall_top_depth=args.cover_wall_top_depth,
                  rectangle_face_pose_feedback=args.rectangle_face_pose_feedback,
                  rectangle_grasp_force=args.rectangle_grasp_force,
                  rectangle_left_base_margin=args.rectangle_left_base_margin,
                  rectangle_carry_roll=args.rectangle_carry_roll,
                  rectangle_carry_align=args.rectangle_carry_align,
                  rectangle_grasp_height=args.rectangle_grasp_height,
                  rectangle_right_source_pitch=args.rectangle_right_source_pitch,
                  cylinder_left_wrist_margin=args.cylinder_left_wrist_margin,
                  cylinder_right_shoulder_margin=args.cylinder_right_shoulder_margin,
                  cylinder_pose_feedback=args.cylinder_pose_feedback,
                  cylinder_right_carry_pitch=args.cylinder_right_carry_pitch,
                  cylinder_cover_left_reachability=args.cylinder_cover_left_reachability,
                  object_inspection=args.qwen_object_closeup,
                  object_inspection_view=args.qwen_object_view,
                  cover_inspection=args.qwen_cover_closeup,
                  assembly_inspection=args.qwen_assembly_closeup,
                  cover_inspection_view=args.qwen_cover_view,
                  triangle_right_shoulder_margin=args.triangle_right_shoulder_margin,
                  triangle_right_vertex_roll=args.triangle_right_vertex_roll)
    result["triangle_tracked_approach"] = args.triangle_tracked_approach
    result["triangle_left_tool_roll"] = args.triangle_left_tool_roll
    result["triangle_carry_yaw_deg"] = args.triangle_carry_yaw_deg
    result["triangle_yaw_bounded_transfer"] = args.triangle_yaw_bounded_transfer
    result["triangle_cover_reachability"] = args.triangle_cover_reachability
    result["triangle_align_object_to_cover"] = args.triangle_align_object_to_cover
    result["triangle_cover_grasp_height"] = args.triangle_cover_grasp_height
    result["triangle_cover_left_pitch_change"] = args.triangle_cover_left_pitch_change
    result["triangle_cover_right_source_pitch"] = args.triangle_cover_right_source_pitch
    result["rectangle_source_alignment_probe"] = args.rectangle_source_alignment_probe
    result["rectangle_source_align_regrasp"] = args.rectangle_source_align_regrasp
    result["rectangle_open_regrasp"] = args.rectangle_open_regrasp
    result["triangle_left_source_pitch"] = args.triangle_left_source_pitch
    result["triangle_right_source_pitch"] = args.triangle_right_source_pitch
    result["triangle_left_carry_pitch"] = args.triangle_left_carry_pitch
    result["triangle_release_bottom_z"] = args.triangle_release_bottom_z
    result["triangle_right_carry_roll"] = args.triangle_right_carry_roll
    result["triangle_vertex_contact_pivot"] = args.triangle_vertex_contact_pivot
    result["triangle_vertex_prism_contact"] = args.triangle_vertex_prism_contact
    try:
        env.reset()
        if args.enable_cameras:
            position_external_cameras(env)
        teacher = JointTeacher(env, args.output)
        teacher.native_ee_control = args.native_ee_control
        teacher.rectangle_face_grasp = args.rectangle_face_grasp
        teacher.rectangle_corner_grasp = args.rectangle_corner_grasp
        teacher.cover_wall_carry_probe = args.cover_wall_carry_probe
        teacher.triangle_wall_pregrasp_pitch = args.triangle_wall_pregrasp_pitch
        teacher.triangle_wall_balanced_grasp = args.triangle_wall_balanced_grasp
        teacher.rectangle_cover_wall_grasp = args.rectangle_cover_wall_grasp
        teacher.cover_wall_top_depth = args.cover_wall_top_depth
        teacher.rectangle_face_pose_feedback = args.rectangle_face_pose_feedback
        teacher.rectangle_grasp_force = args.rectangle_grasp_force
        teacher.rectangle_left_base_margin = args.rectangle_left_base_margin
        teacher.rectangle_carry_roll = args.rectangle_carry_roll
        teacher.rectangle_carry_align = args.rectangle_carry_align
        teacher.rectangle_grasp_height = args.rectangle_grasp_height
        teacher.rectangle_right_source_pitch = args.rectangle_right_source_pitch
        teacher.rectangle_source_alignment_probe = args.rectangle_source_alignment_probe
        teacher.rectangle_source_align_regrasp = args.rectangle_source_align_regrasp
        teacher.rectangle_open_regrasp = args.rectangle_open_regrasp
        teacher.cylinder_left_wrist_margin = args.cylinder_left_wrist_margin
        teacher.cylinder_right_shoulder_margin = args.cylinder_right_shoulder_margin
        teacher.cylinder_pose_feedback = args.cylinder_pose_feedback
        teacher.cylinder_right_carry_pitch = args.cylinder_right_carry_pitch
        teacher.cylinder_cover_left_reachability = args.cylinder_cover_left_reachability
        teacher.triangle_right_carry_pitch = args.triangle_right_carry_pitch
        teacher.triangle_right_shoulder_margin = args.triangle_right_shoulder_margin
        teacher.triangle_right_vertex_roll = args.triangle_right_vertex_roll
        teacher.triangle_left_tool_roll = args.triangle_left_tool_roll
        teacher.triangle_carry_yaw_deg = args.triangle_carry_yaw_deg
        teacher.triangle_yaw_bounded_transfer = args.triangle_yaw_bounded_transfer
        teacher.triangle_carry_yaw_completed = False
        teacher.triangle_tracked_approach = args.triangle_tracked_approach
        teacher.triangle_lift_settling = args.triangle_lift_settling
        teacher.triangle_left_bounded_lift = args.triangle_left_bounded_lift
        teacher.triangle_left_bounded_transfer = args.triangle_left_bounded_transfer
        teacher.triangle_left_transfer_wrist_margin = args.triangle_left_transfer_wrist_margin
        teacher.triangle_transfer_settling = args.triangle_transfer_settling
        teacher.triangle_transfer_rotation_limit = args.triangle_transfer_rotation_limit
        teacher.triangle_early_left_wrist_turn = args.triangle_early_left_wrist_turn
        teacher.triangle_early_turn_rotation_limit = args.triangle_early_turn_rotation_limit
        teacher.triangle_cover_reachability = args.triangle_cover_reachability
        teacher.triangle_align_object_to_cover = args.triangle_align_object_to_cover
        teacher.triangle_cover_grasp_height = args.triangle_cover_grasp_height
        teacher.triangle_cover_left_pitch_change = args.triangle_cover_left_pitch_change
        teacher.triangle_cover_right_source_pitch = args.triangle_cover_right_source_pitch
        teacher.triangle_left_source_pitch = args.triangle_left_source_pitch
        teacher.triangle_right_source_pitch = args.triangle_right_source_pitch
        teacher.triangle_left_carry_pitch = args.triangle_left_carry_pitch
        teacher.triangle_release_bottom_z = args.triangle_release_bottom_z
        teacher.triangle_right_carry_roll = args.triangle_right_carry_roll
        teacher.triangle_vertex_contact_pivot = args.triangle_vertex_contact_pivot
        teacher.triangle_vertex_prism_contact = args.triangle_vertex_prism_contact
        teacher.log("cargo_geometry",object_scale=args.object_scale,
                    local_sizes_m={name:(teacher.local_vertices(name).max(0)-teacher.local_vertices(name).min(0))
                                   for name in ("object","cover")},
                    cargo_mass_kg={name:getattr(cfg.scene,name).spawn.mass_props.mass for name in ("object","cover")})
        if args.mode == "full":
            from CoverObjects_FourAgents_v2.qwen_coordinator import QwenCoordinator
            coordinator = QwenCoordinator(args.qwen_endpoint,args.qwen_model)
            if args.qwen_handoff_endpoint:
                from CoverObjects_FourAgents_v2.handoff_coordinator import HandoffQwenCoordinator
                coordinator_class,extra = HandoffQwenCoordinator,{}
                if args.qwen_final_endpoint:
                    from CoverObjects_FourAgents_v2.final_coordinator import FinalQwenCoordinator
                    coordinator_class = FinalQwenCoordinator
                    extra = dict(final_endpoint=args.qwen_final_endpoint,final_model=args.qwen_final_model,
                                 final_reference=args.qwen_final_reference)
                coordinator = coordinator_class(args.qwen_endpoint,args.qwen_model,
                    handoff_endpoint=args.qwen_handoff_endpoint,handoff_model=args.qwen_handoff_model,
                    inspect_crops=args.qwen_inspection_crops,object_endpoint=args.qwen_object_endpoint,
                    object_model=args.qwen_object_model if args.qwen_object_endpoint else None,
                    object_closeup=args.qwen_object_closeup,cover_closeup=args.qwen_cover_closeup,
                    object_references=args.qwen_object_references,
                    object_references_sha256=args.qwen_object_references_sha256,**extra)
            result.update(teacher.full_task(coordinator,raw_output=args.raw_output,episode_id=args.episode_id))
        elif args.mode == "button_probe":
            result.update(teacher.button_probe())
        elif args.mode == "cover_probe":
            result.update(teacher.cover_lift_probe())
        elif args.mode == "cover_side_probe":
            result.update(teacher.cover_side_probe())
        elif args.mode == "cover_pose_probe":
            result.update(teacher.cover_side_probe(pose_probe=True))
        elif args.mode == "assembly_probe":
            result.update(teacher.object_transfer_probe(place=True))
            result.update(teacher.cover_side_probe(assemble=True))
        else:
            result.update(teacher.object_transfer_probe(place=args.mode == "object_transfer"))
        result["probe_passed"] = True
    except Exception as error:
        result.update(probe_passed=False, failure=str(error))
        (args.output / "failure.txt").write_text(traceback.format_exc())
        print(traceback.format_exc(), flush=True)
    finally:
        if teacher is not None:
            result["final_state"] = teacher.observation()
            result.setdefault("qwen_decisions",teacher.visual_decisions)
            if teacher.recorder is not None:
                teacher.recorder.close(result)
            teacher.close()
        if args.enable_cameras:
            from PIL import Image
            for name in ("external_north", "external_south"):
                Image.fromarray(env.scene[name].data.output["rgb"][0].cpu().numpy()).save(args.output/f"{name}.png")
        (args.output / "result.json").write_text(json.dumps(result, indent=2))
        print("COVEROBJECTS_TEACHER_RESULT " + json.dumps({k:v for k,v in result.items() if k!='final_state'}),flush=True)
        env.close()
    return result.get("probe_passed",False)


if __name__ == "__main__":
    try:
        passed = main()
    finally:
        launcher.app.close()
    raise SystemExit(0 if passed else 2)
