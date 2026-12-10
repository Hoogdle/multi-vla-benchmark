"""Physical cover wall-pinch carry diagnostic, using ordinary motor commands."""
import math

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from isaaclab.utils.math import matrix_from_quat, quat_from_matrix

from .physical_teacher import TeacherFailure
from .teacher_contacts import object_finger_loads


def wall_cover_carry_probe(teacher, *, assemble=False):
    team = ("north_left", "north_right")
    triangle = teacher.env.cfg.shape == "triangle"
    cover = teacher.env.scene["cover"]
    path = cover.root_physx_view.prim_paths[0]
    names = {agent:teacher.env.scene[f"robot_{agent}"].root_physx_view.prim_paths[0].split("/")[-1]
             for agent in team}

    def measured():
        return (cover.data.root_pos_w[0].cpu().numpy().copy(),
                matrix_from_quat(cover.data.root_quat_w)[0].cpu().numpy().copy())

    def loads():
        return {a:object_finger_loads(teacher.current_contact_pairs,path,names[a],teacher.step) for a in team}

    # Capture the actual loaded pose only after sustained contact on all four fingers.
    streak = 0
    for _ in range(40):
        teacher.tick()
        forces = loads()
        streak = streak+1 if min(v for values in forces.values() for v in values)>2. else 0
        if streak >= 5:
            break
    teacher.log("cover_wall_loaded",finger_loads_n=forces,consecutive=streak)
    if streak < 5:
        raise TeacherFailure("Wall carry requires sustained cover contact on all four fingers")
    pivot, cr = measured()
    references = {}
    for agent in team:
        p, q = teacher.tcp(agent)
        r = matrix_from_quat(q)[0].cpu().numpy()
        references[agent] = (cr.T@(p[0].cpu().numpy()-pivot), cr.T@r)
    teacher.log("cover_wall_grasp_geometry",cargo_local_vertices=teacher.local_vertices("cover"),
        references=references,palm_tcp_vertices={a:teacher.body_collision_vertices(a,("panda_hand",))[0] for a in team})
    integral_p, integral_r = np.zeros(3), np.zeros(3)
    # The native Cartesian decoder and two loaded arm drives introduce a
    # small steady-state offset at the precise center hold.  Keep enough
    # integral authority to cancel that compliance instead of accepting a
    # looser pose tolerance; the physical containment check still decides
    # whether insertion is geometrically valid.
    position_integral_limit = .04 if teacher.native_ee_control else .03
    rotation_integral_limit = .12
    # The native EE decoder adds a second bounded Cartesian-to-joint step.
    # Under the symmetric wall load, the legacy 25 mm correction saturated
    # while both arms still had ample joint travel.  Give the feedback target
    # the same 40 mm translation envelope as the verified native object carry.
    position_correction_limit = .04 if teacher.native_ee_control else .025
    rotation_correction_limit = .12
    teacher.log("cover_wall_controller",position_integral_limit_m=position_integral_limit,
                position_correction_limit_m=position_correction_limit,
                rotation_integral_limit_rad=rotation_integral_limit,
                rotation_correction_limit_rad=rotation_correction_limit,
                velocity_damping=("all_waypoints" if triangle else "insertion_only"))

    def servo(position, rotation, *, precise=False, damped=False):
        nonlocal integral_p, integral_r
        for _ in range(200 if precise or triangle else 100):
            actual, actual_r = measured()
            ep = position-actual
            er = Rotation.from_matrix(rotation@actual_r.T).as_rotvec()
            integral_p = np.clip(integral_p+.02*ep,-position_integral_limit,position_integral_limit)
            integral_r = np.clip(integral_r+.02*er,-rotation_integral_limit,rotation_integral_limit)
            correction_p, correction_r = .5*ep+integral_p, .5*er+integral_r
            if triangle or damped:
                velocity = cover.data.root_com_vel_w[0].cpu().numpy()
                correction_p -= .2*velocity[:3]
                correction_r -= .15*velocity[3:]
            correction_limit = (.045 if precise and teacher.native_ee_control
                                else position_correction_limit)
            correction_p *= min(1.,correction_limit/max(np.linalg.norm(correction_p),1e-9))
            correction_r *= min(1.,rotation_correction_limit/max(np.linalg.norm(correction_r),1e-9))
            corrected = Rotation.from_rotvec(correction_r).as_matrix()@rotation
            targets = {a:((position+correction_p+corrected@p).tolist(),
                         quat_from_matrix(torch.tensor(corrected@r,dtype=torch.float32)).tolist())
                       for a,(p,r) in references.items()}
            teacher.tick(targets)
            actual, actual_r = measured()
            error = [float(np.linalg.norm(position-actual)),
                     float(np.linalg.norm(Rotation.from_matrix(rotation@actual_r.T).as_rotvec()))]
            wrist_error = max(float(np.linalg.norm(Rotation.from_matrix(
                (corrected@references[a][1])@matrix_from_quat(teacher.tcp(a)[1])[0].cpu().numpy().T
            ).as_rotvec())) for a in team)
            position_tolerance = .001 if precise else .006
            rotation_tolerance = .004 if precise else .02
            if error[0] < position_tolerance and error[1] < rotation_tolerance and wrist_error<.02:
                return
        teacher.log("cover_wall_tracking_failed",target_position=position,error=error,
                    wrist_error_rad=wrist_error,finger_loads_n=loads(),
                    integral_position=integral_p,integral_rotation=integral_r,
                    target_rotation=rotation)
        raise TeacherFailure("Wall-pinched cover did not follow the cooperative pose command")

    pregrasp_pitch = getattr(teacher,"triangle_wall_pregrasp_pitch",0.) if triangle else 0.
    originals = {a:r@Rotation.from_euler("y",-pregrasp_pitch,degrees=True).as_matrix()
                 for a,(p,r) in references.items()}
    # Left 45 degrees and right 60 degrees each passed the continuous IK
    # screen. Full trial003 touched the left palm to the cover above 50
    # degrees, although the earlier isolated 60-degree probe had cleared it.
    wrist_pitch = {"north_left":60. if triangle or getattr(teacher,"cover_wall_top_depth",.025)<.025 else 45.,
                   "north_right":60.}
    for i in range(0 if pregrasp_pitch==60. else 60):
        for a in team:
            references[a] = (references[a][0], originals[a]@Rotation.from_euler(
                "y",pregrasp_pitch+(wrist_pitch[a]-pregrasp_pitch)*(i+1)/60,degrees=True).as_matrix())
        servo(pivot,cr)
        if i%10 == 9:
            teacher.log("cover_wall_wrist",pitch_deg={a:value*(i+1)/60 for a,value in wrist_pitch.items()},
                        finger_loads_n=loads())
    if pregrasp_pitch:
        teacher.log("cover_wall_pregrasp_wrist",pitch_deg=pregrasp_pitch,finger_loads_n=loads())
    high = pivot.copy()
    clearance = .01 if getattr(teacher,"cover_wall_top_depth",.025)<.025 else .02
    carry_height = max(float(teacher.world_vertices("object")[:,2].max())+clearance,1.18) if assemble else 1.190265+clearance
    # Rim-level fingers need a lower off-center wrist-change waypoint. The
    # central carry still rises above the solid object's top before insertion.
    rim_pregrasp = triangle and pregrasp_pitch==60. and getattr(teacher,"cover_wall_top_depth",.025)==0.
    high[2] = (1.15 if rim_pregrasp else 1.18) if triangle else carry_height
    teacher.log("cover_wall_carry_height_plan",cover_root_z=high[2],planned_object_clearance_m=clearance)
    for i in range(80):
        servo(pivot+(high-pivot)*(i+1)/80,cr)
    teacher.log("cover_wall_high",finger_loads_n=loads())
    obr = matrix_from_quat(teacher.env.scene["object"].data.root_quat_w)[0].cpu().numpy()
    period = 2*math.pi/3 if triangle else math.pi/2
    yaw = (math.atan2(obr[1,0],obr[0,0])-math.atan2(cr[1,0],cr[0,0])+period/2)%period-period/2
    horizontal = cr[:,0].copy()
    horizontal[2] = 0.
    horizontal /= np.linalg.norm(horizontal)
    upright = np.column_stack((horizontal,[0.,0.,1.],np.cross(horizontal,[0.,0.,1.])))
    servo(high,upright)
    for i in range(80):
        aligned = Rotation.from_euler("z",yaw*(i+1)/80).as_matrix()@upright
        servo(high,aligned)
    teacher.log("cover_wall_aligned",yaw_deg=math.degrees(yaw),finger_loads_n=loads())
    center = np.array([-1.725065,0.,high[2]])
    if assemble:
        center[:2] = teacher.env.scene["object"].data.root_pos_w[0,:2].cpu().numpy()
    center[2] = carry_height
    if triangle:
        staging = np.array([center[0],.5,high[2]])
        if rim_pregrasp:
            from pxr import Usd, UsdGeom
            stage = teacher.env.sim.get_initial_stage()
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),["default","render","proxy"])
            planned = teacher.local_vertices("cover")@aligned.T+staging
            margins = []
            for segment in ("ConveyorTrack","ConveyorTrack_01","ConveyorTrack_02"):
                prim = stage.GetPrimAtPath(f"/World/HybridFactoryConveyorVisual/{segment}/SM_ConveyorBelt_A06_02")
                if not prim.IsValid():
                    raise TeacherFailure("Missing main conveyor frame for low cover staging")
                bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                lower,upper = np.asarray(bounds.GetMin()),np.asarray(bounds.GetMax())
                if planned[:,0].max()>=lower[0] and planned[:,0].min()<=upper[0]:
                    margins.append(float(planned[:,1].min()-upper[1]))
            if not margins or min(margins)<.015:
                raise TeacherFailure("Low cover staging lacks lateral main-frame clearance")
            teacher.log("cover_wall_low_staging_clearance",planned_frame_gap_m=min(margins))
        if assemble:
            planned = teacher.local_vertices("cover")@aligned.T+staging
            if planned[:,1].min() <= teacher.world_vertices("object")[:,1].max()+.02:
                raise TeacherFailure("Low cover staging would overlap the solid object")
        for i in range(100):
            servo(high+(staging-high)*(i+1)/100,aligned)
        teacher.log("cover_wall_staging",finger_loads_n=loads())
        for i in range(120):
            pitch = 60.-120.*(i+1)/120
            a = "north_right"
            references[a] = (references[a][0],originals[a]@Rotation.from_euler("y",pitch,degrees=True).as_matrix())
            servo(staging,aligned)
            if i%20==19:
                teacher.log("cover_wall_carry_wrist",agent=a,pitch_deg=pitch,finger_loads_n=loads())
        raised = staging.copy()
        raised[2] = carry_height
        for i in range(50):
            servo(staging+(raised-staging)*(i+1)/50,aligned)
        high = raised
        teacher.log("cover_wall_staged_lift",finger_loads_n=loads())
    for i in range(180):
        fraction = .5-.5*math.cos(math.pi*(i+1)/180)
        servo(high+(center-high)*fraction,aligned)
        if i%30==29:
            teacher.log("cover_wall_carry",fraction=fraction,finger_loads_n=loads())
    actual,actual_r = measured()
    teacher.log("cover_wall_carry_passed",finger_loads_n=loads())
    if not assemble:
        return dict(cover_wall_carry_passed=True,cover_root_position=actual.tolist(),task_success_measured=False)
    servo(center,aligned,precise=True)
    if teacher.world_vertices("cover")[:,2].min() < teacher.world_vertices("object")[:,2].max()+.005:
        raise TeacherFailure("Wall-pinched cover did not clear the object")
    if teacher.assembly_measurement()["containment_violation_m"] > 0.:
        raise TeacherFailure("Wall-pinched cover is not aligned with the insertion footprint")
    # Keep every finger and the palm above the solid object's top. The cover
    # can surround the object before the grippers open; gravity seats the rest.
    actual,_ = measured()
    offsets = []
    for a in team:
        p,q = teacher.tcp(a)
        r = matrix_from_quat(q)[0].cpu().numpy()
        bodies = teacher.body_collision_vertices(a,("panda_hand","panda_leftfinger","panda_rightfinger"))
        offsets.extend(float((points@r.T+p[0].cpu().numpy())[:,2].min()-actual[2]) for points in bodies)
    obj_z = float(teacher.env.scene["object"].data.root_pos_w[0,2])
    top = float(teacher.world_vertices("object")[:,2].max())
    release_z = max(obj_z+.05,top+.015-min(offsets))
    if release_z-obj_z > .15:
        raise TeacherFailure("Wall pinch leaves insufficient partial insertion before hand clearance")
    teacher.log("cover_wall_release_plan",release_root_z=release_z,hand_min_relative_z=min(offsets))
    release = center.copy()
    release[2] = release_z
    gravity_seating = teacher.native_ee_control and teacher.env.cfg.shape == "rectangle"
    if gravity_seating:
        # The sub-millimetre free-space alignment already places the square
        # rim inside its measured clearance.  Driving both loaded hands into
        # first contact creates a 37 N one-sided finger load and twists the
        # cover out of alignment.  Release from the verified 8 mm staging gap
        # and let gravity provide the insertion force without that hand torque.
        teacher.log("cover_wall_gravity_seating",drop_from_root_z=float(center[2]),
                    expected_seated_root_z=float(release[2]))
    else:
        for i in range(150):
            servo(center+(release-center)*(i+1)/150,aligned,precise=True,damped=True)
        servo(release,aligned,precise=True,damped=True)
        teacher.log("cover_wall_partial_seated",measurement=teacher.assembly_measurement())
    teacher.set_gripper(team,True)
    # Release accumulated arm commands before opening and withdrawing.
    from .task_contract import AGENTS
    for a in team:
        teacher.command[0,AGENTS.index(a)*8:AGENTS.index(a)*8+7] = teacher.env.scene[f"robot_{a}"].data.joint_pos[0,teacher.joints[a]]
    teacher.tick(steps=20)
    start = {a:(teacher.tcp(a)[0][0].cpu().numpy().copy(),teacher.tcp(a)[1][0].tolist()) for a in team}
    for i in range(100):
        teacher.tick({a:((p+[0.,0.,.20*(i+1)/100]).tolist(),q) for a,(p,q) in start.items()})
    # The two wall-pinched wrists have different upward reach at the center.
    # Requiring both to attain an arbitrary 200 mm Cartesian endpoint rejects
    # an otherwise clean release after they have already separated from the
    # cover.  Measure the achieved withdrawal and require physical clearance;
    # the subsequent per-arm park still uses its strict Cartesian waypoints.
    achieved = {a:float(teacher.tcp(a)[0][0,2].item()-p[2]) for a,(p,_) in start.items()}
    cover_contacts = []
    for pair in teacher.current_contact_pairs.values():
        actors = pair.get("actors",())
        joined = " ".join(actors)
        if (pair.get("step",-1) >= teacher.step-5 and path in actors
                and any(names[a] in joined for a in team)):
            cover_contacts.append(pair)
    teacher.log("cover_wall_release_clear",achieved_vertical_m=achieved,
                cover_robot_contacts=cover_contacts)
    if min(achieved.values()) < .03 or cover_contacts:
        raise TeacherFailure("Released wall-pinched cover did not clear both grippers")
    # Retreat both north arms together.  Their loaded wall-grasp poses are
    # mirrored around the assembly and the safe exit is a shared +Y sweep.
    # Parking one arm first leaves it in the narrow authored home branch while
    # the other arm crosses that branch; the measured result is a hand/link5
    # collision even though both TCP paths are individually reachable.
    teacher.park(team)
    teacher.tick(steps=100)
    result = teacher.assembly_measurement()
    teacher.log("assembly_measurement",measurement=result)
    if not result["assembly_verified"]:
        raise TeacherFailure("Released wall-pinched cover is not fully seated")
    teacher.finish_team(team)
    return dict(cover_wall_carry_passed=True,**result,task_success_measured=False)
