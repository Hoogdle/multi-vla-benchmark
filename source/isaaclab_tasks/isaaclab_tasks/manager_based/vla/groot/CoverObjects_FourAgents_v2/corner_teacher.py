"""Physical opposing-corner pinches with the existing binary gripper action."""
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from isaaclab.utils.math import matrix_from_quat, quat_from_matrix, compute_pose_error

from .diagnose_rectangle_corners import corner_pose
from .task_contract import AGENTS
from .teacher_kinematics import PandaKinematics,conveyor_side_rail_top_boxes
from .teacher_contacts import convex_separation, object_finger_loads


def rectangle_corner_transfer(teacher, *, place):
    from pxr import Usd, UsdGeom
    from .physical_teacher import TeacherFailure
    team = ("south_left", "south_right")
    if teacher.memory is None:
        teacher.tick(steps=300)
    teacher.require_upright_feed("object")
    teacher.set_gripper(team,True)
    teacher.tick(steps=50)
    cargo = teacher.env.scene["object"]
    cargo_p = cargo.data.root_pos_w[0].cpu().numpy().copy()
    cargo_r = matrix_from_quat(cargo.data.root_quat_w)[0].cpu().numpy()
    vertices = teacher.local_vertices("object")
    corners = np.unique(vertices[:,[0,2]],axis=0)
    pairs = [(corners[0],-corners[0]),(corners[1],-corners[1])]
    pairs.sort(key=lambda pair:abs((cargo_r@np.r_[pair[0][0],0.,pair[0][1]])[0]),reverse=True)
    descriptor = Path(sys.prefix)/"lib/python3.11/site-packages/isaacsim/exts/isaacsim.robot_motion.motion_generation/motion_policy_configs/franka/rmpflow/robot_descriptor.yaml"
    stage = teacher.env.sim.get_initial_stage()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),["default","render","proxy"])
    boxes=[]
    for root in ("/World/HybridFactoryConveyorVisual","/World/HybridFactorySouthCrossConveyor"):
        for segment in ("ConveyorTrack","ConveyorTrack_01","ConveyorTrack_02"):
            prim=stage.GetPrimAtPath(f"{root}/{segment}/SM_ConveyorBelt_A06_02")
            if not prim.IsValid():
                raise TeacherFailure("Missing conveyor frame for corner grasp planning")
            bounds=cache.ComputeWorldBound(prim).ComputeAlignedRange()
            boxes.append([list(bounds.GetMin()),list(bounds.GetMax())])
    # SM_ConveyorBelt_A06_02 is a frame, so its full AABB includes the empty
    # belt opening and would reject every valid low corner grasp.  The observed
    # panda_hand impact was on the top of a side rail.  Approximate only those
    # two solid longitudinal rails for the three south-cross segments.
    hand_boxes=conveyor_side_rail_top_boxes(boxes[3:]).tolist()
    models={}
    reports=[]
    selected=None
    for pair in pairs:
        ordered=sorted(pair,key=lambda p:(cargo_r@np.r_[p[0],0.,p[1]])[0])
        candidates={}
        for agent,corner in zip(team,ordered):
            robot=teacher.env.scene[f"robot_{agent}"]
            br=matrix_from_quat(robot.data.root_quat_w)[0].cpu().numpy()
            base=robot.data.root_pos_w[0].cpu().numpy()
            model=PandaKinematics()
            if agent=="south_left":
                # Full corner001 retained its grip but reached joint7's
                # upper stop during carry. The symmetric rolled hand keeps
                # this joint near zero at lift and about one radian at center.
                model.limits[6,1]=min(model.limits[6,1],2.60)
            model.filter_shoulder_wrist_collision(descriptor,pairs=((1,5),(2,5)))
            model.filter_obstacle_boxes(descriptor,boxes,base,br,links=(6,7,"hand"),
                                        hand_boxes=hand_boxes)
            models[agent]=(model,base,br)
            current=robot.data.joint_pos[0,teacher.joints[agent]].cpu().numpy()
            fingers=teacher.finger_collision_vertices(agent)
            palm=teacher.body_collision_vertices(agent,("panda_hand",))[0]
            opening=robot.data.joint_pos[0,-2:].cpu().numpy()
            rolls=(True,False) if agent=="south_left" else (False,True)
            for height,pitch,roll in ((h,p,r) for h in (.25,.275,.20) for p in (45.,60.,30.) for r in rolls):
                p,r,normal,geometry=corner_pose(vertices,fingers,opening,cargo_p,cargo_r,corner,
                    height=height*getattr(teacher.env.cfg,"object_scale",1.),pitch=pitch,roll=roll)
                palm_margin=convex_separation((palm@r.T+p-cargo_p)@cargo_r,vertices)
                if palm_margin<.010:
                    reports.append(dict(agent=agent,corner=corner,height=height,pitch=pitch,roll=roll,
                        failed_phase="palm_cargo_clearance",palm_margin_m=palm_margin))
                    continue
                pre=p-normal*.08+[0.,0.,.12]
                q=current.copy()
                path=[]
                failure=None
                targets=[("pre",pre),*( (f"approach_{i:02d}",pre+(p-pre)*i/12) for i in range(1,13)),
                         ("lift",p+[0.,0.,.54 if place else .20])]
                if place:
                    targets.append(("center",p+[-1.725065-cargo_p[0],-cargo_p[1],.54]))
                for phase,target in targets:
                    try:
                        q=model.solve(br.T@(target-base),br.T@r,q,attempts=6)
                    except ValueError:
                        failure=phase
                        break
                    path.append(dict(phase=phase,position=target,q=q.copy()))
                reports.append(dict(agent=agent,corner=corner,height=height,pitch=pitch,roll=roll,
                                    failed_phase=failure,palm_margin_m=palm_margin))
                if failure is None:
                    candidates[agent]=dict(position=p,rotation=r,inward=normal,path=path,geometry=geometry)
                    break
            if agent not in candidates:
                break
        if len(candidates)==2:
            selected=candidates
            break
    teacher.log("rectangle_corner_plan",candidates=reports,selected=selected,frame_boxes=boxes,
                hand_frame_boxes=hand_boxes)
    if selected is None:
        raise TeacherFailure("No screened opposing-corner approach and lift path")
    def tracked_targets(index):
        teacher.require_upright_feed("object")
        actual_p=cargo.data.root_pos_w[0].cpu().numpy()
        actual_r=matrix_from_quat(cargo.data.root_quat_w)[0].cpu().numpy()
        delta=actual_r@cargo_r.T
        delta=Rotation.from_euler("z",np.arctan2(delta[1,0],delta[0,0])).as_matrix()
        return {a:((actual_p+delta@(selected[a]["path"][index]["position"]-cargo_p)).tolist(),
                   quat_from_matrix(torch.tensor(delta@selected[a]["rotation"],dtype=torch.float32)).tolist()) for a in team}
    for index in range(13):
        targets=tracked_targets(index)
        desired={}
        for agent,(point,quaternion) in targets.items():
            model,base,br=models[agent]
            robot=teacher.env.scene[f"robot_{agent}"]
            q=robot.data.joint_pos[0,teacher.joints[agent]].cpu().numpy()
            r=matrix_from_quat(torch.tensor(quaternion)).cpu().numpy()
            desired[agent]=model.solve(br.T@(np.asarray(point)-base),br.T@r,q,attempts=12)
        teacher.execute_joint_targets(targets,desired,label=f"corner_approach_{index:02d}")
    reached=0
    for _ in range(100):
        targets=tracked_targets(12)
        teacher.tick(targets)
        current_targets=tracked_targets(12)
        errors=[]
        for agent,(point,quat) in current_targets.items():
            p,q=teacher.tcp(agent)
            dp,dr=compute_pose_error(p,q,torch.tensor([point],device=teacher.env.device),
                                    torch.tensor([quat],device=teacher.env.device))
            errors.append([float(dp.norm()),float(dr.norm())])
        reached=reached+1 if all(p<.002 and r<.025 for p,r in errors) else 0
        if reached>=3:
            break
    teacher.log("rectangle_corner_tracked_ready",errors=errors,consecutive_observations=reached)
    if reached<3:
        raise TeacherFailure("Corner jaws did not track the moving cargo before closure")
    teacher.signal_ready(team,targets)
    teacher.set_gripper(team,False)
    teacher.corner_pinch_streak=0
    loads={}
    openings={}
    for _ in range(100):
        teacher.tick(targets)
        stable=True
        for agent in team:
            robot=teacher.env.scene[f"robot_{agent}"]
            openings[agent]=robot.data.joint_pos[0,-2:].cpu().numpy()
            loads[agent]=object_finger_loads(teacher.current_contact_pairs,cargo.root_physx_view.prim_paths[0],
                f"RobotSouth{'Left' if agent.endswith('left') else 'Right'}",teacher.step)
            stable &= min(loads[agent])>2. and float(openings[agent].min())>.004
        teacher.corner_pinch_streak=teacher.corner_pinch_streak+1 if stable else 0
        if teacher.corner_pinch_streak>=5:
            break
    teacher.log("rectangle_corner_pinch",finger_object_forces_n=loads,finger_joint_positions_m=openings,
                consecutive_loaded_observations=teacher.corner_pinch_streak)
    if teacher.corner_pinch_streak<5:
        raise TeacherFailure("Opposite corners require both jaws loaded on the object before lift")
    return teacher.opposed_pose_transfer(team,place=place,grasp_targets=targets,
        grasp_axis=selected[team[0]]["inward"],finger_pinch=True)
