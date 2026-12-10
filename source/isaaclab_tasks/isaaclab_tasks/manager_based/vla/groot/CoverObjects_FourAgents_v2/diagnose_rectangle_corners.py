"""Screen opposite-corner pinch poses using authored finger and cargo geometry."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .asset_conversion import read_obj
from .paths import artifact_path, checkout_root
from .teacher_contacts import prism_fingertip_pose
from .teacher_kinematics import PandaKinematics


def corner_pose(vertices, fingers, opening, cargo_p, cargo_r, corner, *, height, pitch, roll=False):
    """Open jaws approach a pose whose two faces contact at 20 mm joint opening."""
    inward_body = np.array([-corner[0], 0., -corner[1]])
    inward_body /= np.linalg.norm(inward_body)
    inward = cargo_r@inward_body
    inward[2] = 0.
    inward /= np.linalg.norm(inward)
    down = np.array([0., 0., -1.])
    theta = np.deg2rad(pitch)
    z = inward*np.cos(theta)+down*np.sin(theta)
    x = down*np.cos(theta)-inward*np.sin(theta)
    rotation = np.column_stack((x, np.cross(z, x), z))
    if roll:
        rotation[:, :2] *= -1.
    pinched = [np.asarray(f).copy() for f in fingers]
    for f, measured, sign in zip(pinched, opening, (1., -1.)):
        f[:, 1] += sign*(.02-measured)
    p, report = prism_fingertip_pose(vertices, pinched, cargo_r.T@rotation, inward_body,
                                    np.array([corner[0], height, corner[1]]))
    return cargo_p+cargo_r@p, rotation, inward, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--finger-trace", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = artifact_path(args.output)
    if output.exists():
        raise FileExistsError(output)
    rows = [json.loads(s) for s in artifact_path(args.trace).read_text().splitlines()]
    source = next(r for r in rows if r["event"]=="settled")
    finger_rows = [json.loads(s) for s in artifact_path(args.finger_trace).read_text().splitlines()]
    fingers = next(r for r in finger_rows if r["event"]=="triangle_grasp_calibration")
    geometry = fingers["finger_geometry"]["south_left"]
    opening = fingers["robots"]["south_left"]["joints"][7:9]
    assets = checkout_root()/"source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/CoverObjects_FourAgents_v2/assets"
    vertices = np.asarray(read_obj(assets/"RectangleObject.obj")[0])*.25
    pose = source["cargo"]["object"]["pose"]
    cargo_p = np.asarray(pose[:3])
    cargo_r = Rotation.from_quat([*pose[4:],pose[3]]).as_matrix()
    corners = np.unique(vertices[:,[0,2]],axis=0)
    pairs = [(corners[0],-corners[0]),(corners[1],-corners[1])]
    reports = []
    for pair_id, pair in enumerate(pairs):
        pair = sorted(pair,key=lambda p:(cargo_r@np.array([p[0],0.,p[1]]))[0])
        for pitch in (30.,45.,60.,75.):
            for height in (.20,.25):
                for roll in (False, True):
                    report = dict(pair=pair_id,pitch=pitch,height=height,roll=roll,agents={},passed=True)
                    for agent, corner in zip(("south_left","south_right"),pair):
                        p,r,normal,contact = corner_pose(vertices,geometry,opening,cargo_p,cargo_r,corner,
                                                       height=height,pitch=pitch,roll=roll)
                        left = agent.endswith("left")
                        base = np.array([-2.19496 if left else -1.25517,-.44721,.7])
                        br = np.eye(3) if left else np.diag([-1.,-1.,1.])
                        q = np.asarray(source["robots"][agent]["joints"][:7])
                        model = PandaKinematics()
                        model.filter_shoulder_wrist_collision(Path(sys.prefix)/
                            "lib/python3.11/site-packages/isaacsim/exts/isaacsim.robot_motion.motion_generation/motion_policy_configs/franka/rmpflow/robot_descriptor.yaml",
                            pairs=((1,5),(2,5)))
                        path=[]
                        targets=[("pre",p-normal*.08+[0.,0.,.12]),("pinch",p),
                                 ("lift",p+[0.,0.,.54]),
                                 ("center",p+np.array([-1.725065-cargo_p[0],-cargo_p[1],.54]))]
                        failure=None
                        for label,target in targets:
                            try:
                                q=model.solve(br.T@(target-base),br.T@r,q,attempts=6)
                            except ValueError:
                                failure=label;report["passed"]=False;break
                            path.append(dict(phase=label,q=q.tolist()))
                        report["agents"][agent]=dict(tcp=p.tolist(),rotation=r.tolist(),inward=normal.tolist(),
                            corner=np.asarray(corner).tolist(),geometry=contact,path=path,failed_phase=failure)
                    reports.append(report)
                    print(json.dumps({k:v for k,v in report.items() if k!="agents"}),flush=True)
    output.write_text(json.dumps(dict(kind="offline_corner_ik_not_physical_success",source=args.trace,
        planned_finger_joint_m=.02,limitations="Endpoint and selected self-contact screening only; "
        "no loaded grasp or conveyor collision proof",reports=reports),indent=2))


if __name__ == "__main__":
    main()
