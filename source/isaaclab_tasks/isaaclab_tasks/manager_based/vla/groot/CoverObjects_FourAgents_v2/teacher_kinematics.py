"""URDF pose search for demonstration planning; never used by learned policies."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares, lsq_linear

from .paths import checkout_root


def bounded_pose_step(jacobian,error,current,lower,upper, *, max_step=.04,damping=.025,posture=None):
    """Solve the coupled TCP step within the remaining joint-command range."""
    jacobian,error,current = np.asarray(jacobian),np.asarray(error),np.asarray(current)
    lower,upper = np.asarray(lower),np.asarray(upper)
    if (jacobian.ndim!=2 or jacobian.shape!=(len(error),len(current))
            or lower.shape!=current.shape or upper.shape!=current.shape
            or np.any(lower>=upper) or max_step<=0 or damping<=0
            or not all(np.isfinite(v).all() for v in (jacobian,error,current,lower,upper))):
        raise ValueError("Expected finite compatible pose and joint bounds")
    posture = np.zeros_like(current) if posture is None else np.asarray(posture)
    if posture.shape!=current.shape or not np.isfinite(posture).all():
        raise ValueError("Invalid joint posture step")
    lo,hi = np.clip(lower-current,-max_step,max_step),np.clip(upper-current,-max_step,max_step)
    fixed = hi-lo<1e-10
    delta = np.zeros_like(current,dtype=float)
    delta[fixed] = .5*(lo[fixed]+hi[fixed])
    matrix = np.vstack((jacobian,damping*np.eye(len(current))))
    target = np.r_[error,damping*posture]-matrix[:,fixed]@delta[fixed]
    if np.any(~fixed):
        solution = lsq_linear(matrix[:,~fixed],target,bounds=(lo[~fixed],hi[~fixed]),
                              method="bvls",tol=1e-8,max_iter=100)
        if not solution.success:
            raise ValueError(f"Bounded teacher pose step did not converge: status={solution.status}, "
                             f"iterations={solution.nit}, optimality={solution.optimality:.3g}")
        delta[~fixed] = solution.x
    return delta


def conveyor_side_rail_top_boxes(frame_boxes, *, rail_thickness=.015, rail_half_height=.03):
    """Approximate the solid side-rail tops without filling the open belt area."""
    frames = PandaKinematics._validated_boxes(frame_boxes)
    if rail_thickness <= 0 or rail_half_height <= 0:
        raise ValueError("Rail dimensions must be positive")
    result = []
    for lower,upper in frames:
        if 2*rail_thickness >= upper[0]-lower[0]:
            raise ValueError("Rail thickness must leave an open conveyor span")
        top = upper[2]
        result.extend((
            [[lower[0],lower[1],top-rail_half_height],
             [lower[0]+rail_thickness,upper[1],top+rail_half_height]],
            [[upper[0]-rail_thickness,lower[1],top-rail_half_height],
             [upper[0],upper[1],top+rail_half_height]],
        ))
    return np.asarray(result,dtype=float)


class PandaKinematics:
    def __init__(self):
        root = checkout_root()
        urdf = root / "source/isaaclab/isaaclab/controllers/config/data/lula_franka_gen.urdf"
        joints = {j.attrib["name"]: j for j in ET.parse(urdf).getroot().findall("joint")}
        self.origins = []
        self.limits = []
        for name in [*[f"panda_joint{i}" for i in range(1, 9)], "panda_hand_joint", "panda_end_effector"]:
            joint = joints[name]
            origin = joint.find("origin")
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.attrib["rpy"], sep=" ")).as_matrix()
            transform[:3, 3] = np.fromstring(origin.attrib["xyz"], sep=" ")
            self.origins.append(transform)
            if joint.attrib["type"] == "revolute":
                limit = joint.find("limit")
                self.limits.append([float(limit.attrib["lower"])+.04, float(limit.attrib["upper"])-.04])
        self.limits = np.asarray(self.limits)
        self.self_collision_spheres = None
        self.obstacle_spheres = None
        self.hand_obstacle_boxes = None

    @staticmethod
    def _validated_boxes(boxes):
        boxes = np.asarray(boxes,dtype=float)
        if (boxes.ndim != 3 or boxes.shape[1:] != (2,3) or not len(boxes)
                or not np.isfinite(boxes).all() or np.any(boxes[:,0] >= boxes[:,1])):
            raise ValueError("Expected nonempty finite obstacle boxes with positive extents")
        return boxes

    def filter_obstacle_boxes(self, descriptor, boxes, base_position, base_rotation, *, links=(6,),
                              hand_boxes=None):
        """Conservatively screen selected robot links against world-space boxes."""
        import yaml
        links = tuple(links)
        if not links or any(link != "hand" and (type(link) is not int or not 1 <= link <= 7)
                            for link in links):
            raise ValueError("Expected Panda links 1..7 and/or 'hand'")
        groups = yaml.safe_load(Path(descriptor).read_text())["collision_spheres"]
        spheres = {name:values for group in groups for name,values in group.items()}
        # The two fixed joints after panda_link7 place panda_hand at chain
        # transform 9.  Keep integer link keys compatible with the existing
        # clearance code while allowing the installed hand collision model.
        self.obstacle_spheres = {
            (9 if link == "hand" else link): spheres["panda_hand" if link == "hand"
                                                    else f"panda_link{link}"]
            for link in links
        }
        self.obstacle_boxes = self._validated_boxes(boxes)
        if hand_boxes is not None and "hand" not in links:
            raise ValueError("Hand-specific boxes require the 'hand' collision model")
        self.hand_obstacle_boxes = (None if hand_boxes is None
                                    else self._validated_boxes(hand_boxes))
        self.obstacle_base_position = np.asarray(base_position,dtype=float)
        self.obstacle_base_rotation = np.asarray(base_rotation,dtype=float)

    def obstacle_clearances(self, q):
        transform = np.eye(4)
        clearances = []
        for i,origin in enumerate(self.origins[:max(self.obstacle_spheres)]):
            transform = transform@origin
            if i < 7:
                c,s = np.cos(q[i]),np.sin(q[i])
                transform = transform@np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]])
            boxes = (self.hand_obstacle_boxes if i+1 == 9 and self.hand_obstacle_boxes is not None
                     else self.obstacle_boxes)
            middle = boxes.mean(axis=1)
            half = (boxes[:,1]-boxes[:,0])*.5
            for sphere in self.obstacle_spheres.get(i+1,[]):
                local = transform[:3,:3]@sphere["center"]+transform[:3,3]
                center = self.obstacle_base_rotation@local+self.obstacle_base_position
                delta = np.abs(center-middle)-half
                distance = np.linalg.norm(np.maximum(delta,0.),axis=1)+np.minimum(delta.max(axis=1),0.)
                clearances.extend(distance-float(sphere["radius"]))
        return np.asarray(clearances)

    def filter_shoulder_wrist_collision(self, descriptor, *, pairs=((1,5),)):
        """Screen selected nonadjacent link pairs using the installed robot model."""
        import yaml
        pairs = tuple(tuple(pair) for pair in pairs)
        if not pairs or any(len(pair)!=2 or not 1<=pair[0]<pair[1]<=7 or pair[1]-pair[0]<2 for pair in pairs):
            raise ValueError("Expected nonadjacent Panda link pairs between 1 and 7")
        groups = yaml.safe_load(Path(descriptor).read_text())["collision_spheres"]
        spheres = {name:values for group in groups for name,values in group.items()}
        self.self_collision_pairs = pairs
        self.self_collision_spheres = {i:spheres[f"panda_link{i}"] for pair in pairs for i in pair}

    def shoulder_wrist_clearances(self,q):
        transform = np.eye(4)
        centers = {}
        for i,origin in enumerate(self.origins[:max(self.self_collision_spheres)]):
            c,s = np.cos(q[i]),np.sin(q[i])
            transform = transform@origin@np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]])
            if i+1 in self.self_collision_spheres:
                centers[i+1] = [(transform[:3,:3]@sphere["center"]+transform[:3,3],sphere["radius"])
                                for sphere in self.self_collision_spheres[i+1]]
        return np.array([np.linalg.norm(a-b)-ra-rb for first,second in self.self_collision_pairs
                         for a,ra in centers[first] for b,rb in centers[second]])

    def forward(self, q):
        transform = np.eye(4)
        for i, origin in enumerate(self.origins):
            transform = transform @ origin
            if i < 7:
                angle = float(q[i])
                c, s = np.cos(angle), np.sin(angle)
                transform = transform @ np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]])
        return transform

    def solve(self, position, rotation, seed, *, attempts=12):
        measured_seed = np.asarray(seed,dtype=float).copy()
        seed = np.clip(seed, self.limits[:, 0], self.limits[:, 1])
        rng = np.random.default_rng(401)
        solutions = []
        def clearances(q):
            values = []
            if self.self_collision_spheres is not None:
                values.extend(self.shoulder_wrist_clearances(q))
            if self.obstacle_spheres is not None:
                values.extend(self.obstacle_clearances(q))
            return np.asarray(values)
        def error(q):
            t = self.forward(q)
            residual = np.r_[t[:3,3]-position, .3*Rotation.from_matrix(rotation @ t[:3,:3].T).as_rotvec(), .0002*(q-seed)]
            if self.self_collision_spheres is not None or self.obstacle_spheres is not None:
                residual = np.r_[residual,2.*np.maximum(.008-clearances(q),0.)]
            return residual
        for i in range(attempts):
            initial = seed if i == 0 else rng.uniform(self.limits[:, 0], self.limits[:, 1])
            result = least_squares(error, initial, bounds=(self.limits[:, 0], self.limits[:, 1]), max_nfev=180)
            residual = error(result.x)[:6]
            if np.linalg.norm(residual[:3]) < .002 and np.linalg.norm(residual[3:]) < .006:
                if self.self_collision_spheres is not None or self.obstacle_spheres is not None:
                    if clearances(result.x).min() < .005:
                        continue
                    # Bounds clip the optimizer's initial guess, not the
                    # robot's physical starting pose for the path audit.
                    current = measured_seed.copy()
                    clear = clearances(current).min() >= .002
                    for _ in range(180):
                        current += np.clip(result.x-current,-.04,.04)
                        if clearances(current).min() < .002:
                            clear = False
                            break
                        if np.abs(current-result.x).max() < 1e-6:
                            break
                    if not clear:
                        continue
                solutions.append(result.x)
                if i == 0:
                    break
        if not solutions:
            raise ValueError("No joint-limited IK solution for the teacher waypoint")
        return min(solutions, key=lambda q: np.linalg.norm(q-seed))
