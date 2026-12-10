"""Plan demonstration tip contact from the robot's authored collision vertices."""
import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation


def object_finger_loads(contact_pairs, object_path, robot_name, step):
    """Count current fingertip load on the specified cargo, excluding frame contacts."""
    if not isinstance(object_path,str) or not object_path.startswith("/"):
        raise ValueError("Expected one absolute cargo actor path")
    return [sum(pair["force_n"] for pair in contact_pairs.values()
                if pair["step"]>=step-5 and object_path in pair["actors"]
                and any(path.endswith(f"/{robot_name}/{finger}") for path in pair["actors"]))
            for finger in ("panda_leftfinger","panda_rightfinger")]


def convex_separation(first, second):
    """Signed separating-axis margin of two convex vertex clouds, in metres."""
    from scipy.spatial import ConvexHull
    first,second=np.asarray(first,dtype=float),np.asarray(second,dtype=float)
    hulls=[ConvexHull(points) for points in (first,second)]
    edges=[]
    for points,hull in zip((first,second),hulls):
        pairs={tuple(sorted((int(a),int(b)))) for face in hull.simplices
               for a,b in zip(face,np.roll(face,-1))}
        directions=np.array([points[a]-points[b] for a,b in pairs])
        directions/=np.linalg.norm(directions,axis=1)[:,None]
        edges.append(np.unique(np.round(directions,8),axis=0))
    axes=np.vstack((hulls[0].equations[:,:3],hulls[1].equations[:,:3],
                    np.cross(edges[0][:,None,:],edges[1][None,:,:]).reshape(-1,3)))
    lengths=np.linalg.norm(axes,axis=1)
    axes=axes[lengths>1e-8]/lengths[lengths>1e-8,None]
    axes=np.unique(np.round(axes,8),axis=0)
    a,b=first@axes.T,second@axes.T
    return float(np.maximum(a.min(0)-b.max(0),b.min(0)-a.max(0)).max())


def horizontal_grasp_axis(rotation):
    """A pitched tool still squeezes the prism along its horizontal wall normal."""
    frame = np.asarray(rotation,dtype=float)
    if frame.shape != (3,3) or not np.isfinite(frame).all():
        raise ValueError("Grasp orientation must be a finite 3x3 rotation")
    normal = frame[:,2].copy()
    normal[2] = 0.
    length = np.linalg.norm(normal)
    if length < 1e-6:
        raise ValueError("A vertical approach does not determine a horizontal wall normal")
    return normal/length


def paired_finger_plane(fingers, rotation, inward, contact):
    """Align the two leading finger surfaces with one wall, preserving tool pitch.

    Fingers are expressed in the real TCP frame. Their leading surfaces can be
    offset from the TCP; equalize them before adding explicit contact penetration.
    """
    inward = np.asarray(inward,dtype=float)
    inward /= np.linalg.norm(inward)
    def pose(angle):
        return Rotation.from_euler("z",angle).as_matrix() @ rotation
    def support(angle):
        frame = pose(angle)
        return [(points @ frame.T @ inward).max() for points in fingers]
    def difference(angle):
        values = support(angle)
        return values[0]-values[1]
    grid = np.linspace(-np.pi/4,np.pi/4,65)
    roots = []
    for a,b in zip(grid[:-1],grid[1:]):
        if difference(a)*difference(b) <= 0.:
            roots.append(brentq(difference,a,b,xtol=1e-12))
    if not roots:
        raise ValueError("No paired fingertip contact within the allowed wrist yaw correction")
    angle = min(roots,key=abs)
    frame = pose(angle)
    leading = []
    for points in fingers:
        world = points @ frame.T
        distances = world @ inward
        leading.append(world[distances > distances.max()-2e-5].mean(0))
    midpoint = np.mean(leading,axis=0)
    if abs(float((leading[0]-leading[1])@inward)) > 5e-5:
        raise ValueError("The two fingertip supports do not share a contact plane")
    return np.asarray(contact)-midpoint,frame,dict(
        yaw_correction_deg=float(np.degrees(angle)),tcp_contact_offset_m=midpoint.tolist(),
        support_span_m=float(np.linalg.norm(leading[0]-leading[1])))


def calibrated_finger_plane_motion(fingers, position, rotation, inward, contact, candidate):
    """Anchor a plane-preserving wrist motion to the measured starting pose.

    The geometric plane fit may move the TCP even at zero wrist rotation.
    Apply one rigid calibration transform to the entire planned motion so
    its first pose is the loaded pose, while retaining a shared finger plane.
    """
    baseline_p,baseline_r,baseline_report = paired_finger_plane(fingers,rotation,inward,contact)
    planned_p,planned_r,report = paired_finger_plane(fingers,candidate,inward,contact)
    calibration = np.asarray(rotation)@baseline_r.T
    calibrated_normal = calibration@np.asarray(inward,dtype=float)
    calibrated_normal /= np.linalg.norm(calibrated_normal)
    return (np.asarray(position)+calibration@(planned_p-baseline_p),calibration@planned_r,
            dict(report,normal=calibrated_normal.tolist(),
                 initial_plan_shift_m=float(np.linalg.norm(baseline_p-position)),
                 initial_plan_yaw_deg=baseline_report["yaw_correction_deg"]))


class FingerForceBalance:
    """Bounded demonstration-only feedback for two contacts on an exterior wall."""
    def __init__(self,fingers,rotation,inward, *, yaw_balance=True):
        self.fingers = fingers
        self.local_normal = rotation.T @ np.asarray(inward)
        self.compression = 0.
        self.compression_lower = -.002
        self.yaw = 0.
        self.target_force = 10.
        self.report = {}
        self.yaw_balance = yaw_balance

    def update(self,position,rotation,forces):
        normal = rotation @ self.local_normal
        force = np.abs(np.asarray(forces) @ normal)
        self.compression = float(np.clip(self.compression+np.clip(.0001*(self.target_force-force.sum()),-.00025,.00025),self.compression_lower,.015))
        balanced_rotation = self.balance_rotation(rotation,forces)
        self.report.update(target_force_n=self.target_force,compression_m=self.compression)
        return np.asarray(position)+normal*self.compression,balanced_rotation

    def balance_rotation(self,rotation,forces):
        """Restore two-finger contact independently of the shared squeeze controller."""
        normal = rotation @ self.local_normal
        force = np.abs(np.asarray(forces) @ normal)
        if not self.yaw_balance:
            # Closed tips support the two sides of a triangle vertex. They
            # are not separated contacts on one flat wall.
            self.report = dict(normal_forces_n=force.tolist(),yaw_correction_deg=0.)
            return rotation
        def difference(angle):
            frame = Rotation.from_euler("z",angle).as_matrix() @ rotation
            return ((self.fingers[0] @ frame.T @ normal).max()
                    -(self.fingers[1] @ frame.T @ normal).max())
        derivative = (difference(self.yaw+.001)-difference(self.yaw-.001))/.002
        if abs(derivative) < .025:
            raise ValueError("The two fingers have insufficient separation for force balancing")
        self.yaw = float(np.clip(self.yaw+np.clip(-.000015*(force[0]-force[1])/derivative,-.002,.002),-.12,.12))
        self.report = dict(normal_forces_n=force.tolist(),yaw_correction_deg=float(np.degrees(self.yaw)))
        return Rotation.from_euler("z",self.yaw).as_matrix() @ rotation


class PrismVertexForceBalance(FingerForceBalance):
    """Balance the two sloping vertex contacts by bounded transverse motion."""
    def __init__(self,fingers,rotation,inward,transverse,depth_derivative):
        super().__init__(fingers,rotation,inward,yaw_balance=False)
        if not np.isfinite(depth_derivative) or abs(depth_derivative)<.1:
            raise ValueError("Vertex force balancing needs distinct sloping contact boundaries")
        self.local_transverse = rotation.T@np.asarray(transverse,dtype=float)
        self.depth_derivative = float(depth_derivative)
        self.transverse = 0.
        # The steep low grasp can load one tip even at zero nominal
        # penetration. Permit a small outward correction before rebalancing.
        self.compression_lower = -.006

    def balance_position(self,position,rotation,forces):
        normal = rotation@self.local_normal
        force = np.abs(np.asarray(forces)@normal)
        # F0-F1 changes as -K*d(depth0-depth1)/dt. Move toward the
        # more deeply loaded finger's boundary to unload it and load its mate.
        step = .00005*(force[0]-force[1])/self.depth_derivative
        self.transverse = float(np.clip(self.transverse+np.clip(step,-.00015,.00015),-.005,.005))
        self.report.update(transverse_correction_m=self.transverse,
                           contact_depth_derivative=self.depth_derivative)
        return np.asarray(position)+(rotation@self.local_transverse)*self.transverse

    def update(self,position,rotation,forces):
        position,rotation = super().update(position,rotation,forces)
        return self.balance_position(position,rotation,forces),rotation


def prism_fingertip_pose(vertices, fingers, rotation, inward, preferred):
    """Find two simultaneous contacts on a convex Y-up prism.

    All inputs are in the cargo frame except finger vertices, which are in
    the TCP frame. Keep the preferred TCP height; clip each fingertip hull
    to the prism height before solving its horizontal contact boundary.
    """
    from scipy.spatial import ConvexHull
    vertices,rotation = np.asarray(vertices,dtype=float),np.asarray(rotation,dtype=float)
    preferred,inward = np.asarray(preferred,dtype=float),np.asarray(inward,dtype=float)
    if (vertices.ndim!=2 or vertices.shape[1]!=3 or rotation.shape!=(3,3)
            or preferred.shape!=(3,) or inward.shape!=(3,) or len(fingers)!=2
            or not all(np.isfinite(x).all() for x in (vertices,rotation,preferred,inward))):
        raise ValueError("Finite prism geometry, two fingertips and a 3D preferred pose are required")
    normal = inward[[0,2]].copy()
    if np.linalg.norm(normal)<1e-6:
        raise ValueError("Prism approach requires a horizontal component")
    normal /= np.linalg.norm(normal)
    tangent = np.array([-normal[1],normal[0]])
    transverse = float(preferred[[0,2]]@tangent)
    low,high = float(vertices[:,1].min()),float(vertices[:,1].max())
    polygon = np.unique(vertices[:,[0,2]],axis=0)
    polygon = polygon[ConvexHull(polygon).vertices]
    equations = []
    for finger in fingers:
        points = np.asarray(finger,dtype=float)@rotation.T
        points[:,1] += preferred[1]
        hull = ConvexHull(points)
        clipped = [p for p in points if low<=p[1]<=high]
        edges = {tuple(sorted((int(a),int(b)))) for face in hull.simplices
                 for a,b in zip(face,np.roll(face,-1))}
        for i,j in edges:
            a,b = points[i],points[j]
            for height in (low,high):
                if (a[1]-height)*(b[1]-height)<0:
                    clipped.append(a+(b-a)*(height-a[1])/(b[1]-a[1]))
        if len(clipped)<3:
            raise ValueError("No fingertip geometry within the prism height")
        projected = np.unique(np.round(np.asarray(clipped)[:,[0,2]],12),axis=0)
        projected = projected[ConvexHull(projected).vertices]
        forbidden = (polygon[:,None,:]-projected[None,:,:]).reshape(-1,2)
        equations.append(ConvexHull(forbidden).equations)
    def boundary(planes,value):
        lower,upper = -np.inf,np.inf
        for plane in planes:
            coefficient = plane[:2]@normal
            constant = plane[:2]@tangent*value+plane[2]
            if abs(coefficient)<1e-10:
                if constant>1e-9:
                    return None
            elif coefficient<0:
                lower = max(lower,-constant/coefficient)
            else:
                upper = min(upper,-constant/coefficient)
        return lower if lower<=upper and np.isfinite(lower) else None
    def difference(value):
        limits = [boundary(planes,value) for planes in equations]
        return None if any(x is None for x in limits) else limits[0]-limits[1]
    candidates = []
    value = difference(transverse)
    if value is not None and abs(value)<1e-8:
        candidates.append(transverse)
    grid = np.linspace(transverse-.04,transverse+.04,161)
    for a,b in zip(grid[:-1],grid[1:]):
        fa,fb = difference(a),difference(b)
        if fa is None or fb is None:
            continue
        if abs(fa)<1e-8:
            candidates.append(a)
        elif fa*fb<0:
            candidates.append(brentq(difference,a,b,xtol=1e-12))
    if not candidates:
        raise ValueError("No balanced two-fingertip prism contact within 40 mm")
    selected = min(candidates,key=lambda x:abs(x-transverse))
    depth = .5*sum(boundary(planes,selected) for planes in equations)
    point = normal*depth+tangent*selected
    below,above = difference(selected-1e-5),difference(selected+1e-5)
    derivative = None if below is None or above is None else float((above-below)/2e-5)
    return np.array([point[0],preferred[1],point[1]]),dict(
        transverse_adjustment_m=float(selected-transverse),
        transverse_direction=[float(tangent[0]),0.,float(tangent[1])],
        contact_depth_derivative=derivative,
        contact_depth_difference_m=float(difference(selected)))
