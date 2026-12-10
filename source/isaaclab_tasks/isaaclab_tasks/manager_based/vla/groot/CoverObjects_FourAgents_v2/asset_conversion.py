"""Cache standalone USD meshes on the server; preserve the supplied OBJ coordinates.

The original cargo USDs reference OBJ payloads that a plain USD stage cannot read.
These simple task meshes use one untextured material per file. No mesh decimation,
unit conversion, centering or convexification is performed here. The explicitly
approved triangle clearance adjustment affects only its generated inner walls.
"""
import hashlib
import math
import json
from pathlib import Path

from .paths import RUN_ROOT, artifact_path


def read_obj(path):
    vertices, normals, indices, normal_indices, counts = [], [], [], [], []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] in ("v", "vn"):
            vector = tuple(map(float, parts[1:4]))
            if len(vector) != 3 or not all(math.isfinite(x) for x in vector):
                raise ValueError("Invalid OBJ vertex/normal")
            (vertices if parts[0] == "v" else normals).append(vector)
        elif parts[0] == "f":
            if len(parts) < 4:
                raise ValueError("OBJ face needs at least three vertices")
            counts.append(len(parts) - 1)
            for corner in parts[1:]:
                fields = corner.split("/")
                value = int(fields[0])
                indices.append(value - 1 if value > 0 else len(vertices) + value)
                if len(fields) > 2 and fields[2]:
                    value = int(fields[2])
                    normal_indices.append(value - 1 if value > 0 else len(normals) + value)
    if not vertices or not counts or any(i < 0 or i >= len(vertices) for i in indices):
        raise ValueError("OBJ contains no valid mesh")
    if normal_indices and (len(normal_indices) != len(indices)
                           or any(i < 0 or i >= len(normals) for i in normal_indices)):
        raise ValueError("Partial or invalid OBJ normals")
    return vertices, counts, indices, [normals[i] for i in normal_indices]


def triangle_clearance_vertices(vertices, object_vertices, *, clearance_m=.002, scale=.25):
    """Move inner triangle planes to exactly the requested object clearance; keep exterior/Y."""
    import numpy as np
    from scipy.spatial import ConvexHull
    original = np.asarray(vertices,dtype=float)
    points = np.unique(original[:,[0,2]],axis=0)*scale
    outer_hull = ConvexHull(points)
    inner = points[[i for i in range(len(points)) if i not in outer_hull.vertices]]
    if len(inner) != 3 or len(outer_hull.vertices) != 3:
        raise ValueError("The triangle clearance transform requires nested triangular prisms")
    planes = ConvexHull(inner).equations
    normals = planes[:,:2]
    object_points = np.asarray(object_vertices)[:,[0,2]]*scale
    constants = -(object_points @ normals.T).max(axis=0)-clearance_m
    replacements = {}
    for point in inner:
        incident = np.flatnonzero(np.abs(normals@point+planes[:,2]) < 1e-7)
        if len(incident) != 2:
            raise ValueError("Unexpected triangle vertex adjacency")
        changed = np.linalg.solve(normals[incident],-constants[incident])
        if (outer_hull.equations[:,:2]@changed+outer_hull.equations[:,2]).max() >= -.001:
            raise ValueError("Requested clearance would leave an outer wall thinner than 1 mm")
        replacements[tuple(point)] = changed/scale
    result = original.copy()
    for i,point in enumerate(original[:,[0,2]]*scale):
        if tuple(point) in replacements:
            result[i,[0,2]] = replacements[tuple(point)]
    return result.tolist()


def standalone_mesh(source, *, triangle_clearance_m=0.):
    source = Path(source)
    material = source.with_suffix(".mtl")
    options = {"export":"coverobjects_obj_export_v2", "triangle_clearance_m":triangle_clearance_m}
    object_source = source.with_name("TriangleObject.obj") if triangle_clearance_m else None
    if triangle_clearance_m and source.stem != "TriangleCase":
        raise ValueError("Clearance adjustment is authorized only for the triangle cover")
    digest = hashlib.sha256(source.read_bytes() + (material.read_bytes() if material.exists() else b"")
                            + (object_source.read_bytes() if object_source else b"")
                            + json.dumps(options,sort_keys=True).encode()).hexdigest()
    output = artifact_path(RUN_ROOT / "cache/meshes" / digest / (source.stem + ".usda"))
    if output.exists():
        return str(output)
    from pxr import Gf, Usd, UsdGeom
    vertices, counts, indices, normals = read_obj(source)
    if triangle_clearance_m:
        vertices = triangle_clearance_vertices(vertices, read_obj(object_source)[0], clearance_m=triangle_clearance_m)
    color = (0.7, 0.7, 0.7)
    if material.exists():
        for line in material.read_text().splitlines():
            parts = line.split()
            if parts and parts[0].startswith("map_"):
                raise ValueError("Textured assets require an explicit texture-preserving converter")
            if parts and parts[0] == "Kd":
                color = tuple(map(float, parts[1:4]))
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Asset")
    root.GetPrim().SetCustomData({"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(), **options})
    stage.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/Asset/Mesh")
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in vertices])
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if normals:
        mesh.CreateNormalsAttr([Gf.Vec3f(*n) for n in normals])
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateExtentAttr([Gf.Vec3f(*(min(v[i] for v in vertices) for i in range(3))),
                           Gf.Vec3f(*(max(v[i] for v in vertices) for i in range(3)))])
    stage.GetRootLayer().Save()
    output.with_suffix(".provenance.json").write_text(json.dumps({"source":str(source),
        "source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"cache_digest":digest,
        "outer_dimensions_preserved":True, **options},indent=2))
    return str(output)
