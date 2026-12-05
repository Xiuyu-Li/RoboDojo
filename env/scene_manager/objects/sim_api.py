"""Small Isaac Lab / Isaac Sim 6.2 API helpers for scene domain objects.

Public RoboDojo transforms use WXYZ quaternions. Isaac Lab spawners use XYZW,
while the Sim 6.2 experimental prim wrappers use WXYZ. Keep conversions at the
spawner boundary instead of leaking Lab's convention into task and reward code.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.utils.string import find_unique_string_name
from isaacsim.core.experimental.materials import PreviewSurfaceMaterial
import numpy as np
from pxr import Gf, Usd, UsdShade
import torch
import warp as wp


def get_current_stage():
    return sim_utils.get_current_stage()


def get_prim_at_path(prim_path: str):
    prim = get_current_stage().GetPrimAtPath(str(prim_path))
    return prim if prim.IsValid() else None


def is_prim_path_valid(prim_path: str) -> bool:
    return get_prim_at_path(prim_path) is not None


def add_reference_to_stage(usd_path: str, prim_path: str):
    existing = get_prim_at_path(prim_path)
    if existing is not None:
        return existing
    return sim_utils.create_prim(prim_path=prim_path, usd_path=usd_path)


def delete_prim(prim_path: str) -> bool:
    return sim_utils.delete_prim(prim_path)


def unique_prim_path(initial_name: str) -> str:
    return find_unique_string_name(initial_name, lambda path: not is_prim_path_valid(path))


def wxyz_to_xyzw(quaternion) -> tuple[float, float, float, float]:
    w, x, y, z = (float(value) for value in quaternion)
    return (x, y, z, w)


def to_numpy(value) -> np.ndarray:
    """Convert Warp, Torch, USD array, and NumPy values to a CPU array."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if isinstance(value, wp.array):
        if str(value.device).startswith("cuda"):
            return wp.to_torch(value).detach().cpu().numpy()
        return value.numpy()
    return np.asarray(value)


def single_value(value):
    """Return one prim value as NumPy on CPU or Torch on CUDA."""
    if isinstance(value, wp.array):
        if str(value.device).startswith("cuda"):
            return wp.to_torch(value)[0]
        return value.numpy()[0]
    if isinstance(value, torch.Tensor):
        return value[0]
    return np.asarray(value)[0]


def as_batch(value) -> np.ndarray:
    array = to_numpy(value)
    return array.reshape((1,) + array.shape) if array.ndim == 1 else array


def pose_matrix(position, orientation):
    """Build a USD transform from an XYZ position and WXYZ orientation."""
    w, x, y, z = to_numpy(orientation).reshape(4).tolist()
    matrix = Gf.Matrix4d(1).SetRotate(Gf.Quatd(w, x, y, z))
    return matrix.SetTranslateOnly(Gf.Vec3d(*to_numpy(position).reshape(3).tolist()))


def matrix_pose(matrix):
    """Extract XYZ position and WXYZ orientation from a USD transform."""
    rotation = matrix.RemoveScaleShear().ExtractRotationQuat()
    return np.asarray(matrix.ExtractTranslation(), dtype=np.float32), np.asarray(
        [rotation.GetReal(), *rotation.GetImaginary()], dtype=np.float32
    )


def create_preview_surface(prim_path: str, color=None) -> PreviewSurfaceMaterial:
    if not is_prim_path_valid(prim_path):
        cfg = sim_utils.PreviewSurfaceCfg(
            diffuse_color=tuple(float(v) for v in color) if color is not None else (0.18, 0.18, 0.18)
        )
        cfg.func(prim_path, cfg)
    material = PreviewSurfaceMaterial(prim_path)
    if color is not None:
        material.set_input_values("diffuseColor", np.asarray(color, dtype=np.float32).reshape(1, 3))
    return material


def create_mdl_material(mdl_path: str, mdl_name: str, prim_path: str) -> None:
    if is_prim_path_valid(prim_path):
        delete_prim(prim_path)
    cfg = sim_utils.MdlFileCfg(mdl_path=mdl_path)
    cfg.func(prim_path, cfg)
    shader = UsdShade.Shader(get_prim_at_path(f"{prim_path}/Shader"))
    shader.SetSourceAssetSubIdentifier(mdl_name, "mdl")


def bind_visual_material(prim_path: str, material_path: str) -> None:
    sim_utils.bind_visual_material(prim_path, material_path, stronger_than_descendants=True)


def bind_physics_material(prim_path: str, material_path: str) -> None:
    sim_utils.bind_physics_material(prim_path, material_path, stronger_than_descendants=True)


def mesh_world_geometry(mesh_prim) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return authored mesh points in world/local frames and its WXYZ pose."""
    from pxr import UsdGeom

    points_local = np.asarray(UsdGeom.Mesh(mesh_prim).GetPointsAttr().Get(), dtype=np.float32)
    transform = UsdGeom.Xformable(mesh_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    points_world = np.asarray(
        [tuple(transform.Transform(point.tolist())) for point in points_local], dtype=np.float32
    ).reshape(-1, 3)
    rotation = transform.ExtractRotationQuat()
    position = np.asarray(transform.ExtractTranslation(), dtype=np.float32)
    orientation = np.asarray([rotation.GetReal(), *rotation.GetImaginary()], dtype=np.float32)
    return points_world, points_local, position, orientation
