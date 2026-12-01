import random

from isaacsim.core.experimental.prims import XformPrim
import numpy as np
from omegaconf import DictConfig
from pxr import Usd, UsdGeom
import torch

from env.scene_manager.layout_manager import LayoutManager
from env.scene_manager.objects.sim_api import (
    add_reference_to_stage,
    as_batch,
    mesh_world_geometry,
    single_value,
    to_numpy,
)


class DynamicObject:
    """Transform-only USD asset with no RoboDojo-authored rigid body."""

    def __init__(
        self,
        prim_path: str,
        usd_path: str,
        inst_config: DictConfig,
        env_origin: torch.Tensor,
        default_pos: tuple,
        default_ori: tuple,
        scale: tuple,
    ):
        if not usd_path:
            raise ValueError("DynamicObject requires a valid usd_path.")
        self.prim = add_reference_to_stage(usd_path, prim_path)
        if self.prim is None:
            raise RuntimeError(f"Failed to load USD from {usd_path} to {prim_path}")
        self.stage = self.prim.GetStage()
        self._prim_path = prim_path
        self.prim_path = prim_path
        self.usd_prim_path = prim_path
        self.usd_path = usd_path
        parts = prim_path.split("/")
        self.category_name = parts[-2]
        self.instance_name = parts[-1]
        try:
            self.model_name, self.model_id = LayoutManager.decode_inst_name(self.instance_name)
        except ValueError:
            self.model_name, self.model_id = self.instance_name, None
        self.instance_config = inst_config
        self.visual_config = inst_config.get("visual", {})
        self.physics_config = inst_config.get("physics", {})
        self.env_origin = to_numpy(env_origin).reshape(-1)[:3].tolist()
        self.default_pos = tuple(default_pos)
        self.default_ori = tuple(default_ori)
        self.scale = tuple(scale)
        self.visible = self.visual_config.get("visible")
        self._xform = XformPrim(
            prim_path,
            translations=as_batch(default_pos),
            orientations=as_batch(default_ori),
            scales=as_batch(scale),
            reset_xform_op_properties=True,
        )

    def initialize(self):
        pass

    def get_world_pose(self):
        return tuple(single_value(value) for value in self._xform.get_world_poses())

    def get_local_pose(self):
        return tuple(single_value(value) for value in self._xform.get_local_poses())

    def set_local_pose(self, translation=None, orientation=None):
        self._xform.set_local_poses(
            translations=None if translation is None else as_batch(translation),
            orientations=None if orientation is None else as_batch(orientation),
        )

    def set_world_pose(self, position=None, orientation=None):
        self._xform.set_world_poses(
            positions=None if position is None else as_batch(position),
            orientations=None if orientation is None else as_batch(orientation),
        )

    def set_local_scale(self, scale):
        self._xform.set_local_scales(as_batch(scale))

    def _find_first_mesh_in_hierarchy(self, prim_path):
        root = self.stage.GetPrimAtPath(prim_path)
        for prim in Usd.PrimRange(root):
            if prim.IsA(UsdGeom.Mesh):
                return prim
        return None

    def sample_mesh_vertices(self):
        mesh = self._find_first_mesh_in_hierarchy(self._prim_path)
        if mesh is None:
            return np.array([]), np.array([]), None, None
        return mesh_world_geometry(mesh)

    def get_bbox(self, is_relative: bool = True):
        _, points_local, position, orientation = self.sample_mesh_vertices()
        if points_local.size == 0:
            position, orientation = self.get_world_pose()
            position = to_numpy(position)
            bbox = np.zeros(6, dtype=np.float32)
        else:
            bbox = np.concatenate([points_local.min(axis=0), points_local.max(axis=0)])
        if is_relative:
            position = position - np.asarray(self.env_origin)
        return position, orientation, bbox

    def apply_saved_pose(self):
        self.set_local_pose(self.default_pos, self.default_ori)
        self.set_local_scale(self.scale)

    def relocate_offscreen(self):
        far = tuple(100000.0 + random.uniform(-1000.0, 1000.0) for _ in range(3))
        self.set_local_pose(far, self.default_ori)
        self.set_local_scale(self.scale)
