from __future__ import annotations

import os
from pathlib import Path
import random

from isaacsim.core.experimental.prims import GeomPrim
from pxr import Gf

from env.scene_manager.objects.physics_material import PhysicsMaterial
from env.scene_manager.objects.primitives import CubeMesh
from env.scene_manager.objects.rigid_body import RigidBody
from env.scene_manager.objects.sim_api import (
    as_batch,
    bind_physics_material,
    bind_visual_material,
    create_mdl_material,
    get_prim_at_path,
    unique_prim_path,
)


def resolve_path(path: str) -> str | None:
    if not path:
        return None
    candidate = Path(path).expanduser()
    return str(candidate.resolve()) if candidate.exists() else None


class Table:
    """RoboDojo support surface with authored collision and MDL material."""

    def __init__(
        self,
        prim_path: str,
        mdl_file_path: str,
        instance_config: dict,
        mdl_name: str = "Ceiling_Tiles",
        resolution: int = 10,
    ):
        if get_prim_at_path(prim_path) is None:
            CubeMesh(prim_path, position=Gf.Vec3f(0, 0, 0), resolution=resolution)
        self.prim = get_prim_at_path(prim_path)
        if self.prim is None:
            raise RuntimeError(f"Failed to create table at '{prim_path}'.")
        self.stage = self.prim.GetStage()
        self._prim_path = prim_path
        self.prim_path = prim_path
        parts = prim_path.split("/")
        self.category_name = parts[-2]
        self.instance_name = parts[-1]
        self.scale = instance_config.get("scale", [1.0, 1.0, 1.0])
        self.position = instance_config.get("default_pos", [0.0, 0.0, 0.0])
        self.orientation = instance_config.get("default_ori", [1.0, 0.0, 0.0, 0.0])
        self.is_static = bool(instance_config.get("static", True))
        self.mass = float(instance_config.get("mass", 0.05))
        self._default_linear_velocity = [0.0, 0.0, 0.0]
        self._default_angular_velocity = [0.0, 0.0, 0.0]

        self._geom = GeomPrim(
            prim_path,
            translations=as_batch(self.position),
            orientations=as_batch(self.orientation),
            scales=as_batch(self.scale),
            reset_xform_op_properties=True,
            apply_collision_apis=True,
        )
        self._geom.set_collision_approximations(["convexDecomposition"])
        self.physics_material_path = unique_prim_path(f"{prim_path}/physics_material")
        self.physics_material = PhysicsMaterial(
            prim_path=self.physics_material_path,
            static_friction=0.8,
            dynamic_friction=0.8,
            restitution=0,
        )
        self._rigid = None
        if not self.is_static:
            bind_physics_material(prim_path, self.physics_material_path)
            self._rigid = RigidBody(prim_path, masses=[max(self.mass, 0.05)])

        self.mdl_file_path = mdl_file_path
        self.mdl_name = mdl_name
        self.instance_config = instance_config
        resolved_mdl_path = resolve_path(mdl_file_path)
        if resolved_mdl_path:
            name = mdl_name or os.path.splitext(os.path.basename(resolved_mdl_path))[0]
            self.materials_prim_path = unique_prim_path(f"{prim_path}/Material")
            create_mdl_material(resolved_mdl_path, name, self.materials_prim_path)
            bind_visual_material(prim_path, self.materials_prim_path)
            self.visual_material_path = self.materials_prim_path

    def apply_saved_pose(self):
        source = self._rigid or self._geom
        source.set_local_poses(translations=as_batch(self.position), orientations=as_batch(self.orientation))
        self._geom.set_local_scales(as_batch(self.scale))
        self._apply_default_velocities()

    def relocate_offscreen(self):
        far = tuple(100000.0 + random.uniform(-1000.0, 1000.0) for _ in range(3))
        source = self._rigid or self._geom
        source.set_local_poses(translations=as_batch(far), orientations=as_batch(self.orientation))
        self._geom.set_local_scales(as_batch(self.scale))
        self._apply_default_velocities()

    def _apply_default_velocities(self):
        if self._rigid is not None:
            self._rigid.set_velocities(
                linear_velocities=as_batch(self._default_linear_velocity),
                angular_velocities=as_batch(self._default_angular_velocity),
            )
