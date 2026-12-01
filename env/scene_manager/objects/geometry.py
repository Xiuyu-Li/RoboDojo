import random

from isaacsim.core.experimental.prims import GeomPrim
import numpy as np
from omegaconf import DictConfig
from pxr import UsdPhysics
import torch

from env.scene_manager.objects.physics_material import PhysicsMaterial
from env.scene_manager.objects.physics_utils import enable_collision_tree, enable_contact_report, set_kinematic_body
from env.scene_manager.objects.rigid_body import RigidBody
from env.scene_manager.objects.sim_api import (
    add_reference_to_stage,
    as_batch,
    bind_physics_material,
    bind_visual_material,
    create_preview_surface,
    get_prim_at_path,
    single_value,
    to_numpy,
    unique_prim_path,
)


class GeometryObject:
    """Static or kinematic RoboDojo geometry using Sim 6.2 public prims."""

    def __init__(
        self,
        prim_path: str,
        usd_path: str,
        inst_config: DictConfig,
        env_origin: torch.Tensor,
        default_pos: tuple,
        default_ori: tuple,
        scale: tuple,
        primitive_type: str = None,
    ):
        self.prim = add_reference_to_stage(usd_path, prim_path) if usd_path else get_prim_at_path(prim_path)
        if self.prim is None:
            raise RuntimeError(f"Failed to resolve geometry '{usd_path or prim_path}' at '{prim_path}'.")
        self.stage = self.prim.GetStage()
        self.env_origin = to_numpy(env_origin).reshape(-1)[:3]
        self._prim_path = prim_path
        self.prim_path = prim_path
        self.usd_prim_path = prim_path
        self.usd_path = usd_path
        parts = prim_path.split("/")
        self.category_name = parts[-2]
        self.instance_name = parts[-1]
        self.primitive_type = primitive_type
        self.instance_config = inst_config
        self.visual_config = inst_config.get("visual", {})
        self.physics_config = inst_config.get("physics", {})
        self.default_pos = tuple(default_pos)
        self.default_ori = tuple(default_ori)
        self.scale = tuple(scale)
        collision = bool(self.physics_config.get("collision", False))
        if self.prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(self.prim).CreateRigidBodyEnabledAttr().Set(False)
        if collision:
            enable_collision_tree(self.prim)
        self._geom = GeomPrim(
            prim_path,
            translations=as_batch(default_pos),
            orientations=as_batch(default_ori),
            scales=as_batch(scale),
            reset_xform_op_properties=True,
        )
        self._rigid = None
        if self.physics_config.get("kinematic", False):
            set_kinematic_body(self.prim)
            self._rigid = RigidBody(prim_path)
        if self.physics_config.get("contact_report", False):
            enable_contact_report(self.prim, threshold=0.0, include_colliders=True)
        self.physics_material = PhysicsMaterial(
            prim_path=f"{prim_path}/physics_material",
            static_friction=self.physics_config.get("static_friction", 0.0),
            dynamic_friction=self.physics_config.get("dynamic_friction", 0.0),
            restitution=self.physics_config.get("restitution", 0.5),
            config=self.physics_config,
        )
        if collision:
            bind_physics_material(prim_path, self.physics_material._prim_path)
        self._geom.set_visibilities([self.visual_config.get("visible", True)])
        self._current_color = self.visual_config.get("color")
        if self._current_color is not None:
            self.color_material_path = unique_prim_path(f"{prim_path}/Looks/color_material")
            create_preview_surface(self.color_material_path, self._current_color)
            bind_visual_material(prim_path, self.color_material_path)
        elif self.visual_config.get("visual_usd_path"):
            self._apply_visual_material(self.visual_config.visual_usd_path)
        elif not usd_path:
            material_path = f"{prim_path}/Looks/default_material"
            create_preview_surface(material_path)
            bind_visual_material(prim_path, material_path)

    def _apply_visual_material(self, material_path):
        material_root = unique_prim_path(f"{self.usd_prim_path}/visual_material")
        add_reference_to_stage(material_path, material_root)
        reference = get_prim_at_path(material_root)
        children = list(reference.GetChildren()) if reference is not None else []
        if not children:
            raise RuntimeError(f"Material USD '{material_path}' has no child material.")
        bind_visual_material(self._prim_path, children[0].GetPath().pathString)
        self.visual_material_path = children[0].GetPath().pathString

    def initialize(self):
        pass

    def get_world_pose(self):
        source = self._rigid or self._geom
        return tuple(single_value(value) for value in source.get_world_poses())

    def set_world_pose(self, position=None, orientation=None):
        source = self._rigid or self._geom
        source.set_world_poses(
            positions=None if position is None else as_batch(position),
            orientations=None if orientation is None else as_batch(orientation),
        )

    def get_local_pose(self):
        source = self._rigid or self._geom
        return tuple(single_value(value) for value in source.get_local_poses())

    def set_local_pose(self, translation=None, orientation=None):
        source = self._rigid or self._geom
        source.set_local_poses(
            translations=None if translation is None else as_batch(translation),
            orientations=None if orientation is None else as_batch(orientation),
        )

    def set_local_scale(self, scale):
        self._geom.set_local_scales(as_batch(scale))

    def apply_saved_pose(self):
        self.set_local_pose(self.default_pos, self.default_ori)
        self.set_local_scale(self.scale)

    def relocate_offscreen(self):
        far = tuple(100000.0 + random.uniform(-1000.0, 1000.0) for _ in range(3))
        self.set_local_pose(far, self.default_ori)
        self.set_local_scale(self.scale)

    def get_state(self, is_relative: bool = False):
        position, orientation = self.get_world_pose()
        position = to_numpy(position).reshape(3)
        orientation = to_numpy(orientation).reshape(4)
        if is_relative:
            position = position - self.env_origin
        return {"root_pose": torch.as_tensor(np.concatenate([position, orientation]), dtype=torch.float32)}

    def destroy(self):
        self._geom.set_visibilities([False])
        if self._rigid is not None and self._rigid.view is not None:
            self._rigid.set_property("disable_simulations", True)
        self._geom.set_enabled_collisions([False])
