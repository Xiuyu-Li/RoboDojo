import random

import numpy as np
from omegaconf import DictConfig
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull, QhullError
import torch

from env.scene_manager.layout_manager import LayoutManager
from env.scene_manager.objects.physics_material import PhysicsMaterial
from env.scene_manager.objects.physics_utils import (
    disable_nested_rigid_bodies,
    enable_collision_tree,
    enable_contact_report,
    get_or_apply_api,
    set_kinematic_body,
)
from env.scene_manager.objects.rigid_body import RigidBody
from env.scene_manager.objects.sim_api import (
    add_reference_to_stage,
    as_batch,
    get_prim_at_path,
    mesh_world_geometry,
    single_value,
    to_numpy,
    unique_prim_path,
)

MIN_RIGID_MASS = 0.05
MAX_RIGID_MASS = 0.5


class RigidObject:
    """RoboDojo rigid body with USD authoring and live PhysX state."""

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
        prim = add_reference_to_stage(usd_path, prim_path) if usd_path else get_prim_at_path(prim_path)
        if prim is None:
            raise RuntimeError(f"Failed to resolve rigid asset '{usd_path or prim_path}' at '{prim_path}'.")
        self.stage = prim.GetStage()
        self.prim = prim
        self._prim_path = prim_path
        self.prim_path = prim_path
        self.usd_prim_path = prim_path
        self.usd_path = usd_path
        parts = prim_path.split("/")
        self.category_name = parts[-2]
        self.instance_name = parts[-1]
        self.model_name, self.model_id = LayoutManager.decode_inst_name(self.instance_name)
        self.instance_config = inst_config
        self.visual_config = inst_config.get("visual", {})
        self.physics_config = inst_config.get("physics", {})
        self.env_origin = to_numpy(env_origin).reshape(-1)[:3].tolist()
        self.default_pos = tuple(default_pos)
        self.default_ori = tuple(default_ori)
        self.scale = tuple(scale)
        self.visible = self.visual_config.get("visible", True)
        self._default_linear_velocity = [0.0, 0.0, 0.0]
        self._default_angular_velocity = [0.0, 0.0, 0.0]

        self._mass_api_prim = self._find_mass_api_prim()
        self._asset_mass = self._read_asset_mass()
        self._asset_diagonal_inertia = self._read_asset_diagonal_inertia()
        self._asset_center_of_mass = self._read_mass_attribute("GetCenterOfMassAttr")
        self._asset_principal_axes = self._read_mass_attribute("GetPrincipalAxesAttr")
        configured_mass = self.physics_config.get("mass")
        initial_mass = configured_mass if configured_mass is not None else self._asset_mass
        self.mass = self._clamp_mass(initial_mass if initial_mass is not None else MAX_RIGID_MASS)

        disable_nested_rigid_bodies(prim)
        if self.physics_config.get("collision", False):
            enable_collision_tree(prim)
        self.physics_material_path = unique_prim_path(f"{prim_path}/physics_material")
        self.physics_material = PhysicsMaterial(
            prim_path=self.physics_material_path,
            static_friction=self.physics_config.get("static_friction", 0.5),
            dynamic_friction=self.physics_config.get("dynamic_friction", 0.5),
            restitution=self.physics_config.get("restitution", 0.0),
            config=self.physics_config,
        )
        from env.scene_manager.objects.sim_api import bind_physics_material

        bind_physics_material(prim_path, self.physics_material_path)
        self._write_mass_to_usd(self.mass)
        self._rigid = RigidBody(
            prim_path,
            translations=as_batch(self.default_pos),
            orientations=as_batch(self.default_ori),
            scales=as_batch(self.scale),
            masses=[self.mass],
            reset_xform_op_properties=True,
        )
        if self.physics_config.get("kinematic", False):
            set_kinematic_body(prim)
        if self.physics_config.get("contact_report", False):
            enable_contact_report(prim, threshold=0.0, include_colliders=False)
        self._rigid.prim.set_visibilities([self.visible])
        self._mass_inertia_synced = False

    def initialize(self):
        self._sync_mass_properties()

    @property
    def _physics_ready(self) -> bool:
        return self._rigid.view is not None

    def get_world_pose(self):
        return tuple(single_value(value) for value in self._rigid.get_world_poses())

    def set_world_pose(self, position=None, orientation=None):
        self._rigid.set_world_poses(
            positions=None if position is None else as_batch(position),
            orientations=None if orientation is None else as_batch(orientation),
        )

    def get_local_pose(self):
        return tuple(single_value(value) for value in self._rigid.get_local_poses())

    def set_local_pose(self, translation=None, orientation=None):
        self._rigid.set_local_poses(
            translations=None if translation is None else as_batch(translation),
            orientations=None if orientation is None else as_batch(orientation),
        )

    def set_local_scale(self, scale):
        self._rigid.prim.set_local_scales(as_batch(scale))

    def get_local_scale(self):
        return single_value(self._rigid.prim.get_local_scales())

    def get_world_scale(self):
        return single_value(self._rigid.prim.get_world_scales())

    def get_linear_velocity(self):
        return single_value(self._rigid.get_velocities()[0])

    def get_angular_velocity(self):
        return single_value(self._rigid.get_velocities()[1])

    def get_com_local(self) -> np.ndarray:
        if not self._physics_ready:
            return np.zeros(3, dtype=np.float32)
        return to_numpy(self._rigid.view.get_coms()).reshape(1, 7)[0, :3]

    def set_linear_velocity(self, velocity):
        self._rigid.set_velocities(linear_velocities=as_batch(velocity))

    def set_angular_velocity(self, velocity):
        self._rigid.set_velocities(angular_velocities=as_batch(velocity))

    def set_default_state(self, linear_velocity=None, angular_velocity=None):
        if linear_velocity is not None:
            self._default_linear_velocity = list(to_numpy(linear_velocity).reshape(-1)[:3])
        if angular_velocity is not None:
            self._default_angular_velocity = list(to_numpy(angular_velocity).reshape(-1)[:3])

    def _get_object_transform(self, device=None):
        position, orientation = self.get_local_pose()
        device = device or (position.device if isinstance(position, torch.Tensor) else "cpu")
        return (
            torch.as_tensor(position, dtype=torch.float32, device=device).squeeze()[:3],
            torch.as_tensor(orientation, dtype=torch.float32, device=device).squeeze()[:4],
            device,
        )

    def _find_mass_api_prim(self):
        root = self.stage.GetPrimAtPath(self._prim_path)
        for prim in Usd.PrimRange(root):
            if prim.HasAPI(UsdPhysics.MassAPI):
                return prim
        return None

    def _read_mass_attribute(self, getter_name):
        if self._mass_api_prim is None:
            return None
        api = UsdPhysics.MassAPI.Get(self.stage, self._mass_api_prim.GetPath())
        return getattr(api, getter_name)().Get()

    def _read_asset_mass(self):
        value = self._read_mass_attribute("GetMassAttr")
        return float(value) if value is not None and float(value) > 0.0 else None

    def _read_asset_diagonal_inertia(self):
        value = self._read_mass_attribute("GetDiagonalInertiaAttr")
        if value is None or not any(float(component) > 0.0 for component in value):
            return None
        return value

    def _write_mass_to_usd(self, mass):
        prim = self.stage.GetPrimAtPath(self._prim_path)
        api = get_or_apply_api(prim, UsdPhysics.MassAPI)
        previous_mass = api.GetMassAttr().Get()
        previous_inertia = api.GetDiagonalInertiaAttr().Get()
        api.CreateMassAttr().Set(float(mass))
        if previous_mass and previous_inertia is not None and float(previous_mass) > 0.0:
            ratio = float(mass) / float(previous_mass)
            api.CreateDiagonalInertiaAttr().Set(
                Gf.Vec3f(*(np.asarray(previous_inertia, dtype=np.float32) * ratio).tolist())
            )
        self._mass_api_prim = prim

    def _sync_mass_properties(self):
        if self._mass_inertia_synced or not self._physics_ready:
            return
        current_mass = float(to_numpy(self._rigid.view.get_masses()).reshape(-1)[0])
        inertia = to_numpy(self._rigid.view.get_inertias()).reshape(1, 9).copy()
        if self._asset_diagonal_inertia is not None and self._asset_mass:
            diagonal = np.asarray(self._asset_diagonal_inertia) * (self.mass / self._asset_mass)
            inertia[0] = self._usd_inertia_attributes_to_matrix(diagonal, self._asset_principal_axes).reshape(9)
        elif current_mass > 0.0 and not np.isclose(current_mass, self.mass):
            inertia[0] *= self.mass / current_mass
        self._rigid.set_property("masses", self.mass)
        self._rigid.set_property("inertias", inertia)
        self._mass_inertia_synced = True

    def set_mass(self, mass: float):
        mass = self._clamp_mass(mass)
        previous_mass = self.mass
        if self._physics_ready:
            inertia = to_numpy(self._rigid.view.get_inertias()).reshape(1, 9).copy()
            if previous_mass > 0.0:
                inertia[0] *= mass / previous_mass
            self._rigid.set_property("masses", mass)
            self._rigid.set_property("inertias", inertia)
        else:
            self._write_mass_to_usd(mass)
        self.mass = mass
        self._mass_inertia_synced = self._physics_ready

    @staticmethod
    def _clamp_mass(mass):
        return min(max(float(mass), MIN_RIGID_MASS), MAX_RIGID_MASS)

    @staticmethod
    def _usd_inertia_attributes_to_matrix(diagonal_inertia, principal_axes=None):
        diagonal = np.asarray(diagonal_inertia, dtype=np.float64).reshape(3)
        if principal_axes is None:
            return np.diag(diagonal)
        w = float(principal_axes.GetReal())
        x, y, z = (float(value) for value in principal_axes.GetImaginary())
        norm = np.sqrt(w * w + x * x + y * y + z * z)
        if norm < 1e-12:
            return np.diag(diagonal)
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
        rotation = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ]
        )
        return rotation @ np.diag(diagonal) @ rotation.T

    @property
    def local_collision_vertices(self):
        root = self.stage.GetPrimAtPath(self._prim_path)
        xforms = UsdGeom.XformCache()
        vertices = []
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                continue
            points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            if not points:
                continue
            matrix = np.asarray(xforms.ComputeRelativeTransform(prim, root)[0])
            vertices.append(np.asarray(points) @ matrix[:3, :3] + matrix[3, :3])
        if not vertices:
            return np.empty((0, 3))
        points = np.concatenate(vertices) * np.asarray(self.scale)
        try:
            return points[ConvexHull(points).vertices]
        except QhullError:
            return points

    def _find_first_mesh_in_hierarchy(self, prim_path):
        root = self.stage.GetPrimAtPath(prim_path)
        for prim in Usd.PrimRange(root):
            if prim.IsA(UsdGeom.Mesh):
                return prim.GetPath().pathString
        return None

    def sample_mesh_vertices(self):
        mesh_path = self._find_first_mesh_in_hierarchy(self._prim_path)
        if mesh_path is None:
            return np.array([]), np.array([]), None, None
        return mesh_world_geometry(self.stage.GetPrimAtPath(mesh_path))

    def get_bbox(self, is_relative=True):
        points_world, points_local, position, orientation = self.sample_mesh_vertices()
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
        self._apply_default_velocities()

    def relocate_offscreen(self):
        far = tuple(100000.0 + random.uniform(-1000.0, 1000.0) for _ in range(3))
        self.set_local_pose(far, self.default_ori)
        self.set_local_scale(self.scale)
        self._apply_default_velocities()

    def _apply_default_velocities(self):
        self.set_linear_velocity(self._default_linear_velocity)
        self.set_angular_velocity(self._default_angular_velocity)

    def destroy(self):
        if self._physics_ready:
            self._rigid.set_property("disable_gravities", True)
            self._rigid.set_property("disable_simulations", True)
        self._rigid.prim.set_visibilities([False])
        for prim in Usd.PrimRange(self.prim):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
