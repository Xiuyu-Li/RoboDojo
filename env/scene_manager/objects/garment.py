import random

from isaaclab.assets import DeformableObject, DeformableObjectCfg
import isaaclab.sim as sim_utils
from isaaclab.sim.schemas import OmniPhysicsDeformableBodyCfg, UsdPhysicsCollisionCfg
from isaaclab_physx.sim.schemas import (
    PhysxCollisionCfg,
    PhysxDeformableBodyCfg,
    PhysxSurfaceDeformableBodyCfg,
)
from isaaclab_physx.sim.spawners.materials import PhysxSurfaceDeformableBodyMaterialCfg
import numpy as np
from omegaconf import DictConfig
from pxr import Usd, UsdGeom, Vt
import torch

from env.scene_manager.objects.garment_mesh import weld_surface_vertices
from env.scene_manager.objects.sim_api import (
    add_reference_to_stage,
    bind_visual_material,
    create_preview_surface,
    get_prim_at_path,
    to_numpy,
    unique_prim_path,
    wxyz_to_xyzw,
)


def _quat_wxyz_to_matrix(quaternion) -> np.ndarray:
    w, x, y, z = np.asarray(quaternion, dtype=np.float64).reshape(4)
    norm = np.linalg.norm([w, x, y, z])
    if norm == 0.0:
        return np.eye(3)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class GarmentObject:
    """Native PhysX surface deformable with original render-mesh landmarks."""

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
        if primitive_type not in (None, "Plane"):
            raise ValueError(f"Garment '{prim_path}' only supports Plane primitives, got '{primitive_type}'.")
        self.usd_prim_path = prim_path
        self._prim_path = prim_path
        self.prim_path = prim_path
        self.usd_path = usd_path
        self.instance_config = inst_config
        self.visual_cfg = inst_config.get("visual", {})
        self.physics_cfg = inst_config.get("physics", {})
        self.garment_cfg = self.physics_cfg.get("garment_config", {})
        self.particle_system_cfg = self.physics_cfg.get("particle_system", {})
        self.particle_material_cfg = self.physics_cfg.get("particle_material", {})
        self.env_origin = to_numpy(env_origin).reshape(-1)[:3].astype(np.float32)
        self.default_pos = tuple(default_pos)
        self.default_ori = tuple(default_ori)
        self.init_pos = self.default_pos
        self.init_ori = self.default_ori
        self.init_scale = tuple(scale)
        self.scale = self.init_scale
        parts = prim_path.split("/")
        self.category_name = parts[-2]
        self.instance_name = parts[-1]
        self.env_name = parts[-4]
        self.primitive_type = primitive_type
        self._current_color = self.visual_cfg.get("color")

        if usd_path:
            add_reference_to_stage(usd_path, prim_path)
        self.prim = get_prim_at_path(prim_path)
        if self.prim is None:
            raise RuntimeError(f"Garment prim '{prim_path}' does not exist.")
        self.stage = self.prim.GetStage()
        self.mesh_prim_path = self._find_original_render_mesh()
        self.render_mesh = UsdGeom.Mesh.Get(self.stage, self.mesh_prim_path)
        self.render_points_local = np.asarray(self.render_mesh.GetPointsAttr().Get(), dtype=np.float32)
        if self.render_points_local.ndim != 2 or self.render_points_local.shape[1] != 3:
            raise ValueError(f"Garment render mesh '{self.mesh_prim_path}' has no valid points array.")
        self.landmark_indices = np.arange(len(self.render_points_local), dtype=np.int32)

        self._author_surface_deformable()
        self._prepare_simulation_mesh()
        sim_utils.standardize_xform_ops(
            self.prim,
            translation=tuple(float(value) for value in self.default_pos),
            orientation=wxyz_to_xyzw(self.default_ori),
            scale=tuple(float(value) for value in self.init_scale),
        )
        self._deformable = DeformableObject(DeformableObjectCfg(prim_path=prim_path))
        self._deformable.set_visibility(self.visual_cfg.get("visible", True))
        self._apply_visuals()
        self._initial_nodal_positions = None

    def _find_original_render_mesh(self) -> str:
        for prim in Usd.PrimRange(self.prim):
            if prim.IsA(UsdGeom.Mesh) and prim.GetName() != "sim_mesh":
                return prim.GetPath().pathString
        raise RuntimeError(f"No original render mesh found under garment '{self.usd_prim_path}'.")

    def _author_surface_deformable(self):
        particle_mass = float(self.garment_cfg.get("particle_mass", 1e-2))
        body_mass = self.garment_cfg.get("mass", particle_mass * len(self.render_points_local))
        solver_iterations = int(self.particle_system_cfg.get("solver_position_iteration_count", 16))
        self_collision = bool(self.garment_cfg.get("self_collision", True))
        filter_distance = self.garment_cfg.get("self_collision_filter_distance")
        body_fragments = [
            OmniPhysicsDeformableBodyCfg(deformable_body_enabled=True, mass=float(body_mass)),
            PhysxDeformableBodyCfg(
                solver_position_iteration_count=solver_iterations,
                max_depenetration_velocity=self.particle_system_cfg.get("max_depenetration_velocity"),
                self_collision=self_collision,
                self_collision_filter_distance=filter_distance,
                enable_speculative_c_c_d=bool(self.particle_system_cfg.get("enable_ccd", True)),
            ),
            PhysxSurfaceDeformableBodyCfg(
                collision_pair_update_frequency=self.garment_cfg.get("collision_pair_update_frequency"),
                collision_iteration_multiplier=self.garment_cfg.get("collision_iteration_multiplier"),
            ),
        ]
        friction = float(self.particle_material_cfg.get("friction", 10.0))
        material = PhysxSurfaceDeformableBodyMaterialCfg(
            density=float(self.garment_cfg.get("density", 1000.0)),
            static_friction=float(self.particle_material_cfg.get("static_friction", friction)),
            dynamic_friction=float(self.particle_material_cfg.get("dynamic_friction", friction)),
            youngs_modulus=float(self.garment_cfg.get("youngs_modulus", 1e6)),
            poissons_ratio=float(self.garment_cfg.get("poissons_ratio", 0.45)),
            surface_thickness=float(self.garment_cfg.get("surface_thickness", 0.01)),
            surface_stretch_stiffness=float(self.garment_cfg.get("stretch_stiffness", 1e8)),
            surface_shear_stiffness=float(self.garment_cfg.get("shear_stiffness", 1000.0)),
            surface_bend_stiffness=float(self.garment_cfg.get("bend_stiffness", 1000.0)),
            elasticity_damping=float(self.garment_cfg.get("spring_damping", 10.0)),
            bend_damping=float(self.garment_cfg.get("bend_damping", 0.0)),
        )
        collision_fragments = [
            UsdPhysicsCollisionCfg(collision_enabled=True),
            PhysxCollisionCfg(
                contact_offset=float(self.particle_system_cfg.get("contact_offset", 0.01)),
                rest_offset=float(self.particle_system_cfg.get("rest_offset", 0.0075)),
            ),
        ]
        spawn_cfg = sim_utils.UsdFileCfg(
            usd_path=self.usd_path or "",
            scale=tuple(float(value) for value in self.init_scale),
            surface_deformable_props={"": body_fragments},
            collision_props={"/sim_mesh": collision_fragments},
            physics_material=material,
            physics_material_path="surface_material",
            make_uninstanceable=True,
        )
        # The asset reference already exists. Lab's public spawner adds the
        # native surface schemas and copies, without altering, the render mesh.
        spawn_cfg.func(
            self.usd_prim_path,
            spawn_cfg,
            translation=tuple(float(value) for value in self.default_pos),
            orientation=wxyz_to_xyzw(self.default_ori),
        )
        self.simulation_mesh_path = f"{self.usd_prim_path}/sim_mesh"

    def _prepare_simulation_mesh(self):
        mesh = UsdGeom.Mesh.Get(self.stage, self.simulation_mesh_path)
        face_counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        if not len(face_counts) or not np.all(face_counts == 3):
            raise ValueError(f"Garment simulation mesh '{self.simulation_mesh_path}' must contain triangles")
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
        triangles = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        simulation_points, simulation_triangles, render_to_simulation = weld_surface_vertices(points, triangles)
        self._simulation_points_local = simulation_points
        self._render_to_simulation = render_to_simulation

        if len(simulation_points) != len(points):
            # The solver requires a welded surface. Keep the referenced render
            # mesh and its bind pose intact so landmark indices stay valid.
            points_array = Vt.Vec3fArray.FromNumpy(simulation_points)
            faces = simulation_triangles.astype(np.int32)
            mesh.GetPointsAttr().Set(points_array)
            mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.ravel()))
            prim = mesh.GetPrim()
            prim.GetAttribute("omniphysics:restShapePoints").Set(points_array)
            prim.GetAttribute("omniphysics:restTriVtxIndices").Set(Vt.Vec3iArray.FromNumpy(faces))

    def _apply_visuals(self):
        if self._current_color is not None:
            material_path = unique_prim_path(f"{self.usd_prim_path}/Looks/color_material")
            create_preview_surface(material_path, self._current_color)
            bind_visual_material(self.mesh_prim_path, material_path)
            self.color_material_path = material_path
            return
        visual_usd_path = self.visual_cfg.get("visual_usd_path")
        if visual_usd_path:
            material_root = unique_prim_path(f"{self.usd_prim_path}/Looks/visual_material")
            add_reference_to_stage(visual_usd_path, material_root)
            reference = get_prim_at_path(material_root)
            children = list(reference.GetChildren()) if reference is not None else []
            if not children:
                raise RuntimeError(f"Visual material asset '{visual_usd_path}' has no material child.")
            bind_visual_material(self.mesh_prim_path, children[0].GetPath().pathString)
            self.visual_material_path = children[0].GetPath().pathString

    def initialize(self):
        if not self._deformable.is_initialized:
            raise RuntimeError(
                f"Native surface deformable '{self.usd_prim_path}' has no valid PhysX tensor view. "
                "Surface deformables require a GPU PhysX scene initialized after asset creation."
            )
        simulation = self._deformable.data.nodal_pos_w.torch
        count = int(simulation.shape[1])
        if count != len(self._simulation_points_local):
            raise RuntimeError(
                f"Garment '{self.usd_prim_path}' has {count} PhysX nodes, "
                f"expected {len(self._simulation_points_local)} simulation vertices."
            )
        self._initial_nodal_positions = self._nodes_for_pose(self.default_pos, self.default_ori, self.init_scale)
        self.reset()

    def _nodes_for_pose(self, position, orientation, scale) -> np.ndarray:
        points = self._simulation_points_local * np.asarray(scale, dtype=np.float32)
        points = points @ _quat_wxyz_to_matrix(orientation).T
        world_position = np.asarray(position, dtype=np.float32) + self.env_origin
        return (points + world_position).astype(np.float32)[None, :, :]

    def reset(self):
        if not self._deformable.is_initialized:
            return
        if self._initial_nodal_positions is None:
            self._initial_nodal_positions = self._nodes_for_pose(self.default_pos, self.default_ori, self.init_scale)
        positions = torch.as_tensor(self._initial_nodal_positions, device=self._deformable.device)
        self._deformable.write_nodal_pos_to_sim_index(positions)
        self._deformable.write_nodal_velocity_to_sim_index(torch.zeros_like(positions))

    def apply_saved_pose(self):
        self._initial_nodal_positions = self._nodes_for_pose(self.default_pos, self.default_ori, self.init_scale)
        self.reset()

    def relocate_offscreen(self):
        far = tuple(100000.0 + random.uniform(-1000.0, 1000.0) for _ in range(3))
        self._initial_nodal_positions = self._nodes_for_pose(far, self.default_ori, self.init_scale)
        self.reset()

    def _render_points_world(self):
        simulation = self._deformable.data.nodal_pos_w.torch
        return to_numpy(simulation)[0, self._render_to_simulation].astype(np.float32)

    def sample_mesh_vertices(self):
        points_world = self._render_points_world()
        position = points_world.mean(axis=0)
        orientation = np.asarray(self.default_ori, dtype=np.float32)
        return points_world, self.render_points_local.copy(), position, orientation

    def get_world_pose(self):
        return self._render_points_world().mean(axis=0), np.asarray(self.default_ori, dtype=np.float32)

    def get_state(self, is_relative: bool = False) -> dict[str, torch.Tensor]:
        position, orientation = self.get_world_pose()
        if is_relative:
            position = position - self.env_origin
        return {"root_pose": torch.as_tensor(np.concatenate([position, orientation]), dtype=torch.float32)}

    def destroy(self):
        self._deformable.set_visibility(False)
        sim_mesh = get_prim_at_path(self.simulation_mesh_path)
        if sim_mesh is not None:
            UsdGeom.Imageable(sim_mesh).MakeInvisible()
