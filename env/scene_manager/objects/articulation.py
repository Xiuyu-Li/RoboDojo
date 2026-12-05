import random

from isaaclab.sim.schemas.schemas import create_world_fixed_joint
from isaaclab.sim.utils import find_global_fixed_joint_prim
from isaacsim.core.experimental.prims import Articulation
import numpy as np
from omegaconf import DictConfig
from pxr import Gf, Usd, UsdGeom, UsdPhysics
import torch
import warp as wp

from env.scene_manager.objects.sim_api import (
    add_reference_to_stage,
    as_batch,
    bind_visual_material,
    create_preview_surface,
    get_prim_at_path,
    matrix_pose,
    pose_matrix,
    single_value,
    to_numpy,
    unique_prim_path,
)


class ArticulationObject:
    """RoboDojo articulation backed by Sim 6.2's public ``Articulation``."""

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
        """
        Initialize the ArticulationObject with position, orientation, and configuration.
        """
        if usd_path:
            prim = add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)
        else:
            prim = get_prim_at_path(prim_path)
        if not prim or not prim.IsValid():
            error_message = (
                f"Failed to load USD from {usd_path} to {prim_path}"
                if usd_path
                else f"Failed to find an existing prim at path {prim_path}"
            )
            raise RuntimeError(error_message)
        self.stage = prim.GetStage()
        self.prim = prim
        self.prim_path = prim_path
        self._current_color = None
        self._prim_path = prim_path
        prim_path_parts = prim_path.split("/")
        self.category_name = prim_path_parts[-2]
        self.instance_name = prim_path_parts[-1]
        self.instance_config = inst_config
        self.visual_cfg = self.instance_config.get("visual", {})
        self.physics_cfg = self.instance_config.get("physics", {})
        self.env_origin = env_origin
        self.physics_cfg = self._apply_physics_ratio_randomization(self.physics_cfg)
        self.usd_prim_path = prim_path
        self.usd_path = usd_path
        self.prim_name = prim_path_parts[-1]
        self._initial_joints_captured = False
        self.initial_joint_positions = None
        self.initial_drive_targets = {}
        self._reset_drive_dof_targets = None
        self.app = None
        env_id = self._extract_env_id_from_prim_path()
        if env_id is None:
            raise ValueError(f"Could not extract env_id from prim path: {self._prim_path}")
        self.default_pos = default_pos
        self.default_ori = default_ori
        self._default_linear_velocity = [0.0, 0.0, 0.0]
        self._default_angular_velocity = [0.0, 0.0, 0.0]
        self.init_scale = scale
        if self.physics_cfg.get("fixed_base", False):
            self.fix_root_link()
        self._configured_total_mass = self._read_configured_total_mass()
        self._apply_configured_mass_to_usd()
        self._articulation = Articulation(
            self._prim_path,
            translations=as_batch(self.default_pos),
            orientations=as_batch(self.default_ori),
            scales=as_batch(self.init_scale),
            reset_xform_op_properties=True,
        )
        self.color_material_path = None
        self._current_color = self.visual_cfg.get("color", None)
        if self._current_color is not None:
            self._apply_color_material(self._current_color)
        else:
            self.visual_usd_path = self.visual_cfg.get("visual_usd_path", None)
            if self.visual_usd_path:
                self._apply_visual_material(self.visual_usd_path)
        visible = self.visual_cfg.get("visible", True)
        self._articulation.set_visibilities([visible])

    def _read_configured_total_mass(self):
        """Return the configured articulation mass when it is finite and positive."""
        value = self.physics_cfg.get("mass")
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(value) or value <= 0.0:
            return None
        return value

    def _mass_api_prims(self):
        root_prim = self.stage.GetPrimAtPath(self._prim_path)
        if not root_prim or not root_prim.IsValid():
            return []
        result = []
        for prim in Usd.PrimRange(root_prim):
            if prim.HasAPI(UsdPhysics.MassAPI):
                result.append(prim)
        return result

    def _apply_configured_mass_to_usd(self):
        """Scale authored link masses and inertias to the metadata total mass."""
        target_mass = self._configured_total_mass
        if target_mass is None:
            return
        mass_entries = []
        for prim in self._mass_api_prims():
            mass_api = UsdPhysics.MassAPI(prim)
            mass_attr = mass_api.GetMassAttr()
            authored_mass = mass_attr.Get()
            if authored_mass is None or float(authored_mass) <= 0.0:
                continue
            mass_entries.append((mass_api, float(authored_mass)))
        total_mass = sum(mass for _, mass in mass_entries)
        if total_mass <= 0.0:
            return
        scale = target_mass / total_mass
        for mass_api, authored_mass in mass_entries:
            mass_api.CreateMassAttr().Set(authored_mass * scale)
            inertia_attr = mass_api.GetDiagonalInertiaAttr()
            authored_inertia = inertia_attr.Get()
            if authored_inertia is not None:
                scaled_inertia = np.asarray(authored_inertia, dtype=np.float32) * scale
                inertia_attr.Set(Gf.Vec3f(*scaled_inertia.tolist()))

    def _apply_default_velocities(self):
        """Re-apply default linear/angular velocity if configured."""
        if self._default_linear_velocity is not None:
            self.set_linear_velocity(torch.tensor(self._default_linear_velocity))
        if self._default_angular_velocity is not None:
            self.set_angular_velocity(torch.tensor(self._default_angular_velocity))

    def fix_root_link(self):
        stage = self.stage
        articulation_prim = stage.GetPrimAtPath(self._prim_path)
        if not UsdPhysics.ArticulationRootAPI(articulation_prim):
            return
        children = articulation_prim.GetChildren()
        if not children:
            print(f"Warning: No children found under {self._prim_path} to fix.")
            return
        children_id = 0
        while children_id < len(children):
            child = children[children_id]
            if child.GetPrimTypeInfo().GetTypeName() == "Xform" and child.HasAPI(UsdPhysics.RigidBodyAPI):
                break
            children_id += 1
        if children_id >= len(children):
            print(f"Warning: No Xform child found under {self._prim_path} to fix.")
            return
        target_prim = children[children_id]
        target_prim_path = target_prim.GetPath().pathString
        existing_joint = find_global_fixed_joint_prim(target_prim_path)
        if existing_joint is not None:
            existing_joint.GetJointEnabledAttr().Set(True)
            return
        create_world_fixed_joint(target_prim, stage)

    def _apply_color_material(self, color):
        """Creates or updates the PreviewSurface material with the specified color."""
        if self.color_material_path is None:
            self.color_material_path = unique_prim_path(f"{self.usd_prim_path}/Looks/color_material")
        create_preview_surface(self.color_material_path, color)
        bind_visual_material(self._prim_path, self.color_material_path)

    def _apply_visual_material(self, material_path: str):
        """Applies a visual material from a USD file using the original logic."""
        self.visual_material_path = unique_prim_path(self.usd_prim_path + "/visual_material")
        add_reference_to_stage(material_path, self.visual_material_path)
        visual_material_ref_prim = get_prim_at_path(self.visual_material_path)
        material_children = list(visual_material_ref_prim.GetChildren())
        if not material_children:
            print(f"Warning: Material USD at {material_path} has no child prims to bind.")
            return
        self.material_prim = material_children[0]
        self.material_prim_path = self.material_prim.GetPath()
        material_prim_path_str = self.material_prim.GetPath().pathString
        for child_prim in Usd.PrimRange(self.prim):
            if (
                child_prim.IsA(UsdGeom.Mesh)
                or child_prim.IsA(UsdGeom.Capsule)
                or child_prim.IsA(UsdGeom.Sphere)
                or child_prim.IsA(UsdGeom.Cube)
                or child_prim.IsA(UsdGeom.Cylinder)
                or child_prim.IsA(UsdGeom.Cone)
            ):
                bind_visual_material(child_prim.GetPath().pathString, material_prim_path_str)

    def _apply_physics_ratio_randomization(self, physics_config):
        """Apply ratio-based randomization to physics parameters.

        Args:
            physics_config: Original physics configuration dictionary

        Returns:
            Modified physics configuration with randomized values
        """
        modified_config = physics_config.copy()
        ratio = modified_config.get("ratio", 1.0)
        if ratio == 1.0:
            return modified_config
        physics_params_to_randomize = ["mass", "density", "linear_velocity", "angular_velocity"]
        for param in physics_params_to_randomize:
            if param in modified_config and modified_config[param] is not None:
                original_value = modified_config[param]
                if isinstance(original_value, int | float):
                    variation = original_value * (ratio - 1)
                    min_val = original_value - variation
                    max_val = original_value + variation
                    modified_config[param] = random.uniform(min_val, max_val)
                elif isinstance(original_value, list) and len(original_value) > 0:
                    randomized_list = []
                    for val in original_value:
                        if isinstance(val, int | float):
                            variation = val * (ratio - 1)
                            min_val = val - variation
                            max_val = val + variation
                            randomized_list.append(random.uniform(min_val, max_val))
                        else:
                            randomized_list.append(val)
                    modified_config[param] = randomized_list
        return modified_config

    def initialize(self):
        from isaaclab.sim import SimulationContext

        self._physics_manager = SimulationContext.instance().physics_manager
        physics_view = self._physics_manager.get_physics_sim_view()
        self._link_transform_view = physics_view.create_articulation_view(self._articulation.paths[0])
        self._apply_configured_mass_to_runtime()
        limits = to_numpy(self._link_transform_view.get_dof_limits().view(wp.float32)).reshape(1, -1, 2)
        self.lower_joint_positions = limits[0, :, 0].copy()
        self.upper_joint_positions = limits[0, :, 1].copy()
        if not getattr(self, "_initial_joints_captured", False):
            initial_positions = self.get_current_joint_positions()
            self.initial_joint_positions = (
                initial_positions.clone() if hasattr(initial_positions, "clone") else np.array(initial_positions, copy=True)
            )
            self.initial_drive_targets = self._capture_drive_targets()
            # Restoring the USD targetPosition attribute alone does not reach PhysX once
            # set_joint_positions() has overwritten the runtime drive target (re-setting an
            # unchanged USD value emits no change notification), so the joint settles at the
            # captured, partly sagged pose. Keep the authored targets per DOF, reset positions
            # to the limit-clipped targets, and push the targets to PhysX on every reset.
            self._reset_drive_dof_targets = None
            if self.physics_cfg.get("reset_drive", False):
                self._reset_drive_dof_targets = self._dof_drive_targets(self.initial_drive_targets)
                if self._reset_drive_dof_targets is not None:
                    self.initial_joint_positions = np.clip(
                        self._reset_drive_dof_targets,
                        self.lower_joint_positions,
                        self.upper_joint_positions,
                    ).copy()
            self._initial_joints_captured = True
        self.handles_initialized = True

    @property
    def dof_names(self):
        physics_view = getattr(self, "_link_transform_view", None)
        if physics_view is not None:
            return physics_view.shared_metatype.dof_names
        return self._articulation.dof_names

    def get_joint_positions(self):
        physics_view = getattr(self, "_link_transform_view", None)
        if physics_view is not None:
            return single_value(physics_view.get_dof_positions())
        return single_value(self._articulation.get_dof_positions())

    def set_joint_positions(self, positions):
        physics_view = getattr(self, "_link_transform_view", None)
        if physics_view is not None:
            values = physics_view.get_dof_positions()
            native_positions = wp.to_torch(values)
            native_positions[0] = torch.as_tensor(
                positions, dtype=native_positions.dtype, device=native_positions.device
            ).reshape(-1)
            indices = self._index(values.device)
            physics_view.set_dof_positions(values, indices)
            # Match Articulation.set_dof_positions(): teleporting DOFs also sets their targets.
            physics_view.set_dof_position_targets(values, indices)
            self._physics_manager.invalidate_transforms(kinematics=True)
            return
        self._articulation.set_dof_positions(as_batch(positions))

    @staticmethod
    def _index(device):
        return wp.zeros(1, dtype=wp.int32, device=device)

    def _parent_transform(self):
        return UsdGeom.XformCache(Usd.TimeCode.Default()).GetParentToWorldTransform(self.prim)

    def get_local_pose(self):
        physics_view = getattr(self, "_link_transform_view", None)
        if physics_view is not None:
            values = physics_view.get_root_transforms()
            root_pose = to_numpy(values.view(wp.float32)).reshape(7)
            world_pose = pose_matrix(root_pose[:3], root_pose[[6, 3, 4, 5]])
            return matrix_pose(world_pose * self._parent_transform().GetInverse())
        return tuple(single_value(value) for value in self._articulation.get_local_poses())

    def set_local_pose(self, translation=None, orientation=None):
        physics_view = getattr(self, "_link_transform_view", None)
        if physics_view is not None:
            if translation is None or orientation is None:
                current_translation, current_orientation = self.get_local_pose()
                translation = current_translation if translation is None else translation
                orientation = current_orientation if orientation is None else orientation
            world_pose = pose_matrix(translation, orientation) * self._parent_transform()
            world_translation, world_orientation = matrix_pose(world_pose)
            values = physics_view.get_root_transforms()
            transforms = values.view(wp.float32).reshape((1, 7))
            native_pose = wp.to_torch(transforms)
            native_pose[0, :3] = torch.as_tensor(
                world_translation, dtype=native_pose.dtype, device=native_pose.device
            )
            native_pose[0, 3:] = torch.as_tensor(
                world_orientation[[1, 2, 3, 0]], dtype=native_pose.dtype, device=native_pose.device
            )
            physics_view.set_root_transforms(transforms, self._index(values.device))
            self._physics_manager.invalidate_transforms(kinematics=True)
            return
        self._articulation.set_local_poses(
            translations=None if translation is None else as_batch(translation),
            orientations=None if orientation is None else as_batch(orientation),
        )

    def set_local_scale(self, scale):
        self._articulation.set_local_scales(as_batch(scale))

    def _set_native_root_velocity(self, velocity, offset):
        physics_view = self._link_transform_view
        values = physics_view.get_root_velocities()
        velocities = values.view(wp.float32).reshape((1, 6))
        native_velocity = wp.to_torch(velocities)
        native_velocity[0, offset : offset + 3] = torch.as_tensor(
            velocity, dtype=native_velocity.dtype, device=native_velocity.device
        ).reshape(3)
        physics_view.set_root_velocities(velocities, self._index(values.device))

    def set_linear_velocity(self, velocity):
        if getattr(self, "_link_transform_view", None) is not None:
            self._set_native_root_velocity(velocity, 0)
            return
        self._articulation.set_velocities(linear_velocities=as_batch(velocity))

    def set_angular_velocity(self, velocity):
        if getattr(self, "_link_transform_view", None) is not None:
            self._set_native_root_velocity(velocity, 3)
            return
        self._articulation.set_velocities(angular_velocities=as_batch(velocity))

    def _apply_configured_mass_to_runtime(self):
        """Apply and verify the metadata total mass after PhysX handles exist."""
        target_mass = self._configured_total_mass
        articulation_view = self._link_transform_view
        if target_mass is None or articulation_view is None:
            return
        raw_masses = articulation_view.get_masses()
        if raw_masses is None:
            raise RuntimeError(f"Unable to read PhysX link masses for articulation {self._prim_path}")
        masses_np = np.asarray(to_numpy(raw_masses), dtype=np.float64).reshape(1, -1).copy()
        total_mass = float(masses_np[0].sum())
        if not np.isfinite(total_mass) or total_mass <= 0.0:
            raise RuntimeError(f"Invalid PhysX link masses for articulation {self._prim_path}: {masses_np}")
        scale = target_mass / total_mass
        masses_np[0] *= scale
        scaled_masses = wp.from_numpy(
            np.ascontiguousarray(masses_np, dtype=np.float32), dtype=wp.float32, device="cpu"
        )
        articulation_view.set_masses(scaled_masses, self._index("cpu"))
        readback = articulation_view.get_masses()
        if readback is None:
            raise RuntimeError(f"Unable to read back PhysX link masses for articulation {self._prim_path}")
        readback_np = np.asarray(to_numpy(readback), dtype=np.float64)
        if readback_np.ndim == 1:
            readback_np = readback_np.reshape(1, -1)
        readback_total = float(readback_np[0].sum())
        if not np.isfinite(readback_total) or not np.isclose(readback_total, target_mass, rtol=1e-3, atol=1e-5):
            raise RuntimeError(
                f"PhysX mass readback mismatch for {self._prim_path}: expected {target_mass}, got {readback_total}"
            )

    def get_current_joint_positions(self):
        return self.get_joint_positions()

    def set_current_joint_positions(self, positions):
        if not isinstance(positions, torch.Tensor):
            positions = torch.tensor(positions, dtype=torch.float32)
        self.set_joint_positions(positions)

    def _extract_env_id_from_prim_path(self):
        """ "get env_id from prim_path"""
        try:
            parts = self._prim_path.split("/")
            for part in parts:
                if part.startswith("env_"):
                    return int(part.split("_")[1])
        except (ValueError, IndexError):
            pass
        return None

    def apply_saved_pose(self):
        if self.initial_joint_positions is not None:
            self.set_current_joint_positions(self.initial_joint_positions)
        if self.physics_cfg.get("reset_drive", False) and self.initial_drive_targets:
            self.reset_drive_targets()
        pos = self.default_pos
        ori = self.default_ori
        scale = self.init_scale
        self.set_local_pose(pos, ori)
        self.set_local_scale(np.array(scale))
        if getattr(self, "handles_initialized", True):
            self._apply_default_velocities()
        if self.app is not None:
            self.app.update()
        visible = self.visual_cfg.get("visible", True)
        imageable = UsdGeom.Imageable(self.prim)
        if imageable:
            if visible:
                imageable.MakeVisible()
            else:
                imageable.MakeInvisible()

    def relocate_offscreen(self):
        _FAR_CENTER = (100000.0, 100000.0, 100000)
        _FAR_JITTER = 1000.0
        pos = (
            _FAR_CENTER[0] + random.uniform(-_FAR_JITTER, _FAR_JITTER),
            _FAR_CENTER[1] + random.uniform(-_FAR_JITTER, _FAR_JITTER),
            _FAR_CENTER[2] + random.uniform(-_FAR_JITTER, _FAR_JITTER),
        )
        if self.initial_joint_positions is not None:
            self.set_current_joint_positions(self.initial_joint_positions)
        if self.physics_cfg.get("reset_drive", False) and self.initial_drive_targets:
            self.reset_drive_targets()
        ori = self.default_ori
        scale = self.init_scale
        self.set_local_pose(pos, ori)
        self.set_local_scale(np.array(scale))
        if getattr(self, "handles_initialized", True):
            self._apply_default_velocities()
        if self.app is not None:
            self.app.update()
        visible = self.visual_cfg.get("visible", True)
        imageable = UsdGeom.Imageable(self.prim)
        if imageable:
            if visible:
                imageable.MakeVisible()
            else:
                imageable.MakeInvisible()

    def _get_object_transform(self, device=None):
        """
        Get Pose and Orientation Matrix

        Returns:
            Tuple of (obj_pos, obj_quat, device)
        """
        obj_translation, obj_orientation = self.get_local_pose()
        if device is None:
            if isinstance(obj_translation, torch.Tensor):
                device = obj_translation.device
            elif isinstance(obj_orientation, torch.Tensor):
                device = obj_orientation.device
            else:
                device = "cpu"
        if isinstance(obj_translation, torch.Tensor):
            obj_pos = obj_translation.to(dtype=torch.float32, device=device).squeeze()[:3]
        else:
            obj_pos = torch.tensor(obj_translation, dtype=torch.float32, device=device)[:3]
        if isinstance(obj_orientation, torch.Tensor):
            obj_quat = obj_orientation.to(dtype=torch.float32, device=device).squeeze()[:4]
        else:
            obj_quat = torch.tensor(obj_orientation, dtype=torch.float32, device=device)[:4]
        return (obj_pos, obj_quat, device)

    def _find_link_prim_by_name(self, link_name: str):
        """
        Recursively search under self._prim_path for a prim whose name matches link_name.
        Returns:
            Usd.Prim or None
        """
        root_prim = get_prim_at_path(self._prim_path)
        if root_prim is None or not root_prim.IsValid():
            raise ValueError(f"Invalid articulation root path: {self._prim_path}")
        matched_prims = []
        for prim in Usd.PrimRange(root_prim):
            if prim.GetName() == link_name:
                matched_prims.append(prim)
        if len(matched_prims) == 0:
            return None
        if len(matched_prims) > 1:
            raise ValueError(
                f"Multiple prims named '{link_name}' found under {self._prim_path}: {[p.GetPath().pathString for p in matched_prims]}"
            )
        return matched_prims[0]

    def get_link_pose(self, link_name: str):
        """
        Get the current world pose of a link from PhysX after initialization.

        The USD transform is used only for authoring queries before initialization.

        Args:
            link_name (str): link name, e.g. "panda_hand"

        Returns:
            np.ndarray:
                shape (7,), format [x, y, z, qw, qx, qy, qz]
        """
        physics_view = getattr(self, "_link_transform_view", None)
        if physics_view is not None:
            link_index = physics_view.shared_metatype.link_indices.get(link_name)
            if link_index is None:
                raise ValueError(f"Cannot find link '{link_name}' under articulation root {self._prim_path}")
            self._physics_manager.update_kinematics()
            transforms = to_numpy(physics_view.get_link_transforms().view(wp.float32)).reshape(1, -1, 7)
            transform = transforms[0, link_index]
            if not np.isfinite(transform).all():
                raise RuntimeError(f"Invalid PhysX transform for link '{link_name}' at {self._prim_path}")
            # PhysX tensors use XYZW; RoboDojo's public pose layout is WXYZ.
            return np.asarray(
                [
                    transform[0],
                    transform[1],
                    transform[2],
                    transform[6],
                    transform[3],
                    transform[4],
                    transform[5],
                ],
                dtype=np.float32,
            )

        link_prim = self._find_link_prim_by_name(link_name)
        if link_prim is None:
            raise ValueError(f"Cannot find link '{link_name}' under articulation root {self._prim_path}")
        world_tf = UsdGeom.Xformable(link_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        pos_world = np.array(world_tf.ExtractTranslation(), dtype=np.float32)
        quat = world_tf.ExtractRotationQuat()
        quat_wxyz = np.array(
            [quat.GetReal(), quat.GetImaginary()[0], quat.GetImaginary()[1], quat.GetImaginary()[2]], dtype=np.float32
        )
        pose = np.concatenate([pos_world, quat_wxyz], axis=0)
        return pose

    def _get_joint_drive_type(self, joint_prim) -> str:
        """Infer the DriveAPI token ('linear' or 'angular') for a joint prim."""
        if joint_prim.IsA(UsdPhysics.PrismaticJoint):
            return "linear"
        if joint_prim.IsA(UsdPhysics.RevoluteJoint):
            return "angular"
        for drive_type in ("linear", "angular"):
            if joint_prim.HasAPI(UsdPhysics.DriveAPI, drive_type):
                return drive_type
        return "linear"

    def _iter_drive_joint_prims(self):
        """Yield (joint_prim, drive_type) for every joint with a DriveAPI."""
        root_prim = get_prim_at_path(self._prim_path)
        if root_prim is None or not root_prim.IsValid():
            raise ValueError(f"Invalid articulation root path: {self._prim_path}")

        for prim in Usd.PrimRange(root_prim):
            if not (
                prim.IsA(UsdPhysics.PrismaticJoint) or prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.Joint)
            ):
                continue
            drive_type = self._get_joint_drive_type(prim)
            if prim.HasAPI(UsdPhysics.DriveAPI, drive_type):
                yield prim, drive_type

    def _capture_drive_targets(self) -> dict:
        """Snapshot the current drive target position of every drivable joint."""
        targets = {}
        for joint_prim, drive_type in self._iter_drive_joint_prims():
            drive_api = UsdPhysics.DriveAPI.Get(joint_prim, drive_type)
            target_attr = drive_api.GetTargetPositionAttr()
            if target_attr:
                targets[joint_prim.GetPath().pathString] = target_attr.Get()
        return targets

    def reset_drive_targets(self):
        """Reset every joint's DriveAPI target position back to its initial value."""
        physics_view = getattr(self, "_link_transform_view", None)
        dof_targets = getattr(self, "_reset_drive_dof_targets", None)
        if physics_view is not None and dof_targets is not None:
            values = physics_view.get_dof_position_targets()
            native_targets = wp.to_torch(values)
            native_targets[0] = torch.as_tensor(
                dof_targets, dtype=native_targets.dtype, device=native_targets.device
            )
            physics_view.set_dof_position_targets(values, self._index(values.device))
            return
        for path, value in (self.initial_drive_targets or {}).items():
            joint_prim = get_prim_at_path(path)
            if joint_prim is None or not joint_prim.IsValid():
                continue
            drive_type = self._get_joint_drive_type(joint_prim)
            drive_api = UsdPhysics.DriveAPI.Get(joint_prim, drive_type)
            if not drive_api:
                continue
            target_attr = drive_api.GetTargetPositionAttr()
            if not target_attr:
                target_attr = drive_api.CreateTargetPositionAttr()
            target_attr.Set(value)
        if physics_view is None and dof_targets is not None:
            self._articulation.set_dof_position_targets(as_batch(dof_targets))

    def _dof_drive_targets(self, drive_targets: dict):
        """Order captured drive targets by DOF in PhysX units.

        Returns None unless every DOF maps to exactly one drive target.
        USD angular drive targets are in degrees; PhysX joint positions and
        limits are in radians.
        """
        by_name = {}
        for path, value in drive_targets.items():
            name = path.rsplit("/", 1)[-1]
            if name in by_name or value is None:
                return None
            joint_prim = get_prim_at_path(path)
            if joint_prim is None or not joint_prim.IsValid():
                return None
            value = float(value)
            if self._get_joint_drive_type(joint_prim) == "angular":
                value = float(np.deg2rad(value))
            by_name[name] = value
        targets = []
        for name in self.dof_names:
            if name not in by_name:
                return None
            targets.append(by_name[name])
        return np.asarray(targets, dtype=np.float32)

    def get_joint_info(self, joint_name: str = "button_joint"):
        if joint_name not in self.dof_names:
            raise ValueError(f"Joint '{joint_name}' not found")
        idx = self.dof_names.index(joint_name)
        pos = self.get_joint_positions()[idx]
        lower = self.lower_joint_positions[idx]
        upper = self.upper_joint_positions[idx]
        return {
            "index": idx,
            "position": pos.item() if hasattr(pos, "item") else pos,
            "lower": lower.item() if hasattr(lower, "item") else lower,
            "upper": upper.item() if hasattr(upper, "item") else upper,
        }

    def get_all_joints_info(self):
        joint_info = {}
        joint_positions = self.get_joint_positions()
        for idx, joint_name in enumerate(self.dof_names):
            pos = joint_positions[idx]
            lower = self.lower_joint_positions[idx]
            upper = self.upper_joint_positions[idx]
            joint_info[joint_name] = {
                "index": idx,
                "position": pos.item() if hasattr(pos, "item") else pos,
                "lower": lower.item() if hasattr(lower, "item") else lower,
                "upper": upper.item() if hasattr(upper, "item") else upper,
            }
        return joint_info
