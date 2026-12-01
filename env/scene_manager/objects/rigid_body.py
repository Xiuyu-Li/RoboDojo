"""Author a USD rigid body and access its live state through Isaac Lab's PhysX view."""

from isaaclab.sim import SimulationContext
from isaacsim.core.experimental.prims import RigidPrim
import numpy as np
from pxr import Usd, UsdGeom
import torch
import warp as wp

from env.scene_manager.objects.sim_api import matrix_pose, pose_matrix


class RigidBody:
    def __init__(self, path, **authoring):
        self.prim = RigidPrim(path, **authoring)
        self._simulation_view = None
        self._body_view = None

    @property
    def view(self):
        sim = SimulationContext.instance()
        simulation_view = sim.physics_manager.get_physics_sim_view() if sim else None
        if simulation_view is None:
            return None
        if simulation_view is not self._simulation_view or self._body_view is None:
            path = self.prim.paths[0]
            body_view = simulation_view.create_rigid_body_view(path)
            if body_view is None or not body_view.check():
                raise RuntimeError(f"PhysX rigid body at {path} is unavailable in the simulation view")
            count = body_view.count
            if count != 1:
                raise RuntimeError(f"Expected one PhysX rigid body at {path}, got {count}")
            self._simulation_view = simulation_view
            self._body_view = body_view
        return self._body_view

    def get_world_poses(self):
        view = self.view
        if view is None:
            return self.prim.get_world_poses()
        pose = wp.to_torch(view.get_transforms())
        return pose[:, :3].clone(), pose[:, [6, 3, 4, 5]]

    def set_world_poses(self, positions=None, orientations=None):
        view = self.view
        if view is None:
            self.prim.set_world_poses(positions=positions, orientations=orientations)
            return
        values = view.get_transforms()
        pose = wp.to_torch(values)
        if positions is not None:
            pose[:, :3] = torch.as_tensor(positions, dtype=pose.dtype, device=pose.device)
        if orientations is not None:
            orientation = torch.as_tensor(orientations, dtype=pose.dtype, device=pose.device).reshape(1, 4)
            pose[:, 3:] = orientation[:, [1, 2, 3, 0]]
        view.set_transforms(values, self._index(values.device))
        SimulationContext.instance().physics_manager.invalidate_transforms()

    @staticmethod
    def _index(device):
        return wp.zeros(1, dtype=wp.int32, device=device)

    def _parent_transform(self):
        return UsdGeom.XformCache(Usd.TimeCode.Default()).GetParentToWorldTransform(self.prim.prims[0])

    def get_local_poses(self):
        if self.view is None:
            return self.prim.get_local_poses()
        pose = pose_matrix(*self.get_world_poses())
        position, orientation = matrix_pose(pose * self._parent_transform().GetInverse())
        return position[None, :], orientation[None, :]

    def set_local_poses(self, translations=None, orientations=None):
        if self.view is None:
            self.prim.set_local_poses(translations=translations, orientations=orientations)
            return
        if translations is None or orientations is None:
            current_translation, current_orientation = self.get_local_poses()
            translations = current_translation if translations is None else translations
            orientations = current_orientation if orientations is None else orientations
        pose = pose_matrix(translations, orientations) * self._parent_transform()
        self.set_world_poses(*matrix_pose(pose))

    def get_velocities(self):
        view = self.view
        if view is None:
            return self.prim.get_velocities()
        velocity = wp.to_torch(view.get_velocities())
        return velocity[:, :3].clone(), velocity[:, 3:].clone()

    def set_velocities(self, linear_velocities=None, angular_velocities=None):
        view = self.view
        if view is None:
            self.prim.set_velocities(linear_velocities=linear_velocities, angular_velocities=angular_velocities)
            return
        values = view.get_velocities()
        velocity = wp.to_torch(values)
        if linear_velocities is not None:
            velocity[:, :3] = torch.as_tensor(linear_velocities, dtype=velocity.dtype, device=velocity.device)
        if angular_velocities is not None:
            velocity[:, 3:] = torch.as_tensor(angular_velocities, dtype=velocity.dtype, device=velocity.device)
        view.set_velocities(values, self._index(values.device))

    def set_property(self, name, value):
        view = self.view
        original = getattr(view, f"get_{name}")()
        values = wp.array(np.broadcast_to(value, original.shape).copy(), dtype=original.dtype, device=original.device)
        getattr(view, f"set_{name}")(values, self._index(original.device))
