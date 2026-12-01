from __future__ import annotations

from typing import Any, Dict

from isaacsim.core.experimental.prims import GeomPrim

from env.scene_manager.objects.sim_api import add_reference_to_stage, as_batch


class Room(GeomPrim):
    """Geometry wrapper for the room USD asset."""

    def __init__(
        self,
        prim_path: str | None = None,
        usd_path: str | None = None,
        instance_config: Dict[str, Any] | None = None,
    ):
        """
        Initialize Room object wrapping the room geometry prim.

        Args:
            prim_path: Prim path in Isaac Sim (optional)
            usd_path: USD asset file path (optional, if None will wrap existing prim)
            instance_config: Instance configuration dictionary (optional)
        """
        if prim_path is not None:
            # Load USD asset if usd_path is provided
            if usd_path is not None:
                room_prim = add_reference_to_stage(usd_path, prim_path)
                if not room_prim or not room_prim.IsValid():
                    raise RuntimeError(f"Failed to load USD from {usd_path} to {prim_path}")

            collision = instance_config.get("collision", True) if instance_config else True
            GeomPrim.__init__(self, prim_path, apply_collision_apis=collision)

            if instance_config:
                path_parts = prim_path.split("/")
                self.instance_name = path_parts[-1]
                self.category_name = self.instance_name.rsplit("_", 1)[0]
                pos = instance_config.get("default_pos", [0.0, 0.0, 0])
                rot = instance_config.get("default_ori", [1.0, 0.0, 0.0, 0.0])
                self.set_local_poses(translations=as_batch(pos), orientations=as_batch(rot))
                scale = instance_config.get("scale", [1.0, 1.0, 1.0])
                self.set_local_scales(as_batch(scale))
