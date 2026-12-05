"""Native tiled RTX camera capture for evaluation observations."""

from copy import deepcopy
import math
from typing import Any, List

from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.sensors.experimental.rtx import RtxCamera, TiledCameraSensor
from omegaconf import DictConfig, OmegaConf
import omni.replicator.core as rep
import torch
import warp as wp

from env.camera_manager.camera_manager import CameraManager
from env.environment.isaac.isaac_rl_env import IsaacRLEnv

# Keep the public annotator names and capture-buffer layout used by ObsManager.
# Native "rgba" supplies the four channels that the previous RGB capture exposed.
NATIVE_ANNOTATOR_NAMES = {
    "rgb": "rgba",
    "rgba": "rgba",
    "depth": "distance_to_image_plane",
    "distance_to_image_plane": "distance_to_image_plane",
    "distance_to_camera": "distance_to_camera",
    "normals": "normals",
    "motion_vectors": "motion_vectors",
    "semantic_segmentation": "semantic_segmentation",
    "instance_segmentation": "instance_segmentation",
    "instance_segmentation_fast": "instance_segmentation",
    "instance_id_segmentation": "instance_id_segmentation",
    "instance_id_segmentation_fast": "instance_id_segmentation",
}

ANNOTATOR_SPEC = {
    "rgb": {"channels": 4, "dtype": wp.uint8},
    "rgba": {"channels": 4, "dtype": wp.uint8},
    "depth": {"channels": 1, "dtype": wp.float32},
    "distance_to_image_plane": {"channels": 1, "dtype": wp.float32},
    "distance_to_camera": {"channels": 1, "dtype": wp.float32},
    "normals": {"channels": 3, "dtype": wp.float32},
    "motion_vectors": {"channels": 2, "dtype": wp.float32},
    "semantic_segmentation": {"channels": 1, "dtype": wp.uint32},
    "instance_segmentation": {"channels": 1, "dtype": wp.uint32},
    "instance_segmentation_fast": {"channels": 1, "dtype": wp.uint32},
    "instance_id_segmentation": {"channels": 1, "dtype": wp.uint32},
    "instance_id_segmentation_fast": {"channels": 1, "dtype": wp.uint32},
}

FRAME_TIME_ANNOTATOR = "IsaacReadSimulationTime"
TIME_TOLERANCE_SECONDS = 1e-9


class TiledCaptureManager:
    """Own native tiled sensors and preserve the historical capture payload layout."""

    def __init__(
        self,
        num_envs: int,
        config: DictConfig,
        camera_manager: CameraManager,
        device: torch.device,
    ):
        self.sim: IsaacRLEnv = None
        self.config = config
        self.camera_manager = camera_manager
        self.num_envs = num_envs
        self.device = device
        self.tiled_render_products: List[Any] = []
        self.annotator: List[List[List[Any]]] = []
        self.annotator_type: List[List[str]] = []
        self.annotator_device: List[List[List[str]]] = []
        self.cameras: List[List[RtxCamera]] = camera_manager.cameras
        self.camera_names: List[List[str]] = camera_manager.camera_names
        self.tiled_cameras: List[TiledCameraSensor] = []
        self.camera_prim_paths: List[List[str]] = []
        self._output_buffers: dict[int, dict[str, wp.array]] = {}
        self._camera_generation = -1
        self._frame_time_annotators: List[Any] = []
        self._tick_periods: List[float] = []
        self._last_frame_times: List[float | None] = []
        self._cached_frames: dict[int, dict[str, tuple[Any, dict]]] = {}
        self._cached_frame_simulation_time: float | None = None

    def initialize(self, sim: IsaacRLEnv):
        """Bind the simulation before the first reset creates native sensors."""
        self.cameras = self.camera_manager.cameras
        self.camera_names = self.camera_manager.camera_names
        self.num_cams = len(self.cameras[0])
        self.sim = sim

    def _clear_cached_frames(self) -> None:
        self._cached_frames = {}
        self._cached_frame_simulation_time = None

    @staticmethod
    def _tick_is_due(previous_frame_time: float, simulation_time: float, tick_period: float) -> bool:
        elapsed = simulation_time - previous_frame_time
        if tick_period == 0.0:
            return elapsed > TIME_TOLERANCE_SECONDS
        return elapsed >= tick_period - TIME_TOLERANCE_SECONDS

    def _read_frame_time(self, cam_id: int) -> float | None:
        data = self._frame_time_annotators[cam_id].get_data()
        if not data or "simulationTime" not in data:
            return None
        try:
            frame_time = float(data["simulationTime"])
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                f"Native camera {self.camera_names[0][cam_id]} returned an invalid render timestamp"
            ) from error
        if not math.isfinite(frame_time):
            raise RuntimeError(f"Native camera {self.camera_names[0][cam_id]} returned a non-finite render timestamp")
        return frame_time

    def _frame_is_current(self, cam_id: int, frame_time: float, simulation_time: float) -> bool:
        """Accept the latest scheduled frame, requiring a new timestamp when a tick is due."""
        previous_frame_time = self._last_frame_times[cam_id]
        if previous_frame_time is None:
            return True
        camera_name = self.camera_names[0][cam_id]
        if frame_time < previous_frame_time - TIME_TOLERANCE_SECONDS:
            raise RuntimeError(
                f"Native camera {camera_name} render timestamp regressed from "
                f"{previous_frame_time} to {frame_time}; recreate the render product before capturing"
            )
        due = self._tick_is_due(previous_frame_time, simulation_time, self._tick_periods[cam_id])
        return not due or frame_time > previous_frame_time + TIME_TOLERANCE_SECONDS

    def _prepare_data(self) -> bool:
        """Fetch a stable payload and reject stale frames when a native camera tick is due."""
        self._clear_cached_frames()
        simulation_time = float(SimulationManager.get_simulation_time())
        frames = {}
        frame_times = []
        for cam_id, tiled_camera in enumerate(self.tiled_cameras):
            frame_time_before = self._read_frame_time(cam_id)
            if frame_time_before is None:
                return False
            frames[cam_id] = {}
            for annotator_name in self.annotator_type[cam_id]:
                out, info = tiled_camera.get_data(
                    NATIVE_ANNOTATOR_NAMES[annotator_name],
                    out=self._output_buffers[cam_id][annotator_name],
                )
                if out is None:
                    return False
                frames[cam_id][annotator_name] = (out, info)
            frame_time_after = self._read_frame_time(cam_id)
            if frame_time_after is None or frame_time_after != frame_time_before:
                return False
            if not self._frame_is_current(cam_id, frame_time_after, simulation_time):
                return False
            frame_times.append(frame_time_after)
        self._cached_frames = frames
        self._cached_frame_simulation_time = simulation_time
        self._last_frame_times = frame_times
        return True

    def _clear_tiled_cameras(self):
        """Release native annotators, callbacks, and render products before rebuilding."""
        for frame_time_annotator in self._frame_time_annotators:
            frame_time_annotator.detach()
        self._frame_time_annotators.clear()
        self.tiled_cameras.clear()
        self.tiled_render_products.clear()
        self.annotator.clear()
        self.annotator_type.clear()
        self.annotator_device.clear()
        self._output_buffers.clear()
        self.camera_prim_paths.clear()
        self._camera_generation = -1
        self._tick_periods.clear()
        self._last_frame_times.clear()
        self._clear_cached_frames()

    def init_cameras(self):
        """Create one native tiled sensor per camera type across all environments."""
        self.cameras = self.camera_manager.cameras
        self.camera_names = self.camera_manager.camera_names
        self.num_cams = len(self.cameras[0])
        self._clear_tiled_cameras()
        for env_id in range(self.num_envs):
            self.camera_prim_paths.append([camera.paths[0] for camera in self.cameras[env_id]])

        for _ in range(self.num_cams):
            self.annotator.append([])
            self.annotator_type.append([])
            self.annotator_device.append([])

        config = OmegaConf.to_container(self.config, resolve=True)
        config.pop("colorize_depth", None)
        config.pop("default_frequency", None)
        self.config = OmegaConf.create(config)
        annotator_config = OmegaConf.to_container(self.config.annotator, resolve=True) or {}

        for cam_id, camera_name in enumerate(self.camera_names[0]):
            capture_config = annotator_config.get(camera_name, annotator_config.get("common"))
            if capture_config is None:
                capture_config = {"enabled": False}
            if capture_config.get("enabled", False):
                annotators = deepcopy(capture_config)
                annotators.pop("enabled")
                for annotator_setting in annotators.values():
                    annotator_name = annotator_setting["type"]
                    if annotator_name not in NATIVE_ANNOTATOR_NAMES:
                        raise ValueError(f"Unsupported native camera annotator: {annotator_name}")
                    self.annotator_type[cam_id].append(annotator_name)

            prim_paths = [row[cam_id] for row in self.camera_prim_paths]
            width, height = self.camera_manager.camera_resolutions[0][cam_id]
            native_annotators = list(
                dict.fromkeys(NATIVE_ANNOTATOR_NAMES[name] for name in self.annotator_type[cam_id])
            )
            tiled_camera = TiledCameraSensor(
                prim_paths,
                resolution=(height, width),
                annotators=native_annotators,
            )
            self.tiled_cameras.append(tiled_camera)
            self.tiled_render_products.append(tiled_camera.render_product)
            frame_time_annotator = rep.AnnotatorRegistry.get_annotator(
                FRAME_TIME_ANNOTATOR,
                init_params={"resetOnStop": True},
            )
            frame_time_annotator.attach([str(tiled_camera.render_product.GetPath())])
            self._frame_time_annotators.append(frame_time_annotator)
            tick_rate_attribute = tiled_camera.authoring_object.prims[0].GetAttribute("omni:sensor:tickRate")
            tick_rate = float(tick_rate_attribute.Get())
            self._tick_periods.append(1.0 / tick_rate if tick_rate > 0.0 else 0.0)
            self._last_frame_times.append(None)
            self._output_buffers[cam_id] = {}

            for annotator_name in self.annotator_type[cam_id]:
                spec = ANNOTATOR_SPEC[annotator_name]
                shape = (self.num_envs, height, width, spec["channels"])
                self._output_buffers[cam_id][annotator_name] = wp.zeros(
                    shape,
                    dtype=spec["dtype"],
                    device="cuda:0",
                )
        self._camera_generation = self.camera_manager.generation

    def step(self, env_ids: List[int] = None, cam_ids: List[int] = None) -> List[List[List[Any]]]:
        """Fetch selected frames as ``data[cam_id][annotator_name][env_id]``.

        Each environment entry remains ``{"data": numpy_array, "info": dict}``.
        Annotator metadata, including any timestamps or frame IDs, is forwarded unchanged.
        """
        if env_ids is None:
            env_ids = list(range(self.num_envs))
        if cam_ids is None:
            cam_ids = list(range(len(self.cameras[0])))

        data = []
        simulation_time = float(SimulationManager.get_simulation_time())
        cached_frames = self._cached_frames if self._cached_frame_simulation_time == simulation_time else None
        if cached_frames is None:
            if not self._prepare_data():
                raise RuntimeError(
                    "Native camera capture has no complete fresh frame; render until all due camera ticks advance"
                )
            cached_frames = self._cached_frames
        for cam_id in cam_ids:
            cam_data = {}
            for annotator_name in self.annotator_type[cam_id]:
                out, info = cached_frames[cam_id][annotator_name]

                if hasattr(out, "numpy"):
                    out_np = out.numpy()
                elif hasattr(out, "cpu"):
                    out_np = out.cpu().numpy()
                else:
                    out_np = out
                cam_data[annotator_name] = [{"data": out_np[env_id], "info": info} for env_id in env_ids]
            data.append(cam_data)

        self._clear_cached_frames()
        return data

    def _can_reuse_tiled_cameras(self) -> bool:
        """Return whether native sensors match the current camera generation and layout."""
        cameras = self.camera_manager.cameras
        if self._camera_generation != self.camera_manager.generation:
            return False
        if not self.tiled_cameras or not cameras or len(cameras) != self.num_envs:
            return False
        num_cams = len(cameras[0])
        if len(self.tiled_cameras) != num_cams:
            return False
        expected_paths = [[camera.paths[0] for camera in cameras[env_id]] for env_id in range(self.num_envs)]
        if expected_paths != self.camera_prim_paths:
            return False
        for cam_id, tiled_camera in enumerate(self.tiled_cameras):
            width, height = self.camera_manager.camera_resolutions[0][cam_id]
            if tuple(tiled_camera.resolution) != (height, width):
                return False
            try:
                if not tiled_camera.authoring_object.valid:
                    return False
                tiled_camera.render_product.GetPath()
            except Exception:
                return False
        return True

    def reset(self):
        """Reuse live sensors on soft reset and rebuild invalid ones after a scene reset."""
        self._clear_cached_frames()
        if self._can_reuse_tiled_cameras():
            self.cameras = self.camera_manager.cameras
            self.camera_names = self.camera_manager.camera_names
            return
        self.init_cameras()

    def destroy(self):
        """Release native render resources without mutating CameraManager's lists."""
        self._clear_tiled_cameras()
        self.cameras = []
        self.camera_names = []
        self.sim = None
