from collections.abc import Sequence, Sequence as SequenceABC
from typing import Any

import gymnasium as gym
from isaaclab.scene import InteractiveSceneCfg
from isaaclab_physx.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererGlobalSettingsCfg
from isaaclab_physx.renderers.isaac_rtx_renderer_utils import apply_isaac_rtx_global_settings
from omegaconf import DictConfig, OmegaConf

from env.environment.isaac.isaac_rl_env import IsaacRLEnv, IsaacRLEnvCfg
from env.seeding import seed_everywhere

DEFAULT_SIM_DEVICE = "cuda:0"
DEFAULT_USE_FABRIC = True

DEFAULT_PHYSX_CONFIG = {
    "solver_type": 1,
    "min_position_iteration_count": 1,
    "max_position_iteration_count": 255,
    "min_velocity_iteration_count": 0,
    "max_velocity_iteration_count": 255,
    "enable_ccd": False,
    "enable_stabilization": False,
    "enable_enhanced_determinism": False,
    "bounce_threshold_velocity": 0.5,
    "friction_offset_threshold": 0.04,
    "friction_correlation_distance": 0.025,
    "gpu_max_rigid_contact_count": 8388608,
    "gpu_max_rigid_patch_count": 163840,
    "gpu_found_lost_pairs_capacity": 2097152,
    "gpu_found_lost_aggregate_pairs_capacity": 33554432,
    "gpu_total_aggregate_pairs_capacity": 2097152,
    "gpu_collision_stack_size": 100000000,
    "gpu_heap_capacity": 67108864,
    "gpu_temp_buffer_capacity": 16777216,
    "gpu_max_num_partitions": 8,
    "gpu_max_soft_body_contacts": 1048576,
    "gpu_max_particle_contacts": 1048576,
}

DEFAULT_RENDER_CONFIG = {
    "enable_translucency": True,
    "enable_reflections": True,
    "enable_global_illumination": True,
    "antialiasing_mode": "DLAA",
    "enable_dlssg": None,
    "enable_dl_denoiser": None,
    "dlss_mode": 2,
    "enable_direct_lighting": None,
    "samples_per_pixel": None,
    "enable_shadows": None,
    "enable_ambient_occlusion": None,
    "carb_settings": None,
}

DEFAULT_FREQUENCY_SETTINGS = {
    "/app/runLoops/main/rateLimitFrequency": 125,
}

def _resolve_sim_section(defaults, overrides):
    merged = dict(defaults)
    if overrides is None:
        return merged
    if isinstance(overrides, DictConfig):
        overrides = OmegaConf.to_container(overrides, resolve=True)
    merged.update(dict(overrides))
    return merged


def _apply_physx_settings(physx_cfg, config):
    for key, value in config.items():
        setattr(physx_cfg, key, value)


class BaseEnv(gym.Env):
    def __init__(self, config: DictConfig, app, **kwargs):
        """
        Args:
            config (DictConfig): The configuration for the environment. This comes from hydra yaml.
            cli_arg: Command line arguments. This comes from the tyro.
        """
        self.app = app
        self.config = config
        self.device = self.config.get("device", DEFAULT_SIM_DEVICE)
        self.use_fabric = self.config.get("use_fabric", DEFAULT_USE_FABRIC)
        self._seed_list: list[int] | None = None
        self._global_seed: int | None = None
        self.env_seeds: list[int] | None = None
        self._configure_seed_config(self.config.seed)
        self.sim = None
        self.interactiveSceneCfg = kwargs.get("interactiveSceneCfg", None)

    def launch_sim(self, config):
        """
        This function will launch the isaaclab simulation with the given configuration.

        Args:
            config (DictConfig): The configuration for the environment. This comes from hydra yaml.
        """
        self.sim_cfg = IsaacRLEnvCfg()
        self.sim_cfg.decimation = config.decimation
        self.sim_cfg.sim.device = self.device
        self.sim_cfg.sim.use_fabric = self.use_fabric
        self.sim_cfg.sim.dt = config.get("dt", 1 / 60)
        self.sim_cfg.sim.render_interval = config.get("render_interval", 1)
        self.sim_cfg.seed = self._global_seed if self._global_seed is not None else config.seed
        if self.interactiveSceneCfg is None:
            self.sim_cfg.scene = InteractiveSceneCfg(
                num_envs=config.scene.num_envs,
                env_spacing=config.scene.env_spacing,
                replicate_physics=False,
            )
        else:
            self.sim_cfg.scene = self.interactiveSceneCfg

        self.setup_sim_cfg(config)

        self.sim = IsaacRLEnv(
            cfg=self.sim_cfg,
            render_mode="rgb_array",
            func={
                "_setup_scene": self._setup_scene,
                "_reset_idx": self._reset_idx,
                "_post_setup_scene": self._post_setup_scene,
            },
        )
        self.env_spacing = config.scene.env_spacing
        self.sim.env_spacing = self.env_spacing
        self.env_origins = self.sim.scene.env_origins

    def render(self):
        """
        Render the simulation. This will call the render function of the simulation backend.
        """
        if self.sim is not None:
            self.sim.sim.render()

    def setup_sim_cfg(self, config):
        """
        Setup the simulation configuration.
        This function will be called before launching the simulation.
        You can modify the sim_cfg here.

        Args:
            config (DictConfig): The configuration for the environment. This comes from hydra yaml.
        """
        physx_config = _resolve_sim_section(DEFAULT_PHYSX_CONFIG, self.config.get("physx"))
        render_config = _resolve_sim_section(DEFAULT_RENDER_CONFIG, self.config.get("render"))
        frequency_settings = _resolve_sim_section(
            DEFAULT_FREQUENCY_SETTINGS,
            self.config.get("frequency_settings"),
        )

        render_config["carb_settings"] = {**(render_config["carb_settings"] or {}), **frequency_settings}
        apply_isaac_rtx_global_settings(IsaacRtxRendererGlobalSettingsCfg(**render_config))
        _apply_physx_settings(self.sim_cfg.sim.physics, physx_config)

    def sim_step(self, render: bool = True):
        """
        sim backend step
        """
        self.sim.sim_step(render=render)

    def close(self):
        if self.sim is not None:
            self.sim.close()
            self.sim = None

    def update_seed(self, seed: Any | None = None):
        global_seed, _ = self._process_seed_input(seed)
        if global_seed is not None:
            seed_everywhere(global_seed)  # Set seed for all envs

    def reset(self, seed: Any | None = None, options: dict[str, Any] | None = None):
        """
        Reset All Environment.
        isaaclab soft reset function. This will not reset the simulation backend.
        """
        self.update_seed(seed)
        if self.sim is None:
            self.launch_sim(self.config)
        self.sim.reset(options=options)

    def _setup_scene(self, sim: IsaacRLEnv):
        pass

    def _reset_idx(self, env, env_ids=None):
        pass

    def _post_setup_scene(self, sim: IsaacRLEnv):
        pass

    def _configure_seed_config(self, seed_cfg: Any):
        if seed_cfg is None:
            self._global_seed = None
            self._seed_list = None
            self.env_seeds = None
            return
        if self._is_sequence_seed(seed_cfg):
            seeds = [int(s) for s in seed_cfg]
            self._set_env_seeds_full(seeds)
        else:
            self._set_global_seed(int(seed_cfg))

    def get_env_seed(self, env_id: int) -> int | None:
        if self._seed_list is not None:
            if env_id >= len(self._seed_list):
                raise IndexError(f"Requested env_id {env_id} exceeds configured seeds (len={len(self._seed_list)}).")
            return self._seed_list[env_id]
        return self._global_seed

    def _set_env_seed(self, env_id: int):
        seed = self.get_env_seed(env_id)
        if seed is not None:
            seed_everywhere(seed)

    # ------------------------------------------------------------------
    # Seed management helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _is_sequence_seed(seed: Any) -> bool:
        return isinstance(seed, SequenceABC) and not isinstance(seed, str | bytes)

    def _set_global_seed(self, seed_value: int):
        self._global_seed = int(seed_value)
        if self.env_seeds is not None:
            self.env_seeds = [self._global_seed for _ in self.env_seeds]
            self._seed_list = list(self.env_seeds)
        else:
            self._seed_list = None

    def _set_env_seeds_full(self, seeds: Sequence[int]):
        num_envs = int(self.config.scene.num_envs)
        seed_list = [int(s) for s in seeds]
        if len(seed_list) != num_envs:
            raise ValueError(f"Seed list length {len(seed_list)} does not match num_envs {num_envs}.")
        self.env_seeds = list(seed_list)
        self._seed_list = list(seed_list)
        self._global_seed = seed_list[0] if seed_list else None

    def _process_seed_input(self, seed: Any) -> tuple[int | None, list[int] | None]:
        if seed is None:
            return None, self.env_seeds if self.env_seeds is not None else None

        if self._is_sequence_seed(seed):
            self._set_env_seeds_full(seed)
            return (
                self._global_seed,
                list(self.env_seeds) if self.env_seeds is not None else None,
            )

        self._set_global_seed(int(seed))
        return self._global_seed, None
