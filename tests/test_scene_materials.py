"""Unit tests for physics-material binding on Table and GeometryObject.

Runs offline: each test loads the module under a temporary name with simulator-only
modules stubbed, so nothing stays in ``sys.modules`` afterwards.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types
from unittest.mock import patch

import numpy as np


def _load_scene_module(name: str):
    """Load ``env/scene_manager/objects/<name>.py`` with Isaac Sim / USD modules stubbed."""
    calls: dict[str, list] = {
        "bind_physics_material": [],
        "bind_visual_material": [],
        "rigid_body": [],
        "enable_collision_tree": [],
        "remove_rigid_bodies": [],
        "set_kinematic_body": [],
        "physics_material": [],
    }

    fake_prim = types.SimpleNamespace(
        GetStage=lambda: object(),
        HasAPI=lambda _api: False,
    )

    isaacsim_mod = types.ModuleType("isaacsim")
    isaacsim_core = types.ModuleType("isaacsim.core")
    isaacsim_exp = types.ModuleType("isaacsim.core.experimental")
    isaacsim_prims = types.ModuleType("isaacsim.core.experimental.prims")

    class FakeGeomPrim:
        def __init__(self, prim_path, **kwargs):
            self.prim_path = prim_path
            self.kwargs = kwargs

        def set_collision_approximations(self, _approx):
            pass

        def set_visibilities(self, _vis):
            pass

    isaacsim_prims.GeomPrim = FakeGeomPrim

    pxr_mod = types.ModuleType("pxr")
    pxr_mod.Gf = types.SimpleNamespace(Vec3f=lambda x, y, z: (x, y, z))
    pxr_mod.UsdPhysics = types.SimpleNamespace(RigidBodyAPI=object)

    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = type("FakeTensor", (), {})
    torch_mod.float32 = "float32"
    torch_mod.as_tensor = lambda arr, dtype=None: np.asarray(arr)

    sim_api_mod = types.ModuleType("env.scene_manager.objects.sim_api")
    sim_api_mod.add_reference_to_stage = lambda _usd, _path: fake_prim
    sim_api_mod.as_batch = lambda v: np.asarray(v)
    sim_api_mod.bind_physics_material = lambda p, m: calls["bind_physics_material"].append((p, m))
    sim_api_mod.bind_visual_material = lambda p, m: calls["bind_visual_material"].append((p, m))
    sim_api_mod.create_mdl_material = lambda *_a, **_kw: None
    sim_api_mod.create_preview_surface = lambda *_a, **_kw: None
    sim_api_mod.get_prim_at_path = lambda _p: fake_prim
    sim_api_mod.single_value = lambda v: v
    sim_api_mod.to_numpy = lambda v: np.asarray(v, dtype=float)
    sim_api_mod.unique_prim_path = lambda p: p

    phys_mat_mod = types.ModuleType("env.scene_manager.objects.physics_material")

    class FakePhysicsMaterial:
        def __init__(self, prim_path, **kwargs):
            self._prim_path = prim_path
            self.kwargs = kwargs
            calls["physics_material"].append((prim_path, kwargs))

    phys_mat_mod.PhysicsMaterial = FakePhysicsMaterial

    prim_mod = types.ModuleType("env.scene_manager.objects.primitives")
    prim_mod.CubeMesh = lambda *_a, **_kw: None

    rigid_body_mod = types.ModuleType("env.scene_manager.objects.rigid_body")

    class FakeRigidBody:
        def __init__(self, prim_path, **kwargs):
            self.prim_path = prim_path
            self.kwargs = kwargs
            calls["rigid_body"].append((prim_path, kwargs))

    rigid_body_mod.RigidBody = FakeRigidBody

    phys_utils_mod = types.ModuleType("env.scene_manager.objects.physics_utils")
    phys_utils_mod.enable_collision_tree = lambda prim: calls["enable_collision_tree"].append(prim)
    phys_utils_mod.enable_contact_report = lambda *_a, **_kw: None
    phys_utils_mod.remove_rigid_bodies = lambda prim, include_root=True: calls["remove_rigid_bodies"].append(
        (prim, include_root)
    )
    phys_utils_mod.set_kinematic_body = lambda prim: calls["set_kinematic_body"].append(prim)

    stubs = {
        "isaacsim": isaacsim_mod,
        "isaacsim.core": isaacsim_core,
        "isaacsim.core.experimental": isaacsim_exp,
        "isaacsim.core.experimental.prims": isaacsim_prims,
        "pxr": pxr_mod,
        "torch": torch_mod,
        "env.scene_manager.objects.sim_api": sim_api_mod,
        "env.scene_manager.objects.physics_material": phys_mat_mod,
        "env.scene_manager.objects.primitives": prim_mod,
        "env.scene_manager.objects.rigid_body": rigid_body_mod,
        "env.scene_manager.objects.physics_utils": phys_utils_mod,
    }
    module_path = Path(__file__).parents[1] / "env/scene_manager/objects" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", module_path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module, calls


def test_static_table_keeps_default_friction_and_dynamic_table_binds_material():
    table_mod, calls = _load_scene_module("table")

    static_table = table_mod.Table(
        prim_path="/World/envs/env_0/Table/table_0",
        mdl_file_path="",
        instance_config={"static": True},
    )
    assert static_table.is_static is True
    assert static_table._rigid is None
    assert static_table.physics_material is not None
    assert calls["bind_physics_material"] == []
    assert calls["rigid_body"] == []

    dynamic_table = table_mod.Table(
        prim_path="/World/envs/env_0/Table/table_1",
        mdl_file_path="",
        instance_config={"static": False, "mass": 0.2},
    )
    assert dynamic_table.is_static is False
    assert dynamic_table._rigid is not None
    assert calls["bind_physics_material"] == [
        ("/World/envs/env_0/Table/table_1", "/World/envs/env_0/Table/table_1/physics_material")
    ]
    assert len(calls["rigid_body"]) == 1


def test_geometry_object_does_not_bind_physics_material_when_collision_enabled():
    geometry_mod, calls = _load_scene_module("geometry")

    geom = geometry_mod.GeometryObject(
        prim_path="/World/envs/env_0/Geometry/xylophone_key_0",
        usd_path="",
        inst_config={"physics": {"collision": True}, "visual": {}},
        env_origin=np.zeros(3),
        default_pos=(0.0, 0.0, 0.0),
        default_ori=(1.0, 0.0, 0.0, 0.0),
        scale=(1.0, 1.0, 1.0),
    )
    assert geom.physics_material is not None
    assert len(calls["enable_collision_tree"]) == 1
    assert calls["bind_physics_material"] == []
