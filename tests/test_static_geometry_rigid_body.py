"""Unit tests for removing RigidBodyAPI from static geometry.

Runs offline: each test loads the module under a temporary name, so nothing stays in
``sys.modules`` afterwards. The referenced-asset test needs OpenUSD (``pip install usd-core``)
and is skipped without it.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types
from unittest.mock import patch

import numpy as np
import pytest

OBJECTS_DIR = Path(__file__).parents[1] / "env/scene_manager/objects"


def _load_module(name: str, stubs: dict):
    """Load ``env/scene_manager/objects/<name>.py`` under a temporary name with ``stubs`` in ``sys.modules``."""
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", OBJECTS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


def _load_scene_module(name: str):
    """Load a scene-object module with Isaac Sim / USD modules stubbed."""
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
    return _load_module(name, stubs), calls


def test_geometry_object_removes_rigid_body_api_when_static_and_preserves_root_when_kinematic():
    geometry_mod, calls = _load_scene_module("geometry")

    static_geom = geometry_mod.GeometryObject(
        prim_path="/World/envs/env_0/Geometry/bread_shelf/bread_shelf_0_5",
        usd_path="bread_shelf_00000.usdz",
        inst_config={"physics": {"collision": True, "kinematic": False}, "visual": {}},
        env_origin=np.zeros(3),
        default_pos=(0.0, 0.0, 0.0),
        default_ori=(1.0, 0.0, 0.0, 0.0),
        scale=(1.0, 1.0, 1.0),
    )
    assert static_geom._rigid is None
    assert calls["remove_rigid_bodies"] == [(static_geom.prim, True)]
    assert calls["set_kinematic_body"] == []

    kinematic_geom = geometry_mod.GeometryObject(
        prim_path="/World/envs/env_0/Geometry/xylophone/xylophone_0_1",
        usd_path="xylophone_00000.usdz",
        inst_config={"physics": {"collision": True, "kinematic": True}, "visual": {}},
        env_origin=np.zeros(3),
        default_pos=(0.0, 0.0, 0.0),
        default_ori=(1.0, 0.0, 0.0, 0.0),
        scale=(1.0, 1.0, 1.0),
    )
    assert kinematic_geom._rigid is not None
    assert calls["remove_rigid_bodies"][-1] == (kinematic_geom.prim, False)
    assert calls["set_kinematic_body"] == [kinematic_geom.prim]


def test_remove_rigid_bodies_strips_root_and_descendant_apis():
    class FakeAttr:
        def __init__(self, log, name):
            self._log = log
            self._name = name

        def Set(self, value):
            self._log.append((self._name, value))

    class FakeRigidBodyAPI:
        def __init__(self, prim):
            self._prim = prim

        def CreateRigidBodyEnabledAttr(self):
            return FakeAttr(self._prim.attr_sets, "rigidBodyEnabled")

    class FakePhysxRigidBodyAPI:
        pass

    class FakePrim:
        def __init__(self, path, apis, *, proxy=False):
            self.path = path
            self.apis = set(apis)
            self._proxy = proxy
            self.attr_sets = []
            self.removed = []

        def IsValid(self):
            return True

        def IsInstanceProxy(self):
            return self._proxy

        def HasAPI(self, api_cls):
            return api_cls in self.apis

        def RemoveAPI(self, api_cls):
            self.apis.discard(api_cls)
            self.removed.append(api_cls)

    root = FakePrim("/root", {FakeRigidBodyAPI, FakePhysxRigidBodyAPI})
    child = FakePrim("/root/mesh", {FakeRigidBodyAPI})
    proxy = FakePrim("/root/inst/mesh", {FakeRigidBodyAPI}, proxy=True)
    tree = [root, child, proxy]

    pxr_mod = types.ModuleType("pxr")
    pxr_mod.Usd = types.SimpleNamespace(PrimRange=lambda _root: list(tree))
    pxr_mod.UsdPhysics = types.SimpleNamespace(RigidBodyAPI=FakeRigidBodyAPI)
    pxr_mod.PhysxSchema = types.SimpleNamespace(PhysxRigidBodyAPI=FakePhysxRigidBodyAPI)

    phys_utils = _load_module("physics_utils", {"pxr": pxr_mod})

    # include_root=False leaves root intact and strips non-proxy descendants only.
    phys_utils.disable_nested_rigid_bodies(root)
    assert FakeRigidBodyAPI in root.apis
    assert FakePhysxRigidBodyAPI in root.apis
    assert child.apis == set()
    assert child.attr_sets == [("rigidBodyEnabled", False)]
    assert FakeRigidBodyAPI in proxy.apis  # instance proxies are skipped

    # include_root=True strips root RigidBodyAPI + PhysxRigidBodyAPI too.
    phys_utils.remove_rigid_bodies(root, include_root=True)
    assert root.apis == set()
    assert root.attr_sets == [("rigidBodyEnabled", False)]
    assert root.removed == [FakeRigidBodyAPI, FakePhysxRigidBodyAPI]


def test_remove_rigid_bodies_removes_schemas_authored_in_a_referenced_asset():
    pytest.importorskip("pxr")
    from pxr import Sdf, Usd, UsdPhysics

    stubs = {}
    try:
        from pxr import PhysxSchema  # noqa: F401
    except ImportError:
        # usd-core has no PhysX schemas. MassAPI stands in for PhysxRigidBodyAPI:
        # the asset below never applies it, so that branch does nothing here.
        stubs["pxr.PhysxSchema"] = types.ModuleType("pxr.PhysxSchema")
        stubs["pxr.PhysxSchema"].PhysxRigidBodyAPI = UsdPhysics.MassAPI
    phys_utils = _load_module("physics_utils", stubs)

    asset = Sdf.Layer.CreateAnonymous("shelf.usda")
    asset.ImportFromString(
        """#usda 1.0
(
    defaultPrim = "shelf"
)

def Xform "shelf" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI"]
)
{
    def Mesh "board" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI"]
    )
    {
    }
}
"""
    )
    asset_text = asset.ExportToString()

    stage = Usd.Stage.CreateInMemory()
    roots = {}
    for name in ("static", "kinematic"):
        roots[name] = stage.DefinePrim(f"/World/envs/env_0/Geometry/{name}_shelf", "Xform")
        roots[name].GetReferences().AddReference(asset.identifier)
        assert roots[name].HasAPI(UsdPhysics.RigidBodyAPI)
        assert roots[name].GetChild("board").HasAPI(UsdPhysics.RigidBodyAPI)

    phys_utils.remove_rigid_bodies(roots["static"])
    phys_utils.remove_rigid_bodies(roots["kinematic"], include_root=False)

    assert not roots["static"].HasAPI(UsdPhysics.RigidBodyAPI)
    assert not roots["static"].GetChild("board").HasAPI(UsdPhysics.RigidBodyAPI)
    assert roots["static"].GetChild("board").HasAPI(UsdPhysics.CollisionAPI)
    assert roots["kinematic"].HasAPI(UsdPhysics.RigidBodyAPI)
    assert not roots["kinematic"].GetChild("board").HasAPI(UsdPhysics.RigidBodyAPI)
    # The removals are local opinions on the stage; the referenced asset is unchanged.
    assert asset.ExportToString() == asset_text
