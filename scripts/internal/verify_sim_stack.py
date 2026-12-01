"""Check simulator package pins without starting Kit or accepting its license."""

from importlib.metadata import version
import sys


def main() -> None:
    from curobo.batch_motion_planner import BatchMotionPlanner, MotionPlannerCfg  # noqa: F401
    from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg  # noqa: F401
    from curobo.motion_planner import MotionPlanner  # noqa: F401
    from curobo.types import ToolPoseCriteria  # noqa: F401
    import torch

    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(f"RoboDojo requires Python 3.12, found {sys.version.split()[0]}")
    expected = {
        "isaacsim": "6.2.0.0",
        "isaaclab": "3.0.0",
        "torch": "2.11.0",
        "torchvision": "0.26.0",
    }
    for package, wanted in expected.items():
        installed = version(package).split("+", 1)[0]
        if installed != wanted:
            raise RuntimeError(f"{package} {installed} installed, expected {wanted}")
    if torch.version.cuda != "13.0":
        raise RuntimeError(f"Expected Torch cu130, found CUDA {torch.version.cuda}")
    if version("nvidia-cuda-runtime").split(".", 1)[0] != "13":
        raise RuntimeError("cuRobo's CUDA 13 runtime dependency is missing")


if __name__ == "__main__":
    main()
