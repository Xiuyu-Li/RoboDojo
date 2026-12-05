"""Render native cameras before reading their latest scheduled frames."""

from __future__ import annotations


def wait_for_latest_cameras(
    env,
    capture_manager=None,
    min_passes: int = 1,
    max_passes: int = 16,
) -> int:
    """Render at least ``min_passes`` and bound native annotator warm-up.

    RTX cameras use physics simulation time and their authored tick rates. A
    render with no due camera tick intentionally leaves the latest scheduled
    frame available. A due tick must advance its render product's simulation
    timestamp. This function does not read timeline time or advance physics.
    """
    required = max(1, int(min_passes))
    max_passes = max(required, int(max_passes))
    passes = 0
    while passes < max_passes:
        env.render()
        passes += 1
        ready = capture_manager is None or capture_manager._prepare_data()
        if passes >= required and ready:
            return passes

    raise RuntimeError(
        f"Native cameras produced no complete fresh render after {passes} passes; "
        "every due render-product tick must advance its simulation timestamp"
    )
