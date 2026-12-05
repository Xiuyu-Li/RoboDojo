import os
from pathlib import Path
import subprocess
import sys

from scripts.internal.task_inventory import build_inventory

ROOT = Path(__file__).resolve().parents[1]


def test_pinned_benchmark_flag_is_consumed_by_shell_launcher(tmp_path):
    python = tmp_path / "python"
    python.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    python.chmod(0o755)
    env = dict(os.environ, PATH=os.pathsep.join([str(tmp_path), str(Path(sys.executable).parent), os.environ["PATH"]]))
    result = subprocess.run(
        [
            "bash", "scripts/eval_policy.sh", "--bench_name", "RoboDojo", "--task_name", "stack_bowls",
            "--policy_name", "demo_policy", "--env_cfg_type", "arx_x5", "--root_dir", str(ROOT),
            "--port", "9999", "--device_id", "0", "--additional_info", "test", "--seed", "0",
        ],
        cwd=ROOT, env=env, text=True, capture_output=True, check=True,
    )
    argv = result.stdout.split("src/eval_client/main.py\n", 1)[1].splitlines()
    assert "--bench_name" not in argv
    assert argv[argv.index("--task_name") + 1] == "stack_bowls"


def test_liquid_tasks_are_unavailable_in_inventory_and_preflight():
    tasks = {task["name"]: task for task in build_inventory()["tasks"]}
    for name in ("pour_by_language", "pour_liquid_into_cup", "pour_liquid_into_cup_random"):
        assert tasks[name]["runnable"] is False
        assert "GPU particle simulation" in tasks[name]["unsupported_reason"]

    result = subprocess.run(
        [sys.executable, "scripts/internal/task_inventory.py", "--validate-task", "pour_by_language"],
        cwd=ROOT, text=True, capture_output=True,
    )
    assert result.returncode == 2
    assert "pour_by_language: liquid tasks require GPU particle simulation" in result.stderr
