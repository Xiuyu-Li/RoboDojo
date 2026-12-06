import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_docker_client_preserves_full_tls_endpoint(tmp_path):
    url = "wss://policy.example/ws/evaluate"
    python = tmp_path / "python"
    python.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    python.chmod(0o755)
    timeout = tmp_path / "timeout"
    timeout.write_text("#!/bin/bash\nexit 1\n")
    timeout.chmod(0o755)
    path = os.pathsep.join([str(tmp_path), str(Path(sys.executable).parent), os.environ["PATH"]])
    result = subprocess.run(
        [
            "bash",
            "scripts/robodojo.sh",
            "client",
            "--task",
            "stack_bowls",
            "--policy-name",
            "demo_policy",
            "--policy-url",
            url,
        ],
        cwd=ROOT,
        env=dict(os.environ, PATH=path),
        check=True,
        capture_output=True,
        text=True,
    )
    argv = result.stdout.split("src/eval_client/main.py\n", 1)[1].splitlines()
    assert argv[argv.index("--policy_server_url") + 1] == url
    assert argv[argv.index("--host") + 1] == "policy.example"
    assert argv[argv.index("--port") + 1] == "443"
