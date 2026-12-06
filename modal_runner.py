"""Modal source launcher for one RoboDojo simulator client.

Run with ``modal run modal_runner.py ...``. This file defines the
recipe only; it does not launch work when imported or during repository checks.
The two Modal Volumes must exist before invocation. Assets are preseeded at the
assets Volume root, and eval_result artifacts are committed to the output Volume.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
from queue import Empty
import socket
import subprocess
import time
import uuid

import modal

from src.eval_client.policy_address import policy_address

REPO_ROOT = Path(__file__).resolve().parent
CONTAINER_ROOT = Path("/workspace/RoboDojo")
ASSETS_MOUNT = CONTAINER_ROOT / "Assets"
OUTPUT_MOUNT = CONTAINER_ROOT / "eval_result"
STARTUP_TIMEOUT_SECONDS = int(os.environ.get("MODAL_STARTUP_TIMEOUT_SECONDS", "180"))
EVAL_TIMEOUT_SECONDS = int(os.environ.get("MODAL_TIMEOUT_SECONDS", "1800"))

app = modal.App("robodojo-isaac62-client", include_source=False)
assets_volume = modal.Volume.from_name(
    os.environ.get("ROBODOJO_ASSETS_VOLUME", "robodojo-assets"),
    create_if_missing=False,
)
output_volume = modal.Volume.from_name(
    os.environ.get("ROBODOJO_OUTPUT_VOLUME", "robodojo-output"),
    create_if_missing=True,
)

# Modal supplies its own runner command. Clear any image ENTRYPOINT so a vendor
# launcher cannot consume runner flags.
simulator_image = (
    modal.Image.from_dockerfile(
        str(REPO_ROOT / "Dockerfile"),
        context_dir=str(REPO_ROOT),
        build_args={
            "ROBODOJO_CODE_REVISION": os.environ.get("ROBODOJO_CODE_REVISION", ""),
            "UBUNTU_APT_MIRROR": os.environ.get("UBUNTU_APT_MIRROR", ""),
        },
    )
    .entrypoint([])
    .add_local_file(REPO_ROOT / "modal_runner.py", "/root/modal_runner.py")
)


def policy_target_args(policy_name: str, host: str, port: int, url: str) -> list[str]:
    if url:
        if host or port:
            raise ValueError("--policy-url cannot be combined with --policy-host or --policy-port")
        policy_address(url)
        return ["--policy-url", url]
    if not host and policy_name != "demo_policy":
        raise ValueError("Use --policy-url or --policy-host for an external policy server")
    return ["--policy-host", host or "127.0.0.1", "--policy-port", str(port or 9999)]


@contextmanager
def demo_policy_server(task, env_cfg, action_type, seed, port):
    """Run XPolicyLab's demo server on loopback for an isolated smoke run."""
    command = [
        "python",
        "XPolicyLab/setup_policy_server.py",
        "--config_path",
        "XPolicyLab/policy/demo_policy/deploy.yml",
        "--protocol",
        "ws",
        "--overrides",
        f"port={port}",
        "host=127.0.0.1",
        "dataset_name=RoboDojo",
        f"task_name={task}",
        "ckpt_name=demo",
        f"env_cfg_type={env_cfg}",
        f"seed={seed}",
        "policy_name=demo_policy",
        f"action_type={action_type}",
    ]
    env = dict(os.environ, PYTHONPATH=f"{CONTAINER_ROOT}:{CONTAINER_ROOT / 'XPolicyLab'}")
    server = subprocess.Popen(command, cwd=CONTAINER_ROOT, env=env)
    try:
        deadline = time.monotonic() + 30
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"Demo policy exited during startup with status {server.returncode}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise RuntimeError("Demo policy did not start listening within 30 seconds") from exc
                time.sleep(0.25)
        yield
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


@app.function(
    image=simulator_image,
    gpu=os.environ.get("MODAL_GPU", "L40S"),
    volumes={str(ASSETS_MOUNT): assets_volume, str(OUTPUT_MOUNT): output_volume},
    startup_timeout=STARTUP_TIMEOUT_SECONDS,
    timeout=EVAL_TIMEOUT_SECONDS,
)
def run_client(
    task: str,
    policy_name: str,
    policy_host: str = "",
    policy_port: int = 0,
    policy_url: str = "",
    env_cfg: str = "arx_x5",
    env_gpu: int = 0,
    ckpt: str = "external",
    action_type: str = "ee",
    eval_num: int = 1,
    num_envs: int = 1,
    seed: int = 0,
    assets_revision: str = "",
    accept_nvidia_eula: bool = False,
    startup_signal: modal.Queue | None = None,
) -> dict[str, str | int]:
    """Run the simulator client against a separately hosted policy server."""
    if startup_signal is not None:
        startup_signal.put(True)
    if not accept_nvidia_eula:
        raise ValueError("Review the NVIDIA Isaac Sim terms and pass --accept-nvidia-eula to launch.")
    if eval_num < 1 or num_envs < 1:
        raise ValueError("eval_num and num_envs must be positive integers")
    target_args = policy_target_args(policy_name, policy_host, policy_port, policy_url)

    # Modal's container is root. These settings are process-local and are not
    # persisted in the Dockerfile or in the user's shell.
    os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
    os.environ["OMNI_KIT_ALLOW_ROOT"] = "1"
    if assets_revision:
        os.environ["ROBODOJO_ASSETS_REVISION"] = assets_revision

    run_id = f"modal_{uuid.uuid4().hex}"
    os.environ["ROBODOJO_RUN_ID"] = run_id
    run_dir = (
        OUTPUT_MOUNT
        / "RoboDojo"
        / task
        / policy_name
        / env_cfg
        / f"{seed}_ckpt_name={ckpt},action_type={action_type}"
        / run_id
    )
    command = [
        "bash",
        "scripts/robodojo.sh",
        "client",
        "--task",
        task,
        "--policy-name",
        policy_name,
        "--env-cfg",
        env_cfg,
        "--env-gpu",
        str(env_gpu),
        "--ckpt",
        ckpt,
        "--action-type",
        action_type,
        "--eval-num",
        str(eval_num),
        "--num-envs",
        str(num_envs),
        "--seed",
        str(seed),
        *target_args,
    ]
    try:
        if not (ASSETS_MOUNT / "Robots").is_dir():
            raise RuntimeError(f"Preseeded assets are missing under {ASSETS_MOUNT}")
        policy_server = (
            nullcontext()
            if policy_host or policy_url
            else demo_policy_server(task, env_cfg, action_type, seed, policy_port or 9999)
        )
        with policy_server:
            completed = subprocess.run(command, cwd=CONTAINER_ROOT, check=False)
        if completed.returncode:
            raise RuntimeError(f"RoboDojo client exited with status {completed.returncode}")
        checked = subprocess.run(
            [
                "python",
                "scripts/internal/check_eval_artifacts.py",
                str(run_dir),
                "--episodes",
                str(eval_num),
            ],
            cwd=CONTAINER_ROOT,
            check=False,
        )
        if checked.returncode:
            raise RuntimeError(f"Evaluation artifacts are incomplete: {run_dir}")
    finally:
        output_volume.commit()
    return {"returncode": 0, "run_id": run_id, "run_dir": str(run_dir)}


def wait_for_client(call: modal.FunctionCall, startup_signal: modal.Queue) -> dict[str, str | int]:
    """Give container startup and evaluation separate deadlines."""
    startup_deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    try:
        while (remaining := startup_deadline - time.monotonic()) > 0:
            try:
                startup_signal.get(timeout=min(remaining, 5))
                break
            except Empty:
                # A failure before startup acknowledgement may already be available.
                try:
                    return call.get(timeout=0)
                except TimeoutError:
                    continue
        else:
            raise TimeoutError(f"The simulator container did not start within {STARTUP_TIMEOUT_SECONDS} seconds")
        return call.get(timeout=EVAL_TIMEOUT_SECONDS)
    except (TimeoutError, KeyboardInterrupt):
        call.cancel(terminate_containers=True)
        raise


@app.local_entrypoint()
def main(
    task: str,
    policy_name: str,
    policy_host: str = "",
    policy_port: int = 0,
    policy_url: str = "",
    env_cfg: str = "arx_x5",
    env_gpu: int = 0,
    ckpt: str = "external",
    action_type: str = "ee",
    eval_num: int = 1,
    num_envs: int = 1,
    seed: int = 0,
    assets_revision: str = "",
    accept_nvidia_eula: bool = False,
) -> None:
    """Expose arguments as ``modal run`` command-line options."""
    if not accept_nvidia_eula:
        raise ValueError("Review the NVIDIA Isaac Sim terms and pass --accept-nvidia-eula to launch.")
    policy_target_args(policy_name, policy_host, policy_port, policy_url)
    if eval_num < 1 or num_envs < 1:
        raise ValueError("eval_num and num_envs must be positive integers")
    with modal.Queue.ephemeral() as startup_signal:
        call = run_client.spawn(
            task=task,
            policy_name=policy_name,
            policy_host=policy_host,
            policy_port=policy_port,
            policy_url=policy_url,
            env_cfg=env_cfg,
            env_gpu=env_gpu,
            ckpt=ckpt,
            action_type=action_type,
            eval_num=eval_num,
            num_envs=num_envs,
            seed=seed,
            assets_revision=assets_revision,
            accept_nvidia_eula=accept_nvidia_eula,
            startup_signal=startup_signal,
        )
        print(wait_for_client(call, startup_signal))
