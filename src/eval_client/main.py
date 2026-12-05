import argparse
import importlib
import json
import os

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_physx.physics import PhysxCfg
from omegaconf import OmegaConf

from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
from src.eval_client.path_utils import make_run_id, safe_path_component
from src.eval_client.recovery import exit_for_shell_restart, restart_or_exit
from utils.cluttered_generator import UnStableError
from utils.load_file import load_yaml
from utils.pipeline_utils import process_config, process_randomization, resolve_random_task_num_envs

parser = argparse.ArgumentParser()
parser.add_argument("--task_name", required=True)
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn.")
parser.add_argument(
    "--env_cfg_type",
    type=str,
    required=True,
    help="config file name for evaluation",
)
parser.add_argument("--device_id", type=int, required=True, help="the device id for current process")
parser.add_argument(
    "--policy_name",
    type=str,
    required=True,
    help="XPolicyLab module name for deployment",
)
parser.add_argument("--port", type=int, required=True, help="the port for the policy WebSocket server")
parser.add_argument(
    "--host",
    type=str,
    default="localhost",
    help="IP address or hostname of the policy server. Defaults to localhost.",
)
parser.add_argument(
    "--protocol",
    choices=("ws",),
    default="ws",
    help=(
        "Env-to-policy transport. 'ws' is the default WebSocket protocol "
        "(msgpack frames over ws://host:port); also set as protocol: ws in deploy.yml."
    ),
)
parser.add_argument(
    "--policy_server_url",
    type=str,
    default="",
    help=(
        "Full WebSocket URL for the policy server (e.g. ws://127.0.0.1:9999). "
        "Built from --host and --port when omitted."
    ),
)
parser.add_argument(
    "--additional_info",
    type=str,
    required=True,
    help="additional information for the evaluation",
)


parser.add_argument("--seed", type=int, required=True, help="policy seed for eval")

parser.add_argument("--headless", action="store_true", help="Run without a viewport")
# Pinned XPolicyLab adapters still pass this flag when launching the client directly.
parser.add_argument("--enable_cameras", action="store_true", default=True, help=argparse.SUPPRESS)
add_launcher_args(parser)

task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")
BENCHMARK_PATH = os.path.join(ROOT_DIR, "task", BENCHMARK)


def _physx_monitor_needed(task_name) -> bool:
    """Enable the PhysX log monitor only for tasks whose Config declares a
    non-empty `Articulation` section (those bodies trigger the PhysX
    "Invalid PhysX transform" / CUDA failures we recover from). Read with a
    lightweight YAML load before Kit; any failure falls back to
    enabled (fail-safe).
    """
    cfg_path = task_registry.task_config_path(os.path.join(ROOT_DIR, "task", BENCHMARK, "config"), task_name)
    try:
        import yaml

        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return bool(cfg.get("Articulation"))
    except Exception:
        return True


def _eval_batch_from_deploy(policy_name):
    deploy_yml_path = os.path.join(ROOT_DIR, "XPolicyLab", "policy", policy_name, "deploy.yml")
    deploy_yml = load_yaml(deploy_yml_path) if os.path.isfile(deploy_yml_path) else {}
    return bool(deploy_yml.get("eval_batch", False))


def _resume_manifest_path(eval_cfg, run_id):
    """Mirror of EvalEnv.resume_manifest_path() so we can load BEFORE
    constructing the env. Keeping the layout aligned avoids drift between
    the writer and reader paths.
    """
    safe_task_name = safe_path_component(eval_cfg["task_name"], "task_name")
    safe_policy_name = safe_path_component(eval_cfg["policy_name"], "policy_name")
    safe_config_name = safe_path_component(eval_cfg["config_name"], "config_name")
    safe_additional_info = safe_path_component(eval_cfg.get("additional_info", ""), "additional_info", allow_empty=True)
    safe_run_id = safe_path_component(run_id, "ROBODOJO_RUN_ID")
    eval_seed_component = safe_path_component(f"{eval_cfg.get('seed', 0)}_{safe_additional_info}", "eval seed")
    return os.path.join(
        "eval_result",
        BENCHMARK,
        safe_task_name,
        safe_policy_name,
        safe_config_name,
        eval_seed_component,
        f"_resume_{safe_run_id}.json",
    )


def _load_resume_manifest(eval_cfg, run_id):
    """Return parsed manifest dict, or None if no resume is in progress."""
    path = _resume_manifest_path(eval_cfg, run_id)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fp:
            data = json.load(fp)
    except Exception as e:
        print(f"[main] failed to load resume manifest at {path}: {e}; ignoring.")
        return None
    print(
        f"[main] resuming from manifest {path} "
        f"(success={data.get('success_nums')} fail={data.get('fail_nums')} "
        f"unstable={data.get('unstable_nums', 0)} "
        f"completed={len(data.get('completed_layout_ids') or [])} "
        f"abandoned={len(data.get('abandoned_layout_ids') or [])} "
        f"unstable_layouts={len(data.get('unstable_layout_ids') or [])} "
        f"restart_count={data.get('restart_count', 0)})"
    )
    return data


def _delete_resume_manifest(env):
    """Best-effort cleanup at normal completion. Failure is non-fatal."""
    try:
        path = env.resume_manifest_path()
    except Exception:
        return
    try:
        if os.path.exists(path):
            os.unlink(path)
            print(f"[main] removed resume manifest {path} (eval completed)")
    except Exception as e:
        print(f"[main] failed to unlink resume manifest {path}: {e}")


def _close_model_client(env):
    """Best-effort graceful close for policy communication."""
    try:
        model_client = getattr(env, "model_client", None)
        close = getattr(model_client, "close", None)
        if callable(close):
            close()
    except Exception as e:
        print(f"[main] failed to close model client: {e}")


FATAL_INFRA_EXCEPTIONS = (
    ImportError,
    ConnectionError,
    TimeoutError,
    FileNotFoundError,
    PermissionError,
    OSError,
)


def _is_fatal_infra_error(exc: Exception) -> bool:
    from torch import AcceleratorError

    if isinstance(exc, (*FATAL_INFRA_EXCEPTIONS, AcceleratorError)):
        return True
    return any(
        cls.__module__.startswith("websockets") and cls.__name__ == "WebSocketException" for cls in type(exc).__mro__
    )


def main():
    args_cli = parser.parse_args()
    config_path = task_registry.task_config_path(os.path.join(BENCHMARK_PATH, "config"), args_cli.task_name)
    if not args_cli.task_name.isidentifier() or not config_path.is_file():
        parser.error(f"unknown task {args_cli.task_name!r}")
    if reason := task_registry.unsupported_reason(config_path):
        parser.error(f"{args_cli.task_name}: {reason}")
    if not os.environ.get("ROBODOJO_RUN_ID"):
        os.environ["ROBODOJO_RUN_ID"] = make_run_id()
    os.environ["ROBODOJO_RUN_ID"] = safe_path_component(os.environ["ROBODOJO_RUN_ID"], "ROBODOJO_RUN_ID")

    from src.eval_client.physx_warning_monitor import get_monitor

    enable_monitor = _physx_monitor_needed(args_cli.task_name)
    print(f"[main] PhysX monitor enabled={enable_monitor} (task={args_cli.task_name})")
    if enable_monitor:
        get_monitor().start(enabled=True)
    try:
        # Enable Lab's offscreen render pump for RoboDojo's direct camera render products.
        args_cli.video = True
        args_cli.kit_args = (
            f"{args_cli.kit_args} --enable isaacsim.sensors.experimental.rtx --enable isaacsim.core.nodes"
        ).strip()
        with launch_simulation(PhysxCfg(), args_cli):
            run_evaluation(args_cli, enable_monitor)
    finally:
        if enable_monitor:
            get_monitor().shutdown()


def run_evaluation(args_cli, enable_monitor):
    from omni.kit.app import get_app

    from src.eval_client.eval_env import create_eval_env
    from src.eval_client.physx_warning_monitor import PhysXBrokenError, PhysXFatalError, get_monitor

    task_name = args_cli.task_name
    num_envs = args_cli.num_envs
    eval_cfg_name = args_cli.env_cfg_type
    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, eval_cfg_name + ".yml"))
    eval_cfg["task_name"] = task_name
    eval_cfg["num_envs"] = num_envs
    eval_cfg["device_id"] = args_cli.device_id
    eval_batch = _eval_batch_from_deploy(args_cli.policy_name)
    eval_cfg["eval_batch"] = eval_batch
    eval_cfg["policy_name"] = args_cli.policy_name
    eval_cfg["additional_info"] = args_cli.additional_info
    eval_cfg["seed"] = args_cli.seed
    eval_cfg["physx_monitor_enabled"] = enable_monitor

    deploy_cfg = {}
    deploy_cfg["policy_name"] = args_cli.policy_name
    deploy_cfg["port"] = args_cli.port
    deploy_cfg["host"] = args_cli.host
    deploy_cfg["protocol"] = args_cli.protocol
    deploy_cfg["policy_server_url"] = args_cli.policy_server_url or f"ws://{args_cli.host}:{args_cli.port}"
    deploy_cfg["evaluation_id"] = os.environ["ROBODOJO_RUN_ID"]
    deploy_cfg["trial_id"] = f"{task_name}-{os.environ['ROBODOJO_RUN_ID']}"
    deploy_cfg["action_case_id"] = f"{task_name}_case"
    deploy_cfg["repeat_index"] = None
    env_cfg = OmegaConf.create(
        {
            "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", eval_cfg["config"]["sim"] + ".yml")),
            "scene": load_yaml(
                os.path.join(
                    ENV_CONFIG_PATH,
                    "scene",
                    eval_cfg["config"]["scene"] + ".yml",
                )
            ),
            "camera": load_yaml(
                os.path.join(
                    ENV_CONFIG_PATH,
                    "camera",
                    eval_cfg["config"]["camera"] + ".yml",
                )
            ),
            "robot": load_yaml(
                os.path.join(
                    ENV_CONFIG_PATH,
                    "robot",
                    eval_cfg["config"]["robot"] + ".yml",
                )
            ),
            "task_env": load_yaml(task_registry.task_config_path(os.path.join(BENCHMARK_PATH, "config"), task_name)),
            "eval_cfg": eval_cfg,
            "deploy_cfg": deploy_cfg,
        }
    )
    capped_num_envs = resolve_random_task_num_envs(task_name, num_envs, env_cfg.sim)
    if capped_num_envs != num_envs:
        print(f"[main] Random task {task_name}: num_envs capped {num_envs} -> {capped_num_envs} ")
    num_envs = capped_num_envs
    if not eval_batch and num_envs != 1:
        print(
            f"[main] eval_batch=false in XPolicyLab/policy/{args_cli.policy_name}/deploy.yml; "
            f"forcing num_envs {num_envs} -> 1"
        )
        num_envs = 1
    eval_cfg["num_envs"] = num_envs
    OmegaConf.update(env_cfg, "sim.scene.num_envs", num_envs, force_add=True)
    OmegaConf.update(env_cfg, "eval_cfg.num_envs", num_envs, force_add=True)
    env_cfg = process_randomization(env_cfg)
    env_cfg, eval_num = process_config(env_cfg, task_name=task_name)

    if os.environ.get("EVAL_NUM"):
        _env_eval_num = os.environ.get("EVAL_NUM")
        if str(_env_eval_num).lower() != "native":
            eval_num = min(int(_env_eval_num), int(eval_num))
    eval_cfg["eval_num"] = eval_num

    OmegaConf.update(
        env_cfg,
        "camera.default_frequency",
        eval_cfg["observation"].get("collect_freq", 0),
        force_add=True,
    )

    env_cfg.sim.seed = [0 for _ in range(num_envs)]
    env_cfg.sim.device = args_cli.device
    run_id = os.environ["ROBODOJO_RUN_ID"]
    resume_state = _load_resume_manifest(eval_cfg, run_id)
    env = create_eval_env(env_cfg, get_app(), resume_state=resume_state)
    eval_time = env.success_nums + env.fail_nums
    if eval_time >= eval_num:
        # Already complete on resume - nothing left to do.
        env.env_seeds = None
    else:
        env.env_seeds = env.seed_manager.get_seeds(max_count=eval_num - eval_time)
    while env.env_seeds is not None:
        retry_round = False
        if enable_monitor:
            get_monitor().reset()
        bad_envs = None
        try:
            env.reset(seed=env.env_seeds)
            env.run_eval()
            env.seed_manager.eval_step()

        except PhysXFatalError as e:
            # Unrecoverable: GPU/CUDA context is dead. Persist progress
            # and re-exec (or sys.exit(99) for bash to restart).
            if not enable_monitor:
                raise
            if get_monitor().requires_shell_restart():
                exit_for_shell_restart(env, str(e))
            restart_or_exit(env, str(e))

        except PhysXBrokenError as e:
            # Monitor caught the warning in time. Abandon broken-env seeds and
            # refill from the queue rather than counting simulator errors as
            # policy failures.
            active_env_slots = set(getattr(env, "current_env_seed_map", {}).keys())
            active_bad = sorted(i for i in e.broken_envs if i in active_env_slots)
            if active_bad:
                bad_envs = active_bad
            else:
                bad_envs = None
                env.seed_manager.eval_step()

        except UnStableError:
            env.seed_manager.eval_step()
        except Exception as e:
            import traceback

            print(
                f"[Eval] unhandled exception during reset/run_eval: {type(e).__name__}: {e}",
                flush=True,
            )
            traceback.print_exc()
            if enable_monitor and get_monitor().is_fatal():
                fatal_msg = get_monitor().get_fatal_message() or str(e)
                if get_monitor().requires_shell_restart():
                    exit_for_shell_restart(env, fatal_msg)
                restart_or_exit(env, fatal_msg)
            active_env_slots = set(getattr(env, "current_env_seed_map", {}).keys())
            bad = {i for i in get_monitor().get_broken_envs() if i in active_env_slots} if enable_monitor else set()
            if bad:
                print(
                    f"[PhysX] downstream exception {type(e).__name__} with "
                    f"monitor broken_envs={sorted(bad)}; treating as PhysX break."
                )
                bad_envs = sorted(bad)
            elif _is_fatal_infra_error(e):
                print(
                    f"[Eval] fatal infrastructure error ({type(e).__name__}); aborting evaluation.",
                    flush=True,
                )
                _close_model_client(env)
                try:
                    env.close()
                except Exception:
                    pass
                if enable_monitor:
                    get_monitor().shutdown()
                raise
            else:
                try:
                    env.record_batch_failure(e)
                except Exception as record_error:
                    print(f"[Eval] failed to record batch failure: {record_error}", flush=True)
                env.seed_manager.eval_step()

        if bad_envs is not None:
            # Abandon broken-env seeds, refill from the seed queue, and
            # retry this round iff there is at least one real seed left.
            bad_seeds = env.get_seeds_for_envs(bad_envs)
            env.abandoned_seeds.update(bad_seeds)
            try:
                env.persist_resume_manifest()
            except Exception as persist_error:
                print(f"[PhysX] persist_resume_manifest after abandon failed: {persist_error}", flush=True)

            replacements = env.seed_manager.get_seeds(max_count=len(bad_envs)) or []
            bad_env_set = set(bad_envs)
            active_bad = bad_env_set & set(env.current_env_seed_map)
            already_unstable_seeds = set(getattr(env, "unstable_seeds", ()))
            new_batch = [None] * env.num_envs
            for env_idx, seed in env.current_env_seed_map.items():
                if env_idx not in bad_env_set and seed not in already_unstable_seeds:
                    new_batch[env_idx] = seed
            for k, env_idx in enumerate(bad_envs):
                if k < len(replacements):
                    new_batch[env_idx] = replacements[k]
            env.env_seeds = new_batch

            real_remaining = sum(1 for s in env.env_seeds if s is not None)
            print(
                f"[PhysX] broken envs={bad_envs} -> abandon seeds={sorted(bad_seeds)}; "
                f"refill from queue={replacements}; new batch={env.env_seeds}; "
                f"real_remaining={real_remaining}"
            )
            env.close()
            if real_remaining == 0 or not active_bad:
                print("[PhysX] no actionable seeds remaining in this batch, advancing.")
                retry_round = False
            else:
                retry_round = True

        if retry_round:
            continue

        print(f"Success nums: {env.success_nums}, Fail nums: {env.fail_nums}, Unstable nums: {env.unstable_nums}")
        eval_time = env.success_nums + env.fail_nums
        if eval_time >= eval_num:
            break

        env.env_seeds = env.seed_manager.get_seeds(max_count=eval_num - eval_time)
        if env.env_seeds is None:
            print("No more seeds to run, exiting.")
            break

    _close_model_client(env)
    env.close()
    _delete_resume_manifest(env)


if __name__ == "__main__":
    main()
