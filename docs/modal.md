# Run the RoboDojo simulator on Modal

`modal_runner.py` builds the same Dockerfile with Modal, clears the
image entrypoint for Modal's runner, mounts preseeded Volumes, and invokes the
existing RoboDojo client. See the [Docker image requirements](../docker/README.md#prerequisites)
for the RTX and driver requirements. Trained policies require a server reachable
from the Modal container.

Install and authenticate the Modal CLI in the calling environment. Create an
assets Volume whose root contains `Robots/`, `Object/`, `Eval_Layout/`, and the
other RoboDojo asset directories. The output Volume can be empty. Override the
default Volume names and GPU type through the calling environment.

```bash
export ROBODOJO_ASSETS_VOLUME=robodojo-assets
export ROBODOJO_OUTPUT_VOLUME=robodojo-output
export MODAL_GPU=L40S
export ROBODOJO_CODE_REVISION="$(git rev-parse HEAD)"

modal run modal_runner.py \
  --task stack_bowls \
  --policy-name <POLICY_NAME> \
  --policy-url wss://policy.example/ws \
  --env-gpu 0 \
  --eval-num 1 \
  --assets-revision <ASSETS_REVISION> \
  --accept-nvidia-eula
```

The flag is required. Without it, the launcher exits before remote execution.
The remote process sets `OMNI_KIT_ALLOW_ROOT=1` because Modal runs as root, and
sets `OMNI_KIT_ACCEPT_EULA=YES` for that process only. Other client options include
`--env-cfg`, `--ckpt`, `--action-type`, and `--seed`.
`ROBODOJO_CODE_REVISION` and `UBUNTU_APT_MIRROR` are forwarded as image build arguments.
`--assets-revision` sets `ROBODOJO_ASSETS_REVISION` for the remote client so the
core can record both revisions in `_provenance.json`.
Use `--num-envs` to set the client environment count (default `1`). `--eval-num`
is a positive integer and is also the exact episode count required from the
completed run (default `1`).

Use `--policy-url` for WebSocket endpoints with TLS or a path. If using a
private tunnel, configure it separately so the runner can reach the endpoint.
Use `--policy-host HOST --policy-port PORT` for a plain WebSocket server.

For a simulator-only smoke test, omit the endpoint flags and select the bundled
demo policy. The launcher starts it on loopback for the duration of the run.

```bash
modal run modal_runner.py \
  --task stack_bowls --policy-name demo_policy --action-type joint \
  --ckpt demo --eval-num 1 --accept-nvidia-eula
```

Each invocation assigns a unique `ROBODOJO_RUN_ID`. After a normal client exit,
the runner calls `scripts/internal/check_eval_artifacts.py` on the exact run
directory and requires the requested episodes and complete camera recordings.
Missing or invalid artifacts fail the function. The output Volume is committed
after successful and failed remote execution.

After the image builds, `modal run` gives the container `180` seconds to reach
the evaluation function, including scheduling and any startup retries. Set
`MODAL_STARTUP_TIMEOUT_SECONDS` to change this deadline. Evaluation has its own
timeout of `1800` seconds, configurable with `MODAL_TIMEOUT_SECONDS`. The launcher
cancels the invocation if either wait expires or you interrupt the command.

## Pi_05 checkpoint smoke test

Prepare the policy in its own environment using the [pinned Pi_05 instructions](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0/policy/Pi_05/README.md).
Use the public `RoboDojo-sim-arx_x5-joint-2` checkpoint at step `59999`, as selected
by the pinned policy's `deploy.yml`. Start the server on a network interface
reachable by your simulator client.

```bash
bash scripts/robodojo.sh server \
  --policy-dir XPolicyLab/policy/Pi_05 --task stack_bowls \
  --ckpt RoboDojo-sim-arx_x5-joint-2 --policy-env uv \
  --env-cfg arx_x5 --action-type joint --policy-port 9999

modal run modal_runner.py \
  --task stack_bowls --policy-name Pi_05 --policy-host <POLICY_HOST> \
  --policy-port 9999 --env-cfg arx_x5 --action-type joint \
  --ckpt RoboDojo-sim-arx_x5-joint-2 --eval-num 1 --accept-nvidia-eula
```
