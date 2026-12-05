# RoboDojo Docker runner

This recipe packages only the RoboDojo simulator client, Isaac Sim, Isaac Lab,
cuRobo, and the lightweight XPolicyLab client/adapters. Run the policy server in
a separate runtime with its own dependencies and checkpoints. The client reaches
it over WebSocket through `scripts/robodojo.sh client`.

| Component | Pinned release |
| --- | --- |
| Base | `nvidia/cuda:13.0.0-devel-ubuntu24.04` |
| Python | 3.12 in `/opt/robodojo`, a uv virtualenv on `PATH` |
| Isaac Sim | 6.2.0 (`6.2.0.0` package version) |
| Isaac Lab | `isaaclab[isaacsim]==3.0.0` with the v3.0.0 overrides |
| Torch | `torch==2.11.0`, `torchvision==0.26.0`, cu130 |
| cuRobo | `d17b54ce32cba095c0b000c4c58777075d11de0e`, `cu13` extra |

## Distribution and license acceptance

The Dockerfile is distributed as source. Building the recipe downloads
official dependencies directly from NVIDIA, PyTorch, and the other upstream
package indexes. Users obtain and use those dependencies under their providers'
terms.

Review the [NVIDIA Isaac Sim license](https://www.nvidia.com/en-us/agreements/enterprise-software/isaac-sim-additional-software-and-materials-license/)
before launch. Isaac Sim 6.2 requires `OMNI_KIT_ACCEPT_EULA=YES` for
non-interactive Python launch. Set this at runtime for your own launch.

## Prerequisites

- Linux x86_64, Docker, and NVIDIA Container Toolkit.
- A GPU and Linux driver supported by the [Isaac Sim 6.2 requirements](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html).
  Camera evaluations need a GPU with RTX rendering support. NVIDIA lists Linux
  driver `595.58.03` for Isaac Sim RTX on x86_64. Driver `580.65.06` is the
  CUDA 13 compatibility floor for the Torch stack.
- Enough disk space for the large Isaac Sim package set and build cache.
- A predownloaded RoboDojo `Assets/` directory and a writable `eval_result/`.
- A separately running policy server reachable from the container.

Verify the container toolkit with:

```bash
docker run --rm --gpus all \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi
```

`docker/install_docker_nvidia.sh` is available for hosts that still need Docker
and the NVIDIA Container Toolkit.

## Build

From the repository root:

```bash
docker build \
  --build-arg ROBODOJO_CODE_REVISION="$(git rev-parse HEAD)" \
  -t robodojo:isaac6.2 .
```

The optional build argument records the source revision in runtime provenance.
It can also be supplied or overridden with `-e ROBODOJO_CODE_REVISION=<REVISION>`.
Set `--build-arg UBUNTU_APT_MIRROR=<MIRROR_URL>` to select an Ubuntu mirror that
carries the signed Noble release, updates, security updates, and backports.

The build uses the official Isaac Lab 3.0.0 `isaacsim` extra and its
release-tagged uv override file. It then reinstalls the exact cu130 Torch wheels
to prevent index resolution from leaving a CPU Torch build. cuRobo is built from
the existing pinned gitlink. The old vendored IsaacLab submodule is not used.
Adapters with additional client-side dependencies, such as PhysicalRSI, require
those dependencies in a derived image.

## Run against a local policy server

Start the policy server in its own environment and bind it to an interface the
container can reach. For a server listening on the same host, this example uses
host networking. Set `OMNI_KIT_ACCEPT_EULA=YES` after accepting the NVIDIA terms.

```bash
docker run --rm -it --gpus all --network host --ipc host \
  -e OMNI_KIT_ACCEPT_EULA=YES \
  -e OMNI_KIT_ALLOW_ROOT=1 \
  -v "$PWD/Assets:/workspace/RoboDojo/Assets:ro" \
  -v "$PWD/Assets:$PWD/Assets:ro" \
  -v "$PWD/eval_result:/workspace/RoboDojo/eval_result" \
  -v "$HOME/.cache/warp:/root/.cache/warp" \
  -v "$HOME/.local/share/ov:/root/.local/share/ov" \
  -v "$HOME/.cache/ov:/root/.cache/ov" \
  robodojo:isaac6.2 \
  bash scripts/robodojo.sh client \
    --task stack_bowls \
    --policy-name <POLICY_NAME> \
    --policy-host 127.0.0.1 \
    --policy-port 9999 \
    --ckpt <CHECKPOINT_LABEL> \
    --eval-num 1 \
    --env-gpu 0
```

The second Assets mount preserves pre-generated cuRobo YAMLs with absolute host
paths. Fresh public asset bundles can use their included cuRobo templates
directly from the read-only mount.
The cache mounts avoid repeated Isaac Sim and cuRobo initialization work.

For a bridge-network container, add
`--add-host=host.docker.internal:host-gateway` and use
`--policy-host host.docker.internal`. For a policy server on another machine,
use its reachable hostname or address. Use `--policy-url wss://policy.example/ws`
for a TLS endpoint or `--policy-url ws://policy.example:9999/ws` for a plain
WebSocket endpoint with a path.

To expose one host GPU, use `--gpus '"device=0"'` and keep `--env-gpu 0` because
the selected device becomes index 0 inside the container. With `--gpus all`,
`--env-gpu` selects among the visible devices.

See the [Modal runner guide](../docs/modal.md) for launching the same image on
Modal.

## Validation and troubleshooting

Run package/config validation inside the built image without a policy server:

```bash
docker run --rm --gpus all --network host --ipc host \
  -v "$PWD/Assets:/workspace/RoboDojo/Assets:ro" \
  robodojo:isaac6.2 \
  bash scripts/robodojo.sh doctor --skip-conda --skip-policy
```

The doctor checks distribution versions and cuRobo imports without launching
Kit. Full evaluations require the caller's EULA opt-in.

The end-to-end Docker smoke script starts the bundled demo policy in its own
container using the same image. Explicitly accept the NVIDIA terms for the run:

```bash
ROBODOJO_ACCEPT_NVIDIA_EULA=YES bash docker/smoke_docker.sh run
```

The script checks GPU visibility, builds the image, starts the demo policy,
and validates the result JSON and camera recordings. Use
`bash docker/smoke_docker.sh clean` to stop containers from the latest smoke run.

Common failures:

- **EULA prompt or immediate Kit exit.** Pass the explicit acceptance variables
  shown above after reviewing the terms.
- **Kit rejects root.** Keep `OMNI_KIT_ALLOW_ROOT=1` for this root container, or
  adapt the recipe to a writable non-root runtime.
- **No rendering device.** Use a supported driver, `--gpus`, and
  `NVIDIA_DRIVER_CAPABILITIES=all` (already set in the image). The recipe selects
  `/etc/vulkan/icd.d/nvidia_icd.json` to avoid duplicate Vulkan drivers.
- **Cannot reach the policy server.** Check its bind address, port, firewall,
  and container networking with `nc -vz <HOST> <PORT>`.
- **Missing robot URDF.** Regenerate the cuRobo YAML paths for the active Assets
  location or provide the second Assets mount shown above.
