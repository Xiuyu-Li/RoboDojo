# syntax=docker/dockerfile:1
# Source recipe for the RoboDojo simulator client. The policy server, its Python
# environment, and its checkpoints run separately. Assets and results are mounts.
#
# Build: docker build -t robodojo:isaac6.2 .
# NVIDIA packages are downloaded by the caller from the official package indexes.

ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.12.9
ARG CUDA_IMAGE=nvidia/cuda:13.0.0-devel-ubuntu24.04
FROM ${UV_IMAGE} AS uv
FROM ${CUDA_IMAGE}

COPY --from=uv /uv /uvx /usr/local/bin/
ARG UBUNTU_APT_MIRROR=""

SHELL ["/bin/bash", "-c"]

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    CUDA_HOME=/usr/local/cuda-13.0 \
    PATH=/opt/robodojo/bin:/usr/local/cuda-13.0/bin:${PATH} \
    VIRTUAL_ENV=/opt/robodojo \
    LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH} \
    MUJOCO_GL=egl \
    TERM=xterm-256color \
    PIP_USER=0 \
    PYTHONNOUSERSITE=1 \
    PYTHONPATH=/workspace/RoboDojo \
    VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json

# No EULA or telemetry consent is baked into this image. Callers that launch
# Isaac Sim must explicitly set OMNI_KIT_ACCEPT_EULA=YES after reviewing the
# NVIDIA terms. Root containers also require OMNI_KIT_ALLOW_ROOT=1.

RUN sources=/etc/apt/sources.list.d/ubuntu.sources && \
    if [[ -n "${UBUNTU_APT_MIRROR}" ]]; then \
        awk -v mirror="${UBUNTU_APT_MIRROR}" \
            '/^URIs: https?:\/\/(archive|security)\.ubuntu\.com\/ubuntu\/?$/ { $0 = "URIs: " mirror } { print }' \
            "${sources}" > "${sources}.tmp" && mv "${sources}.tmp" "${sources}"; \
    else \
        sed -i -E 's@http://(archive|security)\.ubuntu\.com/ubuntu@https://\1.ubuntu.com/ubuntu@g' "${sources}"; \
    fi && \
    apt-get -o APT::Update::Error-Mode=any -o Acquire::Retries=3 update && \
    apt-get -o Acquire::Retries=3 install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        ffmpeg \
        git \
        libatomic1 \
        libegl1 \
        libgl1 \
        libglib2.0-0 \
        libglu1-mesa \
        libglx0 \
        libgomp1 \
        libice6 \
        libnghttp2-14 \
        libsm6 \
        libvulkan1 \
        libx11-6 \
        libxcursor1 \
        libxext6 \
        libxi6 \
        libxinerama1 \
        libxrandr2 \
        libxrender1 \
        libxt6 \
        netcat-openbsd \
        ninja-build \
        pkg-config \
        wget \
    && rm -rf /var/lib/apt/lists/*

# Select the NVIDIA EGL driver supplied by the container runtime. Vulkan uses
# the driver-matched ICD injected at VK_DRIVER_FILES, avoiding duplicate ICDs.
RUN mkdir -p /usr/share/glvnd/egl_vendor.d && \
    printf '%s\n' \
        '{' \
        '    "file_format_version" : "1.0.0",' \
        '    "ICD" : { "library_path" : "libEGL_nvidia.so.0" }' \
        '}' \
        > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

WORKDIR /workspace/RoboDojo

# The simulator client needs no conda wrapper: its virtualenv is on PATH.
RUN uv venv --python 3.12 --seed /opt/robodojo

COPY scripts/requirements.txt /workspace/RoboDojo/scripts/requirements.txt
RUN python -m pip install --upgrade pip && \
    uv --no-config pip install --python "$(command -v python)" -r scripts/requirements.txt

# Isaac Lab 3.0.0's official isaacsim extra installs Isaac Sim 6.2.0.0. The
# release-tagged overrides are required to reconcile Isaac Sim and Lab pins.
# Reinstall the release Torch wheels explicitly so the final stack is cu130.
ARG ISAACLAB_OVERRIDES_URL=https://raw.githubusercontent.com/isaac-sim/IsaacLab/v3.0.0/tools/wheel_builder/uv-overrides.txt
RUN uv --no-config pip install --python "$(command -v python)" \
        "isaaclab[isaacsim]==3.0.0" \
        --overrides "${ISAACLAB_OVERRIDES_URL}" \
        --extra-index-url https://pypi.nvidia.com \
        --torch-backend cu130 \
        --index-strategy unsafe-best-match && \
    uv --no-config pip install --python "$(command -v python)" \
        --reinstall-package torch --reinstall-package torchvision \
        torch==2.11.0 torchvision==0.26.0 \
        --index-url https://download.pytorch.org/whl/cu130

# Keep the existing cuRobo v2 gitlink. Its cu13 extra uses the already-installed
# Torch stack and CUDA 13 runtime. The build context excludes Git metadata.
COPY third_party/curobo/ /workspace/RoboDojo/third_party/curobo/
RUN cd third_party/curobo && \
    python -m pip uninstall -y nvidia-curobo curobo 2>/dev/null || true; \
    cd /workspace/RoboDojo/third_party/curobo && \
    python -m pip install -e ".[cu13]" --no-build-isolation

# Fail the build on a wrong package or CUDA stack before copying source layers.
COPY scripts/internal/verify_sim_stack.py /workspace/RoboDojo/scripts/internal/verify_sim_stack.py
RUN python scripts/internal/verify_sim_stack.py

# The .dockerignore allowlist limits XPolicyLab to its transport, policy
# adapters and their client-side dependencies.
COPY env/ /workspace/RoboDojo/env/
COPY env_cfg/ /workspace/RoboDojo/env_cfg/
COPY task/ /workspace/RoboDojo/task/
COPY src/ /workspace/RoboDojo/src/
COPY utils/ /workspace/RoboDojo/utils/
COPY scripts/ /workspace/RoboDojo/scripts/
COPY XPolicyLab/ /workspace/RoboDojo/XPolicyLab/
COPY pyproject.toml README.md LICENSE /workspace/RoboDojo/

RUN test -f scripts/internal/check_eval_artifacts.py && \
    test -f scripts/robodojo.sh && \
    test -f XPolicyLab/client_server/ws/model_client.py && \
    test -f XPolicyLab/policy/demo_policy/model.py && \
    test -f XPolicyLab/policy/Pi_05/deploy.py

ARG ROBODOJO_CODE_REVISION=""
ENV ROBODOJO_CODE_REVISION=${ROBODOJO_CODE_REVISION}

CMD ["bash"]
