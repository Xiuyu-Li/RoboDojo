#!/usr/bin/env bash
# Install the native RoboDojo simulator client. Policy servers use separate
# environments owned by XPolicyLab and are not installed by this script.
set -euo pipefail

export PIP_USER=0
export PYTHONNOUSERSITE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CURRENT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SIM_ENV_NAME="${ROBODOJO_CONDA_ENV:-RoboDojo}"
ISAACLAB_VERSION="3.0.0"
ISAACSIM_VERSION="6.2.0.0"
TORCH_VERSION="2.11.0"
TORCHVISION_VERSION="0.26.0"
UV_VERSION="0.12.9"
CUROBO_COMMIT="d17b54ce32cba095c0b000c4c58777075d11de0e"
ISAACLAB_OVERRIDES_URL="${ISAACLAB_OVERRIDES_URL:-https://raw.githubusercontent.com/isaac-sim/IsaacLab/v3.0.0/tools/wheel_builder/uv-overrides.txt}"

info() { printf '\033[1;32m>>> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m>>> %s\033[0m\n' "$*"; }
error() { printf '\033[1;31m[ERROR] %s\033[0m\n' "$*" >&2; exit 1; }

activate_sim_env() {
  eval "$(conda shell.bash hook)"
  conda activate "${SIM_ENV_NAME}"
  [[ "${CONDA_DEFAULT_ENV}" == "${SIM_ENV_NAME}" ]] || error "Failed to activate ${SIM_ENV_NAME}"
}

require_python_312() {
  python - <<'PY' || error "${SIM_ENV_NAME} must be a fresh Python 3.12 environment; recreate it before installing Isaac Lab 3.0"
import sys

raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)
PY
}

uv_pip() {
  uv --no-config pip install --python "$(command -v python)" "$@"
}

install_cuda_torch() {
  uv_pip \
    --reinstall-package torch \
    --reinstall-package torchvision \
    "torch==${TORCH_VERSION}" \
    "torchvision==${TORCHVISION_VERSION}" \
    --index-url https://download.pytorch.org/whl/cu130
}

verify_stack() {
  python "${CURRENT_DIR}/scripts/internal/verify_sim_stack.py"
}

setup_system() {
  local missing=()
  local package
  for package in cmake build-essential ffmpeg git curl wget ca-certificates; do
    dpkg -s "${package}" &>/dev/null || missing+=("${package}")
  done
  if ((${#missing[@]})); then
    info "[0/6] Installing system dependencies: ${missing[*]}"
    if [[ "$(id -u)" -ne 0 ]]; then
      sudo apt-get update && sudo apt-get install -y "${missing[@]}"
    else
      apt-get update && apt-get install -y "${missing[@]}"
    fi
  else
    warn "[0/6] System dependencies already installed"
  fi
}

setup_conda() {
  if ! command -v conda &>/dev/null; then
    info "[1/6] Installing Miniforge"
    local installer
    installer="$(mktemp)"
    wget -q "${CONDA_INSTALLER_URL:-https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh}" -O "${installer}"
    bash "${installer}" -b -p "${HOME}/miniforge3"
    rm -f "${installer}"
    eval "$("${HOME}/miniforge3/bin/conda" shell.bash hook)"
  else
    eval "$(conda shell.bash hook)"
    warn "[1/6] Using the existing conda installation"
  fi

  if conda env list | awk 'NF && $1 !~ /^#/ {print $1}' | grep -qx "${SIM_ENV_NAME}"; then
    conda run -n "${SIM_ENV_NAME}" python -c 'import sys; raise SystemExit(sys.version_info[:2] != (3, 12))' \
      || error "${SIM_ENV_NAME} is not Python 3.12. Create a fresh environment instead of upgrading Isaac Lab 2.x in place."
  else
    info "    Creating ${SIM_ENV_NAME} with Python 3.12"
    conda create -n "${SIM_ENV_NAME}" --override-channels -c conda-forge python=3.12 -y
  fi
  activate_sim_env
  require_python_312
}

setup_base_deps() {
  info "[2/6] Installing RoboDojo client dependencies"
  python -m pip install --upgrade pip "uv==${UV_VERSION}"
  uv_pip -r "${CURRENT_DIR}/scripts/requirements.txt"
}

setup_submodules() {
  info "[3/6] Initializing pinned cuRobo and XPolicyLab submodules"
  cd "${CURRENT_DIR}"
  local submodules=(third_party/curobo XPolicyLab)
  git submodule sync -- "${submodules[@]}"
  git submodule update --init --progress "${submodules[@]}"
  [[ "$(git -C third_party/curobo rev-parse HEAD)" == "${CUROBO_COMMIT}" ]] \
    || error "cuRobo must remain pinned at ${CUROBO_COMMIT}"
  [[ -f XPolicyLab/client_server/ws/model_client.py ]] \
    || error "XPolicyLab initialization did not provide the WebSocket client"
}

setup_isaaclab() {
  info "[4/6] Installing Isaac Lab ${ISAACLAB_VERSION} with its official Isaac Sim ${ISAACSIM_VERSION} extra"
  require_python_312
  python -m pip install --upgrade "uv==${UV_VERSION}"
  uv_pip \
    "isaaclab[isaacsim]==${ISAACLAB_VERSION}" \
    --overrides "${ISAACLAB_OVERRIDES_URL}" \
    --extra-index-url https://pypi.nvidia.com \
    --torch-backend cu130 \
    --index-strategy unsafe-best-match
  install_cuda_torch
}

setup_curobo() {
  info "[5/6] Installing cuRobo ${CUROBO_COMMIT} with the cu13 extra"
  [[ "$(git -C "${CURRENT_DIR}/third_party/curobo" rev-parse HEAD)" == "${CUROBO_COMMIT}" ]] \
    || error "cuRobo checkout does not match ${CUROBO_COMMIT}"
  cd "${CURRENT_DIR}/third_party/curobo"
  python -m pip uninstall -y nvidia-curobo curobo 2>/dev/null || true
  python -m pip install -e ".[cu13]" --no-build-isolation
  cd "${CURRENT_DIR}"
  info "[6/6] Verifying package versions and importable public APIs"
  verify_stack
}

usage() {
  cat <<EOF
Usage: bash scripts/install.sh --install
       bash scripts/install.sh --from STEP

Steps: system | conda | base_deps | submodules | isaaclab | curobo

Environment:
  ROBODOJO_CONDA_ENV       Simulator environment name (default: RoboDojo)
  CONDA_INSTALLER_URL      Optional Miniforge installer URL
  ISAACLAB_OVERRIDES_URL   Optional local/remote copy of the v3.0.0 uv overrides

This installer downloads NVIDIA dependencies directly from their official indexes.
Review the NVIDIA terms before launching Isaac Sim, then explicitly set
OMNI_KIT_ACCEPT_EULA=YES for the process that launches or imports Isaac Sim.
EOF
}

run_from() {
  local from="$1"
  local steps=(system conda base_deps submodules isaaclab curobo)
  local start=-1
  local index
  for index in "${!steps[@]}"; do
    [[ "${steps[${index}]}" == "${from}" ]] && start="${index}"
  done
  ((start >= 0)) || error "Unknown step '${from}'. Valid steps: ${steps[*]}"

  if [[ "${from}" != "system" && "${from}" != "conda" ]]; then
    activate_sim_env
  fi
  for index in "${!steps[@]}"; do
    ((index >= start)) && "setup_${steps[${index}]}"
  done
}

case "${1:-}" in
  -h|--help)
    usage
    ;;
  -i|--install)
    run_from system
    info "RoboDojo simulator installation completed"
    warn "Activate with: conda activate ${SIM_ENV_NAME}"
    ;;
  --from)
    [[ -n "${2:-}" ]] || error "--from requires a step name"
    run_from "$2"
    info "Installation resumed from '$2' completed"
    ;;
  *)
    usage
    exit 1
    ;;
esac
