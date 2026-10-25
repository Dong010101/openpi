#!/usr/bin/env bash
# Source this file before conversion, validation or training on this machine.
PEG_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${PEG_REPO_ROOT}/src:${PEG_REPO_ROOT}/packages/openpi-client/src${PYTHONPATH:+:${PYTHONPATH}}"
# The shared Python runtime needs the newer libstdc++ shipped in its environment.
export LD_LIBRARY_PATH="/mnt/work/shidong/envs/forcevla/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export HF_LEROBOT_HOME=/mnt/work/shidong/datasets/lerobot
# This installed v2.1 reader rejects the deprecated environment variable.
unset LEROBOT_HOME
export OPENPI_DATA_HOME=/mnt/work/shidong/models/openpi
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export WANDB_MODE="${WANDB_MODE:-offline}"
PEG_PYTHON="${PEG_REPO_ROOT}/.venv/bin/python"
