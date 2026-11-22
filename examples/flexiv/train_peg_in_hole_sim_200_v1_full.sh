#!/usr/bin/env bash
set -euo pipefail

# shellcheck source=peg_in_hole_z_env.sh
source "$(dirname "${BASH_SOURCE[0]}")/peg_in_hole_z_env.sh"
cd "${PEG_REPO_ROOT}"

test -f "${HF_LEROBOT_HOME}/shidong/peg_in_hole_sim_200_v1_15hz/meta/source_scene_ids.json"
test -f "assets/pi05_full_peg_in_hole_sim_200_v1_15hz/shidong/peg_in_hole_sim_200_v1_15hz/norm_stats.json"
test -f "${OPENPI_DATA_HOME}/openpi-assets/checkpoints/pi05_base/params/_METADATA"

# The last four physical GPUs on this host.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"
exec "${PEG_PYTHON}" scripts/train.py pi05_full_peg_in_hole_sim_200_v1_15hz "$@"
