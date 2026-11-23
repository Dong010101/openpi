#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/peg_in_hole_z_env.sh"
cd "${PEG_REPO_ROOT}"
RAW=/mnt/work/shidong/datasets/raw/flip_sim_lhs50_v1_force_rawgravity_v1
PROCESSED=/mnt/work/shidong/datasets/processed/flip_sim_lhs50_v1_rawgravity_legacy_update_v1
AUDIT=/mnt/work/shidong/repos/diagnostics/flip_sim_lhs50_rawgravity_legacy_20261122
COMPAT_PYTHON=/mnt/work/shidong/envs/hdf5-compat/bin/python
REPO_ID=shidong/flip_sim_lhs50_v1_rawgravity_legacy_15hz
CONFIG=pi05_lora_flip_sim_lhs50_v1_rawgravity_legacy_15hz_50k
export TMPDIR=/mnt/work/shidong/results/tmp/flip_sim_lhs50_rawgravity_legacy
export HF_HOME=/mnt/work/shidong/cache/huggingface
export XDG_CACHE_HOME=/mnt/work/shidong/cache
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "${TMPDIR}"

if [[ ! -d "${PROCESSED}" ]]; then
  "${COMPAT_PYTHON}" "${AUDIT}/make_hdf5_compat.py" --source "${RAW}" --output "${PROCESSED}"
fi
test -f "${PROCESSED}/compatibility_manifest.json"
if [[ ! -f "${PROCESSED}/remove_begin_manifest.json" ]]; then
  "${COMPAT_PYTHON}" "${AUDIT}/trim_cameras.py" --source "${RAW}" --output "${PROCESSED}"
fi
if [[ ! -f "${PROCESSED}/update_validation.json" ]]; then
  "${COMPAT_PYTHON}" - "${PROCESSED}" <<'PY'
from pathlib import Path
import sys
if list(Path(sys.argv[1]).glob("scene_*/lowdim/lowdim_updated.h5")):
    raise SystemExit("Found unvalidated fill output; validate it before reusing this stage")
PY
  "${COMPAT_PYTHON}" "${AUDIT}/fill_data.py" \
    --data_path "${PROCESSED}" \
    --fields_info \
      tcp_pose_JNheYc:lowdim:tcp_pose_JNheYc:float32:pose_linear \
      force_torque_JNheYc:lowdim:force_torque_JNheYc:float32:linear \
      ee_command_JNheYc:lowdim:ee_command_JNheYc:float32:linear \
      ee_state_JNheYc:lowdim:ee_state_JNheYc:float32:linear \
      tcp_vel_JNheYc:lowdim:tcp_vel_JNheYc:float32:linear \
    --save_name lowdim_updated --pedal_name lowdim --pedal_field pedal_0
  "${COMPAT_PYTHON}" "${AUDIT}/validate_update.py" \
    --source "${RAW}" --output "${PROCESSED}" --report "${PROCESSED}/update_validation.json"
fi
if [[ ! -f "${HF_LEROBOT_HOME}/${REPO_ID}/meta/source_scene_ids.json" ]]; then
  "${PEG_PYTHON}" "${AUDIT}/converter_used.py" \
    --data-dir "${PROCESSED}" --repo-name "${REPO_ID}" \
    --global-cam-id cam_scene --left-wrist-cam-id cam_wrist --robot-id JNheYc \
    --task-desc 'flip the yellow block against the cube'
fi
if [[ ! -f "assets/${CONFIG}/${REPO_ID}/normalization_manifest.json" ]]; then
  CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu "${PEG_PYTHON}" \
    examples/flexiv/compute_peg_norm_stats.py --config-name "${CONFIG}"
fi
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu "${PEG_PYTHON}" \
  examples/flexiv/verify_flip_sim_lhs50_legacy.py \
  --processed "${PROCESSED}" --config-name "${CONFIG}"
