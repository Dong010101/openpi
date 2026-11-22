#!/usr/bin/env bash
# Reproduce the real PEG pipeline without modifying raw recordings.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/peg_in_hole_z_env.sh"
cd "${PEG_REPO_ROOT}"

RAW=/mnt/work/shidong/datasets/raw/peg_in_hole_sim_same
PROCESSED=/mnt/work/shidong/datasets/processed/peg_in_hole_sim_same_hdf5_compat
AUDIT=/mnt/work/shidong/repos/diagnostics/peg_in_hole_sim_same_20261028
COMPAT_PYTHON=/mnt/work/shidong/envs/hdf5-compat/bin/python
FILL_SCRIPT=/mnt/work/shidong/repos/diagnostics/peg_in_hole_z_20261024/fill_trial/fill_data_original.py

# Each stage refuses to replace existing outputs. Completed compatibility
# copies can be reused only when their manifest is present.
if [[ ! -d "${PROCESSED}" ]]; then
  "${COMPAT_PYTHON}" "${AUDIT}/make_hdf5_compat.py" --source "${RAW}" --output "${PROCESSED}"
fi
test -f "${PROCESSED}/compatibility_manifest.json"
"${COMPAT_PYTHON}" - "${PROCESSED}" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1])
existing = list(root.glob('scene_*/lowdim/lowdim_updated.h5'))
if existing:
    raise SystemExit(f'Refusing to overwrite {len(existing)} filled files in {root}')
PY

"${COMPAT_PYTHON}" "${FILL_SCRIPT}" \
  --data_path "${PROCESSED}" \
  --fields_info \
    tcp_pose_JNheYc:lowdim:tcp_pose_JNheYc:float32:pose_linear \
    force_torque_JNheYc:lowdim:force_torque_JNheYc:float32:linear \
    ee_command_JNheYc:lowdim:ee_command_JNheYc:float32:linear \
    ee_state_JNheYc:lowdim:ee_state_JNheYc:float32:linear \
    tcp_vel_JNheYc:lowdim:tcp_vel_JNheYc:float32:linear \
  --save_name lowdim_updated --pedal_name lowdim --pedal_field pedal_0

"${PEG_PYTHON}" examples/flexiv/convert_peg_in_hole_z_to_lerobot.py \
  --data-dir "${PROCESSED}" \
  --repo-name shidong/peg_in_hole_sim_same_15hz \
  --global-cam-id cam_scene --left-wrist-cam-id cam_wrist --robot-id JNheYc \
  --task-desc 'pick the peg to the hole and insert it fully'

JAX_PLATFORMS=cpu "${PEG_PYTHON}" examples/flexiv/compute_peg_norm_stats.py \
  --config-name pi05_lora_peg_in_hole_sim_same_15hz
