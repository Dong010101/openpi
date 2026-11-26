#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/peg_in_hole_z_env.sh"
cd "${PEG_REPO_ROOT}"

RAW="${VEQ_RAW_DIR:-/mnt/work/shidong/datasets/raw/flip_sim_lhs50_v1_force_rawgravity_v1}"
COMPAT="${VEQ_COMPAT_DIR:-/mnt/work/shidong/datasets/processed/flip_sim_lhs50_v1_force_rawgravity_veq_compat_v1}"
REPO_ID="shidong/flip_sim_lhs50_v1_force_rawgravity_veq_15hz"
CONFIG="pi05_lora_flip_sim_lhs50_v1_force_rawgravity_veq_15hz_50k"
COMPAT_PYTHON="/mnt/work/shidong/envs/hdf5-compat/bin/python"
AUDIT_DIR="/mnt/work/shidong/repos/diagnostics/flip_sim_lhs50_rawgravity_legacy_20261122"
export TMPDIR="/mnt/work/shidong/results/tmp/flip_lhs50_v1_force_rawgravity_veq"
export HF_HOME="/mnt/work/shidong/cache/huggingface"
export XDG_CACHE_HOME="/mnt/work/shidong/cache"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "${TMPDIR}"

test "$(find "${RAW}" -mindepth 1 -maxdepth 1 -type d -name 'scene_*' | wc -l)" -eq 50
if [[ ! -f "${COMPAT}/compatibility_manifest.json" ]]; then
  if [[ -e "${COMPAT}" ]]; then
    echo "Compatibility output exists without a manifest: ${COMPAT}" >&2
    exit 1
  fi
  "${COMPAT_PYTHON}" "${AUDIT_DIR}/make_hdf5_compat.py" --source "${RAW}" --output "${COMPAT}"
fi

test "$(python - <<PY
import json
from pathlib import Path
p=Path("${COMPAT}/compatibility_manifest.json")
print(json.loads(p.read_text())["scene_count"])
PY
)" -eq 50

"${PEG_PYTHON}" examples/flexiv/convert_flip_v2_veq_15hz.py \
  --data-dir "${COMPAT}" \
  --repo-name "${REPO_ID}" \
  --task-desc 'flip the yellow block against the cube' \
  --global-cam-id cam_scene \
  --left-wrist-cam-id cam_wrist \
  --robot-id JNheYc \
  --fps 15 \
  --stiffness-n-m 3000.0 \
  --wrench-sign -1.0 \
  --max-veq-offset-m 0.008 \
  --gripper-closed-deadband-m 0.002 \
  --image-align causal \
  --overwrite

CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu "${PEG_PYTHON}" \
  examples/flexiv/compute_peg_norm_stats.py --config-name "${CONFIG}"
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu "${PEG_PYTHON}" \
  examples/flexiv/verify_flip_lhs50_v1_force_rawgravity_veq.py \
  --config-name "${CONFIG}" --expected-scenes 50
