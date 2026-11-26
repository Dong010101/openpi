#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/peg_in_hole_z_env.sh"
cd "${PEG_REPO_ROOT}"
CONFIG="pi05_lora_flip_sim_lhs50_v1_force_rawgravity_veq_15hz_50k"
REPO_ID="shidong/flip_sim_lhs50_v1_force_rawgravity_veq_15hz"
export TMPDIR="/mnt/work/shidong/results/tmp/flip_lhs50_v1_force_rawgravity_veq"
export HF_HOME="${HF_HOME:-/mnt/work/shidong/cache/huggingface}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"
export PYTHONUNBUFFERED=1
mkdir -p "${TMPDIR}" /mnt/work/shidong/results/logs/flip_lhs50_v1_force_rawgravity_veq
"${PEG_PYTHON}" - "${HF_LEROBOT_HOME}/${REPO_ID}" "assets/${CONFIG}/${REPO_ID}" <<'PY'
import json
from pathlib import Path
import sys
root, assets = map(Path, sys.argv[1:3])
info = json.loads((root / "meta/info.json").read_text())
validation = json.loads((root / "meta/VEQ_VALIDATION.json").read_text())
normalization = json.loads((assets / "normalization_manifest.json").read_text())
assert validation["passed"] and validation["episodes"] == 50
assert json.loads((root / "meta/source_scene_ids.json").read_text()) == list(range(1, 51))
assert info["fps"] == 15 and info["total_episodes"] == 50
assert normalization["frames"] == info["total_frames"] and normalization["action_horizon"] == 50
assert (assets / "norm_stats.json").is_file()
PY
test -f "${OPENPI_DATA_HOME}/openpi-assets/checkpoints/pi05_base/params/_METADATA"
exec "${PEG_PYTHON}" scripts/train.py "${CONFIG}" "$@"
