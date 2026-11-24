#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/peg_in_hole_z_env.sh"
cd "${PEG_REPO_ROOT}"

CONFIG=${FLIP_CONFIG:-pi05_lora_flip_sim_lhs50_v1_legacy_15hz_50k}
REPO_ID=${FLIP_REPO_ID:-shidong/flip_sim_lhs50_v1_legacy_15hz}
# Use the work disk for Python/W&B temporary files; the host /tmp can be full.
export TMPDIR="${FLIP_TRAIN_TMPDIR:-/mnt/work/shidong/results/tmp/flip_sim_lhs50_legacy}"
export HF_HOME="${HF_HOME:-/mnt/work/shidong/cache/huggingface}"
mkdir -p "${TMPDIR}"
"${PEG_PYTHON}" - "${HF_LEROBOT_HOME}/${REPO_ID}" "assets/${CONFIG}/${REPO_ID}" "${FLIP_EXPECTED_SCENES:-50}" <<'PY'
import json
from pathlib import Path
import sys

root, assets = map(Path, sys.argv[1:3])
expected_scenes = int(sys.argv[3])
assert expected_scenes > 0
info = json.loads((root / "meta/info.json").read_text())
validation = json.loads((root / "meta/LEGACY_VALIDATION.json").read_text())
normalization = json.loads((assets / "normalization_manifest.json").read_text())
assert validation["passed"] and validation["frames"] == info["total_frames"]
assert json.loads((root / "meta/source_scene_ids.json").read_text()) == list(range(1, expected_scenes + 1))
assert info["fps"] == 15 and info["total_episodes"] == expected_scenes
assert normalization["frames"] == info["total_frames"] and normalization["action_horizon"] == 50
assert normalization["action_chunk_padding"] == "repeat final action within the same episode"
assert (assets / "norm_stats.json").is_file()
PY
test -f "${OPENPI_DATA_HOME}/openpi-assets/checkpoints/pi05_base/params/_METADATA"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"
export PYTHONUNBUFFERED=1
exec "${PEG_PYTHON}" scripts/train.py "${CONFIG}" "$@"
