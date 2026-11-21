#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/peg_in_hole_z_env.sh"
cd "${PEG_REPO_ROOT}"
FORCEBENCH_DATA_ROOT="${FORCEBENCH_DATA_ROOT:-${PEG_REPO_ROOT}/../ForcebenchData}"
export PYTHONPATH="${FORCEBENCH_DATA_ROOT}/src:${PYTHONPATH}"

CONFIG="pi05_lora_flip_sim_lhs50_v1_15hz_50k"
REPO_ID="shidong/flip_sim_lhs50_v1_15hz"
DATASET_ROOT="${HF_LEROBOT_HOME}/${REPO_ID}"
NORM_STATS="assets/${CONFIG}/${REPO_ID}/norm_stats.json"

if [[ ! -f "${DATASET_ROOT}/meta/info.json" ]]; then
  echo "Convert the raw lhs50 scenes to ${DATASET_ROOT} first; see examples/flexiv/flip_sim_lhs50_v1.md." >&2
  exit 1
fi

"${PEG_PYTHON}" - "${DATASET_ROOT}/meta/info.json" <<'PY'
import json
import pathlib
import sys
from forcebench_data.training import load_training_manifest

info = json.loads(pathlib.Path(sys.argv[1]).read_text())
training = load_training_manifest(pathlib.Path(sys.argv[1]).parent.parent, 50)
if info.get("fps") != 15 or training["source_scene_ids"] != list(range(1, 51)):
    raise ValueError("Expected the 50-scene lhs50 dataset at 15 Hz")
for key, shape in {
    "images.global": [256, 256, 3],
    "images.left_wrist": [256, 256, 3],
    "state": [7],
    "actions": [7],
}.items():
    if info["features"].get(key, {}).get("shape") != shape:
        raise ValueError(f"Expected {key} with shape {shape}")
PY

test -f "${OPENPI_DATA_HOME}/openpi-assets/checkpoints/pi05_base/params/_METADATA"
if [[ ! -f "${NORM_STATS}" || "${RUN_NORM_STATS:-0}" == "1" ]]; then
  CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu \
    "${PEG_PYTHON}" "${FORCEBENCH_DATA_ROOT}/scripts/compute_lora_norm_stats.py" --config-name "${CONFIG}"
fi
test -f "${NORM_STATS}"
"${PEG_PYTHON}" - "${DATASET_ROOT}" "${NORM_STATS}" <<'PY_CHECK'
import json
import pathlib
import sys
from forcebench_data.training import load_training_manifest
training = load_training_manifest(sys.argv[1], 50)
normalization = json.loads(pathlib.Path(sys.argv[2]).with_name("normalization_manifest.json").read_text())
if normalization.get("training_manifest_digest") != training["digest"]:
    raise ValueError("Normalization belongs to a different dataset; rerun with RUN_NORM_STATS=1")
PY_CHECK
if [[ "${PREPARE_ONLY:-0}" == "1" ]]; then
  exit 0
fi
"${PEG_PYTHON}" - "${DATASET_ROOT}" <<'PY_VALIDATION'
import json
import pathlib
import sys
root = pathlib.Path(sys.argv[1])
training = json.loads((root / "meta/forcebench_training.json").read_text())
validation = json.loads((root / "meta/TRAINING_VALIDATION.json").read_text())
if not validation.get("passed") or validation.get("training_manifest_digest") != training["digest"]:
    raise ValueError("Run ForcebenchData/scripts/verify_lora_dataset.py before training")
PY_VALIDATION

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"
exec "${PEG_PYTHON}" scripts/train.py "${CONFIG}" "$@"
