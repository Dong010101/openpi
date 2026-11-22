#!/usr/bin/env bash
# Build the 200-scene PI05 training dataset from the converted simulation data.
# The raw and processed source directories are read-only inputs.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/peg_in_hole_z_env.sh"
cd "${PEG_REPO_ROOT}"

SOURCE_UPDATE=/mnt/work/shidong/datasets/processed/peg_in_hole_sim_200_v1_update_v1
STAGING=/mnt/work/shidong/datasets/staging/peg_in_hole_sim_200_v1_train_200
REPO_ID=shidong/peg_in_hole_sim_200_v1_15hz
# The first-class recipe for this 200-scene run is full fine-tuning.  Keep the
# override so the additive LoRA experiment can still be prepared explicitly.
CONFIG_NAME="${CONFIG_NAME:-pi05_full_peg_in_hole_sim_200_v1_15hz}"

test -f "${SOURCE_UPDATE}/update_manifest.json"
test "$(find "${SOURCE_UPDATE}" -maxdepth 1 -type d -name 'scene_*' | wc -l)" -eq 210

# The staging root contains symlinks to the first 200 scenes. Reusing an
# existing complete staging root is safe; an incomplete or mismatched one is
# rejected instead of being silently changed.
"${PEG_PYTHON}" - "${SOURCE_UPDATE}" "${STAGING}" <<'PY'
import json
import sys
from pathlib import Path

source = Path(sys.argv[1])
staging = Path(sys.argv[2])
scenes = sorted(source.glob("scene_*"))
if len(scenes) != 210:
    raise SystemExit(f"expected 210 source scenes, found {len(scenes)}")

staging.mkdir(parents=True, exist_ok=True)
for scene in scenes[:200]:
    link = staging / scene.name
    if link.exists() or link.is_symlink():
        if not link.is_symlink() or link.resolve() != scene.resolve():
            raise SystemExit(f"mismatched staging entry: {link}")
    else:
        link.symlink_to(scene, target_is_directory=True)

unexpected = sorted(p.name for p in staging.glob("scene_*") if p.name not in {s.name for s in scenes[:200]})
if unexpected:
    raise SystemExit(f"unexpected staging scenes: {unexpected}")

manifest = {
    "schema": "peg_in_hole_sim_200_v1_training_subset/v1",
    "source": str(source),
    "staging": str(staging),
    "selection": "sorted scene IDs; first 200 scenes for training; final 10 scenes reserved as fixed holdout",
    "train_count": 200,
    "holdout_count": 10,
    "train_scenes": [s.name for s in scenes[:200]],
    "holdout_scenes": [s.name for s in scenes[200:]],
    "source_update_manifest": str(source / "update_manifest.json"),
}
(staging / "subset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"train_count": 200, "holdout_count": 10, "staging": str(staging)}, indent=2))
PY

"${PEG_PYTHON}" examples/flexiv/convert_peg_in_hole_z_to_lerobot.py \
  --data-dir "${STAGING}" \
  --repo-name "${REPO_ID}" \
  --global-cam-id cam_scene \
  --left-wrist-cam-id cam_wrist \
  --robot-id JNheYc \
  --task-desc 'pick the peg to the hole and insert it fully'

JAX_PLATFORMS=cpu "${PEG_PYTHON}" examples/flexiv/compute_peg_norm_stats.py \
  --config-name "${CONFIG_NAME}"
