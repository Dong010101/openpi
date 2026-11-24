#!/usr/bin/env bash
set -euo pipefail
export FLIP_CONFIG=pi05_lora_flip_sim_v2_legacy_15hz_50k
export FLIP_REPO_ID=shidong/flip_sim_v2_legacy_15hz
export FLIP_EXPECTED_SCENES=20
export FLIP_TRAIN_TMPDIR=/mnt/work/shidong/results/tmp/flip_sim_v2_legacy
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/train_flip_sim_lhs50_legacy_lora.sh" "$@"
