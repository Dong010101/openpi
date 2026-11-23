#!/usr/bin/env bash
set -euo pipefail
export FLIP_CONFIG=pi05_lora_flip_sim_lhs50_v1_rawgravity_legacy_15hz_50k
export FLIP_REPO_ID=shidong/flip_sim_lhs50_v1_rawgravity_legacy_15hz
export FLIP_TRAIN_TMPDIR=/mnt/work/shidong/results/tmp/flip_sim_lhs50_rawgravity_legacy
exec bash "$(dirname "${BASH_SOURCE[0]}")/train_flip_sim_lhs50_legacy_lora.sh" "$@"
