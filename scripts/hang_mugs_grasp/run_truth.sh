#!/usr/bin/env bash
# Truth-based first stage of hang_mugs: rim grasp -> lift -> park beside a branch.
# Usage:
#   bash scripts/hang_mugs_grasp/run_truth.sh [output_dir] [extra args...]
# Examples:
#   bash scripts/hang_mugs_grasp/run_truth.sh
#   bash scripts/hang_mugs_grasp/run_truth.sh outputs/hang_mugs_truth/seed0_run2 --arm left_arm
set -euo pipefail

cd "$(dirname "$0")/../.."

export PYTHONPATH="$PWD:$PWD/XPolicyLab"
export PYTHONNOUSERSITE=1
export OMNI_KIT_ACCEPT_EULA=YES

OUT="${1:-outputs/hang_mugs_truth/seed0_auto}"
if [ "$#" -gt 0 ]; then
    shift
fi

exec .cache/direct-eef-runtime/.venv/bin/python -u \
    scripts/hang_mugs_grasp/run_phase1_truth.py \
    --headless \
    --enable_cameras \
    --kit_args '--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera' \
    --seed 0 \
    --output-dir "$OUT" \
    "$@"
