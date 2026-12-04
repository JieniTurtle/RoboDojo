#!/usr/bin/env bash
# Vision-only insertion from a saved hold state.
# Usage: bash scripts/hang_mugs_grasp/run_insert.sh <state.json> [output_dir] [extra args...]
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD:$PWD/XPolicyLab"
export PYTHONNOUSERSITE=1
export OMNI_KIT_ACCEPT_EULA=YES
STATE="${1:?usage: run_insert.sh <final_state.json> [output_dir] [args...]}"
shift
OUT="${1:-outputs/hang_mugs_insert/seed0}"
if [ "$#" -gt 0 ]; then shift; fi
exec .cache/direct-eef-runtime/.venv/bin/python -u scripts/hang_mugs_grasp/run_insert_vision.py \
    --state "$STATE" \
    --headless --enable_cameras \
    --kit_args '--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera' \
    --output-dir "$OUT" "$@"
