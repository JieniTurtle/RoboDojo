#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD:$PWD/XPolicyLab"
export PYTHONNOUSERSITE=1
export OMNI_KIT_ACCEPT_EULA=YES
exec .cache/direct-eef-runtime/.venv/bin/python -u scripts/insert_key_grasp/run.py \
    --headless --enable_cameras \
    --kit_args '--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera' "$@"
