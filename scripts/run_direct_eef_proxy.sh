#!/usr/bin/env bash
# One-episode Direct EEF test using the local Responses API proxy.
# Usage: bash scripts/run_direct_eef_proxy.sh [general_pickup] [--headless]
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
task=${1:-general_pickup}
if [[ $# -gt 0 ]]; then shift; fi
runtime="$ROOT/.cache/direct-eef-runtime"
python_bin="$runtime/.venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
    echo "Missing runtime: $python_bin" >&2
    exit 1
fi
if [[ ! -f "$ROOT/Assets/Robots/x5/curobo.yml" ]]; then
    echo 'Missing planner configuration; run: python utils/update_embodiment_config_path.py' >&2
    exit 1
fi
export PATH="$runtime/.venv/bin:$PATH"
export PYTHONPATH="$ROOT:$ROOT/XPolicyLab${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1
export ROBODOJO_ROOT="$ROOT"
export ROBODOJO_RUN_ID="${ROBODOJO_RUN_ID:-direct-eef-$(date +%Y%m%d-%H%M%S)-$$}"
export EVAL_NUM=1
export ROBODOJO_NUM_ENVS=1
export L4_INSPECT_PLANNER=astra
export L4_INSPECT_MODEL="${L4_INSPECT_MODEL:-gpt-6-astra}"
export L4_INSPECT_BASE_URL="${L4_INSPECT_BASE_URL:-http://127.0.0.1:4141/v1}"
export L4_INSPECT_API_STYLE=responses
# The local proxy already owns its upstream credentials. This is a placeholder
# for the SDK's required API key, not an upstream provider credential.
export DIRECT_EEF_PROXY_KEY="${DIRECT_EEF_PROXY_KEY:-local-proxy}"
export L4_INSPECT_API_KEY_ENV=DIRECT_EEF_PROXY_KEY
export L4_INSPECT_DEPTH=off
export L4_INSPECT_ACTION_TYPE=joint
export ROBODOJO_ACTION_TYPE=joint
export L4_INSPECT_MAX_LLM_CALLS="${L4_INSPECT_MAX_LLM_CALLS:-12}"
export L4_INSPECT_REASONING_EFFORT="${L4_INSPECT_REASONING_EFFORT:-medium}"
export L4_INSPECT_TIMEOUT_S="${L4_INSPECT_TIMEOUT_S:-180}"
export L4_INSPECT_HARD_TIMEOUT_S="${L4_INSPECT_HARD_TIMEOUT_S:-210}"
export L4_INSPECT_KEEP_ALL_IMAGES=0
export L4_INSPECT_IMAGE_HORIZON=2
export L4_INSPECT_TRACE_DIR="$ROOT/eval_result/direct-eef-proxy/$ROBODOJO_RUN_ID/trace"
export OMNI_KIT_ACCEPT_EULA=YES
unset ROBODOJO_ENABLE_METRIC_DEPTH
log_dir="$ROOT/eval_result/direct-eef-proxy/$ROBODOJO_RUN_ID"
mkdir -p "$L4_INSPECT_TRACE_DIR"
port=$(bash "$ROOT/XPolicyLab/utils/get_free_port.sh")
server_pid=''
cleanup() {
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
echo "Run: $ROBODOJO_RUN_ID; task: $task; model: $L4_INSPECT_MODEL"
echo "Logs: $log_dir"
bash "$ROOT/XPolicyLab/policy/GPT_6_Astra_Direct_EEF/setup_eval_policy_server.sh" \
    RoboDojo "$task" no-checkpoint arx_x5 joint 0 0 "$runtime" "$port" 127.0.0.1 \
    > "$log_dir/server.log" 2>&1 &
server_pid=$!
bash "$ROOT/XPolicyLab/utils/wait_for_policy_server.sh" 127.0.0.1 "$port" "$server_pid" 'Direct EEF' 60
"$python_bin" -u src/eval_client/main.py \
    --task_name "$task" --env_cfg_type arx_x5 --device_id 0 --num_envs 1 \
    --policy_name GPT_6_Astra_Direct_EEF --host 127.0.0.1 --port "$port" \
    --protocol ws --seed 0 --additional_info proxy-smoke-test \
    --enable_cameras --kit_args '--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera' \
    "$@" 2>&1 | tee "$log_dir/eval.log"
# Kit can return zero even after a Python startup exception. Require the
# evaluator's completion record; task failure is still a completed test.
if ! grep -q '^Success nums:' "$log_dir/eval.log"; then
    echo "Evaluation did not complete. Inspect $log_dir/eval.log" >&2
    exit 1
fi
