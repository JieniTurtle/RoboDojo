#!/usr/bin/env bash
# Q0 on the existing RoboDojo GPU stack, with an isolated CPU tool prefix.
# Usage: Q0_PREVIEW_MAX_PLANS=2 bash scripts/run_q0_proxy.sh general_pickup --headless
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
task=${1:-general_pickup}
if [[ $# -gt 0 ]]; then shift; fi
eval_python=${Q0_EVAL_PYTHON:-/home/squirtle/miniconda3/envs/RoboDojo/bin/python}
# Reuse the existing system-site-packages overlay for websockets >=14.
policy_python=${Q0_POLICY_PYTHON:-$ROOT/.cache/direct-eef-runtime/.venv/bin/python}
export Q0_PREVIEW_AGENT_PREFIX=${Q0_PREVIEW_AGENT_PREFIX:-$ROOT/.cache/q0-agent}
for executable in "$eval_python" "$policy_python" "$Q0_PREVIEW_AGENT_PREFIX/bin/python"; do
    [[ -x "$executable" ]] || { echo "Missing Python: $executable" >&2; exit 1; }
done
export PYTHONPATH="$ROOT:$ROOT/XPolicyLab${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export ROBODOJO_ROOT="$ROOT" Q0_PREVIEW_XPL_ROOT="$ROOT"
export ROBODOJO_RUN_ID=${ROBODOJO_RUN_ID:-q0-proxy-$(date +%Y%m%d-%H%M%S)-$$}
export EVAL_NUM=1 ROBODOJO_NUM_ENVS=1 ROBODOJO_ACTION_TYPE=joint
export OMNI_KIT_ACCEPT_EULA=YES
export Q0_PREVIEW_API_BASE_URL=${Q0_PREVIEW_API_BASE_URL:-http://127.0.0.1:4141/v1}
export Q0_PREVIEW_API_KEY=${Q0_PREVIEW_API_KEY:-local-proxy}
export ROBODOJO_POLICY_REQUEST_TIMEOUT_S=${ROBODOJO_POLICY_REQUEST_TIMEOUT_S:-10800}
log_dir="$ROOT/eval_result/q0-proxy/$ROBODOJO_RUN_ID"
mkdir -p "$log_dir"
config_path=${Q0_PREVIEW_AGENT_CONFIG:-$log_dir/agent-config.json}
if [[ -z "${Q0_PREVIEW_AGENT_CONFIG:-}" ]]; then
    "$eval_python" - "$config_path" "${Q0_PREVIEW_SANDBOX:-bwrap}" <<'PY'
import json, pathlib, sys
config = json.loads(pathlib.Path('XPolicyLab/policy/Q0_Preview/config/agent.gpt6astra.example.json').read_text())
config['sandbox'] = sys.argv[2]
pathlib.Path(sys.argv[1]).write_text(json.dumps(config, indent=2) + '\n')
PY
fi
port=$(bash "$ROOT/XPolicyLab/utils/get_free_port.sh")
server_pid=''
started=$SECONDS
cleanup() {
    local rc=$?
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
    "$eval_python" - "$log_dir/launcher-timing.json" "$((SECONDS-started))" "$rc" <<'PY'
import json, pathlib, sys
pathlib.Path(sys.argv[1]).write_text(json.dumps({'launcher_wall_time_s': int(sys.argv[2]), 'exit_code': int(sys.argv[3]), 'resolution_s': 1}, indent=2) + '\n')
PY
}
trap cleanup EXIT
echo "Run: $ROBODOJO_RUN_ID; task: $task; logs: $log_dir"
"$policy_python" -u XPolicyLab/policy/Q0_Preview/tools/policy_service.py \
    --root "$log_dir/service" --port "$port" --task "$task" --gpu 0 \
    --python-prefix "$Q0_PREVIEW_AGENT_PREFIX" --config "$config_path" \
    --plans "${Q0_PREVIEW_MAX_PLANS:-100}" --wall-seconds "${Q0_PREVIEW_WALL_SECONDS:-10800}" \
    --turn-seconds "${Q0_PREVIEW_TURN_SECONDS:-3600}" \
    --checkpoint-seconds "${Q0_PREVIEW_CHECKPOINT_SECONDS:-60}" \
    > "$log_dir/service-launch.log" 2>&1 &
server_pid=$!
bash XPolicyLab/utils/wait_for_policy_server.sh 127.0.0.1 "$port" "$server_pid" Q0 240
"$eval_python" -u src/eval_client/main.py \
    --task_name "$task" --env_cfg_type arx_x5 --device_id 0 --num_envs 1 \
    --policy_name Q0_Preview --host 127.0.0.1 --port "$port" --protocol ws --seed 0 \
    --additional_info proxy-test --enable_cameras \
    --kit_args '--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera' \
    "$@" 2>&1 | tee "$log_dir/eval.log"
if ! grep -q '^Success nums:' "$log_dir/eval.log"; then
    echo "Evaluation did not complete; inspect $log_dir" >&2
    exit 1
fi
"$eval_python" - "$log_dir/service/sessions" <<'PY'
import json, pathlib, sys
ends = list(pathlib.Path(sys.argv[1]).glob('*/END.json'))
if not ends:
    raise SystemExit('Q0 did not record an episode end')
for path in ends:
    if json.loads(path.read_text()).get('reason') == 'policy_error':
        raise SystemExit(f'Q0 runtime failed: {path}; inspect service/server.log')
PY
