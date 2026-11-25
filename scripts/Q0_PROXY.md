# Q0 Preview with the local Astra proxy

Run from the RoboDojo workspace root:

```bash
# Short integration test; two planning rounds are not a full task evaluation.
Q0_PREVIEW_MAX_PLANS=2 Q0_PREVIEW_WALL_SECONDS=600 \
Q0_PREVIEW_TURN_SECONDS=300 ROBODOJO_POLICY_REQUEST_TIMEOUT_S=900 \
bash scripts/run_q0_proxy.sh general_pickup --headless

# One episode, with Q0's default 100 planning rounds and 3-hour wall budget.
bash scripts/run_q0_proxy.sh stack_bowls
```

Runtime layout on this machine:

- Simulator: existing `RoboDojo` Conda environment. Override with `Q0_EVAL_PYTHON`.
- Policy/controller: existing `.cache/direct-eef-runtime/.venv`, which inherits
  RoboDojo's PyTorch/CuRobo and supplies websockets 15. Override with `Q0_POLICY_PYTHON`.
- Agent/tools: `.cache/q0-agent`, a separate CPU Python 3.11 prefix with Q0's
  dependencies, including NumPy 1.26.4. Override with `Q0_PREVIEW_AGENT_PREFIX`.
- Tool isolation: Bubblewrap (`bwrap`), supported by Q0. The Docker image download
  timed out on this host. To use prepared Docker instead, set `Q0_PREVIEW_SANDBOX=docker`.
- Model: the bundled Astra Responses configuration; API base defaults to
  `http://127.0.0.1:4141/v1`. The default `local-proxy` key is a placeholder for
  the local gateway, which owns its upstream credentials.

The original RoboDojo environment is not upgraded. Its controller NumPy remains
1.26.0; this is a compatibility test using the current GPU stack, not a fully
pinned reproduction of Q0's documented controller environment.

Local integration changes enable camera intrinsics/extrinsics only for Q0 at
evaluation startup, honor `ROBODOJO_POLICY_REQUEST_TIMEOUT_S`, and permit HTTP
model endpoints only on localhost/loopback. Shared camera YAML remains unchanged.
For Q0, the simulator's unused CuRobo instance is disabled: Q0 already plans in
its policy service and sends joint actions. This avoids duplicate GPU allocation.

Each invocation runs one layout and writes logs under `eval_result/q0-proxy/<run>/`.
The `service/sessions/` directory contains observations, model API archives,
Python tool outputs and execution records. Official scores/videos are under
`eval_result/RoboDojo/<task>/Q0_Preview/`. `launcher-timing.json` records elapsed
launcher wall time including service cleanup, with one-second resolution.

A planning round can contain multiple model/tool calls. Increasing
`Q0_PREVIEW_MAX_PLANS` therefore does not impose the same API-call budget as
Direct EEF. For a custom complete Agent configuration, set
`Q0_PREVIEW_AGENT_CONFIG` to its absolute path.
