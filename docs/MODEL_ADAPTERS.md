# Model Adapters

This repo should be treated as a LIBERO evaluation harness. The default, already validated policy backend is OpenPI `pi05_libero`, but the intended extension point is the policy server contract.

## Default Client Contract

The default LIBERO client is still OpenPI's `examples/libero/main.py`. It is useful beyond OpenPI as long as your model server speaks the same websocket API.

For each replan step, the client sends:

```python
element = {
    "observation/image": image,          # uint8 RGB, 224x224 by default
    "observation/wrist_image": wrist,    # uint8 RGB, 224x224 by default
    "observation/state": state,          # eef pos + axis-angle + gripper qpos
    "prompt": task_description,
}
```

The policy server must return:

```python
{
    "actions": actions
}
```

`actions` must be an action chunk with shape `[horizon, 7]`, where `horizon >= policy.replan_steps`. Each action is passed to `env.step(action.tolist())`, so the adapter is responsible for returning LIBERO-compatible actions.

If a model has different preprocessing, normalization, tokenization, action scaling, or camera conventions, put that logic in a policy adapter server. Do not change the LIBERO task reset, observation keys, or official OpenPI LIBERO preprocessing unless you intentionally want a different benchmark protocol.

## Backend Options

### `openpi_checkpoint`

Use this for OpenPI configs and checkpoints.

```yaml
policy:
  backend: openpi_checkpoint
  framework: jax
  name: my_openpi_model
  openpi_config: my_openpi_config
  checkpoint: gs://bucket/checkpoints/my_model
  client_adapter: openpi_libero
  replan_steps: 5
```

This runs:

```bash
uv run --no-sync scripts/serve_policy.py --port "$PORT" policy:checkpoint \
  --policy.config "$POLICY_CONFIG" \
  --policy.dir "$POLICY_DIR"
```

### `command`

Use this for a model that can start its own policy server process.

```yaml
policy:
  backend: command
  framework: torch
  name: my_torch_policy
  checkpoint: /mnt/checkpoints/my_policy.pt
  server_cwd: .
  server_command: >-
    python -m my_policy.serve_libero
    --checkpoint {checkpoint}
    --host 0.0.0.0
    --port {port}
  client_adapter: openpi_libero
  replan_steps: 5
```

The command may use these template variables:

- `{repo_root}`
- `{run_dir}`
- `{suite}`
- `{num_trials_per_task}`
- `{host}`
- `{port}`
- `{policy_name}`
- `{checkpoint}`
- `{openpi_config}`

The server still needs to speak the websocket contract described above if you use the default client.

### `external`

Use this when the policy server is already running.

```yaml
runtime:
  server_host: 10.0.0.5
  server_port: 8000

policy:
  backend: external
  framework: torch
  name: remote_policy
  checkpoint: /remote/path/or/version-id
  client_adapter: openpi_libero
```

The launcher will skip starting a local server and will only wait for `runtime.server_host:runtime.server_port`.

## When A New Client Adapter Is Needed

The default client works if your model accepts the OpenPI-style websocket request and returns an action chunk.

Write or configure a custom LIBERO client when:

- Your policy must run in the same Python process as the simulator.
- Your model needs a different observation mapping that cannot live cleanly inside a server adapter.
- Your model outputs actions in a stateful streaming format instead of chunks.
- Your policy server uses HTTP/gRPC/custom RPC instead of the OpenPI websocket client.

For that case, set:

```yaml
libero:
  client_command: >-
    python -m my_eval_client
    --suite {suite}
    --trials {num_trials_per_task}
    --host {host}
    --port {port}
    --out {run_dir}/videos
```

The custom client should still write useful logs to stdout/stderr so the launcher can capture `client.log`.

## What Usually Changes Per Model

For another OpenPI checkpoint:

- `policy.name`
- `policy.openpi_config`
- `policy.checkpoint`
- possibly `policy.replan_steps`
- possibly `JAX_TPU_SPEC` if the upstream model requires another JAX version

For a non-OpenPI model:

- `policy.backend`
- `policy.framework`
- `policy.server_command` or `policy.backend: external`
- adapter code that maps LIBERO observations to model input
- adapter code that maps model output to LIBERO `[x, y, z, rx, ry, rz, gripper]` actions

Things that should normally stay fixed for comparable LIBERO evaluation:

- LIBERO suite/task/initial-state handling
- CPU MuJoCo simulation
- camera resolution before model preprocessing
- task language prompt
- success/failure accounting
- output logs, videos, and summary files
