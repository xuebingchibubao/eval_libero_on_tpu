# pi05 LIBERO TPU Eval

Wrapper codebase for evaluating OpenPI `pi05_libero` on LIBERO with TPUv6e policy inference and CPU-based simulation.

The architecture is intentionally two-process:

- OpenPI policy server: JAX, TPUv6e, `pi05_libero`, checkpoint `gs://openpi-assets/checkpoints/pi05_libero`
- LIBERO eval client: Python 3.8 env, robosuite/MuJoCo on CPU, `MUJOCO_GL=osmesa`

This project does not move MuJoCo simulation or OpenGL rendering onto TPU.

## Repository Layout

```text
configs/                    YAML configs for smoke and suite runs
scripts/setup/              TPU VM and Python environment setup
scripts/checks/             JAX, OpenPI, LIBERO, and render checks
scripts/run_*.sh            Server/client/smoke launch scripts
src/pi05_libero_tpu_eval/   Lightweight launcher and result schemas
external/openpi/            Upstream OpenPI checkout, not committed
outputs/                    Run artifacts, not committed
```

## Get OpenPI

```bash
mkdir -p external
git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi.git external/openpi
```

If the checkout already exists:

```bash
cd external/openpi
git submodule update --init --recursive
```

## Setup On TPU VM

Install system packages:

```bash
scripts/setup/install_system_deps.sh
```

Create the OpenPI server environment and install TPU JAX:

```bash
scripts/setup/setup_openpi_server_env.sh
```

The setup script defaults to `jax[tpu]==0.5.3`, matching the current OpenPI pin. Override only if you have verified compatibility:

```bash
JAX_TPU_SPEC='jax[tpu]==0.5.3' scripts/setup/setup_openpi_server_env.sh
```

Create the LIBERO client environment:

```bash
scripts/setup/setup_libero_client_env.sh
```

## Checks

Run this from the OpenPI server environment on a TPUv6e VM:

```bash
cd external/openpi
uv run python ../../scripts/checks/check_jax_tpu.py
```

Run these from the LIBERO client environment:

```bash
cd external/openpi
source examples/libero/.venv/bin/activate
python ../../scripts/checks/check_libero_import.py
python ../../scripts/checks/check_mujoco_render.py
```

## Smoke Eval

Run server and client together:

```bash
scripts/run_smoke_eval.sh
```

Or run them in separate terminals.

Terminal 1:

```bash
scripts/run_policy_server_tpu.sh
```

Terminal 2:

```bash
scripts/run_libero_client_cpu.sh libero_spatial 1
```

Artifacts are written to `outputs/<timestamp>_<suite>_<policy>/`.

## Python Launcher

Install this wrapper if desired:

```bash
python -m pip install -e .
```

Then run:

```bash
python -m pi05_libero_tpu_eval.launcher --config configs/libero_spatial_smoke.yaml
```

The launcher starts the policy server subprocess, waits for the port, runs the LIBERO client, records logs, and writes `summary.json`.

## Common Overrides

```bash
OPENPI_DIR=/path/to/openpi \
OPENPI_DATA_HOME=$HOME/.cache/openpi \
UV_CACHE_DIR=$HOME/.cache/uv \
PORT=8000 \
MUJOCO_GL=osmesa \
scripts/run_smoke_eval.sh
```

For a local checkpoint:

```bash
POLICY_DIR=/path/to/pi05_libero scripts/run_policy_server_tpu.sh
```

## Definition Of Done

Minimum completion for this wrapper:

- `jax.default_backend()` reports `tpu` on TPUv6e.
- The OpenPI `pi05_libero` policy server starts and listens on port 8000.
- The LIBERO client creates a CPU MuJoCo environment with `MUJOCO_GL=osmesa`.
- At least one `libero_spatial` episode completes.
- Server log, client log, replay video, and `summary.json` are saved under `outputs/`.
