# Agent Notes

This repository is a wrapper project for LIBERO policy evaluation. The validated baseline is TPU-accelerated OpenPI pi05, but the intended shape is a pluggable policy-server harness.

## Project Boundary

- The default policy model is OpenPI `pi05_libero`.
- Policy inference may run with OpenPI/JAX on TPUv6e or through another server adapter.
- LIBERO, robosuite, MuJoCo physics, and camera rendering run on the TPU VM host CPU.
- The two processes communicate through the OpenPI policy server client path.
- Do not attempt to port MuJoCo physics or OpenGL rendering to TPU.

## Local Work Rules

- Local machines are for editing, formatting, static checks, and script generation.
- Real JAX TPU checks must run on a TPUv6e VM.
- Real LIBERO/MuJoCo checks must run in the LIBERO client environment on the target host.
- Prefer wrapper scripts and adapter servers over modifying upstream OpenPI files.
- Keep all run outputs under `outputs/`.
- Keep `external/openpi` as a cloned upstream checkout or submodule. Do not vendor OpenPI files into this repo.

## First Smoke Path

1. `scripts/setup/install_system_deps.sh`
2. `scripts/setup/setup_openpi_server_env.sh`
3. `scripts/setup/setup_libero_client_env.sh`
4. `scripts/checks/check_jax_tpu.py`
5. `scripts/run_smoke_eval.sh`

The minimum useful completion is one `libero_spatial` episode with server and client logs, a replay video, and a `summary.json` in `outputs/`.
