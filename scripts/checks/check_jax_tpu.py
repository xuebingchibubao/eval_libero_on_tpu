#!/usr/bin/env python3
"""Validate that JAX sees TPU devices and can execute a small matmul."""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--allow-non-tpu",
        action="store_true",
        help="Print diagnostics without failing when the default backend is not TPU.",
    )
    args = parser.parse_args()

    if args.allow_non_tpu:
        import os

        os.environ.setdefault("JAX_PLATFORMS", "cpu")

    try:
        import jax
        import jax.numpy as jnp
    except Exception as exc:  # pragma: no cover - depends on target env
        print(f"Failed to import JAX: {exc}", file=sys.stderr)
        return 1

    devices = jax.devices()
    backend = jax.default_backend()
    print("JAX devices:", devices)
    print("JAX device count:", jax.device_count())
    print("JAX default backend:", backend)

    x = jnp.ones((1024, 1024), dtype=jnp.bfloat16)
    y = x @ x
    y.block_until_ready()
    print("matmul result shape:", y.shape)
    print("matmul result dtype:", y.dtype)
    print("matmul result sample:", y[0, 0])

    if backend != "tpu" and not args.allow_non_tpu:
        print(
            "Expected JAX default backend to be 'tpu'. "
            "Run this inside the OpenPI server env on a TPU VM.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
