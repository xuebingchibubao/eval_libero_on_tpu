#!/usr/bin/env python3
"""Check that an OpenPI checkout has the policy server entrypoint."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--openpi-dir", default="external/openpi")
    parser.add_argument("--config", default="pi05_libero")
    parser.add_argument(
        "--checkpoint",
        default="gs://openpi-assets/checkpoints/pi05_libero",
    )
    args = parser.parse_args()

    openpi_dir = Path(args.openpi_dir).expanduser().resolve()
    serve_policy = openpi_dir / "scripts" / "serve_policy.py"
    libero_main = openpi_dir / "examples" / "libero" / "main.py"

    print("OpenPI dir:", openpi_dir)
    print("Policy config:", args.config)
    print("Checkpoint:", args.checkpoint)

    missing = [
        str(path)
        for path in (serve_policy, libero_main)
        if not path.exists()
    ]
    if missing:
        print("Missing required OpenPI files:", file=sys.stderr)
        for path in missing:
            print(f"  {path}", file=sys.stderr)
        return 1

    print("Found policy server:", serve_policy)
    print("Found LIBERO client:", libero_main)
    print("Start command:")
    print(
        "  uv run scripts/serve_policy.py --port=8000 policy:checkpoint "
        f"--policy.config={args.config} --policy.dir={args.checkpoint}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
