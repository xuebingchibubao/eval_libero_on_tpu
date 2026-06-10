#!/usr/bin/env bash
set -euo pipefail

if ! command -v sudo >/dev/null 2>&1; then
  echo "sudo is required to install system packages." >&2
  exit 1
fi

sudo apt-get update
sudo apt-get install -y \
  git \
  git-lfs \
  curl \
  wget \
  unzip \
  build-essential \
  python3-venv \
  python3-dev \
  python3-crcmod \
  libosmesa6-dev \
  libgl1-mesa-glx \
  libglfw3 \
  libglew-dev \
  patchelf \
  ffmpeg

echo "System dependencies installed."
echo "Use MUJOCO_GL=osmesa for headless CPU rendering on TPU VM hosts."
