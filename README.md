# LIBERO Policy Eval Harness

这个仓库是一个可复用的 LIBERO policy evaluation harness。当前已经验证的 baseline 是 OpenPI `pi05_libero` 在 TPUv6e 上做 JAX policy inference，LIBERO / robosuite / MuJoCo 在 TPU VM host CPU 上做仿真和 OSMesa 渲染。

项目目标不是只测 `pi05_libero`，而是把 LIBERO 测评流程固定下来，让不同模型通过 policy server / adapter 接入同一套评测入口。

## 当前架构

默认是两个进程：

```text
Process A: policy server
  backend: openpi_checkpoint / command / external
  device: TPU, GPU, CPU, or remote host
  API: websocket, OpenPI-compatible by default

Process B: LIBERO eval client
  env: external/openpi/examples/libero/.venv
  simulator: LIBERO / robosuite / MuJoCo
  render: MUJOCO_GL=osmesa
  output: logs, summary.json, videos
```

MuJoCo physics 和 OpenGL 渲染仍在 CPU host 上运行，不会被移植到 TPU。

## 已验证 Baseline

在当前 TPUv6e VM 上已经验证：

- JAX backend: `tpu`
- TPU devices: 4
- OpenPI checkpoint: `gs://openpi-assets/checkpoints/pi05_libero`
- LIBERO suite: `libero_spatial`
- trials per task: `1`
- episodes: `10`
- successes: `10`
- success rate: `1.0`

最近一次验证产物：

[outputs/20260610-041017_libero_spatial_pi05_libero/summary.json](/home/bennett121358/tpu_eval/outputs/20260610-041017_libero_spatial_pi05_libero/summary.json)

## 目录结构

```text
configs/                    测评配置
configs/examples/           非 OpenPI / 外部 server 示例配置
docs/MODEL_ADAPTERS.md      模型 adapter contract
scripts/setup/              系统依赖和 Python env 安装
scripts/checks/             JAX / LIBERO / render 检查
scripts/run_policy_server.sh 通用 policy server 启动入口
scripts/run_libero_client_cpu.sh
scripts/run_smoke_eval.sh
src/pi05_libero_tpu_eval/   Python launcher 和 schema
external/openpi/            OpenPI checkout，不提交
outputs/                    测评产物，不提交
```

## 一次性 Setup

拉取 OpenPI：

```bash
mkdir -p external
git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi.git external/openpi
```

如果已经有 checkout：

```bash
git -C external/openpi submodule update --init --recursive
```

安装系统依赖：

```bash
scripts/setup/install_system_deps.sh
```

这个脚本会安装 OSMesa、Mesa GL、ffmpeg、git-lfs、`python3-crcmod` 等。`python3-crcmod` 是必须的，否则 `gsutil` 下载 OpenPI 的 GCS composite checkpoint 时会失败。

安装 OpenPI policy server env：

```bash
scripts/setup/setup_openpi_server_env.sh
```

默认安装 `jax[tpu]==0.5.3`，这是为了匹配当前 OpenPI 的 JAX pin。只有确认兼容时才覆盖：

```bash
JAX_TPU_SPEC='jax[tpu]==0.5.3' scripts/setup/setup_openpi_server_env.sh
```

安装 LIBERO client env：

```bash
scripts/setup/setup_libero_client_env.sh
```

如果 `uv` 不在 PATH：

```bash
export PATH="$HOME/.local/bin:$PATH"
```

## 基础检查

检查 JAX 是否看到 TPU：

```bash
OPENPI_DATA_HOME=$PWD/.cache/openpi \
UV_CACHE_DIR=$PWD/.cache/uv \
external/openpi/.venv/bin/python scripts/checks/check_jax_tpu.py
```

预期输出包含：

```text
JAX default backend: tpu
JAX device count: 4
```

检查 LIBERO import：

```bash
PYTHONPATH=$PWD/external/openpi/third_party/libero \
MUJOCO_GL=osmesa \
external/openpi/examples/libero/.venv/bin/python scripts/checks/check_libero_import.py
```

检查 MuJoCo / OSMesa render：

```bash
PYTHONPATH=$PWD/external/openpi/third_party/libero \
MUJOCO_GL=osmesa \
external/openpi/examples/libero/.venv/bin/python scripts/checks/check_mujoco_render.py --steps 1
```

预期输出包含两路图像：

```text
agentview_image: shape=(256, 256, 3) dtype=uint8
robot0_eye_in_hand_image: shape=(256, 256, 3) dtype=uint8
Render check passed.
```

## 最短测评命令

运行已验证的 OpenPI `pi05_libero` smoke eval：

```bash
PATH=$HOME/.local/bin:$PATH \
OPENPI_DATA_HOME=$PWD/.cache/openpi \
UV_CACHE_DIR=$PWD/.cache/uv \
scripts/run_smoke_eval.sh
```

默认会跑：

- suite: `libero_spatial`
- trials per task: `1`
- total episodes: `10`
- policy backend: `openpi_checkpoint`
- policy: `pi05_libero`
- port: `8000`

产物写入：

```text
outputs/<YYYYMMDD-HHMMSS>_<suite>_<policy>/
  server.log
  client.log
  summary.json
  env.txt
  git_revisions.txt
  videos/*.mp4
```

## 分开启动 Server 和 Client

Terminal 1，启动 policy server：

```bash
PATH=$HOME/.local/bin:$PATH \
OPENPI_DATA_HOME=$PWD/.cache/openpi \
UV_CACHE_DIR=$PWD/.cache/uv \
scripts/run_policy_server.sh
```

Terminal 2，启动 LIBERO client：

```bash
scripts/run_libero_client_cpu.sh libero_spatial 1 127.0.0.1 8000
```

常用覆盖：

```bash
SUITE=libero_object \
NUM_TRIALS=10 \
PORT=8000 \
POLICY_NAME=my_policy \
scripts/run_smoke_eval.sh
```

## 用 YAML 配置运行

安装 wrapper package：

```bash
python -m pip install -e .
```

运行配置：

```bash
python -m pi05_libero_tpu_eval.launcher \
  --config configs/libero_spatial_smoke.yaml
```

主要配置文件：

```text
configs/libero_spatial_smoke.yaml
configs/libero_object.yaml
configs/libero_goal.yaml
configs/libero_10.yaml
configs/examples/libero_spatial_custom_policy_server.yaml
configs/examples/libero_spatial_external_policy_server.yaml
```

## 测其它 LIBERO Suite

直接用脚本：

```bash
SUITE=libero_object NUM_TRIALS=10 scripts/run_smoke_eval.sh
SUITE=libero_goal   NUM_TRIALS=10 scripts/run_smoke_eval.sh
SUITE=libero_10     NUM_TRIALS=10 scripts/run_smoke_eval.sh
```

或者用 YAML：

```bash
python -m pi05_libero_tpu_eval.launcher --config configs/libero_object.yaml
python -m pi05_libero_tpu_eval.launcher --config configs/libero_goal.yaml
python -m pi05_libero_tpu_eval.launcher --config configs/libero_10.yaml
```

第一轮建议 `num_trials_per_task=10`。流程稳定后再改为 `50`。

## 更换 OpenPI 模型

如果模型仍然是 OpenPI checkpoint，只需要改配置：

```yaml
policy:
  backend: openpi_checkpoint
  framework: jax
  name: my_openpi_policy
  openpi_config: my_openpi_config
  checkpoint: gs://my-bucket/checkpoints/my_policy
  client_adapter: openpi_libero
  action_chunk: true
  replan_steps: 5
```

也可以用环境变量直接覆盖脚本：

```bash
POLICY_NAME=my_openpi_policy \
POLICY_CONFIG=my_openpi_config \
POLICY_DIR=gs://my-bucket/checkpoints/my_policy \
scripts/run_smoke_eval.sh
```

## 接入非 OpenPI 模型

推荐方式是写一个 policy adapter server。默认 LIBERO client 会发送 OpenPI-compatible websocket request：

```python
{
    "observation/image": image,
    "observation/wrist_image": wrist_image,
    "observation/state": state,
    "prompt": task_description,
}
```

你的 server 返回：

```python
{
    "actions": actions
}
```

`actions` 需要是 `[horizon, 7]` action chunk，并且 `horizon >= replan_steps`。

配置示例：

```yaml
policy:
  backend: command
  framework: torch
  name: my_policy
  checkpoint: /path/to/checkpoint.pt
  server_cwd: .
  server_command: >-
    python -m my_policy.serve_libero
    --checkpoint {checkpoint}
    --host 0.0.0.0
    --port {port}
  client_adapter: openpi_libero
  replan_steps: 5
```

运行：

```bash
python -m pi05_libero_tpu_eval.launcher \
  --config configs/examples/libero_spatial_custom_policy_server.yaml
```

详细 adapter contract 见：

[docs/MODEL_ADAPTERS.md](docs/MODEL_ADAPTERS.md)

## 使用外部 Policy Server

如果你的 policy server 已经在本机或远程机器启动，设置：

```yaml
runtime:
  server_host: 10.0.0.5
  server_port: 8000

policy:
  backend: external
  framework: custom
  name: external_policy
  checkpoint: external-version-or-path
  client_adapter: openpi_libero
```

运行：

```bash
python -m pi05_libero_tpu_eval.launcher \
  --config configs/examples/libero_spatial_external_policy_server.yaml
```

或者直接用脚本：

```bash
POLICY_BACKEND=external \
HOST=10.0.0.5 \
PORT=8000 \
POLICY_NAME=external_policy \
scripts/run_smoke_eval.sh
```

## 关键配置字段

```yaml
runtime:
  policy_device: tpu        # 记录用途，可为 tpu/gpu/cpu/remote
  simulator_device: cpu     # LIBERO/MuJoCo 当前固定 CPU host
  mujoco_gl: osmesa
  server_host: 127.0.0.1
  server_port: 8000
  server_ready_timeout_seconds: 900

policy:
  backend: openpi_checkpoint # openpi_checkpoint / command / external
  framework: jax             # 记录用途，可为 jax/torch/custom
  name: pi05_libero
  checkpoint: gs://openpi-assets/checkpoints/pi05_libero
  openpi_config: pi05_libero
  server_command: null
  client_adapter: openpi_libero
  replan_steps: 5

libero:
  task_suite_name: libero_spatial
  num_trials_per_task: 1
  seed: 7
  resize_size: 224
  num_steps_wait: 10
```

## 常见问题

`gsutil` 下载 checkpoint 时报 crcmod 错误：

```bash
scripts/setup/install_system_deps.sh
gsutil version -l | grep "compiled crcmod"
```

预期：

```text
compiled crcmod: True
```

`uv run` 想重新同步依赖：

本仓库脚本使用 `uv run --no-sync` 启动 OpenPI server，避免覆盖额外安装的 TPU JAX。手动运行时也建议使用：

```bash
cd external/openpi
uv run --no-sync scripts/serve_policy.py --port=8000 policy:checkpoint \
  --policy.config=pi05_libero \
  --policy.dir=gs://openpi-assets/checkpoints/pi05_libero
```

readiness probe 触发 websocket handshake error：

`run_smoke_eval.sh` 用 TCP 连接判断端口是否 ready，OpenPI websocket server 会记录一次 invalid handshake。这不影响真实 client websocket 连接。
