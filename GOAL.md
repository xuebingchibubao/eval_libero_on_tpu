# GOAL.md — π₀.₅ JAX + TPUv6e + LIBERO Eval Codebase 规划

## 0. 项目一句话目标

构建一个可复现的 LIBERO evaluation codebase：

- 使用 **OpenPI 的 π₀.₅ / `pi05_libero` JAX policy** 作为策略模型；
- 在 **TPUv6e** 上运行 policy inference；
- 在 **TPU VM host 的 CPU** 上运行 LIBERO / robosuite / MuJoCo 仿真与相机渲染；
- 通过 policy server / eval client 的方式连接二者；
- 输出每个 LIBERO suite / task / episode 的 success rate、日志、视频、异常信息和性能指标。

本项目的核心定位不是“把 MuJoCo simulator 移植到 TPU 芯片上”，而是：

```text
TPU-accelerated π₀.₅ policy inference for CPU-based LIBERO simulation evaluation
```

---

## 1. 背景事实与外部依据

### 1.1 OpenPI / π₀.₅ / LIBERO

OpenPI 仓库包含 π₀、π₀-FAST 和 π₀.₅ 模型，其中 π₀.₅ 是 π₀ 的升级版本。OpenPI 当前对 π₀.₅ 的训练和推理支持 flow matching head。OpenPI 官方提供了 `π₀.₅-LIBERO` inference checkpoint：

```text
gs://openpi-assets/checkpoints/pi05_libero
```

该 checkpoint 对应配置名：

```text
pi05_libero
```

OpenPI 官方 LIBERO 示例提供了 policy server + LIBERO eval client 的方式：先启动 policy server，再由 `examples/libero/main.py` 查询 server 获取 action chunk。

参考：

- OpenPI repository: https://github.com/Physical-Intelligence/openpi
- OpenPI LIBERO README: https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/README.md
- OpenPI policy server script: https://github.com/Physical-Intelligence/openpi/blob/main/scripts/serve_policy.py
- OpenPI LIBERO client script: https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/main.py

### 1.2 JAX + Cloud TPU

JAX 官方支持 Google Cloud TPU VM。TPU VM 上安装方式为：

```bash
pip install -U "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
```

最小验证方式：

```python
import jax
print(jax.devices())
print(jax.device_count())
```

参考：

- JAX installation docs: https://docs.jax.dev/en/latest/installation.html
- Google Cloud TPU JAX quickstart: https://cloud.google.com/tpu/docs/run-calculation-jax

### 1.3 TPUv6e

TPUv6e 是 Google Cloud TPU 的第 6 代产品，在 Google Cloud 文档中也称为 Trillium，但技术接口和日志中使用 `v6e`。v6e 面向 transformer、text-to-image、CNN 等训练、微调和 serving 场景。每个 v6e chip 有 32GB HBM，并且 `v6e-8` 单 VM 配置适合 inference serving。

参考：

- Google Cloud TPU v6e docs: https://cloud.google.com/tpu/docs/v6e

### 1.4 LIBERO / MuJoCo 渲染

LIBERO 任务基于 robosuite / MuJoCo 生态。MuJoCo 在 Linux 上可以使用 GLX、EGL、OSMesa 等 OpenGL 后端。对于没有 NVIDIA GPU 的 TPU VM，第一版默认使用：

```bash
export MUJOCO_GL=osmesa
```

这代表 CPU software rendering，速度会慢，但更适合无 GPU 的 headless TPU VM。若在带 GPU 的仿真机器上运行 simulator，可以改用：

```bash
export MUJOCO_GL=egl
```

参考：

- MuJoCo programming docs: https://mujoco.readthedocs.io/en/stable/programming/
- LIBERO benchmark: https://github.com/Lifelong-Robot-Learning/LIBERO

---

## 2. 总体架构

第一版采用 **单 TPU VM、双进程、双虚拟环境** 架构。

```text
TPU VM on TPUv6e

Process A: OpenPI π₀.₅ policy server
├── Python env: openpi server env
├── Framework: JAX
├── Device: TPUv6e
├── Model config: pi05_libero
├── Checkpoint: gs://openpi-assets/checkpoints/pi05_libero
└── Listen: websocket server, default port 8000

Process B: LIBERO eval client
├── Python env: libero client env
├── Simulator: LIBERO / robosuite / MuJoCo
├── Device: CPU host
├── Rendering: MUJOCO_GL=osmesa by default
├── Client: openpi-client websocket client
└── Query Process A for action chunks
```

为什么使用两个环境：

1. OpenPI 主环境更适合 Python 3.11 + JAX + TPU。
2. OpenPI 官方 LIBERO non-Docker 示例使用单独的 `examples/libero/.venv`，并指定 Python 3.8 来安装 LIBERO / robosuite 相关依赖。
3. 分开 policy server 和 eval client 可以避免 JAX/TPU 依赖与老版 robosuite/MuJoCo 依赖互相污染。
4. 后续如果要改成 “GPU server 跑 simulator + TPU server 跑 policy”，也只需要把 websocket host/port 改成远程地址。

---

## 3. 非目标 / 不要做的事情

第一阶段不要做以下事情：

1. 不要尝试把 MuJoCo physics step 编译到 TPU 上。
2. 不要尝试让 TPU 直接做 OpenGL 渲染。
3. 不要优先走 PyTorch/XLA 版本的 π₀.₅。
4. 不要一开始重写 OpenPI 的 LIBERO eval client。
5. 不要一开始做多机、多 host、批量并发 rollout。
6. 不要一开始训练或 finetune π₀.₅；先用官方 `pi05_libero` checkpoint 跑通 inference/eval。
7. 不要依赖本地 Mac 跑仿真或 TPU 测试；本地只做代码编辑、静态检查、文档维护。

---

## 4. 推荐仓库结构

可以新建一个 wrapper repo，例如：

```text
pi05-libero-tpu-eval/
├── GOAL.md
├── AGENTS.md
├── README.md
├── configs/
│   ├── libero_spatial_smoke.yaml
│   ├── libero_object.yaml
│   ├── libero_goal.yaml
│   ├── libero_10.yaml
│   └── runtime_tpuv6e.yaml
├── scripts/
│   ├── setup/
│   │   ├── install_system_deps.sh
│   │   ├── setup_openpi_server_env.sh
│   │   └── setup_libero_client_env.sh
│   ├── checks/
│   │   ├── check_jax_tpu.py
│   │   ├── check_openpi_policy.py
│   │   ├── check_libero_import.py
│   │   └── check_mujoco_render.py
│   ├── run_policy_server_tpu.sh
│   ├── run_libero_client_cpu.sh
│   ├── run_smoke_eval.sh
│   └── collect_run_artifacts.sh
├── src/
│   └── pi05_libero_tpu_eval/
│       ├── __init__.py
│       ├── config.py
│       ├── paths.py
│       ├── result_schema.py
│       ├── launcher.py
│       └── log_utils.py
├── external/
│   └── openpi/                 # git submodule or cloned checkout
└── outputs/
    └── .gitkeep
```

也可以直接 fork OpenPI，在 OpenPI 仓库内新增：

```text
scripts/tpu_libero/
docs/tpu_libero/
```

但更推荐 wrapper repo，因为这样更容易把上游 OpenPI 当作稳定依赖，而不是大规模修改上游代码。

---

## 5. 环境安装规划

### 5.1 系统依赖

在 TPU VM 上执行：

```bash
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
  libosmesa6-dev \
  libgl1-mesa-glx \
  libglfw3 \
  libglew-dev \
  patchelf \
  ffmpeg
```

默认渲染环境：

```bash
export MUJOCO_GL=osmesa
```

如后续在带 NVIDIA GPU 的仿真机器上跑 simulator，可改为：

```bash
export MUJOCO_GL=egl
```

### 5.2 获取 OpenPI

```bash
mkdir -p external
cd external

git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi.git
cd openpi

git submodule update --init --recursive
```

注意：OpenPI README 要求初始化 submodules。

### 5.3 OpenPI policy server 环境

OpenPI 使用 `uv` 管理依赖。安装 `uv` 后：

```bash
cd external/openpi

# 安装 uv，如果系统里还没有
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc || true

# OpenPI 官方建议用 GIT_LFS_SKIP_SMUDGE=1，避免拉取 LeRobot 大文件
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

在 OpenPI server env 里安装 / 覆盖 TPU 版 JAX：

```bash
uv pip install -U "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
```

设置 checkpoint cache 路径，避免每次重复下载：

```bash
export OPENPI_DATA_HOME=$HOME/.cache/openpi
mkdir -p "$OPENPI_DATA_HOME"
```

TPU 检查：

```bash
uv run python - <<'PY'
import jax
import jax.numpy as jnp
print("devices:", jax.devices())
print("device_count:", jax.device_count())
print("backend:", jax.default_backend())
print("test:", jnp.add(1, 1))
PY
```

验收标准：

```text
jax.default_backend() 应该显示 tpu。
jax.devices() 应该能看到 TPU devices。
```

### 5.4 LIBERO eval client 环境

根据 OpenPI 官方 LIBERO non-Docker 示例，LIBERO client 单独建 Python 3.8 环境：

```bash
cd external/openpi

uv venv --python 3.8 examples/libero/.venv
source examples/libero/.venv/bin/activate

uv pip sync \
  examples/libero/requirements.txt \
  third_party/libero/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu113 \
  --index-strategy=unsafe-best-match

uv pip install -e packages/openpi-client
uv pip install -e third_party/libero

export PYTHONPATH=$PYTHONPATH:$PWD/third_party/libero
export MUJOCO_GL=osmesa
```

注意：这个 client env 不需要 JAX TPU；它只需要能跑 LIBERO simulator，并能通过 websocket 调用 policy server。

---

## 6. 最小可运行流程

### 6.1 终端 1：启动 π₀.₅ JAX policy server

优先使用显式 checkpoint 命令：

```bash
cd external/openpi

export OPENPI_DATA_HOME=$HOME/.cache/openpi

uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_libero \
  --policy.dir=gs://openpi-assets/checkpoints/pi05_libero \
  --port=8000
```

等价默认命令：

```bash
uv run scripts/serve_policy.py --env LIBERO --port=8000
```

验收标准：

```text
server 监听 0.0.0.0:8000
没有 JAX TPU 初始化错误
第一次收到请求时允许较慢，因为 JAX/XLA 可能需要 compile
```

### 6.2 终端 2：启动 LIBERO smoke eval

```bash
cd external/openpi
source examples/libero/.venv/bin/activate

export PYTHONPATH=$PYTHONPATH:$PWD/third_party/libero
export MUJOCO_GL=osmesa

python examples/libero/main.py \
  --args.host 127.0.0.1 \
  --args.port 8000 \
  --args.task-suite-name libero_spatial \
  --args.num-trials-per-task 1 \
  --args.video-out-path ../../outputs/smoke_libero_spatial/videos
```

验收标准：

```text
能够创建 LIBERO task suite
能够 reset environment
能够获得 agentview_image 和 robot0_eye_in_hand_image
能够连接 policy server
能够拿到 action_chunk
能够执行 env.step(action)
能够保存 replay video
能够输出 success / failure 日志
```

---

## 7. 输入输出接口约定

### 7.1 LIBERO observation 到 OpenPI π₀.₅ 输入

不要随意改动 OpenPI 官方 LIBERO eval client 的输入映射。当前应保持：

```python
element = {
    "observation/image": img,
    "observation/wrist_image": wrist_img,
    "observation/state": np.concatenate((
        obs["robot0_eef_pos"],
        _quat2axisangle(obs["robot0_eef_quat"]),
        obs["robot0_gripper_qpos"],
    )),
    "prompt": str(task_description),
}
```

关键细节：

1. `agentview_image` 和 `robot0_eye_in_hand_image` 需要按官方脚本做 180° 旋转。
2. LIBERO 环境渲染 resolution 使用 256。
3. 送入模型前 resize/pad 到 224。
4. state 使用 end-effector position、end-effector quaternion 转 axis-angle、gripper qpos 拼接。
5. prompt 使用 LIBERO task language description。

这些细节与 `pi05_libero` checkpoint 的训练预处理一致，第一阶段不要改。

### 7.2 π₀.₅ 输出 action chunk

OpenPI policy 返回：

```python
action_chunk = client.infer(element)["actions"]
```

LIBERO client 不应该每一步都请求 policy。应该维护一个 action queue：

```text
obs -> policy server -> action_chunk
执行 action_chunk[:replan_steps]
action queue 用完后再请求下一次 policy
```

官方默认：

```text
replan_steps = 5
```

这样可以减少 CPU simulator 与 TPU policy server 之间的通信开销，也能避免过高的 request 频率。

---

## 8. 评测配置

### 8.1 Smoke config

```yaml
# configs/libero_spatial_smoke.yaml
runtime:
  tpu: v6e
  policy_device: tpu
  simulator_device: cpu
  mujoco_gl: osmesa
  server_host: 127.0.0.1
  server_port: 8000

policy:
  framework: jax
  name: pi05_libero
  checkpoint: gs://openpi-assets/checkpoints/pi05_libero
  openpi_config: pi05_libero
  action_chunk: true
  replan_steps: 5

libero:
  task_suite_name: libero_spatial
  num_trials_per_task: 1
  seed: 7
  video_out_path: outputs/smoke_libero_spatial/videos

outputs:
  run_dir: outputs/smoke_libero_spatial
  save_videos: true
  save_logs: true
  save_summary_json: true
```

### 8.2 Full eval configs

后续分别跑：

```text
libero_spatial
libero_object
libero_goal
libero_10
```

官方 OpenPI LIBERO example 支持的 suite：

```text
libero_spatial
libero_object
libero_goal
libero_10
libero_90
```

第一轮 full eval 建议：

```text
num_trials_per_task = 10
```

确认流程稳定后，再恢复官方默认：

```text
num_trials_per_task = 50
```

---

## 9. 产物标准

每次 eval run 都应该生成一个独立目录：

```text
outputs/<YYYYMMDD-HHMMSS>_<suite>_<policy>/
├── config.resolved.yaml
├── server.log
├── client.log
├── jax_devices.txt
├── git_revisions.txt
├── env.txt
├── results.jsonl
├── summary.json
├── failures.jsonl
└── videos/
    ├── rollout_<task>_success.mp4
    └── rollout_<task>_failure.mp4
```

### 9.1 results.jsonl schema

每行一个 episode：

```json
{
  "suite": "libero_spatial",
  "task_id": 0,
  "task_description": "...",
  "episode_idx": 0,
  "seed": 7,
  "success": true,
  "steps": 143,
  "exception": null,
  "video_path": "videos/rollout_xxx_success.mp4",
  "policy": "pi05_libero",
  "checkpoint": "gs://openpi-assets/checkpoints/pi05_libero"
}
```

### 9.2 summary.json schema

```json
{
  "suite": "libero_spatial",
  "policy": "pi05_libero",
  "checkpoint": "gs://openpi-assets/checkpoints/pi05_libero",
  "num_tasks": 10,
  "num_episodes": 10,
  "num_successes": 9,
  "success_rate": 0.9,
  "mean_steps": 180.4,
  "num_exceptions": 0,
  "mujoco_gl": "osmesa",
  "jax_backend": "tpu",
  "tpu_type": "v6e"
}
```

---

## 10. 分阶段实现计划

### Phase 0：仓库初始化

目标：让 Codex / 开发者看到清楚的项目边界和运行方式。

任务：

- [ ] 新建 repo 或 wrapper repo。
- [ ] 添加 `GOAL.md`。
- [ ] 添加 `AGENTS.md`，说明本地 Mac 只做编辑，不跑 TPU/LIBERO 测试。
- [ ] 添加 `README.md`，写最短启动命令。
- [ ] 添加 `.gitignore`，忽略 `.venv/`、`outputs/`、checkpoint cache、视频文件。
- [ ] 添加 `external/openpi` 的获取方式说明。

验收：

- [ ] 新开发者读完 `GOAL.md` 后知道目标是 TPU 跑 π₀.₅ policy、CPU 跑 LIBERO simulator。
- [ ] 不会误以为要把 simulator port 到 TPU。

---

### Phase 1：TPU/JAX 基础检查

目标：确认 TPUv6e 上 JAX 可用。

任务：

- [ ] 写 `scripts/checks/check_jax_tpu.py`。
- [ ] 输出 `jax.devices()`。
- [ ] 输出 `jax.device_count()`。
- [ ] 输出 `jax.default_backend()`。
- [ ] 执行一个小矩阵乘法。

建议脚本：

```python
# scripts/checks/check_jax_tpu.py
import jax
import jax.numpy as jnp

print("JAX devices:", jax.devices())
print("JAX device count:", jax.device_count())
print("JAX default backend:", jax.default_backend())

x = jnp.ones((1024, 1024), dtype=jnp.bfloat16)
y = x @ x
print("matmul result shape:", y.shape)
print("matmul result dtype:", y.dtype)
print("matmul result sample:", y[0, 0])
```

验收：

- [ ] backend 是 TPU。
- [ ] 小矩阵乘法成功。

---

### Phase 2：OpenPI π₀.₅ policy server 检查

目标：policy server 能在 TPUv6e 上加载 `pi05_libero`。

任务：

- [ ] 写 `scripts/run_policy_server_tpu.sh`。
- [ ] 显式指定 `pi05_libero` config 和 checkpoint。
- [ ] 支持 `OPENPI_DATA_HOME`。
- [ ] 保存 server log。

建议脚本：

```bash
#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../external/openpi"

export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$HOME/.cache/openpi}"
mkdir -p "$OPENPI_DATA_HOME"

PORT="${PORT:-8000}"

uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_libero \
  --policy.dir=gs://openpi-assets/checkpoints/pi05_libero \
  --port="$PORT"
```

验收：

- [ ] server 能启动。
- [ ] server 监听 port 8000。
- [ ] checkpoint 能下载或从 cache 读取。
- [ ] 第一次推理允许慢，但不能 OOM 或 crash。

---

### Phase 3：LIBERO client import / render 检查

目标：确认 CPU host 可以创建 LIBERO env 并拿到图像观测。

任务：

- [ ] 写 `scripts/checks/check_libero_import.py`。
- [ ] 写 `scripts/checks/check_mujoco_render.py`。
- [ ] 设置 `MUJOCO_GL=osmesa`。
- [ ] 创建一个 `libero_spatial` task。
- [ ] reset / set_init_state / step dummy action。
- [ ] 检查 obs 里存在：
  - [ ] `agentview_image`
  - [ ] `robot0_eye_in_hand_image`
  - [ ] `robot0_eef_pos`
  - [ ] `robot0_eef_quat`
  - [ ] `robot0_gripper_qpos`

验收：

- [ ] 能无显示器运行。
- [ ] 能获得 RGB 图像。
- [ ] 能执行至少 5 个 dummy steps。

---

### Phase 4：最小 smoke eval

目标：跑通一个最小 LIBERO episode。

任务：

- [ ] 启动 policy server。
- [ ] 启动 `examples/libero/main.py`，限制为 `libero_spatial` 和 `num_trials_per_task=1`。
- [ ] 保存视频。
- [ ] 保存日志。
- [ ] 记录 success/failure。

命令：

```bash
# Terminal 1
scripts/run_policy_server_tpu.sh

# Terminal 2
scripts/run_libero_client_cpu.sh libero_spatial 1
```

验收：

- [ ] 一个 episode 能完整执行。
- [ ] 能保存 mp4。
- [ ] 能输出 success rate。
- [ ] 如果失败，是策略失败或环境失败，而不是代码流程失败。

---

### Phase 5：封装正式 runner

目标：不要长期依赖手动两个终端启动。

任务：

- [ ] 写 `src/pi05_libero_tpu_eval/launcher.py`。
- [ ] 支持读取 YAML config。
- [ ] 自动创建 run dir。
- [ ] 自动启动 server subprocess。
- [ ] 等待 server ready。
- [ ] 启动 client subprocess。
- [ ] 收集 server/client logs。
- [ ] 捕获退出码。
- [ ] 写 `summary.json`。

验收：

- [ ] `python -m pi05_libero_tpu_eval.launcher --config configs/libero_spatial_smoke.yaml` 能完成 smoke eval。

---

### Phase 6：正式 suite eval

目标：跑完主要 LIBERO suites。

任务：

- [ ] `libero_spatial`。
- [ ] `libero_object`。
- [ ] `libero_goal`。
- [ ] `libero_10`。
- [ ] 每个 suite 先 `num_trials_per_task=10`。
- [ ] 稳定后改为 `num_trials_per_task=50`。

验收：

- [ ] 每个 suite 都有 summary。
- [ ] 每个 suite 都有失败样例日志。
- [ ] 没有 server/client 无声 crash。
- [ ] 可以复现实验 seed。

---

### Phase 7：性能与稳定性优化

目标：在 TPUv6e + CPU simulator 架构下减少无谓开销。

任务：

- [ ] 在 server 启动后发送一次 dummy request 做 JAX warmup。
- [ ] 记录首次 inference latency 与 warm inference latency。
- [ ] 保持固定输入 shape，避免 XLA 反复 compile。
- [ ] 保持 `replan_steps=5` 或更大，减少 request 频率。
- [ ] 记录 simulator step latency。
- [ ] 记录 policy request latency。
- [ ] 尝试多个 LIBERO client 串行/并发请求同一 policy server，但不要在第一版强依赖并发。
- [ ] 如果 CPU rendering 成为瓶颈，设计第二架构：GPU host 跑 LIBERO simulator，TPU host 跑 policy server。

验收：

- [ ] 明确知道瓶颈在 simulator、rendering、network，还是 policy inference。
- [ ] 后续扩展有数据依据。

---

## 11. 关键技术注意事项

### 11.1 JAX/XLA 编译问题

必须避免每一步触发重新编译。

要求：

- 输入 image shape 固定。
- 输入 state shape 固定。
- prompt 类型固定为 string。
- 不在推理热路径里重新 create policy。
- 不在推理热路径里重新 load checkpoint。
- 不在热路径动态改变 batch/tree 结构。

### 11.2 首次推理慢是正常的

JAX 在第一次执行时可能进行 XLA compile。评测性能时要区分：

```text
cold start latency
warm inference latency
```

success rate 评测不应因为首次 compile 慢而误判 episode timeout。建议先 warmup，再正式开始 client eval。

### 11.3 CPU OSMesa 渲染会慢

TPU VM 通常没有 NVIDIA GPU，`MUJOCO_GL=osmesa` 是最稳妥 fallback，但它是 CPU software rendering。第一版追求跑通和正确性，不追求 rollout 吞吐。

如果后续追求吞吐，推荐：

```text
GPU server:
  LIBERO / MuJoCo / EGL rendering

TPU server:
  OpenPI π₀.₅ JAX policy inference
```

两边通过 websocket / gRPC / HTTP 连接。

### 11.4 不要混用 PyTorch π₀.₅ 路线

OpenPI 也提供 PyTorch 实现，但本项目第一阶段明确使用 JAX + TPU。不要引入 torch_xla，除非后续有单独实验分支。

### 11.5 checkpoint 访问问题

如果 TPU VM 无法直接访问：

```text
gs://openpi-assets/checkpoints/pi05_libero
```

则先在有权限的环境下载到本地持久盘，然后改用：

```bash
--policy.dir=/path/to/local/pi05_libero
```

---

## 12. Codex 执行要求

当 Codex 读到本文件时，应遵守：

1. 优先完成 smoke eval，而不是重构大系统。
2. 不要把 simulator 移植到 TPU。
3. 不要把 OpenPI 官方 LIBERO observation/action mapping 改坏。
4. 不要删除 `examples/libero/main.py` 的关键预处理逻辑。
5. 不要在本地 Mac 上尝试运行 JAX TPU 或 MuJoCo 仿真。
6. 在 Mac 上只能做：编辑、格式化、静态检查、生成脚本。
7. 真正运行检查必须在 TPUv6e VM 上完成。
8. 每个脚本都要有清晰错误输出。
9. 所有实验输出都进入 `outputs/`，不要提交到 git。
10. 修改 OpenPI 上游代码前，先考虑 wrapper script；只有无法通过 wrapper 解决时才 patch upstream files。

---

## 13. 最终 Definition of Done

项目完成的最低标准：

- [ ] TPUv6e VM 上 `jax.default_backend()` 为 `tpu`。
- [ ] OpenPI `pi05_libero` policy server 可以启动。
- [ ] LIBERO client 可以在 CPU host + `MUJOCO_GL=osmesa` 下创建环境。
- [ ] `libero_spatial` 至少 1 个 episode 可以完整跑完。
- [ ] policy server 返回 action chunk，client 能执行 action。
- [ ] 能保存 replay video。
- [ ] 能生成 `summary.json`。
- [ ] 能记录 server/client log。
- [ ] 能跑 `libero_spatial`、`libero_object`、`libero_goal`、`libero_10` 的至少小规模 eval。
- [ ] README 里有从零启动命令。

进阶完成标准：

- [ ] 每个 suite 使用 `num_trials_per_task=50` 跑完整评测。
- [ ] 输出 per-suite 和 overall success rate。
- [ ] 记录 cold/warm inference latency。
- [ ] 记录 simulator step latency。
- [ ] 明确指出瓶颈并给出下一步优化方向。

---

## 14. 第一批建议创建的文件

```text
GOAL.md
AGENTS.md
README.md
scripts/setup/install_system_deps.sh
scripts/setup/setup_openpi_server_env.sh
scripts/setup/setup_libero_client_env.sh
scripts/checks/check_jax_tpu.py
scripts/checks/check_libero_import.py
scripts/checks/check_mujoco_render.py
scripts/run_policy_server_tpu.sh
scripts/run_libero_client_cpu.sh
scripts/run_smoke_eval.sh
configs/libero_spatial_smoke.yaml
```

优先级最高的是：

```text
1. check_jax_tpu.py
2. run_policy_server_tpu.sh
3. setup_libero_client_env.sh
4. run_libero_client_cpu.sh
5. run_smoke_eval.sh
```

只要这五个跑通，codebase 的核心闭环就成立。

