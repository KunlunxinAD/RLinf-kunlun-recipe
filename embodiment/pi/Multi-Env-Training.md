# 多 Env 混合异构训练

用 PPO 联合训练 LIBERO-Spatial 和 RoboDojo，共享一份 OpenPI π₀.₅ 权重。XPU 0–1 负责训练，XPU 2–15 负责推理。

## 前置条件

- XPU 节点使用 16 张 XPU 和 XAV 策略镜像。
- GPU 节点使用一张支持 RTX 渲染的 NVIDIA GPU，并安装 RoboDojo 和 LIBERO。
- 两端使用同一版本的 `xav-rlinf`，支持 `openpi + dummy` 安装，并包含 `examples/embodiment/config/libero_robodojo_robolab_ppo_openpi_pi05.yaml`。

## 准备环境和数据

两端容器内的仓库绝对路径须一致。以下命令均在 `xav-rlinf` 根目录执行。

**1. XPU 节点安装并激活 OpenPI 环境。**

```bash
bash requirements/install.sh embodied --model openpi --env dummy \
  --use-mirror --platform kunlun
source .venv/bin/activate
```

**2. XPU 节点下载 RLinf-Pi05-LIBERO-SFT 权重和归一化统计。**

`<ROBODOJO_NORM_STATS>` 填写以 `/norm_stats.json` 结尾的文件路径。

```bash
uv tool run --from huggingface_hub hf download RLinf/RLinf-Pi05-LIBERO-SFT \
  --local-dir "<MODEL_DIR>"
stats=ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999/assets/arx_x5_sim/norm_stats.json
uv tool run --from modelscope-hub==0.7.2 modelscope-hub download \
  RoboDojo-Benchmark/RoboDojo --repo-type dataset \
  --local-dir ./data/robodojo --include "$stats"
install -Dm644 "./data/robodojo/$stats" "<ROBODOJO_NORM_STATS>"
```

**3. GPU 节点下载 LIBERO 和 RoboDojo 仿真资产。**

`<LIBERO_PYTHON>` 和 `<ROBODOJO_PYTHON>` 分别为两个仿真环境的 Python 路径。确保 `data/robodojo/Assets/Robots` 可写。

```bash
uv tool run --from huggingface_hub hf download RLinf/LIBERO-assets --repo-type dataset \
  --local-dir "$("<LIBERO_PYTHON>" -c "from libero.libero import get_libero_path; print(get_libero_path('assets'))" | tail -n 1)"
uv tool run --from modelscope-hub==0.7.2 modelscope-hub download \
  RoboDojo-Benchmark/RoboDojo --repo-type dataset \
  --local-dir ./data/robodojo --include 'Assets/**'
```

## 配置多环境

**1. 在 XPU 节点复制多环境 PPO 配方。**

```bash
cp examples/embodiment/config/libero_robodojo_robolab_ppo_openpi_pi05.yaml \
   examples/embodiment/config/libero_robodojo_ppo_pi05_16xpu.yaml
```

**2. 移除 RoboLab。**

在副本中删除 `defaults` 下包含 `robolab` 的两行，以及 `env.train.envs`、`env.eval.envs` 和 `actor.model.envs` 下的 `robolab` 段。

**3. 替换副本中的 `cluster` 段。**

```yaml
cluster:
  num_nodes: 2
  component_placement:
    actor:
      node_group: policy
      placement: "0-1"
    rollout:
      node_group: policy
      placement: "2-15"
    env:
      node_group: sim
      placement: "0:0-6"
  node_groups:
    - label: policy
      node_ranks: 0
    - label: sim
      node_ranks: 1
```

**4. 配置两个仿真环境。**

在 `env.train.envs` 中更新以下字段，其余配置保留。

```yaml
env:
  train:
    envs:
      libero:
        total_num_envs: 12
        python_interpreter_path: <LIBERO_PYTHON>
        video_cfg:
          save_video: false
      robodojo:
        total_num_envs: 2
        python_interpreter_path: <ROBODOJO_PYTHON>
        auto_reset: false
        video_cfg:
          save_video: false
```

**5. 设置共享权重和训练批量。**

每轮采集 12 条 LIBERO 轨迹和 2 条 RoboDojo 轨迹，每条轨迹包含 8 个动作块，合计 112 个动作块。

```yaml
runner:
  logger:
    experiment_name: libero_robodojo_ppo_pi05_16xpu
  save_interval: 2

actor:
  global_batch_size: 112
  model:
    model_path: <MODEL_DIR>
    envs:
      robodojo:
        norm_stats_path: <ROBODOJO_NORM_STATS>
```

## 启动 Ray 集群

首次启动时，在 XPU 节点执行 `ray get-auth-token --generate >/dev/null`，将 `~/.ray/auth_token` 安全同步到 GPU 节点同一路径。

**1. XPU 节点启动 Ray head。**

```bash
export BKCL_PRELAUNCH_BARRIER=1 BKCL_NONUNIFORM_VISIBLE_DEVICES=1
RLINF_NODE_RANK=0 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 \
  ray start --head --node-ip-address="<XPU_IP>" --port=6379 --num-gpus=0
```

**2. GPU 节点加入集群。**

使用 RoboDojo 环境的 Ray 启动程序替换 `<ROBODOJO_RAY>`。

```bash
export PYTHONPATH="$PWD" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
RLINF_NODE_RANK=1 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 \
  "<ROBODOJO_RAY>" start --address="<XPU_IP>:6379" --node-ip-address="<GPU_IP>" --num-gpus=0
```

**3. 在 XPU 节点确认两个节点均为 Active。**

```bash
export RAY_ADDRESS="<XPU_IP>:6379"
ray status --address="$RAY_ADDRESS"
```

## 启动训练

在 XPU 节点的同一终端执行。

```bash
bash examples/embodiment/run_embodiment.sh libero_robodojo_ppo_pi05_16xpu
```

## 训练结果

每轮应显示 `num_trajectories=14`，并分别输出 `libero/rewards` 和 `robodojo/rewards`。完成两轮训练后，在 `logs/*/libero_robodojo_ppo_pi05_16xpu/checkpoints/global_step_2/` 查看检查点。
