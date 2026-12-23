# RoboDojo 异构评测

在 XPU 上运行 π₀.₅ 推理，在 GPU 上用 RoboDojo 评测 ARX-X5 双臂将瓶子放入垃圾桶的成功率。

## 前置条件

- 准备一张 XPU 和 XAV 策略镜像。
- 准备一张支持 RTX 渲染的 NVIDIA GPU 和 RoboDojo 环境。
- 两端使用同一版本的 `xav-rlinf`，支持 `openpi + dummy` 安装，并包含 `evaluations/robodojo/robodojo_put_bottles_into_dustbin_pi05_eval.yaml`。

## 准备环境和数据

两端容器内的仓库绝对路径须一致。以下命令均在 `xav-rlinf` 根目录执行。

**1. 在 XPU 节点安装并激活 OpenPI 环境。**

```bash
bash requirements/install.sh embodied --model openpi --env dummy \
  --use-mirror --platform kunlun
source .venv/bin/activate
```

**2. 在 GPU 节点下载场景资产。** 确保 `data/robodojo/Assets/Robots` 可写。

```shell
uv tool run --from modelscope-hub==0.7.2 modelscope-hub download RoboDojo-Benchmark/RoboDojo --repo-type dataset --local-dir ./data/robodojo --include 'Assets/**'
```

**3. 在 XPU 节点下载 ARX-X5 的 π₀.₅ 权重。**

```shell
uv tool run --from modelscope-hub==0.7.2 modelscope-hub download RoboDojo-Benchmark/RoboDojo --repo-type dataset --local-dir ./data/robodojo --include 'ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/**'
```

**4. 将第 59999 步的检查点转换为 OpenPI 格式。**

```shell
CKPT="$PWD/data/robodojo/ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999"
OUT="$PWD/data/robodojo/ckpt/RoboDojo/Pi_05_robodojo_arx_x5"
PYTHONPATH="$PWD" python -m rlinf.utils.ckpt_convertor.openpi.convert --mode jax_to_openpi \
  --input-model "$CKPT" --input-norm-stats "$CKPT/assets/arx_x5_sim/norm_stats.json" \
  --output-model "$OUT" --output-norm-stats "$OUT/assets/norm_stats.json" \
  --action-dim 32 --action-horizon 50
```

## 配置异构评测

**1. 在 XPU 节点复制评测配置。**

```shell
cp evaluations/robodojo/robodojo_put_bottles_into_dustbin_pi05_eval.yaml \
  evaluations/robodojo/robodojo_pi05_hetero.yaml
```

**2. 替换副本中的 `cluster` 段。** `<ROBODOJO_PYTHON>` 为 GPU 节点上 RoboDojo 的 Python 可执行文件路径。

```yaml
cluster:
  num_nodes: 2
  component_placement:
    env:
      node_group: sim
      placement: 0-0
    rollout:
      node_group: policy
      placement: 0-0
  node_groups:
    - label: sim
      node_ranks: 1
      env_configs:
        - node_ranks: 1
          python_interpreter_path: <ROBODOJO_PYTHON>
    - label: policy
      node_ranks: 0
```

## 启动 Ray 集群

首次启动时，在 XPU 节点执行 `ray get-auth-token --generate >/dev/null`，将 `~/.ray/auth_token` 安全同步到 GPU 节点的同一路径。

**1. 在 XPU 节点启动 Ray head。**

```bash
RLINF_NODE_RANK=0 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 \
  ray start --head --node-ip-address="<XPU_IP>" --port=6379 --num-gpus=0
```

**2. 在 GPU 节点使用 RoboDojo 环境的 Ray 启动程序 `<ROBODOJO_RAY>` 加入集群。**

```bash
export PYTHONPATH="$PWD"
RLINF_NODE_RANK=1 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 \
  "<ROBODOJO_RAY>" start --address="<XPU_IP>:6379" --node-ip-address="<GPU_IP>" --num-gpus=0
```

**3. 在 XPU 节点确认两个节点均为 Active。**

```bash
export RAY_ADDRESS="<XPU_IP>:6379"
ray status --address="$RAY_ADDRESS"
```

## 启动评测

在 XPU 节点的同一终端执行。

```shell
JAX_PLATFORMS=cpu bash evaluations/run_eval.sh robodojo robodojo_pi05_hetero \
  rollout.model.model_path="$PWD/data/robodojo/ckpt/RoboDojo/Pi_05_robodojo_arx_x5"
```

## 评测结果

在 `logs/*-robodojo_pi05_hetero/eval_embodiment.log` 中查看任务成功率。`success_once` 统计回合内至少成功一次的比例，`success_at_end` 统计回合结束时仍成功的比例。
