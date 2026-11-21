# Flip lhs50 仿真：π0.5 LoRA

配置名：`pi05_lora_flip_sim_lhs50_v1_15hz_50k`。
原始数据：`/mnt/work/shidong/datasets/raw/flip_sim_lhs50_v1/`，共 50 个场景。

本次使用 TCP/gripper 配方：
双 LoRA、50,000 步、batch 16、action horizon 50、workers 4、FSDP 1、
EMA 0.999、每 10,000 步保存、只保留最新 checkpoint。学习率保持
warmup 1,000、峰值 2.5e-5、30,000 步衰减至 2.5e-6。
新配置独立使用 lhs50 数据、统计目录和实验名。

采用 TCP 配方的原因是新数据通过 TCP 遥操作采集：
`joint_position_rad_cmd_JNheYc` 与 `leader_joint_position_rad_JNheYc` 相同，
不能作为从臂关节命令标签；`tcp_pose_cmd_JNheYc` 同样来自主臂，
而 `follower_tcp_target_valid_JNheYc` 全为 false。
标签使用从臂实测 `tcp_pose_JNheYc`，由 ForcebenchData 查询固定 `T + 1/15 s` 的未来 TCP。

## 数据准备契约

2026-11-20：使用 ForcebenchData raw 路径转换已在上游完成 remove-begin 的数据。
两路相机剩余首尾时间的交集约束观测和标签；不重复裁剪、不生成 1 kHz updated H5。
保留踏板和时间缺口边界，缺失点拆成独立 episode；训练仅使用完整 50 步动作块。
训练读取以下独立 LeRobot 数据集：

`/mnt/work/shidong/datasets/lerobot/shidong/flip_sim_lhs50_v1_15hz`

| 项目 | 要求 |
| --- | --- |
| 场景 | scene_0001–scene_0050，全部 50 个场景 |
| 数据频率 | 与现有 TCP/gripper 仿真配方一致，标称 15 Hz |
| `images.global` / `images.left_wrist` | cam_scene / cam_wrist 的 RGB，256×256×3 |
| `state` | 从臂 TCP xyz + 轴角 + 夹爪状态，7 维 |
| `actions` | 固定 T+1/15 s 从臂实测 TCP xyz + 轴角 + 夹爪命令，7 维 |
| `meta/source_scene_ids.json` | 原始场景编号列表 1–50，供统计脚本校验 |

π0.5 沿用该配方，不输入力。TCP 四元数源字段是 wxyz；转换过程中使用从臂字段
`tcp_pose_JNheYc`、`ee_state_JNheYc` 和 `ee_command_JNheYc`。
转换入口为 `../ForcebenchData/scripts/convert_flip_lora.py`，recipe 为
`flip_sim_raw_pi05_15hz.yaml`。每个场景保留 source catalog、sample map、artifact map 和质量报告；
最终数据集的 `meta/forcebench_training.json` 固定完整动作块起点和来源摘要。
`CompleteActionChunkDataset` 在原生训练 loader 中过滤尾部不足 50 步的起点，归一化统计采用
同一批完整样本及 `FlexivPegInputs`、`TCPPoseActions` 变换。


新配置的统计文件为：

`assets/pi05_lora_flip_sim_lhs50_v1_15hz_50k/shidong/flip_sim_lhs50_v1_15hz/norm_stats.json`

## 训练入口

将 [ForceBenchData](https://github.com/forcebench/ForceBenchData) 放在本仓库同级的
`ForcebenchData/`，或设置 `FORCEBENCH_DATA_ROOT`。数据转换入口和依赖说明见该仓库的
`docs/FLIP_SIM_LORA.md`。本机 Python 环境为 `.venv/bin/python`；数据及基础权重需按下文脚本的路径准备。
本次配套版本为 [ForceBenchData 1edb364](https://github.com/forcebench/ForceBenchData/commit/1edb36465cf5fed4bd9e608f495d48cbfd30712b)。

完成 LeRobot 转换后，在 openpi 仓库中先准备统计并验证原生 reader：

```bash
source examples/flexiv/peg_in_hole_z_env.sh
export FORCEBENCH_DATA_ROOT="${FORCEBENCH_DATA_ROOT:-${PEG_REPO_ROOT}/../ForcebenchData}"
export PYTHONPATH="${FORCEBENCH_DATA_ROOT}/src:${PYTHONPATH}"
PREPARE_ONLY=1 bash examples/flexiv/train_flip_sim_lhs50_v1_lora.sh
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu "${PEG_PYTHON}" \
  "${FORCEBENCH_DATA_ROOT}/scripts/verify_lora_dataset.py" \
  --config-name pi05_lora_flip_sim_lhs50_v1_15hz_50k
```

验证成功会生成 `meta/TRAINING_VALIDATION.json`，随后启动训练：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash examples/flexiv/train_flip_sim_lhs50_v1_lora.sh
```

脚本检查原始场景编号、完整动作块清单、频率、字段形状和基础权重；缺少本次数据的统计时，先在 CPU
计算 TCP 相对动作统计，然后启动训练。`PREPARE_ONLY=1` 仅检查数据并准备统计；
`RUN_NORM_STATS=1` 强制重算统计。额外参数会传给 `scripts/train.py`。

checkpoint 目录：

`/mnt/work/shidong/results/openpi/pi05_lora_flip_sim_lhs50_v1_15hz_50k/flip_sim_lhs50_v1_15hz_pi05_lora_50k_v1`

本次 tmux 会话：`pi05_flip_lhs50`，GPU 0–3。转换与训练运行记录见
`/mnt/work/shidong/datasets/processed/flip_sim_lhs50_v1_forcebench_v1/`。
