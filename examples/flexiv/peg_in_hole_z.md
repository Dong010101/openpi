# peg_in_hole_z：π0.5 LoRA

本次配置名：`pi05_lora_peg_in_hole_z_15hz`。配置定义在
`src/openpi/training/config.py`，使用 JAX 训练入口。

## 数据与转换约定

- 原始数据：`/mnt/work/shidong/datasets/raw/peg_in_hole_z`，187 个场景。
- HDF5 兼容副本与 fill 输出：
  `/mnt/work/shidong/datasets/processed/peg_in_hole_z_hdf5_compat`。
- LeRobot v2.1 数据：
  `/mnt/work/shidong/datasets/lerobot/shidong/peg_in_hole_z_15hz`。
- 已完成输出：187 个 episode、52,028 个 observation，数据集标注 15 Hz，约 6.3 GiB。
- 全局相机 `cam_353122061284`；腕部相机 `cam_350122064621`；机器人 `062105`。
- 复用经过核对的 shirun `fill_data.py`：1 ms 时间轴，位置线性插值，
  四元数 SLERP，标量/力/速度线性插值，按最近 pedal 值保留 `pedal_0 == 0`。
  fill 后共 3,511,541 行；原始文件保留。
- 以实际全局相机帧为 observation，选择最近腕部图像和最近 fill 状态；
  保留相机原有帧次序，不额外补图。图像缩放到 256×256 后存入 Parquet。
  LeRobot 时间戳按 15 Hz 帧序号生成，与 shirun 转换方式一致。
- `state[7]`：当前 TCP xyz、旋转向量、`ee_state`。
- Parquet 中的 `actions[7]`：下一相机帧的绝对 TCP xyz、旋转向量、`ee_command`。
  每个场景的最后一张全局图像只用于生成最后一个动作标签。
- 训练时把位置变为世界坐标系差值，旋转变为 `R_action @ R_state.T` 的旋转向量，
  夹爪仍为绝对命令。动作窗口 50 帧，episode 末尾重复最后一个动作，绝不跨场景。
- 使用两路 RGB；第三路空图像设置 mask=false。模型输入缩放至 224×224，
  state/actions 补齐到 32 维。任务提示从 LeRobot task 读取：
  `pick the peg to the hole and insert it fully`。

`meta/source_scene_ids.json` 保存 LeRobot episode 到原始 scene ID 的映射；
只有全部场景转换成功才写入该文件。
全量 52,028 行的 state、下一帧 action、索引与时间戳已逐条核对通过；
跨 5 个场景抽检了 30 张双相机图像，均与对应源图缩放后的像素完全一致。

## 超参数

| 参数 | 值 |
| --- | --- |
| 基座 | `pi05_base` |
| PaliGemma LoRA | `gemma_2b_lora`，rank=16，alpha=16 |
| 动作专家 LoRA | `gemma_300m_lora`，rank=32，alpha=32 |
| 动作窗口 | 50 |
| Batch / steps | 16 / 50,000 |
| 学习率 | warmup 1,000；峰值 2.5e-5；余弦衰减至第 30,000 步的 2.5e-6，此后保持 |
| 优化器 | AdamW，β=(0.9, 0.95)，eps=1e-8，weight decay=1e-10，梯度裁剪=1 |
| EMA | 关闭，遵循仓库 LoRA 训练配置 |
| 归一化 | 本次数据的 q01/q99，使用真实 50 帧 TCP delta 动作窗口统计 |
| FSDP / workers | 1 / 4 |
| 保存间隔 / seed | 10,000 / 42 |
| Checkpoint 保留 | `max_to_keep=1`、`keep_period=None`，仅保留最新成功保存的一份 |

采用 `Pi0Config.get_freeze_filter()` 的标准 LoRA 冻结策略；LLM/动作专家中的基础参数冻结，
LoRA 参数可训练，其余模块沿用仓库策略。
形状检查统计：总参数 3,403,421,456，可训练参数 466,957,072，
其中新增 LoRA 参数 49,987,584；可训练参数也包括视觉编码器和动作映射。

参考此前 ForceVLA 的运行记录和本次 16-worker 启动耗时，将读取进程设为 4。
`fsdp_devices=1` 在默认 4 张 GPU 上仍使用 4 路数据并行，每张卡复制完整参数和优化器状态；
它表示不切分参数，并不表示只用一张卡。正式训练启动后，前百步吞吐约为 1.8 step/s；
GPU 显存采用 90% 预分配，因此 `nvidia-smi` 的占用不能作为实际峰值用量。

每完成 10,000 步保存一次，在 10,000、20,000、30,000、40,000、50,000 步触发保存。
`keep_period` 只控制哪些已有 checkpoint 被永久保留，不会触发保存。
本次将其关闭；新 checkpoint 成功提交后清理旧版本，训练结束最终保留 `50000/`。

本地基座入口为
`/mnt/work/shidong/models/openpi/openpi-assets/checkpoints/pi05_base`，
它链接到 shirun 的已有只读权重。本次不会复制或修改这些权重。

## 归一化与验证

仓库 `.venv` 复用 `/mnt/work/shidong/envs/forcevla` 的 Python 3.11 环境。
环境脚本设置本地数据和 tokenizer 路径，并加载该环境提供的 libstdc++。

```bash
cd /home/shidong/code/openpi
source examples/flexiv/peg_in_hole_z_env.sh
JAX_PLATFORMS=cpu "$PEG_PYTHON" examples/flexiv/compute_peg_norm_stats.py
```

统计脚本只读取数值列，不解码 RGB；使用与训练一致的 TCP delta 变换和
OpenPI `RunningStats`，覆盖全部 observation 及其 50 帧动作窗口。
数值使用 float64 累计；均值、标准差及 5,000 桶估计的 q01/q99 写入：

`assets/pi05_lora_peg_in_hole_z_15hz/shidong/peg_in_hole_z_15hz/norm_stats.json`

同目录的 `normalization_manifest.json` 记录数据量和统计约定。
转换、逐场景数值检查和训练数据读取检查的日志/报告位于：

`/mnt/work/shidong/repos/diagnostics/peg_in_hole_z_20261024`

当前配置已通过 4 张 GPU、FSDP=1、batch=16、workers=4 的原生 OpenPI 读取检查，
mesh 为 `batch=4, fsdp=1`：state `[16,32]`、
actions `[16,50,32]`、图像 `[16,224,224,3]`、prompt `[16,200]`，数值均有限。
还检查了全部 187 个场景的窗口边界，以及跨场景抽样的 15 个原生动作窗口和输出逆变换。
初始 workers=16 的报告另存为 `training_data_validation_workers16.json`。
实际 Orbax 保存/清理/恢复测试已通过；报告为 `checkpoint_policy_validation.json`。
汇总报告为 diagnostics 目录的 `TRAINING_READY.md`。

## 启动训练

```bash
cd /home/shidong/code/openpi
bash examples/flexiv/train_peg_in_hole_z_lora.sh
```

默认使用 GPU 0、1、2、3，W&B 为 offline 模式。可通过环境变量覆盖 GPU 列表。
当前使用 4 个数据 worker；此前本机通过 `spawn` 启动 16 个数据 worker 花费了数分钟。
脚本接受原训练入口的参数，例如 `--exp-name=my_run` 或 `--resume`。
训练输出目录默认：

`/mnt/work/shidong/results/openpi/pi05_lora_peg_in_hole_z_15hz/peg_in_hole_z_15hz_pi05_lora_v1`

2026-10-24 已通过 tmux 启动正式训练，会话名为 `pi05_peg_lora`。
已确认超过 100 步，Step 100 的 loss=0.0614、grad_norm=0.3007，4 张 GPU 均持续计算。
训练终端及持久日志：

```bash
tmux attach -t pi05_peg_lora
tail -f /mnt/work/shidong/results/openpi/logs/pi05_peg_lora_20261024_113206/train.log
```

在 tmux 内按 `Ctrl-b`、再按 `d` 可退出查看并保持训练运行。
本次启动脚本、参数快照和进程退出码（结束后生成）也保存在上述日志目录。
W&B run ID 为 `t59cxbi9`，当前为 offline 模式。
启动验证记录为 diagnostics 目录的 `training_launch_validation.json`。

## 重新转换的命令

以下命令要求输出目录尚不存在；默认拒绝覆盖已有数据。
兼容副本、fill 和早期审计脚本保存在上述 diagnostics 目录。

```bash
source examples/flexiv/peg_in_hole_z_env.sh
"$PEG_PYTHON" examples/flexiv/convert_peg_in_hole_z_to_lerobot.py \
  --data-dir /mnt/work/shidong/datasets/processed/peg_in_hole_z_hdf5_compat \
  --repo-name shidong/peg_in_hole_z_15hz \
  --task-desc 'pick the peg to the hole and insert it fully'
```
