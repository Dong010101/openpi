# Flexiv simulated flip

This example converts `scene_0001` through `scene_0085` into a LeRobot dataset for
fine-tuning `pi05_base`. It uses 7-D measured joint positions plus the 6-D TCP
wrench as state, and the absolute 7-D joint command as the action target.

## Convert and validate

```bash
conda activate pi
cd /home/shidong/code/openpi
python examples/flexiv/convert_flip_h5_to_lerobot.py
LEROBOT_HOME=/data/shidong/data/lerobot \
  python scripts/compute_norm_stats.py --config-name pi05_flexiv_flip_joint
```

The converter creates deterministic, initial-pose-balanced datasets:

- `shidong/flexiv_flip_pi05_joint_train`: 68 episodes
- `shidong/flexiv_flip_pi05_joint_val`: 8 episodes
- `shidong/flexiv_flip_pi05_joint_test`: 9 episodes

Images are aligned on a regular 20 Hz timeline and remain at the native
`400x225` RGB resolution. OpenPI pads the 13-D state and 7-D action to 32
dimensions and resizes images to `224x224` in the model transform. The missing
right wrist image is zero-filled and masked by `FlexivFlipInputs`; it is not
duplicated in the dataset.

## Train

After reviewing the conversion manifest and normalization statistics, training
can be started with:

```bash
LEROBOT_HOME=/data/shidong/data/lerobot \
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  python scripts/train.py pi05_flexiv_flip_joint --exp-name=flip_joint_v1
```

Do not reuse Franka or DROID normalization assets: Flexiv joint zeros differ and
the state contains six additional wrench dimensions.
