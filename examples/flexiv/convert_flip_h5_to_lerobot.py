"""Convert the 85 valid Flexiv flip scenes to train/val/test LeRobot datasets.

The resulting state is [7 joint positions, 6 TCP wrench values]. The action is
the absolute 7-D joint command; OpenPI converts it to a joint delta in the data
transform and restores absolute commands after inference.
"""

from __future__ import annotations

import dataclasses
import functools
import json
from pathlib import Path
import shutil
from typing import Any

import h5py
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
from PIL import Image
import tqdm
import tyro

VALID_SCENE_RANGE = range(1, 86)
IMAGE_HEIGHT = 225
IMAGE_WIDTH = 400
STATE_NAMES = [
    "joint_1_rad",
    "joint_2_rad",
    "joint_3_rad",
    "joint_4_rad",
    "joint_5_rad",
    "joint_6_rad",
    "joint_7_rad",
    "force_x_n",
    "force_y_n",
    "force_z_n",
    "torque_x_nm",
    "torque_y_nm",
    "torque_z_nm",
]
ACTION_NAMES = [f"joint_{index}_command_rad" for index in range(1, 8)]
REQUIRED_H5_KEYS = (
    "timestamp",
    "joint_position_rad_abhlkr",
    "joint_position_rad_cmd_abhlkr",
    "force_torque_abhlkr",
)


@dataclasses.dataclass(frozen=True)
class SceneRecord:
    name: str
    path: Path
    target_object: str
    initial_pose: tuple[float, float, float, float]
    objects: dict[str, Any]


def _load_scene_records(raw_root: Path) -> list[SceneRecord]:
    records = []
    for scene_index in VALID_SCENE_RANGE:
        scene = raw_root / f"scene_{scene_index:04d}"
        required_paths = [
            scene / "lowdim" / "lowdim_updated.h5",
            scene / "cam_scene" / "color",
            scene / "cam_wrist" / "color",
            scene / "obj" / "objects.json",
        ]
        missing = [str(path) for path in required_paths if not path.exists()]
        if missing:
            raise FileNotFoundError(f"{scene.name} is incomplete; missing {missing}")

        with (scene / "obj" / "objects.json").open(encoding="utf-8") as file:
            objects = json.load(file)
        initial_objects = objects["initial"]["objects"]
        movable = sorted(name for name, value in initial_objects.items() if value.get("mass_kg") is not None)
        target_name = movable[0] if movable else sorted(initial_objects)[0]
        target = initial_objects[target_name]
        position = target["position_xyz_m"]
        records.append(
            SceneRecord(
                name=scene.name,
                path=scene,
                target_object=target_name,
                initial_pose=(float(position[0]), float(position[1]), float(position[2]), float(target["yaw_rad"])),
                objects=objects,
            )
        )
    return records


def _pose_balanced_splits(records: list[SceneRecord], seed: int) -> dict[str, list[SceneRecord]]:
    """Spread validation and test scenes across the initial-pose distribution."""
    poses = np.asarray([record.initial_pose for record in records], dtype=np.float64)
    scale = poses.std(axis=0)
    normalized = (poses - poses.mean(axis=0)) / np.where(scale > 1e-9, scale, 1.0)
    projection = np.random.default_rng(seed).normal(size=normalized.shape[1])
    order = np.argsort(normalized @ projection, kind="stable")
    test_indices = set(order[4::10].tolist())
    val_indices = set(order[9::10].tolist())
    splits = {"train": [], "val": [], "test": []}
    for index, record in enumerate(records):
        split = "test" if index in test_indices else "val" if index in val_indices else "train"
        splits[split].append(record)
    expected = {"train": 68, "val": 8, "test": 9}
    actual = {name: len(items) for name, items in splits.items()}
    if actual != expected:
        raise RuntimeError(f"Unexpected split sizes: {actual}, expected {expected}")
    return splits


def _image_paths(camera_dir: Path) -> tuple[list[Path], np.ndarray]:
    paths = sorted(camera_dir.glob("*.png"), key=lambda path: int(path.stem))
    if len(paths) < 2:
        raise ValueError(f"Need at least two images in {camera_dir}")
    timestamps = np.asarray([int(path.stem) for path in paths], dtype=np.float64)
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError(f"Image timestamps are not strictly increasing in {camera_dir}")
    return paths, timestamps


def _nearest_indices(source: np.ndarray, targets: np.ndarray) -> np.ndarray:
    positions = np.clip(np.searchsorted(source, targets, side="left"), 0, len(source) - 1)
    previous = np.clip(positions - 1, 0, len(source) - 1)
    return np.where(np.abs(source[previous] - targets) <= np.abs(source[positions] - targets), previous, positions)


def _interpolate(source_timestamps: np.ndarray, values: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [np.interp(targets, source_timestamps, values[:, dimension]) for dimension in range(values.shape[1])]
    ).astype(np.float32)


@functools.lru_cache(maxsize=8)
def _read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as source_image:
        rgb_image = source_image.convert("RGB")
        if rgb_image.size != (IMAGE_WIDTH, IMAGE_HEIGHT):
            raise ValueError(f"Unexpected image size {rgb_image.size} in {path}")
        return np.asarray(rgb_image, dtype=np.uint8)


def _load_resampled_episode(record: SceneRecord, fps: int, max_image_offset_ms: float) -> dict[str, Any]:
    scene_paths, scene_timestamps = _image_paths(record.path / "cam_scene" / "color")
    wrist_paths, wrist_timestamps = _image_paths(record.path / "cam_wrist" / "color")
    h5_path = record.path / "lowdim" / "lowdim_updated.h5"
    with h5py.File(h5_path, "r") as handle:
        missing_keys = [key for key in REQUIRED_H5_KEYS if key not in handle]
        if missing_keys:
            raise KeyError(f"Missing H5 fields in {h5_path}: {missing_keys}")
        lengths = {key: len(handle[key]) for key in REQUIRED_H5_KEYS}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"H5 fields have inconsistent lengths in {h5_path}: {lengths}")
        lowdim_timestamps = np.asarray(handle["timestamp"][:], dtype=np.float64)
        joint_position = np.asarray(handle["joint_position_rad_abhlkr"][:], dtype=np.float64)
        joint_command = np.asarray(handle["joint_position_rad_cmd_abhlkr"][:], dtype=np.float64)
        wrench = np.asarray(handle["force_torque_abhlkr"][:], dtype=np.float64)

    arrays = (lowdim_timestamps, joint_position, joint_command, wrench)
    if any(not np.isfinite(array).all() for array in arrays):
        raise ValueError(f"Non-finite low-dimensional data in {h5_path}")
    if np.any(np.diff(lowdim_timestamps) <= 0):
        raise ValueError(f"Low-dimensional timestamps are not strictly increasing in {h5_path}")
    if joint_position.shape[1:] != (7,) or joint_command.shape[1:] != (7,) or wrench.shape[1:] != (6,):
        raise ValueError(
            f"Unexpected shapes in {h5_path}: joint={joint_position.shape}, command={joint_command.shape}, "
            f"wrench={wrench.shape}"
        )

    start_ms = max(lowdim_timestamps[0], scene_timestamps[0], wrist_timestamps[0])
    end_ms = min(lowdim_timestamps[-1], scene_timestamps[-1], wrist_timestamps[-1])
    frame_count = int(np.floor((end_ms - start_ms) * fps / 1000.0)) + 1
    targets = start_ms + np.arange(frame_count, dtype=np.float64) * (1000.0 / fps)
    scene_indices = _nearest_indices(scene_timestamps, targets)
    wrist_indices = _nearest_indices(wrist_timestamps, targets)
    scene_offsets = np.abs(scene_timestamps[scene_indices] - targets)
    wrist_offsets = np.abs(wrist_timestamps[wrist_indices] - targets)
    max_offset = float(max(scene_offsets.max(), wrist_offsets.max()))
    if max_offset > max_image_offset_ms:
        raise ValueError(
            f"{record.name} image alignment offset {max_offset:.1f} ms exceeds {max_image_offset_ms:.1f} ms"
        )

    state = np.concatenate(
        [
            _interpolate(lowdim_timestamps, joint_position, targets),
            _interpolate(lowdim_timestamps, wrench, targets),
        ],
        axis=1,
    ).astype(np.float32)
    actions = _interpolate(lowdim_timestamps, joint_command, targets)
    return {
        "state": state,
        "actions": actions,
        "scene_images": [scene_paths[index] for index in scene_indices],
        "wrist_images": [wrist_paths[index] for index in wrist_indices],
        "stats": {
            "source_lowdim_frames": int(len(lowdim_timestamps)),
            "source_scene_frames": int(len(scene_timestamps)),
            "source_wrist_frames": int(len(wrist_timestamps)),
            "output_frames": int(frame_count),
            "max_image_offset_ms": max_offset,
            "scene_image_duplicates": int(frame_count - len(np.unique(scene_indices))),
            "wrist_image_duplicates": int(frame_count - len(np.unique(wrist_indices))),
            "source_start_unix_ms": int(start_ms),
            "source_end_unix_ms": int(end_ms),
        },
    }


def _features() -> dict[str, dict[str, Any]]:
    return {
        "image": {
            "dtype": "image",
            "shape": (IMAGE_HEIGHT, IMAGE_WIDTH, 3),
            "names": ["height", "width", "channel"],
        },
        "wrist_image": {
            "dtype": "image",
            "shape": (IMAGE_HEIGHT, IMAGE_WIDTH, 3),
            "names": ["height", "width", "channel"],
        },
        "state": {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": STATE_NAMES},
        "actions": {"dtype": "float32", "shape": (len(ACTION_NAMES),), "names": ACTION_NAMES},
    }


def _manifest_entry(record: SceneRecord, split: str, episode_index: int, stats: dict[str, Any]) -> dict[str, Any]:
    return {
        "scene": record.name,
        "split": split,
        "episode_index": episode_index,
        "source_path": str(record.path),
        "target_object": record.target_object,
        "initial_pose_xyz_yaw": list(record.initial_pose),
        "objects": record.objects,
        **stats,
    }


def main(
    raw_root: Path = Path("/data/shidong/data/teleop_flip_raw"),
    lerobot_home: Path = Path("/data/shidong/data/lerobot"),
    repo_prefix: str = "shidong/flexiv_flip_pi05_joint",
    task: str = "flip the yellow block upright against the green block",
    fps: int = 20,
    split_seed: int = 42,
    max_image_offset_ms: float = 65.0,
    image_writer_threads: int = 16,
    *,
    overwrite: bool = False,
    audit_only: bool = False,
) -> None:
    if fps <= 0:
        raise ValueError("fps must be positive")
    records = _load_scene_records(raw_root)
    splits = _pose_balanced_splits(records, split_seed)
    output_roots = {split: lerobot_home / f"{repo_prefix}_{split}" for split in splits}

    summary = {
        "raw_root": str(raw_root),
        "repo_prefix": repo_prefix,
        "fps": fps,
        "split_seed": split_seed,
        "task": task,
        "splits": {split: [record.name for record in items] for split, items in splits.items()},
    }
    print(json.dumps(summary, indent=2))
    if audit_only:
        return

    existing = [path for path in output_roots.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Output datasets already exist: {existing}; pass --overwrite to replace them")
    if overwrite:
        for path in existing:
            shutil.rmtree(path)

    all_entries = []
    for split, split_records in splits.items():
        repo_id = f"{repo_prefix}_{split}"
        dataset = LeRobotDataset.create(
            repo_id=repo_id,
            root=output_roots[split],
            fps=fps,
            robot_type="flexiv_rizon_sim_single_arm",
            features=_features(),
            use_videos=False,
            image_writer_threads=image_writer_threads,
        )
        split_entries = []
        for episode_index, record in enumerate(tqdm.tqdm(split_records, desc=f"Converting {split}")):
            episode = _load_resampled_episode(record, fps, max_image_offset_ms)
            for frame_index in range(len(episode["state"])):
                dataset.add_frame(
                    {
                        "image": _read_rgb(episode["scene_images"][frame_index]),
                        "wrist_image": _read_rgb(episode["wrist_images"][frame_index]),
                        "state": episode["state"][frame_index],
                        "actions": episode["actions"][frame_index],
                    }
                )
            dataset.save_episode(task=task)
            entry = _manifest_entry(record, split, episode_index, episode["stats"])
            split_entries.append(entry)
            all_entries.append(entry)
        dataset.stop_image_writer()
        with (output_roots[split] / "source_manifest.json").open("w", encoding="utf-8") as file:
            json.dump({**summary, "episodes": split_entries}, file, indent=2)

    manifest_path = lerobot_home / f"{repo_prefix}_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump({**summary, "episodes": all_entries}, file, indent=2)
    total_frames = sum(entry["output_frames"] for entry in all_entries)
    print(f"Converted {len(all_entries)} episodes and {total_frames} frames. Manifest: {manifest_path}")


if __name__ == "__main__":
    tyro.cli(main)
