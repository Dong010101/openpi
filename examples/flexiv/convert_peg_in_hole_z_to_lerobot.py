"""Convert peg_in_hole_z using shirun's two-camera TCP/gripper recipe.

Adapted from shirun/openpi/data_process/convertion/1arm_2cam_gripper.py.
This preserves nearest-time alignment and next-frame absolute pose actions.

The source directory may contain ``scene_*`` directly or below ``train/``.
Original scene IDs are stored in ``meta/source_scene_ids.json`` so downstream
feature extraction can map contiguous LeRobot episode IDs back to selected,
possibly non-contiguous source scenes.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil

import h5py
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
from PIL import Image
from tqdm import tqdm
from transforms3d.axangles import mat2axangle
from transforms3d.quaternions import quat2mat
import tyro

CAM_IDS = {
    "global": "cam_353122061284",
    "left_wrist": "cam_350122064621",
}
ROBOT_ID = "062105"


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    axis, angle = mat2axangle(quat2mat(quat))
    return np.asarray(axis * angle, dtype=np.float32)


def closest_indices(array: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return np.asarray([np.argmin(np.abs(array - target)) for target in targets])


def scene_root(data_dir: Path) -> Path:
    train_dir = data_dir / "train"
    return train_dir if train_dir.is_dir() else data_dir


def load_image_pair(paths: tuple[Path, Path]) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(paths[0]) as image:
        global_image = np.asarray(image.resize((256, 256)))
    with Image.open(paths[1]) as image:
        wrist_image = np.asarray(image.resize((256, 256)))
    return global_image, wrist_image


def main(
    data_dir: Path,
    repo_name: str,
    task_desc: str,
    *,
    push_to_hub: bool = False,
    overwrite: bool = False,
    global_cam_id: str = CAM_IDS["global"],
    left_wrist_cam_id: str = CAM_IDS["left_wrist"],
    robot_id: str = ROBOT_ID,
):
    scenes = sorted(scene_root(data_dir).glob("scene_*"))
    if not scenes:
        raise FileNotFoundError(f"No scene_* directories found in {data_dir}")
    cam_ids = {
        "global": global_cam_id,
        "left_wrist": left_wrist_cam_id,
    }
    output_path = HF_LEROBOT_HOME / repo_name
    if output_path.exists():
        if not overwrite:
            raise FileExistsError(f"{output_path} already exists; pass --overwrite to replace it")
        shutil.rmtree(output_path)

    dataset = LeRobotDataset.create(
        repo_id=repo_name,
        fps=15,
        robot_type="flexiv_single_arm",
        features={
            "images.global": {
                "dtype": "image",
                "shape": (256, 256, 3),
                "names": ["height", "width", "channel"],
            },
            "images.left_wrist": {
                "dtype": "image",
                "shape": (256, 256, 3),
                "names": ["height", "width", "channel"],
            },
            "state": {"dtype": "float32", "shape": (7,), "names": ["state"]},
            "actions": {
                "dtype": "float32",
                "shape": (7,),
                "names": ["actions"],
            },
        },
        image_writer_threads=8,
        image_writer_processes=0,
    )

    processed_scene_ids = []
    for demo_dir in tqdm(scenes, desc="Processing demonstrations"):
        global_color = demo_dir / cam_ids["global"] / "color"
        wrist_color = demo_dir / cam_ids["left_wrist"] / "color"
        lowdim_path = demo_dir / "lowdim" / "lowdim_updated.h5"
        if not global_color.is_dir() or not wrist_color.is_dir():
            raise FileNotFoundError(f"Missing camera data in {demo_dir}")
        if not lowdim_path.is_file():
            raise FileNotFoundError(lowdim_path)

        global_ts = np.asarray(
            sorted(int(Path(name).stem) for name in os.listdir(global_color) if name.endswith(".png"))
        )
        wrist_ts = np.asarray(sorted(int(Path(name).stem) for name in os.listdir(wrist_color) if name.endswith(".png")))
        if len(global_ts) < 2 or len(wrist_ts) == 0:
            raise ValueError(f"Insufficient camera frames in {demo_dir}")

        with h5py.File(lowdim_path, "r") as lowdim:
            required = [
                "timestamp",
                f"tcp_pose_{robot_id}",
                f"ee_state_{robot_id}",
                f"ee_command_{robot_id}",
            ]
            missing = [key for key in required if key not in lowdim]
            if missing:
                raise KeyError(f"{lowdim_path} missing {missing}")

            lowdim_ts = lowdim["timestamp"][:]
            indices = closest_indices(lowdim_ts, global_ts)
            tcp = lowdim[f"tcp_pose_{robot_id}"][indices]
            ee_state = lowdim[f"ee_state_{robot_id}"][indices].reshape(-1)
            ee_command = lowdim[f"ee_command_{robot_id}"][indices].reshape(-1)

        poses = np.concatenate(
            [
                tcp[:, :3].astype(np.float32),
                np.stack([quat2axisangle(quat) for quat in tcp[:, 3:7]]),
            ],
            axis=-1,
        )

        wrist_indices = closest_indices(wrist_ts, global_ts[:-1])

        image_paths = (
            (
                global_color / f"{int(global_ts[index])}.png",
                wrist_color / f"{int(wrist_ts[wrist_indices[index]])}.png",
            )
            for index in range(len(global_ts) - 1)
        )

        # Prefetch RGB pairs in order; interpolation, frame selection and pixels
        # match shirun's original converter. This only parallelizes PNG reads.
        with ThreadPoolExecutor(max_workers=8) as readers:
            image_pairs = list(readers.map(load_image_pair, image_paths))
        for index, (global_image, wrist_image) in enumerate(image_pairs):
            dataset.add_frame(
                {
                    "images.global": global_image,
                    "images.left_wrist": wrist_image,
                    "state": np.concatenate([poses[index], [ee_state[index]]]).astype(np.float32),
                    "actions": np.concatenate([poses[index + 1], [ee_command[index + 1]]]).astype(np.float32),
                    "task": task_desc,
                }
            )

        dataset.save_episode()
        processed_scene_ids.append(int(demo_dir.name.split("_")[-1]))

    dataset.stop_image_writer()
    mapping_path = output_path / "meta" / "source_scene_ids.json"
    mapping_path.write_text(json.dumps(processed_scene_ids, indent=2) + "\n")
    print(f"Converted {len(processed_scene_ids)} scenes to {output_path}")
    print(f"Source scene mapping: {mapping_path}")

    if push_to_hub:
        dataset.push_to_hub(
            tags=["realworld", "flexiv", "single_arm"],
            private=False,
            push_videos=True,
            license="apache-2.0",
        )


if __name__ == "__main__":
    tyro.cli(main)
