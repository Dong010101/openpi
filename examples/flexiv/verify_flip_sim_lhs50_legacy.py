"""Check the legacy flip export against updated H5, PNGs and the native loader."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from transforms3d.axangles import mat2axangle
from transforms3d.quaternions import quat2mat

from openpi.training import config as config_lib
from openpi.training import data_loader


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--config-name", default="pi05_lora_flip_sim_lhs50_v1_legacy_15hz_50k")
    parser.add_argument("--expected-scenes", type=int, default=50)
    args = parser.parse_args()
    config = config_lib.get_config(args.config_name)
    reference = config_lib.get_config("pi05_lora_flip_sim_lhs50_v1_15hz_50k")
    for key in (
        "model", "weight_loader", "lr_schedule", "optimizer", "ema_decay",
        "num_train_steps", "batch_size", "num_workers", "fsdp_devices", "seed",
        "save_interval", "keep_period",
    ):
        if getattr(config, key) != getattr(reference, key):
            raise ValueError(f"Training recipe changed: {key}")
    data = config.data.create(config.assets_dirs, config.model)
    if data.require_complete_action_chunks:
        raise ValueError("Legacy training must keep native tail repetition")
    root = Path(os.environ["HF_LEROBOT_HOME"]) / data.repo_id
    info = json.loads((root / "meta/info.json").read_text())
    source_ids = json.loads((root / "meta/source_scene_ids.json").read_text())
    episodes = [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines()]
    assert args.expected_scenes > 0
    assert source_ids == list(range(1, args.expected_scenes + 1))
    assert len(episodes) == info["total_episodes"] == args.expected_scenes
    assert info["fps"] == 15
    update = json.loads((args.processed / "update_validation.json").read_text())
    assert update["status"] == "pass" and update["scene_count"] == args.expected_scenes
    dataset = data_loader.create_torch_dataset(data, config.model.action_horizon, config.model)
    model_dataset = data_loader.transform_dataset(dataset, data)
    assert len(dataset) == info["total_frames"]
    normalization_path = config.assets_dirs / data.repo_id / "normalization_manifest.json"
    normalization = json.loads(normalization_path.read_text())
    assert normalization["frames"] == len(dataset) and normalization["action_vectors"] == len(dataset) * 50
    assert normalization["action_chunk_padding"] == "repeat final action within the same episode"

    offset, checked, reports = 0, 0, []
    for episode, source_id in zip(episodes, source_ids, strict=True):
        scene = args.processed / f"scene_{source_id:04d}"
        images = sorted((scene / "cam_scene/color").glob("*.png"))
        wrist = sorted((scene / "cam_wrist/color").glob("*.png"))
        camera_ts = np.array([int(p.stem) for p in images], dtype=np.int64)
        wrist_ts = np.array([int(p.stem) for p in wrist], dtype=np.int64)
        length = episode["length"]
        assert length == len(images) - 1
        index = episode["episode_index"]
        relative = info["data_path"].format(episode_chunk=index // info["chunks_size"], episode_index=index)
        table = pq.read_table(root / relative, columns=["state", "actions"])
        state = np.array(table["state"].to_pylist(), dtype=np.float32)
        actions = np.array(table["actions"].to_pylist(), dtype=np.float32)
        with h5py.File(scene / "lowdim/lowdim_updated.h5", "r") as filled:
            timestamps = filled["timestamp"][:]
            nearest = np.array([np.argmin(np.abs(timestamps - t)) for t in camera_ts])
            pose = filled["tcp_pose_JNheYc"][:][nearest]
            grip_state = filled["ee_state_JNheYc"][:][nearest].reshape(-1)
            grip_command = filled["ee_command_JNheYc"][:][nearest].reshape(-1)
        rotvec = []
        for quat in pose[:, 3:7]:
            axis, angle = mat2axangle(quat2mat(quat))
            rotvec.append(axis * angle)
        tcp = np.concatenate([pose[:, :3], np.asarray(rotvec, dtype=np.float32)], axis=-1)
        expected_state = np.column_stack([tcp[:-1], grip_state[:-1]]).astype(np.float32)
        expected_action = np.column_stack([tcp[1:], grip_command[1:]]).astype(np.float32)
        np.testing.assert_array_equal(state, expected_state)
        np.testing.assert_array_equal(actions, expected_action)
        assert np.isfinite(state).all() and np.isfinite(actions).all()

        for local in sorted({0, length // 2, length - 1}):
            sample = dataset[offset + local]
            chunk_indices = np.minimum(local + np.arange(50), length - 1)
            np.testing.assert_array_equal(sample["state"], state[local])
            np.testing.assert_array_equal(sample["actions"], actions[chunk_indices])
            np.testing.assert_array_equal(sample["actions_is_pad"], local + np.arange(50) >= length)
            assert sample["prompt"] == "flip the yellow block against the cube"
            wrist_index = np.argmin(np.abs(wrist_ts - camera_ts[local]))
            for key, path in (("images.global", images[local]), ("images.left_wrist", wrist[wrist_index])):
                with Image.open(path) as image:
                    expected = np.asarray(image.resize((256, 256))).transpose(2, 0, 1) / 255.0
                np.testing.assert_allclose(np.asarray(sample[key]), expected, atol=1e-7, rtol=0)
            model_sample = model_dataset[offset + local]
            assert model_sample["state"].shape == (32,)
            assert model_sample["actions"].shape == (50, 32)
            assert np.isfinite(model_sample["state"]).all() and np.isfinite(model_sample["actions"]).all()
            checked += 1
        reports.append({
            "scene": scene.name,
            "frames": length,
            "parquet_sha256": file_hash(root / relative),
            "camera_step_ms_min": int(np.diff(camera_ts).min()),
            "camera_step_ms_max": int(np.diff(camera_ts).max()),
            "camera_step_ms_median": float(np.median(np.diff(camera_ts))),
        })
        offset += length
    assert offset == len(dataset)
    report = {
        "passed": True,
        "config": config.name,
        "dataset": str(root),
        "processed": str(args.processed),
        "scenes": reports,
        "frames": offset,
        "episodes": len(episodes),
        "native_chunks_checked": checked,
        "training_recipe_matches_forcebench_run": True,
        "norm_stats_sha256": file_hash(normalization_path.with_name("norm_stats.json")),
        "checks": [
            "all exported numeric rows equal legacy nearest-H5 and next-camera-frame labels",
            f"all {args.expected_scenes} scenes retained as separate episodes",
            "native first/middle/final chunks and terminal padding",
            "RGB pixels match legacy camera selection and PIL resizing",
            "normalized/tokenized/padded model inputs are finite",
        ],
    }
    (root / "meta/LEGACY_VALIDATION.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "scenes"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
