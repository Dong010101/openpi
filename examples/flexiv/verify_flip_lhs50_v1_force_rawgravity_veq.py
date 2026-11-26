"""Verify the flip_sim_v2_veq_15hz LeRobot export, norm_stats, and train/inference parity."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from openpi import transforms as _transforms
from openpi.training import config as config_lib
from openpi.training import data_loader


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", default="pi05_lora_flip_sim_lhs50_v1_force_rawgravity_veq_15hz_50k")
    parser.add_argument("--expected-scenes", type=int, default=50)
    args = parser.parse_args()

    config = config_lib.get_config(args.config_name)
    data = config.data.create(config.assets_dirs, config.model)
    assert not data.require_complete_action_chunks

    root = Path(os.environ["HF_LEROBOT_HOME"]) / data.repo_id
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    source_ids = json.loads((root / "meta/source_scene_ids.json").read_text(encoding="utf-8"))
    episodes = [
        json.loads(line)
        for line in (root / "meta/episodes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    veq_manifest = json.loads((root / "meta/VEQ_CONVERSION_MANIFEST.json").read_text(encoding="utf-8"))

    assert source_ids == list(range(1, args.expected_scenes + 1))
    assert len(episodes) == info["total_episodes"] == args.expected_scenes
    assert info["fps"] == 15

    norm_dir = config.assets_dirs / data.repo_id
    norm_stats_path = norm_dir / "norm_stats.json"
    norm_manifest = json.loads((norm_dir / "normalization_manifest.json").read_text(encoding="utf-8"))
    assert norm_manifest["frames"] == info["total_frames"]
    assert norm_manifest["action_vectors"] == info["total_frames"] * config.model.action_horizon

    dataset = data_loader.create_torch_dataset(data, config.model.action_horizon, config.model)
    model_dataset = data_loader.transform_dataset(dataset, data)
    assert len(dataset) == info["total_frames"]

    max_first_step_dy_mm = -1e9
    offset = 0
    checked_chunks = 0
    for ep in episodes:
        ep_idx = ep["episode_index"]
        length = ep["length"]
        rel = info["data_path"].format(episode_chunk=ep_idx // info["chunks_size"], episode_index=ep_idx)
        table = pq.read_table(root / rel, columns=["state", "actions"])
        state = np.asarray(table["state"].to_pylist(), dtype=np.float32)
        actions = np.asarray(table["actions"].to_pylist(), dtype=np.float32)
        assert state.shape == (length, 7) and actions.shape == (length, 7)
        assert np.isfinite(state).all() and np.isfinite(actions).all()
        assert np.all(state[:, 6] == 0.0)
        assert np.all(actions[:, 6] == 0.0)
        max_first_step_dy_mm = max(max_first_step_dy_mm, float(np.max((actions[:, 1] - state[:, 1]) * 1000.0)))

        for local in sorted({0, length // 2, length - 1}):
            model_sample = model_dataset[offset + local]
            assert model_sample["state"].shape == (32,)
            assert model_sample["actions"].shape == (50, 32)
            assert np.isfinite(model_sample["state"]).all() and np.isfinite(model_sample["actions"]).all()
            checked_chunks += 1
        offset += length
    assert offset == len(dataset)
    assert max_first_step_dy_mm > 4.0, f"Virtual preload too small: {max_first_step_dy_mm:.2f} mm"

    # Train/inference gripper deadband parity check (3.8e-6 m live jitter == 0.0)
    sample0 = dataset[0]
    raw_zero = {
        "observation/global": (np.asarray(sample0["images.global"]).transpose(1, 2, 0) * 255).astype(np.uint8),
        "observation/left_wrist": (np.asarray(sample0["images.left_wrist"]).transpose(1, 2, 0) * 255).astype(np.uint8),
        "observation/state": np.asarray(sample0["state"], dtype=np.float32).copy(),
        "prompt": str(sample0["prompt"]),
    }
    raw_jitter = {**raw_zero, "observation/state": raw_zero["observation/state"].copy()}
    raw_zero["observation/state"][6] = 0.0
    raw_jitter["observation/state"][6] = 3.8e-6

    pipeline = _transforms.compose([*data.data_transforms.inputs, *data.model_transforms.inputs])
    out_zero = pipeline(raw_zero)
    out_jitter = pipeline(raw_jitter)
    np.testing.assert_array_equal(out_zero["state"], out_jitter["state"])
    np.testing.assert_array_equal(out_zero["tokenized_prompt"], out_jitter["tokenized_prompt"])

    report = {
        "passed": True,
        "config": config.name,
        "repo_id": data.repo_id,
        "episodes": len(episodes),
        "frames": offset,
        "chunks_checked": checked_chunks,
        "max_first_step_dy_mm": max_first_step_dy_mm,
        "veq_manifest_offset_y_max_mm": veq_manifest["overall_veq_offset_y_max_mm"],
        "gripper_deadband_parity_3p8um_equals_zero": True,
        "norm_stats_sha256": file_hash(norm_stats_path),
    }
    out_path = root / "meta/VEQ_VALIDATION.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
