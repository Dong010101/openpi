"""Compute TCP/gripper statistics without decoding the two RGB columns.

Uses the same per-episode future action chunks, terminal-frame repetition,
TCP delta transform and RunningStats implementation as the training loader.
Every observation contributes once, including the final partial batch.
"""

import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm
import tyro

from openpi.policies.flexiv_peg_policy import TCPPoseActions
from openpi.shared import normalize
from openpi.training import config as config_lib


def main(config_name: str = "pi05_lora_peg_in_hole_z_15hz"):
    config = config_lib.get_config(config_name)
    if not isinstance(config.data, config_lib.LeRobotFlexivPegDataConfig):
        raise ValueError("This script requires LeRobotFlexivPegDataConfig")
    repo_id = config.data.repo_id
    if repo_id is None:
        raise ValueError("Missing dataset repo_id")
    dataset_home = os.environ.get("HF_LEROBOT_HOME", os.environ.get("LEROBOT_HOME"))
    if dataset_home is None:
        raise ValueError("Set HF_LEROBOT_HOME to the local LeRobot dataset directory")
    root = Path(dataset_home) / repo_id
    info = json.loads((root / "meta/info.json").read_text())
    source_ids = json.loads((root / "meta/source_scene_ids.json").read_text())
    episodes = [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines()]
    if len(episodes) != info["total_episodes"] or len(source_ids) != len(episodes):
        raise ValueError("Conversion is incomplete: episode counts disagree")

    stats = {key: normalize.RunningStats() for key in ("state", "actions")}
    delta_transform = TCPPoseActions()
    horizon = config.model.action_horizon
    total_frames = 0
    for episode in tqdm(episodes, desc="TCP/gripper normalization"):
        index = episode["episode_index"]
        path = root / info["data_path"].format(episode_chunk=index // info["chunks_size"], episode_index=index)
        table = pq.read_table(path, columns=["state", "actions"])
        state = np.asarray(table["state"].to_pylist(), dtype=np.float32)
        actions = np.asarray(table["actions"].to_pylist(), dtype=np.float32)
        length = episode["length"]
        if state.shape != (length, 7) or actions.shape != (length, 7):
            raise ValueError(f"Invalid numeric columns in {path}")
        indices = np.minimum(np.arange(length)[:, None] + np.arange(horizon), length - 1)
        transformed = delta_transform({"state": state, "actions": actions[indices]})
        for key, running in stats.items():
            values = transformed[key]
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite {key} in {path}")
            running.update(values.astype(np.float64))
        total_frames += length
    if total_frames != info["total_frames"]:
        raise ValueError("Conversion is incomplete: frame counts disagree")

    output = config.assets_dirs / repo_id
    normalize.save(output, {key: running.get_statistics() for key, running in stats.items()})
    manifest = {
        "config": config_name,
        "dataset": str(root),
        "episodes": len(episodes),
        "frames": total_frames,
        "action_horizon": horizon,
        "action_vectors": total_frames * horizon,
        "action_chunk_padding": "repeat final action within the same episode",
        "position_delta": "action_xyz - current_state_xyz (world frame)",
        "rotation_delta": "R_action @ R_state.T, principal rotation vector",
        "gripper": "absolute command, no delta transform",
        "normalization": "OpenPI RunningStats, float64 accumulation, 5000-bin q01/q99",
    }
    (output / "normalization_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    print(f"Saved {output / 'norm_stats.json'}")


if __name__ == "__main__":
    tyro.cli(main)
