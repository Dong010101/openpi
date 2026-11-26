"""Convert flip_sim_v2 demonstrations to a LeRobot v2.1 15 Hz dataset with:
1. Virtual equilibrium position action target:
       p_eq(t) = p_meas(t) - clip_norm(R_world_tcp(t) @ F_tcp(t) / K, max_veq_offset_m)
   Empirically verified on scene_0015 (2026-11-25): restores 12-14s open-loop replay
   contact force from 3.45 N back to 17.96 N (matching native teleop 15.6-18.7 N).
2. Fixed closed-gripper state/action semantics:
       values with |width| < gripper_closed_deadband_m (default 0.002 m) are snapped to 0.0
   so 0.1-4.3 um closed-gripper jitter no longer fills all 256 Pi0.5 quantile bins.
3. True uniform 15 Hz physical-time grid (dt = 1/15 s = 66.6667 ms):
       state[i]  = interpolated at t_i
       action[i] = virtual equilibrium pose evaluated at t_i + 1/15 s
   so LeRobot's 50-step chunk actions[i + k] corresponds to exact physical time t_i + (k+1)/15 s.

Works directly on EITHER raw scenes (lowdim/lowdim.h5) OR processed scenes (lowdim/lowdim_updated.h5).
Pass --dry-run to validate all math & statistics without requiring lerobot or writing parquet files.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
from typing import Literal

import h5py
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):  # type: ignore[misc]
        return iterable


def scene_root(data_dir: Path) -> Path:
    train_dir = data_dir / "train"
    return train_dir if train_dir.is_dir() else data_dir


def resolve_lowdim_path(demo_dir: Path, prefer_updated: bool = True) -> Path:
    updated = demo_dir / "lowdim" / "lowdim_updated.h5"
    raw = demo_dir / "lowdim" / "lowdim.h5"
    if prefer_updated and updated.is_file():
        return updated
    if raw.is_file():
        return raw
    if updated.is_file():
        return updated
    raise FileNotFoundError(f"Neither lowdim_updated.h5 nor lowdim.h5 found in {demo_dir / 'lowdim'}")


def canonical_rotvec(rot: Rotation) -> np.ndarray:
    """Principal rotation vector with angle in [0, pi], matching OpenPI / ForceBenchWeb."""
    return np.asarray(rot.as_rotvec(), dtype=np.float32)


def trim_stationary_bounds(
    t_ms: np.ndarray,
    pos: np.ndarray,
    rots: Rotation,
    *,
    pos_thresh_m: float = 0.001,
    rot_thresh_rad: float = 0.05,
) -> tuple[float, float]:
    """Match legacy remove-begin / remove-end stationary trimming thresholds (1 mm / 0.05 rad)."""
    p0, r0 = pos[0], rots[0]
    dp_start = np.linalg.norm(pos - p0, axis=1)
    dr_start = (rots * r0.inv()).magnitude()
    moved_start = np.flatnonzero((dp_start > pos_thresh_m) | (dr_start > rot_thresh_rad))
    start_idx = int(moved_start[0]) if len(moved_start) > 0 else 0

    p1, r1 = pos[-1], rots[-1]
    dp_end = np.linalg.norm(pos - p1, axis=1)
    dr_end = (rots * r1.inv()).magnitude()
    moved_end = np.flatnonzero((dp_end > pos_thresh_m) | (dr_end > rot_thresh_rad))
    end_idx = int(moved_end[-1]) if len(moved_end) > 0 else len(t_ms) - 1

    if end_idx <= start_idx:
        return float(t_ms[0]), float(t_ms[-1])
    return float(t_ms[start_idx]), float(t_ms[end_idx])


def align_image_indices(
    cam_ts: np.ndarray,
    grid_ts: np.ndarray,
    mode: Literal["nearest", "causal"] = "nearest",
    *,
    capture_monotonic_ns: np.ndarray | None = None,
    image_ready_monotonic_ns: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map each uniform grid timestamp to a camera frame index and return (indices, signed_skew_ms)."""
    if mode == "nearest":
        right = np.searchsorted(cam_ts, grid_ts, side="left")
        right_clipped = np.clip(right, 0, len(cam_ts) - 1)
        left_clipped = np.clip(right - 1, 0, len(cam_ts) - 1)
        use_left = np.abs(cam_ts[left_clipped] - grid_ts) <= np.abs(cam_ts[right_clipped] - grid_ts)
        idx = np.where(use_left, left_clipped, right_clipped)
    elif mode == "causal":
        if capture_monotonic_ns is not None and image_ready_monotonic_ns is not None:
            # The lowdim/grid clock is wall time in milliseconds, while frame
            # readiness is recorded on the process monotonic clock. Convert the
            # requested physical timestamp onto that clock before enforcing the
            # causal (image-ready <= observation-time) constraint.
            target_ready_ns = np.interp(
                grid_ts.astype(np.float64),
                cam_ts.astype(np.float64),
                capture_monotonic_ns.astype(np.float64),
            )
            idx = np.clip(
                np.searchsorted(image_ready_monotonic_ns, target_ready_ns, side="right") - 1,
                0,
                len(cam_ts) - 1,
            )
        else:
            idx = np.clip(np.searchsorted(cam_ts, grid_ts, side="right") - 1, 0, len(cam_ts) - 1)
    else:
        raise ValueError(f"Unsupported image alignment mode: {mode}")
    skew_ms = cam_ts[idx].astype(np.float64) - grid_ts.astype(np.float64)
    return idx, skew_ms


def load_frame_timing(camera_dir: Path, camera_ts: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Load capture/ready monotonic timestamps from frames.jsonl when available."""
    metadata_path = camera_dir / "frames.jsonl"
    if not metadata_path.is_file():
        return None
    rows = [json.loads(line) for line in metadata_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_timestamp = {int(row["timestamp_ms"]): row for row in rows if "timestamp_ms" in row}
    if any(int(ts) not in by_timestamp for ts in camera_ts):
        return None
    selected = [by_timestamp[int(ts)] for ts in camera_ts]
    capture_ns = np.asarray(
        [
            row.get("capture_monotonic_s", row.get("source_monotonic_ns", 0) / 1e9) * 1e9
            for row in selected
        ],
        dtype=np.float64,
    )
    ready_ns = np.asarray([row["image_ready_monotonic_ns"] for row in selected], dtype=np.float64)
    if not (np.isfinite(capture_ns).all() and np.isfinite(ready_ns).all()):
        return None
    return capture_ns, ready_ns


def load_image_pair(paths: tuple[Path, Path]) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(paths[0]) as image:
        global_image = np.asarray(
            image.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC),
            dtype=np.uint8,
        )
    with Image.open(paths[1]) as image:
        wrist_image = np.asarray(
            image.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC),
            dtype=np.uint8,
        )
    return global_image, wrist_image


def build_scene_arrays(
    demo_dir: Path,
    *,
    global_cam_id: str,
    left_wrist_cam_id: str,
    robot_id: str,
    fps: float,
    stiffness_n_m: float,
    wrench_sign: float,
    max_veq_offset_m: float,
    gripper_closed_deadband_m: float,
    trim_stationary: bool,
    trim_pos_m: float,
    trim_rot_rad: float,
    prefer_updated_h5: bool,
    image_align: Literal["nearest", "causal"],
) -> dict:
    global_color = demo_dir / global_cam_id / "color"
    wrist_color = demo_dir / left_wrist_cam_id / "color"
    if not global_color.is_dir() or not wrist_color.is_dir():
        raise FileNotFoundError(f"Missing camera directories in {demo_dir}")

    global_ts = np.asarray(
        sorted(int(Path(name).stem) for name in os.listdir(global_color) if name.endswith(".png")),
        dtype=np.int64,
    )
    wrist_ts = np.asarray(
        sorted(int(Path(name).stem) for name in os.listdir(wrist_color) if name.endswith(".png")),
        dtype=np.int64,
    )
    if len(global_ts) < 2 or len(wrist_ts) == 0:
        raise ValueError(f"Insufficient camera frames in {demo_dir}")

    global_timing = load_frame_timing(global_color.parent, global_ts)
    wrist_timing = load_frame_timing(wrist_color.parent, wrist_ts)

    lowdim_path = resolve_lowdim_path(demo_dir, prefer_updated=prefer_updated_h5)
    with h5py.File(lowdim_path, "r") as lowdim:
        required = [
            "timestamp",
            f"tcp_pose_{robot_id}",
            f"force_torque_{robot_id}",
            f"ee_state_{robot_id}",
            f"ee_command_{robot_id}",
        ]
        missing = [k for k in required if k not in lowdim]
        if missing:
            raise KeyError(f"{lowdim_path} missing required datasets: {missing}")

        ts_raw = lowdim["timestamp"][:].astype(np.float64)
        tcp_raw = lowdim[f"tcp_pose_{robot_id}"][:].astype(np.float64)
        wrench_raw = lowdim[f"force_torque_{robot_id}"][:].astype(np.float64)
        ee_state_raw = lowdim[f"ee_state_{robot_id}"][:].reshape(-1).astype(np.float64)
        ee_cmd_raw = lowdim[f"ee_command_{robot_id}"][:].reshape(-1).astype(np.float64)
        pedal_raw = lowdim["pedal_0"][:].reshape(-1) if "pedal_0" in lowdim else None

    if pedal_raw is not None:
        keep = pedal_raw == 0
        if not np.any(keep):
            raise ValueError(f"No pedal_0 == 0 rows in {lowdim_path}")
        ts_raw = ts_raw[keep]
        tcp_raw = tcp_raw[keep]
        wrench_raw = wrench_raw[keep]
        ee_state_raw = ee_state_raw[keep]
        ee_cmd_raw = ee_cmd_raw[keep]

    ts_u, uniq_idx = np.unique(ts_raw, return_index=True)
    tcp_u = tcp_raw[uniq_idx]
    wrench_u = wrench_raw[uniq_idx]
    ee_state_u = ee_state_raw[uniq_idx]
    ee_cmd_u = ee_cmd_raw[uniq_idx]

    if not (
        np.isfinite(ts_u).all()
        and np.isfinite(tcp_u).all()
        and np.isfinite(wrench_u).all()
        and np.isfinite(ee_state_u).all()
        and np.isfinite(ee_cmd_u).all()
    ):
        raise ValueError(f"Non-finite lowdim values found in {lowdim_path}")

    # RDK tcp_pose quaternion order is [qw, qx, qy, qz] -> scipy [qx, qy, qz, qw]
    quats_xyzw = tcp_u[:, [4, 5, 6, 3]]
    q_norms = np.linalg.norm(quats_xyzw, axis=1)
    if np.max(np.abs(q_norms - 1.0)) > 1e-2:
        raise ValueError(f"Invalid quaternion norm in {lowdim_path}: max err {np.max(np.abs(q_norms - 1.0))}")
    quats_xyzw = quats_xyzw / q_norms[:, None]
    rots_u = Rotation.from_quat(quats_xyzw)
    slerp = Slerp(ts_u, rots_u)

    t_low = max(float(ts_u[0]), float(global_ts[0]))
    t_high = min(float(ts_u[-1]), float(global_ts[-1]))
    if trim_stationary:
        in_win = (ts_u >= t_low) & (ts_u <= t_high)
        trim_lo, trim_hi = trim_stationary_bounds(
            ts_u[in_win],
            tcp_u[in_win, :3],
            rots_u[in_win],
            pos_thresh_m=trim_pos_m,
            rot_thresh_rad=trim_rot_rad,
        )
        t_low = max(t_low, trim_lo)
        t_high = min(t_high, trim_hi)

    dt_ms = 1000.0 / float(fps)
    n_points = int(np.floor((t_high - t_low) / dt_ms)) + 1
    if n_points < 2:
        raise ValueError(f"Episode window too short in {demo_dir}: [{t_low}, {t_high}] ms")

    grid_ts = t_low + np.arange(n_points, dtype=np.float64) * dt_ms
    grid_ts[-1] = min(grid_ts[-1], float(ts_u[-1]))

    pos_grid = np.column_stack([np.interp(grid_ts, ts_u, tcp_u[:, i]) for i in range(3)])
    rot_grid = slerp(grid_ts)
    rotvec_grid = canonical_rotvec(rot_grid)
    wrench_grid = np.column_stack([np.interp(grid_ts, ts_u, wrench_u[:, i]) for i in range(3)])
    ee_state_grid = np.interp(grid_ts, ts_u, ee_state_u)
    ee_cmd_grid = np.interp(grid_ts, ts_u, ee_cmd_u)

    if gripper_closed_deadband_m > 0.0:
        ee_state_grid = np.where(np.abs(ee_state_grid) < gripper_closed_deadband_m, 0.0, ee_state_grid)
        ee_cmd_grid = np.where(np.abs(ee_cmd_grid) < gripper_closed_deadband_m, 0.0, ee_cmd_grid)

    f_world_grid = rot_grid.apply(wrench_grid)
    offset_raw_m = (wrench_sign / float(stiffness_n_m)) * f_world_grid
    offset_norm_m = np.linalg.norm(offset_raw_m, axis=1)
    if max_veq_offset_m > 0.0:
        scale = np.minimum(1.0, max_veq_offset_m / np.maximum(offset_norm_m, 1e-12))
        offset_m = offset_raw_m * scale[:, None]
        clamped_count = int(np.sum(offset_norm_m > max_veq_offset_m))
    else:
        offset_m = offset_raw_m
        clamped_count = 0

    pos_veq_grid = pos_grid + offset_m

    states = np.column_stack([pos_grid[:-1], rotvec_grid[:-1], ee_state_grid[:-1]]).astype(np.float32)
    actions = np.column_stack([pos_veq_grid[1:], rotvec_grid[1:], ee_cmd_grid[1:]]).astype(np.float32)

    obs_ts = grid_ts[:-1]
    global_idx, global_skew_ms = align_image_indices(
        global_ts,
        obs_ts,
        mode=image_align,
        capture_monotonic_ns=None if global_timing is None else global_timing[0],
        image_ready_monotonic_ns=None if global_timing is None else global_timing[1],
    )
    wrist_idx, wrist_skew_ms = align_image_indices(
        wrist_ts,
        obs_ts,
        mode=image_align,
        capture_monotonic_ns=None if wrist_timing is None else wrist_timing[0],
        image_ready_monotonic_ns=None if wrist_timing is None else wrist_timing[1],
    )

    image_paths = [
        (
            global_color / f"{int(global_ts[g_i])}.png",
            wrist_color / f"{int(wrist_ts[w_i])}.png",
        )
        for g_i, w_i in zip(global_idx, wrist_idx, strict=True)
    ]

    summary = {
        "scene": demo_dir.name,
        "lowdim_source": lowdim_path.name,
        "frames": int(len(states)),
        "duration_s": float((grid_ts[-1] - grid_ts[0]) / 1000.0),
        "uniform_dt_ms_min_max": [float(np.diff(grid_ts).min()), float(np.diff(grid_ts).max())],
        "veq_offset_norm_mm_p50_p95_max": np.quantile(
            np.linalg.norm(offset_m, axis=1) * 1000.0, [0.5, 0.95, 1.0]
        ).tolist(),
        "veq_offset_y_mm_min_p50_p95_max": np.quantile(
            offset_m[:, 1] * 1000.0, [0.0, 0.5, 0.95, 1.0]
        ).tolist(),
        "veq_clamped_points": clamped_count,
        "gripper_state_minmax": [float(states[:, 6].min()), float(states[:, 6].max())],
        "gripper_action_minmax": [float(actions[:, 6].min()), float(actions[:, 6].max())],
        "global_img_abs_skew_ms_p50_p95_max": np.quantile(
            np.abs(global_skew_ms), [0.5, 0.95, 1.0]
        ).tolist(),
        "wrist_img_abs_skew_ms_p50_p95_max": np.quantile(
            np.abs(wrist_skew_ms), [0.5, 0.95, 1.0]
        ).tolist(),
    }
    return {
        "states": states,
        "actions": actions,
        "image_paths": image_paths,
        "summary": summary,
    }


def main(
    data_dir: Path,
    repo_name: str = "shidong/flip_sim_v2_veq_15hz",
    task_desc: str = "flip the yellow block against the cube",
    *,
    global_cam_id: str = "cam_scene",
    left_wrist_cam_id: str = "cam_wrist",
    robot_id: str = "JNheYc",
    fps: float = 15.0,
    stiffness_n_m: float = 3000.0,
    wrench_sign: float = -1.0,
    max_veq_offset_m: float = 0.008,
    gripper_closed_deadband_m: float = 0.002,
    trim_stationary: bool = True,
    trim_pos_m: float = 0.001,
    trim_rot_rad: float = 0.05,
    prefer_updated_h5: bool = True,
    image_align: Literal["nearest", "causal"] = "nearest",
    overwrite: bool = False,
    push_to_hub: bool = False,
    dry_run: bool = False,
    dry_run_report: Path | None = None,
):
    scenes = sorted(scene_root(data_dir).glob("scene_*"))
    if not scenes:
        raise FileNotFoundError(f"No scene_* directories found in {data_dir}")

    dataset = None
    output_path = None
    if not dry_run:
        from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

        output_path = HF_LEROBOT_HOME / repo_name
        if output_path.exists():
            if not overwrite:
                raise FileExistsError(f"{output_path} already exists; pass --overwrite to replace it")
            shutil.rmtree(output_path)

        dataset = LeRobotDataset.create(
            repo_id=repo_name,
            fps=int(round(fps)),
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
                "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
            },
            image_writer_threads=8,
            image_writer_processes=0,
        )

    processed_scene_ids: list[int] = []
    scene_summaries: list[dict] = []
    total_frames = 0

    for demo_dir in tqdm(scenes, desc="Converting scenes (veq 15 Hz)"):
        pack = build_scene_arrays(
            demo_dir,
            global_cam_id=global_cam_id,
            left_wrist_cam_id=left_wrist_cam_id,
            robot_id=robot_id,
            fps=fps,
            stiffness_n_m=stiffness_n_m,
            wrench_sign=wrench_sign,
            max_veq_offset_m=max_veq_offset_m,
            gripper_closed_deadband_m=gripper_closed_deadband_m,
            trim_stationary=trim_stationary,
            trim_pos_m=trim_pos_m,
            trim_rot_rad=trim_rot_rad,
            prefer_updated_h5=prefer_updated_h5,
            image_align=image_align,
        )
        states = pack["states"]
        actions = pack["actions"]
        image_paths = pack["image_paths"]
        assert np.isfinite(states).all() and np.isfinite(actions).all()

        if not dry_run:
            assert dataset is not None
            with ThreadPoolExecutor(max_workers=8) as readers:
                image_pairs = list(readers.map(load_image_pair, image_paths))
            for idx, (global_image, wrist_image) in enumerate(image_pairs):
                dataset.add_frame(
                    {
                        "images.global": global_image,
                        "images.left_wrist": wrist_image,
                        "state": states[idx],
                        "actions": actions[idx],
                        "task": task_desc,
                    }
                )
            dataset.save_episode()

        processed_scene_ids.append(int(demo_dir.name.split("_")[-1]))
        scene_summaries.append(pack["summary"])
        total_frames += int(len(states))

    manifest = {
        "recipe": "flip_sim_v2_veq_15hz",
        "dry_run": dry_run,
        "source_data_dir": str(data_dir),
        "repo_name": repo_name,
        "task_desc": task_desc,
        "fps": fps,
        "stiffness_n_m": stiffness_n_m,
        "wrench_sign": wrench_sign,
        "max_veq_offset_m": max_veq_offset_m,
        "gripper_closed_deadband_m": gripper_closed_deadband_m,
        "trim_stationary": trim_stationary,
        "trim_pos_m": trim_pos_m,
        "trim_rot_rad": trim_rot_rad,
        "image_align": image_align,
        "total_episodes": len(processed_scene_ids),
        "total_frames": total_frames,
        "source_scene_ids": processed_scene_ids,
        "overall_veq_offset_y_max_mm": max(s["veq_offset_y_mm_min_p50_p95_max"][-1] for s in scene_summaries),
        "overall_veq_offset_norm_max_mm": max(s["veq_offset_norm_mm_p50_p95_max"][-1] for s in scene_summaries),
        "overall_veq_clamped_points": sum(s["veq_clamped_points"] for s in scene_summaries),
        "overall_gripper_state_minmax": [
            min(s["gripper_state_minmax"][0] for s in scene_summaries),
            max(s["gripper_state_minmax"][1] for s in scene_summaries),
        ],
        "overall_gripper_action_minmax": [
            min(s["gripper_action_minmax"][0] for s in scene_summaries),
            max(s["gripper_action_minmax"][1] for s in scene_summaries),
        ],
        "scenes": scene_summaries,
    }

    if dry_run:
        if dry_run_report is not None:
            dry_run_report.parent.mkdir(parents=True, exist_ok=True)
            dry_run_report.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in manifest.items() if k != "scenes"}, indent=2))
        return

    assert dataset is not None and output_path is not None
    dataset.stop_image_writer()
    mapping_path = output_path / "meta" / "source_scene_ids.json"
    mapping_path.write_text(json.dumps(processed_scene_ids, indent=2) + "\n", encoding="utf-8")
    manifest_path = output_path / "meta" / "VEQ_CONVERSION_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Converted {len(processed_scene_ids)} scenes ({total_frames} frames) to {output_path}")
    print(f"Manifest: {manifest_path}")

    if push_to_hub:
        dataset.push_to_hub(
            tags=["sim", "flexiv", "single_arm", "veq"],
            private=False,
            push_videos=True,
            license="apache-2.0",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--repo-name", default="shidong/flip_sim_v2_veq_15hz")
    parser.add_argument("--task-desc", default="flip the yellow block against the cube")
    parser.add_argument("--global-cam-id", default="cam_scene")
    parser.add_argument("--left-wrist-cam-id", default="cam_wrist")
    parser.add_argument("--robot-id", default="JNheYc")
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--stiffness-n-m", type=float, default=3000.0)
    parser.add_argument("--wrench-sign", type=float, default=-1.0)
    parser.add_argument("--max-veq-offset-m", type=float, default=0.008)
    parser.add_argument("--gripper-closed-deadband-m", type=float, default=0.002)
    parser.add_argument("--no-trim-stationary", action="store_true")
    parser.add_argument("--trim-pos-m", type=float, default=0.001)
    parser.add_argument("--trim-rot-rad", type=float, default=0.05)
    parser.add_argument("--prefer-raw-h5", action="store_true")
    parser.add_argument("--image-align", choices=("nearest", "causal"), default="nearest")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-report", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(
        data_dir=args.data_dir,
        repo_name=args.repo_name,
        task_desc=args.task_desc,
        global_cam_id=args.global_cam_id,
        left_wrist_cam_id=args.left_wrist_cam_id,
        robot_id=args.robot_id,
        fps=args.fps,
        stiffness_n_m=args.stiffness_n_m,
        wrench_sign=args.wrench_sign,
        max_veq_offset_m=args.max_veq_offset_m,
        gripper_closed_deadband_m=args.gripper_closed_deadband_m,
        trim_stationary=not args.no_trim_stationary,
        trim_pos_m=args.trim_pos_m,
        trim_rot_rad=args.trim_rot_rad,
        prefer_updated_h5=not args.prefer_raw_h5,
        image_align=args.image_align,
        overwrite=args.overwrite,
        push_to_hub=args.push_to_hub,
        dry_run=args.dry_run,
        dry_run_report=args.dry_run_report,
    )
