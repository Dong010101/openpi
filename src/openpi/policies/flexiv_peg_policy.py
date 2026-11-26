"""Two-camera, 7D TCP/gripper transforms for the peg-in-hole dataset."""

import dataclasses

import numpy as np
from scipy.spatial.transform import Rotation

from openpi import transforms


def _image(value):
    value = np.asarray(value)
    if np.issubdtype(value.dtype, np.floating):
        value = (255 * value).astype(np.uint8)
    if value.shape[0] == 3:
        value = np.moveaxis(value, 0, -1)
    return value


@dataclasses.dataclass(frozen=True)
class FlexivPegInputs(transforms.DataTransformFn):
    gripper_closed_deadband_m: float = 0.0

    def __call__(self, data: dict) -> dict:
        global_image = _image(data["observation/global"])
        state = np.asarray(data["observation/state"], dtype=np.float32).copy()
        if self.gripper_closed_deadband_m > 0.0 and state.shape[-1] >= 7:
            state[..., 6] = np.where(
                np.abs(state[..., 6]) < self.gripper_closed_deadband_m,
                0.0,
                state[..., 6],
            )
        result = {
            "state": state,
            "image": {
                "base_0_rgb": global_image,
                "left_wrist_0_rgb": _image(data["observation/left_wrist"]),
                "right_wrist_0_rgb": np.zeros_like(global_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.False_,
            },
        }
        for key in ("actions", "prompt"):
            if key in data:
                result[key] = data[key]
        return result


@dataclasses.dataclass(frozen=True)
class FlexivPegOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"])[..., :7]}


def _rotation_matrices(rotvec):
    rotvec = np.asarray(rotvec, dtype=np.float64)
    return Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix().reshape(*rotvec.shape[:-1], 3, 3)


@dataclasses.dataclass(frozen=True)
class TCPPoseActions(transforms.DataTransformFn):
    """Match shirun's world-frame position deltas and R_action @ R_state.T.

    Inverse conversion restores absolute TCP poses for the policy output.
    The gripper and any padded dimensions retain their absolute values.
    """

    inverse: bool = False

    def __call__(self, data: dict) -> dict:
        if "actions" not in data:
            return data
        state = np.asarray(data["state"])
        actions = np.asarray(data["actions"])
        state_position = np.expand_dims(state[..., :3], -2)
        state_rotation = np.expand_dims(_rotation_matrices(state[..., 3:6]), -3)
        action_rotation = _rotation_matrices(actions[..., 3:6])
        if self.inverse:
            position = actions[..., :3] + state_position
            rotation = action_rotation @ state_rotation
        else:
            position = actions[..., :3] - state_position
            rotation = action_rotation @ np.swapaxes(state_rotation, -1, -2)
        rotvec = Rotation.from_matrix(rotation.reshape(-1, 3, 3)).as_rotvec()
        rotvec = rotvec.reshape(*actions.shape[:-1], 3)
        data["actions"] = np.concatenate([position, rotvec, actions[..., 6:]], axis=-1).astype(actions.dtype)
        return data
