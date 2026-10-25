import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model

STATE_DIM = 13
ACTION_DIM = 7


def make_flexiv_flip_example() -> dict:
    """Create an inference-shaped observation for the Flexiv flip policy."""
    return {
        "observation/image": np.random.randint(256, size=(225, 400, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(225, 400, 3), dtype=np.uint8),
        "observation/state": np.zeros(STATE_DIM, dtype=np.float32),
        "prompt": "flip the yellow block upright against the green block",
    }


def _parse_image(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * np.clip(image, 0.0, 1.0)).astype(np.uint8)
    if image.ndim != 3:
        raise ValueError(f"Expected a 3-D image, got shape {image.shape}")
    if image.shape[0] == 3 and image.shape[-1] != 3:
        image = einops.rearrange(image, "c h w -> h w c")
    if image.shape[-1] != 3:
        raise ValueError(f"Expected an RGB image, got shape {image.shape}")
    return image


@dataclasses.dataclass(frozen=True)
class FlexivFlipInputs(transforms.DataTransformFn):
    """Map Flexiv observations to the image/state layout consumed by pi0.5."""

    model_type: _model.ModelType
    include_wrench: bool = True

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["observation/state"], dtype=np.float32)
        expected_state_dim = STATE_DIM if self.include_wrench else ACTION_DIM
        if not self.include_wrench and state.shape == (STATE_DIM,):
            state = state[:ACTION_DIM]
        if state.shape != (expected_state_dim,):
            raise ValueError(f"Expected state shape {(expected_state_dim,)}, got {state.shape}")

        base_image = _parse_image(data["observation/image"])
        wrist_image = _parse_image(data["observation/wrist_image"])
        inputs = {
            "state": state,
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": np.zeros_like(wrist_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
            },
        }

        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.shape[-1] != ACTION_DIM:
                raise ValueError(f"Expected action dimension {ACTION_DIM}, got shape {actions.shape}")
            inputs["actions"] = actions
        if "prompt" in data:
            prompt = data["prompt"]
            inputs["prompt"] = prompt.decode("utf-8") if isinstance(prompt, bytes) else prompt
        return inputs


@dataclasses.dataclass(frozen=True)
class FlexivFlipOutputs(transforms.DataTransformFn):
    """Remove pi0.5 action padding and return absolute Flexiv joint commands."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"])[..., :ACTION_DIM]}
