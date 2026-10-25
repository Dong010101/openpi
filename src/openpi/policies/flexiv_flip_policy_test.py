import numpy as np
import pytest

from openpi.models import model as _model
from openpi.policies import flexiv_flip_policy


def test_flexiv_flip_inputs_maps_two_cameras_and_masks_right_wrist():
    transform = flexiv_flip_policy.FlexivFlipInputs(model_type=_model.ModelType.PI05)
    data = flexiv_flip_policy.make_flexiv_flip_example()
    data["actions"] = np.zeros((16, flexiv_flip_policy.ACTION_DIM), dtype=np.float32)

    result = transform(data)

    assert result["state"].shape == (flexiv_flip_policy.STATE_DIM,)
    assert result["actions"].shape == (16, flexiv_flip_policy.ACTION_DIM)
    assert result["image"]["base_0_rgb"].shape == (225, 400, 3)
    assert result["image"]["left_wrist_0_rgb"].shape == (225, 400, 3)
    assert not result["image_mask"]["right_wrist_0_rgb"]
    assert np.count_nonzero(result["image"]["right_wrist_0_rgb"]) == 0


def test_flexiv_flip_inputs_accepts_chw_float_images():
    transform = flexiv_flip_policy.FlexivFlipInputs(model_type=_model.ModelType.PI05)
    data = flexiv_flip_policy.make_flexiv_flip_example()
    data["observation/image"] = np.ones((3, 10, 20), dtype=np.float32)
    data["observation/wrist_image"] = np.ones((3, 10, 20), dtype=np.float32)

    result = transform(data)

    assert result["image"]["base_0_rgb"].shape == (10, 20, 3)
    assert result["image"]["base_0_rgb"].dtype == np.uint8


def test_flexiv_flip_inputs_rejects_wrong_state_dimension():
    transform = flexiv_flip_policy.FlexivFlipInputs(model_type=_model.ModelType.PI05)
    data = flexiv_flip_policy.make_flexiv_flip_example()
    data["observation/state"] = np.zeros(12, dtype=np.float32)

    with pytest.raises(ValueError, match="Expected state shape"):
        transform(data)


def test_flexiv_flip_inputs_q_only_slices_wrench():
    transform = flexiv_flip_policy.FlexivFlipInputs(model_type=_model.ModelType.PI05, include_wrench=False)
    data = flexiv_flip_policy.make_flexiv_flip_example()
    data["observation/state"] = np.arange(flexiv_flip_policy.STATE_DIM, dtype=np.float32)

    result = transform(data)

    np.testing.assert_array_equal(result["state"], np.arange(flexiv_flip_policy.ACTION_DIM, dtype=np.float32))


def test_flexiv_flip_outputs_trims_padding():
    transform = flexiv_flip_policy.FlexivFlipOutputs()
    data = {"actions": np.arange(2 * 32, dtype=np.float32).reshape(2, 32)}

    result = transform(data)

    assert result["actions"].shape == (2, flexiv_flip_policy.ACTION_DIM)
    np.testing.assert_array_equal(result["actions"], data["actions"][:, :7])
