import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_dexhand_example(use_force: bool = False) -> dict:
    """Creates a random input example for the dexhand policy."""
    state_dim = 28 if use_force else 16
    return {
        "state": np.random.rand(state_dim),
        "images": {
            "rgb1": np.random.randint(256, size=(256, 256, 3), dtype=np.uint8),
            "rgb2": np.random.randint(256, size=(256, 256, 3), dtype=np.uint8),
            "rgb3": np.random.randint(256, size=(256, 256, 3), dtype=np.uint8),
        },
        "prompt": "do something",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class DexhandInputs(transforms.DataTransformFn):
    """
    This class is used to convert inputs to the model to the expected format. It is used for both training and inference.

    For your own dataset, you can copy this class and modify the keys based on the comments below to pipe
    the correct elements of your dataset into the model.
    """

    # Determines which model will be used.
    # Do not change this for your own dataset.
    model_type: _model.ModelType

    # If True, force feedback (12-dim) will be concatenated to state (16-dim), yielding a 28-dim state.
    use_force: bool = False

    def __call__(self, data: dict) -> dict:
        # Possibly need to parse images to uint8 (H,W,C) since LeRobot automatically
        # stores as float32 (C,H,W), gets skipped for policy inference.
        # Keep this for your own dataset, but if your dataset stores the images
        # in a different key than "observation/image" or "observation/wrist_image",
        # you should change it below.
        # Pi0 models support three image inputs at the moment: one third-person view,
        # and two wrist views (left and right). If your dataset does not have a particular type
        # of image, e.g. wrist images, you can comment it out here and replace it with zeros like we do for the
        # right wrist image below.
        image1 = _parse_image(data["observation/image1"])
        image2 = _parse_image(data["observation/image2"])
        image3 = _parse_image(data["observation/image3"])

        state = data["observation/state"]
        if self.use_force:
            force = data["observation/force"]
            state = np.concatenate([state, force], axis=-1)

        # Create inputs dict. Do not change the keys in the dict below.
        inputs = {
            "state": state,
            "image": {
                "base_0_rgb": image1,
                # "left_wrist_0_rgb": np.zeros_like(image1),
                "left_wrist_0_rgb": image2,
                # Pad any non-existent images with zero-arrays of the appropriate shape.
                # "right_wrist_0_rgb": np.zeros_like(image1),
                "right_wrist_0_rgb": image3,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                # "left_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
                # "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
        }

        # Pad actions to the model action dimension. Keep this for your own dataset.
        # Actions are only available during training.
        if "actions" in data:
            inputs["actions"] = data["actions"]

        # Pass the prompt (aka language instruction) to the model.
        # Keep this for your own dataset (but modify the key if the instruction is not
        # stored in "prompt"; the output dict always needs to have the key "prompt").
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class DexhandOutputs(transforms.DataTransformFn):
    """
    This class is used to convert outputs from the model back the the dataset specific format. It is
    used for inference only.

    For your own dataset, you can copy this class and modify the action dimension based on the comments below.
    """

    def __call__(self, data: dict) -> dict:
        # Only return the first N actions -- since we padded actions above to fit the model action
        # dimension, we need to now parse out the correct number of actions in the return dict.
        # For Libero, we only return the first 7 actions (since the rest is padding).
        # For your own dataset, replace `7` with the action dimension of your dataset.
        return {"actions": np.asarray(data["actions"][:, :16])}
