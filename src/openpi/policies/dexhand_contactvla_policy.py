import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model
from openpi.policies.dexhand_policy import _parse_image

def make_dexhand_example_contactvla(force_history_len: int = 10) -> dict:
    return {
        "state":        np.random.rand(16).astype(np.float32),
        "force_history": np.random.rand(force_history_len, 12).astype(np.float32),
        "prev_action":  np.zeros(16, dtype=np.float32),
        "image1":       np.random.randint(256, size=(256, 256, 3), dtype=np.uint8),
        "image2":       np.random.randint(256, size=(256, 256, 3), dtype=np.uint8),
        "image3":       np.random.randint(256, size=(256, 256, 3), dtype=np.uint8),
        "prompt":       "do something",
    }

@dataclasses.dataclass(frozen=True)
class DexhandInputsContactVLA(transforms.DataTransformFn):

    action_dim: int
    action_horizon: int
    force_history_len: int
    model_type: _model.ModelType = _model.ModelType.PI0

    def __call__(self, data: dict) -> dict:
        image1 = _parse_image(data["image1"])
        image2 = _parse_image(data["image2"])
        image3 = _parse_image(data["image3"])

        state = np.asarray(data["state"])
        T_f   = self.force_history_len

        if "force" in data:
            force = np.asarray(data["force"])
            force_history = force[:T_f]
            future_forces = force[T_f:]
        elif "force_history" in data:
            force_history = np.asarray(data["force_history"])
            future_forces = None
        else:
            raise KeyError("Expected either 'force' (training) or 'force_history' (inference).")

        if "actions" in data:
            raw_actions = np.asarray(data["actions"])
            prev_action = raw_actions[0]
            actions     = raw_actions[1:]
        else:
            prev_action = np.asarray(data.get("prev_action", state))
            actions     = None

        force_hist_flat = force_history.reshape(-1).astype(np.float32)

        if future_forces is not None:
            future_force_flat = future_forces.reshape(-1).astype(np.float32)
        else:
            future_force_flat = np.zeros(self.action_horizon * 12, dtype=np.float32)

        state_full = np.concatenate([
            state.astype(np.float32),
            force_hist_flat,
            prev_action.astype(np.float32),
            future_force_flat,
        ], axis=-1)

        inputs = {
            "state": state_full,
            "image": {
                "base_0_rgb":        image1,
                "left_wrist_0_rgb":  image2,
                "right_wrist_0_rgb": image3,
            },
            "image_mask": {
                "base_0_rgb":        np.True_,
                "left_wrist_0_rgb":  np.True_,
                "right_wrist_0_rgb": np.True_,
            },
        }

        if actions is not None:
            inputs["actions"] = transforms.pad_to_dim(actions, self.action_dim)

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs

@dataclasses.dataclass(frozen=True)
class DexhandOutputsContactVLA(transforms.DataTransformFn):

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :16])}
