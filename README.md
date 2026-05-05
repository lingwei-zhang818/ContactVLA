# ContactVLA

ContactVLA is a contact-aware Vision-Language-Action model for dexterous robot manipulation. It extends the [π₀](https://www.physicalintelligence.company/blog/pi0) / [π₀.₅](https://www.physicalintelligence.company/blog/pi05) flow-matching VLA with a **Contact Encoder** that fuses visual observations, joint states, force history, and previous actions into a single contact token, enabling the policy to reason about physical contact during dexterous grasping.

## Installation

ContactVLA is built on [openpi](https://github.com/Physical-Intelligence/openpi). Please refer to the openpi installation instructions for environment setup. Once the environment is ready, run:

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

**Requirements**: Ubuntu 22.04, NVIDIA GPU ≥ 48 GB.

## Data Format

ContactVLA expects a [LeRobot](https://github.com/huggingface/lerobot) dataset. Each sample should contain:

| Field | Shape | Description |
|---|---|---|
| `image1` / `image2` / `image3` | `(H, W, 3)` uint8 | Base, left wrist, right wrist RGB |
| `state` | `(16,)` float32 | Joint positions |
| `force` (train) | `(T_f + action_horizon, 12)` float32 | Force sequence; first T_f steps are history, remainder are future ground truth |
| `force_history` (inference) | `(T_f, 12)` float32 | Force history only |
| `actions` | `(action_horizon + 1, 16)` float32 | Actions; index 0 is used as prev_action |
| `prompt` | str | Language instruction |

## Training

Edit `src/openpi/training/config.py` to set your dataset path:

```python
TrainConfig(
    name="contactvla_dexhand",
    root='',  # modify your data path here
    ...
)
```

Compute normalization statistics first:

```bash
uv run scripts/compute_norm_stats.py --config-name contactvla_dexhand
```

Then launch training (fine-tunes from the π₀ base checkpoint with LoRA):

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py contactvla_dexhand \
    --exp-name my_experiment --overwrite
```

Checkpoints are saved under `checkpoints/contactvla_dexhand/my_experiment/`.

**Default hyperparameters:**

| Parameter | Value |
|---|---|
| Base checkpoint | π₀ base (`gs://openpi-assets/checkpoints/pi0_base`) |
| LoRA | PaliGemma 2B + action expert 300M |
| Batch size | 32 |
| Training steps | 30,000 |
| Force loss weight (λ) | 0.01 |
| Force history length (T_f) | 10 |
| Action horizon | 50 |
| Action dim | 32 |
| Force dim | 12 |
| State dim | 16 |

## Inference

Serve the trained policy:

```bash
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=contactvla_dexhand \
    --policy.dir=checkpoints/contactvla_dexhand/my_experiment/30000
```

Example inference call:

```python
from openpi.training import config as _config
from openpi.policies import policy_config
import numpy as np

config = _config.get_config("contactvla_dexhand")
policy = policy_config.create_trained_policy(config, "checkpoints/contactvla_dexhand/my_experiment/30000")

example = {
    "image1":        np.random.randint(256, size=(256, 256, 3), dtype=np.uint8),
    "image2":        np.random.randint(256, size=(256, 256, 3), dtype=np.uint8),
    "image3":        np.random.randint(256, size=(256, 256, 3), dtype=np.uint8),
    "state":         np.zeros(16, dtype=np.float32),
    "force_history": np.zeros((10, 12), dtype=np.float32),
    "prev_action":   np.zeros(16, dtype=np.float32),
    "prompt":        "grasp the object",
}
actions = policy.infer(example)["actions"]  # (50, 16)
```

## Key Files

| File | Description |
|---|---|
| `src/openpi/models/contactvla_encoder.py` | Contact Encoder (Transformer) |
| `src/openpi/models/pi0_contactvla_dexhand.py` | ContactVLA model and config |
| `src/openpi/policies/dexhand_contactvla_policy.py` | Data transform for dexterous hand |
| `src/openpi/training/config.py` | Training config (`contactvla_dexhand`) |

## Acknowledgements

ContactVLA builds on [openpi](https://github.com/Physical-Intelligence/openpi) by Physical Intelligence. The π₀ and π₀.₅ base models and checkpoints are provided by Physical Intelligence under their respective licenses.
