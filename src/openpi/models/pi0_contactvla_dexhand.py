
import dataclasses
import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
import numpy as np
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
from openpi.models.contactvla_encoder import (
    ContactEncoder,
    make_attn_mask,
    posemb_sincos,
)
from openpi.models import tokenizer as _tokenizer
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

@dataclasses.dataclass(frozen=True)
class TokenizePromptJointOnly:
    tokenizer: _tokenizer.PaligemmaTokenizer
    state_dim: int = 16

    def __call__(self, data: dict) -> dict:
        prompt = data.pop("prompt", None)
        if prompt is None:
            raise ValueError("Prompt is required")
        joint = np.asarray(data["state"][:self.state_dim])
        tokens, masks = self.tokenizer.tokenize(prompt, joint)
        return {**data, "tokenized_prompt": tokens, "tokenized_prompt_mask": masks}

@dataclasses.dataclass(frozen=True)
class ContactVLAConfig(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = None

    pi05: bool = False
    discrete_state_input: bool = None

    state_dim: int = 16
    force_dim: int = 12
    force_history_len: int = 10

    interaction_num_layers: int = 2
    interaction_num_heads: int = 8

    force_loss_weight: float = 0.1

    num_cameras: int = 3
    patches_per_image: int = 256

    def __post_init__(self):
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)

    @property
    @override
    def model_type(self) -> _model.ModelType:
        return _model.ModelType.PI05 if self.pi05 else _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "ContactVLA":
        return ContactVLA(self, rngs=nnx.Rngs(rng))

    @property
    def state_total_dim(self) -> int:
        return (self.state_dim
                + self.force_history_len * self.force_dim
                + self.state_dim
                + self.action_horizon * self.force_dim)

    @property
    def _force_hist_dim(self) -> int:
        return self.force_history_len * self.force_dim

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec      = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)
        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb":        image_spec,
                    "left_wrist_0_rgb":  image_spec,
                    "right_wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb":        image_mask_spec,
                    "left_wrist_0_rgb":  image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.state_total_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
            )
        action_spec = jax.ShapeDtypeStruct(
            [batch_size, self.action_horizon, self.action_dim], jnp.float32
        )
        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        filters = []
        has_lora = False
        gemma_params_filter         = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(gemma_params_filter)
            if "lora" not in self.action_expert_variant:
                filters.append(nnx.Not(action_expert_params_filter))
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(action_expert_params_filter)
            has_lora = True
        if has_lora:
            filters.append(nnx.Not(nnx_utils.PathRegex(".*lora.*")))
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)

class ContactVLA(_model.BaseModel):
    def __init__(self, config: ContactVLAConfig, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05

        paligemma_config     = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        ew = action_expert_config.width
        pw = paligemma_config.width

        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=config.pi05,
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True] if config.pi05 else [False, False])

        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=pw,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)

        self.action_in_proj  = nnx.Linear(config.action_dim, ew, rngs=rngs)
        self.action_out_proj = nnx.Linear(ew, config.action_dim, rngs=rngs)

        if config.pi05:
            self.time_mlp_in  = nnx.Linear(ew, ew, rngs=rngs)
            self.time_mlp_out = nnx.Linear(ew, ew, rngs=rngs)
        else:
            self.state_proj          = nnx.Linear(config.action_dim, ew, rngs=rngs)
            self.action_time_mlp_in  = nnx.Linear(2 * ew, ew, rngs=rngs)
            self.action_time_mlp_out = nnx.Linear(ew, ew, rngs=rngs)

        self.contact_encoder = ContactEncoder(
            img_dim=pw,
            state_dim=config.state_dim,
            force_dim=config.force_history_len * config.force_dim,
            action_dim=config.state_dim,
            num_cameras=config.num_cameras,
            dim=ew,
            num_layers=config.interaction_num_layers,
            num_heads=config.interaction_num_heads,
            rngs=rngs,
        )

        self.step_embedding  = nnx.Param(jnp.zeros((config.action_horizon, ew)))
        self.force_pred_head = nnx.Linear(ew, config.force_dim, rngs=rngs)

        self._state_dim         = config.state_dim
        self._force_dim         = config.force_dim
        self._force_hist_dim    = config.force_history_len * config.force_dim
        self._base_action_dim   = config.action_dim
        self._num_image_tokens  = config.num_cameras * config.patches_per_image
        self._patches_per_image = config.patches_per_image
        self._force_loss_weight = config.force_loss_weight

    def _predict_force(
        self, z_int: at.Float[at.Array, "b 1 emb"]
    ) -> at.Float[at.Array, "b ah force_dim"]:
        z = z_int[:, 0, :]
        z_expanded = z[:, None, :] + self.step_embedding.value[None, :, :]
        return self.force_pred_head(z_expanded)

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask, ar_mask, tokens = [], [], []
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)
            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(obs.image_masks[name], "b -> b s", s=image_tokens.shape[1])
            )
            ar_mask += [False] * image_tokens.shape[1]
        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            ar_mask += [False] * tokenized_inputs.shape[1]
        tokens     = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask    = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(
        self,
        obs: _model.Observation,
        noisy_actions: _model.Actions,
        timestep: at.Float[at.Array, " b"],
        interaction_token: at.Float[at.Array, "b 1 emb"],
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | None,
    ]:
        input_mask, ar_mask, tokens = [], [], []
        b = obs.state.shape[0]

        if not self.pi05:
            joints = obs.state[:, : self._state_dim]
            state_input = jnp.concatenate(
                [joints, jnp.zeros((b, self._base_action_dim - self._state_dim), dtype=joints.dtype)],
                axis=-1,
            )
            state_token = self.state_proj(state_input)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((b, 1), dtype=jnp.bool_))
            ar_mask += [True]

        tokens.append(interaction_token)
        input_mask.append(jnp.ones((b, 1), dtype=jnp.bool_))
        ar_mask += [False]

        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        action_tokens = self.action_in_proj(noisy_actions)

        if self.pi05:
            time_emb    = self.time_mlp_in(time_emb)
            time_emb    = nnx.swish(time_emb)
            time_emb    = self.time_mlp_out(time_emb)
            time_emb    = nnx.swish(time_emb)
            adarms_cond = time_emb
            action_expert_tokens = action_tokens
        else:
            time_tokens        = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
            action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            adarms_cond        = None
            action_expert_tokens = action_time_tokens

        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        ar_mask += [True] + [False] * (self.action_horizon - 1)

        tokens     = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask    = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    def _build_interaction_token(
        self,
        prefix_tokens: at.Float[at.Array, "b s emb"],
        obs: _model.Observation,
    ) -> at.Float[at.Array, "b 1 emb"]:
        b = prefix_tokens.shape[0]
        num_cameras = self._num_image_tokens // self._patches_per_image
        img_emb = (
            prefix_tokens[:, : self._num_image_tokens, :]
            .reshape(b, num_cameras, self._patches_per_image, -1)
            .mean(axis=2)
        )
        sd  = self._state_dim
        fhd = self._force_hist_dim
        q_t      = obs.state[:, :sd]
        f_hist   = obs.state[:, sd : sd + fhd]
        prev_act = obs.state[:, sd + fhd : sd + fhd + sd]
        return self.contact_encoder(img_emb, q_t, f_hist, prev_act)

    @override
    def compute_loss(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        actions: _model.Actions,
        *,
        train: bool = False,
    ):
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        b = observation.state.shape[0]
        future_force_start = self._state_dim + self._force_hist_dim + self._state_dim
        force_gt = observation.state[:, future_force_start:].reshape(
            b, self.action_horizon, self._force_dim
        )

        batch_shape   = actions.shape[:-2]
        noise         = jax.random.normal(noise_rng, actions.shape)
        time          = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        interaction_token = self._build_interaction_token(prefix_tokens, observation)
        force_pred        = self._predict_force(interaction_token)

        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
            observation, x_t, time, interaction_token
        )

        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask    = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask  = make_attn_mask(input_mask, ar_mask)
        positions  = jnp.cumsum(input_mask, axis=1) - 1

        (_, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions,
            adarms_cond=[None, adarms_cond],
        )

        v_t         = self.action_out_proj(suffix_out[:, -self.action_horizon:])
        action_loss = jnp.mean(jnp.square(v_t - u_t), axis=-1)
        force_loss  = jnp.mean(jnp.square(force_pred - force_gt), axis=-1)
        total_loss  = action_loss + self._force_loss_weight * force_loss

        return total_loss, {
            "action_loss": jnp.mean(action_loss),
            "force_loss":  jnp.mean(force_loss),
        }

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
    ) -> _model.Actions:
        observation = _model.preprocess_observation(None, observation, train=False)
        dt         = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        noise      = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions        = jnp.cumsum(prefix_mask, axis=1) - 1
        (_, _), kv_cache = self.PaliGemma.llm(
            [prefix_tokens, None], mask=prefix_attn_mask, positions=positions,
            adarms_cond=[None, None],
        )

        interaction_token = self._build_interaction_token(prefix_tokens, observation)

        def step(carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size), interaction_token,
            )
            suffix_attn_mask   = make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_attn_mask_s = einops.repeat(
                prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1]
            )
            full_attn_mask = jnp.concatenate([prefix_attn_mask_s, suffix_attn_mask], axis=-1)
            positions = (
                jnp.sum(prefix_mask, axis=-1)[:, None]
                + jnp.cumsum(suffix_mask, axis=-1) - 1
            )
            (_, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens], mask=full_attn_mask, positions=positions,
                kv_cache=kv_cache, adarms_cond=[None, adarms_cond],
            )
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon:])
            return x_t + dt * v_t, time + dt

        def cond(carry):
            _, time = carry
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0
