
import flax.nnx as nnx
import jax
import jax.numpy as jnp

import openpi.shared.array_typing as at


def make_attn_mask(input_mask, mask_ar):
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)

@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")
    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij", pos, 1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)

class TransformerEncoderLayer(nnx.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: int = 4, *, rngs: nnx.Rngs):
        self.norm1 = nnx.LayerNorm(dim, rngs=rngs)
        self.attn  = nnx.MultiHeadAttention(num_heads=num_heads, in_features=dim, rngs=rngs)
        self.norm2 = nnx.LayerNorm(dim, rngs=rngs)
        self.fc1   = nnx.Linear(dim, dim * mlp_ratio, rngs=rngs)
        self.fc2   = nnx.Linear(dim * mlp_ratio, dim, rngs=rngs)

    def __call__(self, x):
        x = x + self.attn(self.norm1(x), decode=False)
        x = x + self.fc2(nnx.gelu(self.fc1(self.norm2(x))))
        return x

class ContactEncoder(nnx.Module):

    def __init__(
        self,
        img_dim: int,
        state_dim: int,
        force_dim: int,
        action_dim: int,
        num_cameras: int,
        dim: int,
        num_layers: int = 2,
        num_heads: int = 8,
        *,
        rngs: nnx.Rngs,
    ):
        self.dim = dim
        self.img_proj   = nnx.Linear(img_dim,    dim, rngs=rngs)
        self.state_proj = nnx.Linear(state_dim,  dim, rngs=rngs)
        self.force_proj = nnx.Linear(force_dim,  dim, rngs=rngs)
        self.act_proj   = nnx.Linear(action_dim, dim, rngs=rngs)
        self.cam_pos_emb  = nnx.Param(jnp.zeros((num_cameras, dim)))
        self.modality_emb = nnx.Param(jnp.zeros((4, dim)))
        self.int_token    = nnx.Param(jnp.zeros((1, dim)))
        self.layers = {
            f"layer_{i}": TransformerEncoderLayer(dim, num_heads, rngs=rngs)
            for i in range(num_layers)
        }

    def __call__(self, img_emb, state, force, prev_act):
        b = img_emb.shape[0]
        z_img   = (self.img_proj(img_emb)
                   + self.cam_pos_emb.value[None]
                   + self.modality_emb.value[0])
        z_state = (self.state_proj(state)   + self.modality_emb.value[1])[:, None, :]
        z_force = (self.force_proj(force)   + self.modality_emb.value[2])[:, None, :]
        z_act   = (self.act_proj(prev_act)  + self.modality_emb.value[3])[:, None, :]
        int_tok = jnp.broadcast_to(self.int_token.value[None], (b, 1, self.dim))
        seq = jnp.concatenate([int_tok, z_img, z_state, z_force, z_act], axis=1)
        for i in range(len(self.layers)):
            seq = self.layers[f"layer_{i}"](seq)
        return seq[:, :1, :]
