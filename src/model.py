"""Single Unified Masked Rectified Flow Transformer (`pilot_l4` ~25M / `full_a100` ~55M).

Architecture Spec (Strict — per AGENTS.md):
  - Single Unified Masked Rectified Flow Transformer (No JEPA, no text encoder, no Spec-RoPE).
  - State tensor x (noised): (B, T, J, 13) = [p_root(3), R_canon_6d(6), v_root(3), contact(1)]
    EXPLICIT JOINT 0 CONVENTION:
      * Joint 0 (index 0) stores world root delta Delta_p_world (strictly 0 when T == 1) in
        its position slot x[..., 0, 0:3] and world canonical 6D orientation in x[..., 0, 3:9].
      * Joints j >= 1 store root-relative 3D positions in x[..., j, 0:3] and root-space
        canonical 6D orientations in x[..., j, 3:9].
      * Differentiable FK anchors Joint 0 at the origin (0, 0, 0) when computing all
        root-relative child positions j >= 1 from predicted canonical 6D orientations.
  - Conditioning tensor c (unnoised): (B, T, J, 19) + joint_role_ids embedding (12 -> 16).
  - Lightweight Global & Per-Frame AdaLN-Zero Conditioning:
      c_global = e_tau + e_rig + e_rig_tag + e_anim_tag + e_root_vel
      (e_root_vel strictly zeroed when T == 1).
  - Topology inductive bias (3 scales):
      1. Geodesic Graph Attention Bias B^(h) from d_geo, d_euc, and 7 discrete relation types.
      2. Kinematic-Chain Pooling side-path on even layers (with optional chain latent export).
      3. Global rig embedding e_rig + flow time e_tau + tags + root_vel via AdaLN-Zero.
  - Dual-speed support: cleanly bypasses Temporal Attention when T == 1.
  - Offline `sample_heun` supports replacement bridge hard-clamping and optional CFG.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from .rig_io import NUM_JOINT_RELATIONS
from .tags import NUM_ANIM_TAGS, NUM_BUILDS, NUM_JOINT_ROLES, NUM_MORPHOLOGIES

# Explicit tensor channel layout matching AGENTS.md
STATE_DIM = 13
COND_DIM = 19
REST_FEAT_DIM = 7
ROOT_JOINT_IDX = 0

POS_SLICE = slice(0, 3)      # Joint 0: Delta_p_world (0 when T==1); Joint j>=1: p_root
ROT_SLICE = slice(3, 9)      # Joint 0: world canonical 6D; Joint j>=1: root-space canonical 6D
VEL_SLICE = slice(9, 12)     # Joint 0: root world vel; Joint j>=1: v_root
CONTACT_SLICE = slice(12, 13)

COND_REST_SLICE = slice(0, 7)      # [rest_pos(3), bone_len(1), is_root(1), is_leaf(1), chain_u(1)]
COND_MASK_POS_IDX = 7
COND_MASK_ROT_IDX = 8
COND_MASK_KF_IDX = 9
COND_TARGET_POS_SLICE = slice(10, 13)
COND_TARGET_ROT_SLICE = slice(13, 19)


@dataclass
class ModelConfig:
    """Configuration supporting `full_a100` (~55M) and `pilot_l4` (~25M) presets."""

    d_model: int = 512
    num_layers: int = 8
    num_heads: int = 8
    d_ff: int = 1280
    d_chain: int = 256
    chain_heads: int = 4
    geo_bias_hidden: int = 64
    time_embed_dim: int = 256
    state_dim: int = STATE_DIM
    cond_dim: int = COND_DIM
    num_relations: int = NUM_JOINT_RELATIONS
    num_morphologies: int = NUM_MORPHOLOGIES
    num_builds: int = NUM_BUILDS
    num_anim_tags: int = NUM_ANIM_TAGS
    num_joint_roles: int = NUM_JOINT_ROLES
    joint_role_embed_dim: int = 16
    root_vel_hidden: int = 128
    dropout: float = 0.0

    @classmethod
    def from_preset(cls, preset: str) -> ModelConfig:
        key = preset.strip().lower()
        if key == "full_a100":
            return cls(
                d_model=512,
                num_layers=8,
                num_heads=8,
                d_ff=1280,
                d_chain=256,
                chain_heads=4,
            )
        if key == "pilot_l4":
            return cls(
                d_model=384,
                num_layers=6,
                num_heads=8,
                d_ff=1024,
                d_chain=192,
                chain_heads=4,
            )
        raise ValueError(f"Unknown model preset {preset!r}. Expected 'pilot_l4' or 'full_a100'.")


@dataclass(frozen=True)
class RigStaticContext:
    """Cached per-rig static tensors for ultra-low-latency T=1 Auto-Poser dragging."""

    e_rig: Tensor                                      # (B, D)
    spatial_bias: Tensor                               # (B, H, J, J)
    chain_tensors: tuple[Tensor, Tensor, Tensor]       # (pool_w, bcast_m, chain_bias)
    role_emb: Tensor                                   # (B, J, 16)


def _modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1.0 + scale) + shift


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal embedding + 2-layer MLP for continuous Rectified Flow time tau in [0, 1]."""

    def __init__(self, freq_dim: int, d_model: int) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, tau: Tensor) -> Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=tau.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = tau.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb.to(dtype=self.mlp[0].weight.dtype))


class GlobalRigEmbedding(nn.Module):
    """Attention-pooled global rest-pose rig embedding e_rig (Scale 3 inductive bias)."""

    def __init__(self, rest_feat_dim: int, d_model: int) -> None:
        super().__init__()
        self.joint_enc = nn.Sequential(
            nn.Linear(rest_feat_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.score = nn.Linear(d_model, 1)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, rest_feat: Tensor, joint_mask: Tensor | None = None) -> Tensor:
        h = self.joint_enc(rest_feat)
        logits = self.score(h).squeeze(-1)
        if joint_mask is not None:
            logits = logits.masked_fill(~joint_mask, -1e4)
        weights = F.softmax(logits, dim=-1).unsqueeze(-1)
        pooled = (h * weights).sum(dim=1)
        return self.out_proj(pooled)


class GeodesicGraphAttentionBias(nn.Module):
    """Scale 1: Pairwise spatial attention bias B^(h) from d_geo, d_euc, and discrete relation type."""

    def __init__(self, num_heads: int, num_relations: int = NUM_JOINT_RELATIONS, hidden: int = 64) -> None:
        super().__init__()
        self.num_relations = num_relations
        self.rel_embed = nn.Embedding(num_relations, hidden)
        self.dist_proj = nn.Linear(2, hidden)
        self.out_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden, num_heads),
        )

    def forward(self, d_geo: Tensor, d_euc: Tensor, rel_type: Tensor) -> Tensor:
        dist_pair = torch.stack([d_geo, d_euc], dim=-1)
        h = self.dist_proj(dist_pair) + self.rel_embed(rel_type.clamp(0, self.num_relations - 1))
        bias = self.out_proj(h)
        return bias.permute(0, 3, 1, 2).contiguous()


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.dropout(F.silu(gate) * up))


class SpatialSelfAttention(nn.Module):
    """Multi-head self-attention across joints J with Geodesic Graph Attention Bias B^(h)."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(self, x: Tensor, attn_bias: Tensor) -> Tensor:
        B, T, J, D = x.shape
        x_flat = x.reshape(B * T, J, D)
        qkv = self.qkv(x_flat).reshape(B * T, J, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if T == 1:
            bias_bt = attn_bias
        else:
            bias_bt = attn_bias.unsqueeze(1).expand(B, T, self.num_heads, J, J).reshape(
                B * T, self.num_heads, J, J
            )

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias_bt.to(dtype=q.dtype), dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).reshape(B, T, J, D)
        return self.out_proj(out)


def _apply_temporal_rope(q: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
    """Standard 1D temporal Rotary Positional Embedding along frame index T (no Spec-RoPE)."""
    T = q.shape[-2]
    Dh = q.shape[-1]
    half = Dh // 2
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / max(half, 1))
    )
    pos = torch.arange(T, device=q.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = torch.cos(freqs).to(dtype=q.dtype).view(1, 1, T, half)
    sin = torch.sin(freqs).to(dtype=q.dtype).view(1, 1, T, half)

    def _rot(t: Tensor) -> Tensor:
        t1, t2 = t[..., :half], t[..., half:]
        return torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)

    return _rot(q), _rot(k)


class TemporalSelfAttention(nn.Module):
    """Multi-head self-attention across frames T per joint with 1D temporal RoPE."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(self, x: Tensor) -> Tensor:
        B, T, J, D = x.shape
        x_bj = x.permute(0, 2, 1, 3).reshape(B * J, T, D)
        qkv = self.qkv(x_bj).reshape(B * J, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q, k = _apply_temporal_rope(q, k)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).reshape(B, J, T, D).permute(0, 2, 1, 3).contiguous()
        return self.out_proj(out)


class KinematicChainSidePath(nn.Module):
    """Scale 2: Kinematic-Chain Pooling side-path on even layers.

    Partition degree-2 chains deterministically -> mean-pool -> chain self-attention -> gated broadcast.
    Optionally returns pooled chain latents `(B, T, C, d_chain)` for paired twin consistency loss.
    """

    def __init__(self, d_model: int, d_chain: int = 256, num_heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_chain % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_chain // num_heads
        self.norm_in = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_chain)
        self.qkv = nn.Linear(d_chain, 3 * d_chain)
        self.attn_out = nn.Linear(d_chain, d_chain)
        self.out_proj = nn.Linear(d_chain, d_model)
        self.gate = nn.Parameter(torch.zeros(d_model))
        self.dropout = dropout

    def forward(
        self,
        x: Tensor,
        pool_weights: Tensor,
        broadcast_mat: Tensor,
        chain_attn_bias: Tensor,
    ) -> tuple[Tensor, Tensor]:
        B, T, J, _ = x.shape
        C = pool_weights.shape[1]
        h = self.in_proj(self.norm_in(x))
        Dc = h.shape[-1]

        pw = pool_weights.to(dtype=h.dtype).unsqueeze(1)
        h_c = torch.matmul(pw, h).reshape(B * T, C, Dc)

        qkv = self.qkv(h_c).reshape(B * T, C, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if T == 1:
            cbias = chain_attn_bias
        else:
            cbias = chain_attn_bias.unsqueeze(1).expand(B, T, 1, 1, C).reshape(B * T, 1, 1, C)

        c_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=cbias.to(dtype=q.dtype), dropout_p=self.dropout if self.training else 0.0
        )
        chain_latent = self.attn_out(c_out.transpose(1, 2).reshape(B, T, C, Dc))

        bm = broadcast_mat.to(dtype=chain_latent.dtype).unsqueeze(1)
        j_out = self.out_proj(torch.matmul(bm, chain_latent))
        gate = torch.tanh(self.gate).to(dtype=j_out.dtype).view(1, 1, 1, -1)
        return x + gate * j_out, chain_latent


class RigFlowBlock(nn.Module):
    """Factorized Spatial + (Even-Layer Chain Side-Path) + Temporal + SwiGLU block with AdaLN-Zero."""

    def __init__(self, cfg: ModelConfig, use_chain_sidepath: bool) -> None:
        super().__init__()
        D = cfg.d_model
        self.norm_spatial = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.spatial_attn = SpatialSelfAttention(D, cfg.num_heads, dropout=cfg.dropout)

        self.chain_sidepath = (
            KinematicChainSidePath(D, cfg.d_chain, cfg.chain_heads, dropout=cfg.dropout)
            if use_chain_sidepath
            else None
        )

        self.norm_temporal = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.temporal_attn = TemporalSelfAttention(D, cfg.num_heads, dropout=cfg.dropout)

        self.norm_ffn = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.ffn = SwiGLUFFN(D, cfg.d_ff, dropout=cfg.dropout)

        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(D, 9 * D),
        )
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)
        self.grad_checkpoint: bool = False

    def _forward_core(
        self,
        x: Tensor,
        cond: Tensor,
        spatial_bias: Tensor,
        pool_w: Tensor | None,
        bcast_m: Tensor | None,
        c_bias: Tensor | None,
    ) -> tuple[Tensor, Tensor | None]:
        # cond: (B, 1, D) when T==1 or (B, T, D) when T>1 -> modulations broadcast over (B, 1|T, 1, D)
        mod = self.adaLN(cond).unsqueeze(2)
        (
            shift_s, scale_s, gate_s,
            shift_t, scale_t, gate_t,
            shift_f, scale_f, gate_f,
        ) = mod.chunk(9, dim=-1)

        # 1. Spatial Attention across joints with Geodesic Graph Attention Bias
        h_s = _modulate(self.norm_spatial(x), shift_s, scale_s)
        x = x + gate_s * self.spatial_attn(h_s, spatial_bias)

        # 2. Even-layer Kinematic-Chain Pooling side-path
        chain_latent: Tensor | None = None
        if (
            self.chain_sidepath is not None
            and pool_w is not None
            and bcast_m is not None
            and c_bias is not None
        ):
            x, chain_latent = self.chain_sidepath(x, pool_w, bcast_m, c_bias)

        # 3. Dual-speed Temporal Attention — bypassed cleanly when T == 1
        if x.shape[1] > 1:
            h_t = _modulate(self.norm_temporal(x), shift_t, scale_t)
            x = x + gate_t * self.temporal_attn(h_t)

        # 4. SwiGLU FFN
        h_f = _modulate(self.norm_ffn(x), shift_f, scale_f)
        x = x + gate_f * self.ffn(h_f)
        return x, chain_latent

    def _forward_chain(
        self,
        x: Tensor,
        cond: Tensor,
        spatial_bias: Tensor,
        pool_w: Tensor,
        bcast_m: Tensor,
        c_bias: Tensor,
    ) -> tuple[Tensor, Tensor]:
        out_h, out_c = self._forward_core(x, cond, spatial_bias, pool_w, bcast_m, c_bias)
        assert out_c is not None
        return out_h, out_c

    def _forward_plain(self, x: Tensor, cond: Tensor, spatial_bias: Tensor) -> Tensor:
        out_h, _ = self._forward_core(x, cond, spatial_bias, None, None, None)
        return out_h

    def forward(
        self,
        x: Tensor,
        cond: Tensor,
        spatial_bias: Tensor,
        chain_tensors: tuple[Tensor, Tensor, Tensor] | None,
    ) -> tuple[Tensor, Tensor | None]:
        use_ckpt = self.grad_checkpoint and self.training and torch.is_grad_enabled()
        if self.chain_sidepath is not None and chain_tensors is not None:
            pool_w, bcast_m, c_bias = chain_tensors
            if use_ckpt:
                return _torch_checkpoint(
                    self._forward_chain,
                    x,
                    cond,
                    spatial_bias,
                    pool_w,
                    bcast_m,
                    c_bias,
                    use_reentrant=False,
                )
            return self._forward_chain(x, cond, spatial_bias, pool_w, bcast_m, c_bias)
        if use_ckpt:
            out_h = _torch_checkpoint(
                self._forward_plain,
                x,
                cond,
                spatial_bias,
                use_reentrant=False,
            )
            return out_h, None
        return self._forward_plain(x, cond, spatial_bias), None


class RigFlowTransformer(nn.Module):
    """Single Unified Masked Rectified Flow Transformer (`pilot_l4` ~25M / `full_a100` ~55M).

    Predicts the Rectified Flow velocity field v_theta(x_tau, c, tau) of shape (B, T, J, 13).
    """

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        D = self.cfg.d_model

        # Per-joint semantic role embedding (12 classes -> 16 dims) concatenated onto c
        self.joint_role_embed = nn.Embedding(self.cfg.num_joint_roles, self.cfg.joint_role_embed_dim)
        nn.init.normal_(self.joint_role_embed.weight, std=0.02)
        with torch.no_grad():
            self.joint_role_embed.weight[0].zero_()  # 0=unknown maps cleanly to zero

        in_dim = self.cfg.state_dim + self.cfg.cond_dim + self.cfg.joint_role_embed_dim
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        self.time_embed = SinusoidalTimeEmbedding(self.cfg.time_embed_dim, D)
        self.rig_embed = GlobalRigEmbedding(REST_FEAT_DIM, D)

        # Lightweight global tag embeddings summed into AdaLN-Zero
        self.morph_embed = nn.Embedding(self.cfg.num_morphologies, D)
        self.build_embed = nn.Embedding(self.cfg.num_builds, D)
        nn.init.normal_(self.morph_embed.weight, std=0.02)
        nn.init.normal_(self.build_embed.weight, std=0.02)
        with torch.no_grad():
            self.morph_embed.weight[0].zero_()  # 0=none -> exact zero
            self.build_embed.weight[0].zero_()  # 0=none -> exact zero

        self.anim_tag_proj = nn.Linear(self.cfg.num_anim_tags, D, bias=False)
        nn.init.normal_(self.anim_tag_proj.weight, std=0.02)

        # Per-frame target root velocity conditioning (strictly zeroed when T == 1)
        self.root_vel_proj = nn.Sequential(
            nn.Linear(4, self.cfg.root_vel_hidden, bias=False),
            nn.SiLU(),
            nn.Linear(self.cfg.root_vel_hidden, D, bias=False),
        )
        nn.init.zeros_(self.root_vel_proj[2].weight)

        self.geo_bias = GeodesicGraphAttentionBias(
            num_heads=self.cfg.num_heads,
            num_relations=self.cfg.num_relations,
            hidden=self.cfg.geo_bias_hidden,
        )

        self.blocks = nn.ModuleList(
            [RigFlowBlock(self.cfg, use_chain_sidepath=(i % 2 == 0)) for i in range(self.cfg.num_layers)]
        )

        self.final_norm = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(D, 2 * D),
        )
        self.out_proj = nn.Linear(D, self.cfg.state_dim)
        nn.init.zeros_(self.final_adaLN[1].weight)
        nn.init.zeros_(self.final_adaLN[1].bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.grad_checkpoint: bool = False
        self._blocks_compiled: bool = False

    def set_grad_checkpointing(self, enabled: bool = True) -> None:
        """Enable or disable activation checkpointing across Transformer blocks."""
        flag = bool(enabled)
        self.grad_checkpoint = flag
        for blk in self.blocks:
            blk.grad_checkpoint = flag

    def compile_blocks(self, **compile_kwargs: Any) -> None:
        """Compile each RigFlowBlock in-place outside its internal activation checkpoint.

        Applying ``torch.compile`` per-block around each block's internal ``checkpoint`` call
        (the PyTorch/TorchTitan pattern) gives:
          1. AOTAutograd-paired forward + recompute backward per block (eliminates runtime
             ``CheckpointError`` and backward-thread ``num_threads`` recompiles).
          2. Strict 1-block peak recomputation VRAM (eager autograd frees Block i before Block i-1,
             unlike whole-model compile which can hoist all 8 blocks' recomputations simultaneously).
          3. Identical ``state_dict`` keys and ~8x faster compilation.
        """
        for blk in self.blocks:
            blk.compile(**compile_kwargs)
        self._blocks_compiled = True

    def num_parameters(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only))

    @staticmethod
    def _build_chain_tensors(
        chain_ids: Tensor,
        joint_mask: Tensor | None,
        max_chains: int | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        B, J = chain_ids.shape
        device = chain_ids.device
        if max_chains is not None:
            c_max = max_chains
        elif torch.compiler.is_compiling():
            # Avoid data-dependent Tensor.item() graph break under torch.compile:
            # a J-joint tree has at most J chains.
            c_max = J
        else:
            c_max = int(chain_ids.max().clamp(min=0).item()) + 1
        c_range = torch.arange(c_max, device=device, dtype=chain_ids.dtype)

        mem = chain_ids.unsqueeze(1) == c_range.view(1, c_max, 1)
        if joint_mask is not None:
            mem = mem & joint_mask.unsqueeze(1)
        mem_f = mem.to(torch.float32)

        counts = mem_f.sum(dim=-1, keepdim=True)
        pool_weights = mem_f / counts.clamp(min=1.0)
        broadcast_mat = mem_f.transpose(1, 2)

        valid_chain = counts.squeeze(-1) > 0.5
        chain_bias = torch.zeros((B, 1, 1, c_max), dtype=torch.float32, device=device)
        chain_bias = chain_bias.masked_fill((~valid_chain).unsqueeze(1).unsqueeze(2), -1e4)
        return pool_weights, broadcast_mat, chain_bias

    def precompute_static_context(
        self,
        rest_feat: Tensor,
        d_geo: Tensor,
        d_euc: Tensor,
        rel_type: Tensor,
        chain_ids: Tensor,
        joint_mask: Tensor | None = None,
        joint_role_ids: Tensor | None = None,
        max_chains: int | None = None,
    ) -> RigStaticContext:
        """Precompute rig-static embeddings, spatial bias, and chain matrices once per rig."""
        B, J, _ = rest_feat.shape
        e_rig = self.rig_embed(rest_feat, joint_mask=joint_mask)
        spatial_bias = self.geo_bias(d_geo, d_euc, rel_type)
        if joint_mask is not None:
            spatial_bias = spatial_bias.masked_fill((~joint_mask).unsqueeze(1).unsqueeze(2), -1e4)
        chain_tensors = self._build_chain_tensors(chain_ids, joint_mask, max_chains=max_chains)
        if joint_role_ids is None:
            role_emb = torch.zeros(
                (B, J, self.cfg.joint_role_embed_dim), device=rest_feat.device, dtype=e_rig.dtype
            )
        else:
            role_emb = self.joint_role_embed(joint_role_ids.clamp(0, self.cfg.num_joint_roles - 1)).to(
                dtype=e_rig.dtype
            )
        return RigStaticContext(
            e_rig=e_rig,
            spatial_bias=spatial_bias,
            chain_tensors=chain_tensors,
            role_emb=role_emb,
        )

    def forward(
        self,
        x_tau: Tensor,
        c: Tensor,
        tau: Tensor,
        d_geo: Tensor,
        d_euc: Tensor,
        rel_type: Tensor,
        chain_ids: Tensor,
        joint_mask: Tensor | None = None,
        max_chains: int | None = None,
        rig_morphology_id: Tensor | None = None,
        rig_build_id: Tensor | None = None,
        anim_tags: Tensor | None = None,
        joint_role_ids: Tensor | None = None,
        target_root_vel: Tensor | None = None,
        mask_root_vel: Tensor | None = None,
        static_ctx: RigStaticContext | None = None,
        return_chain_latents: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Forward velocity prediction v_theta(x_tau, c, tau) of shape (B, T, J, 13)."""
        B, T, J, _ = x_tau.shape

        if static_ctx is None:
            eff_max_chains = (
                max_chains if max_chains is not None else (J if self._blocks_compiled else None)
            )
            static_ctx = self.precompute_static_context(
                rest_feat=c[:, 0, :, COND_REST_SLICE].contiguous(),
                d_geo=d_geo,
                d_euc=d_euc,
                rel_type=rel_type,
                chain_ids=chain_ids,
                joint_mask=joint_mask,
                joint_role_ids=joint_role_ids,
                max_chains=eff_max_chains,
            )

        # Global AdaLN-Zero conditioning: c_global = e_tau + e_rig + e_rig_tag + e_anim_tag (+ e_root_vel)
        cond_global = self.time_embed(tau) + static_ctx.e_rig  # (B, D)
        if rig_morphology_id is not None:
            cond_global = cond_global + self.morph_embed(
                rig_morphology_id.clamp(0, self.cfg.num_morphologies - 1)
            )
        if rig_build_id is not None:
            cond_global = cond_global + self.build_embed(
                rig_build_id.clamp(0, self.cfg.num_builds - 1)
            )
        if anim_tags is not None:
            cond_global = cond_global + self.anim_tag_proj(anim_tags.to(dtype=cond_global.dtype))

        cond = cond_global.unsqueeze(1)  # (B, 1, D)
        # Per-frame target_root_vel conditioning — strictly zeroed & skipped when T == 1
        if T > 1 and target_root_vel is not None:
            m_rv = (
                mask_root_vel.to(dtype=cond.dtype)
                if mask_root_vel is not None
                else torch.ones((B, T, 1), device=x_tau.device, dtype=cond.dtype)
            )
            rv_in = torch.cat([target_root_vel.to(dtype=cond.dtype) * m_rv, m_rv], dim=-1)  # (B, T, 4)
            e_rv = self.root_vel_proj(rv_in) * m_rv  # (B, T, D)
            cond = cond + e_rv

        role_exp = static_ctx.role_emb.to(dtype=x_tau.dtype).unsqueeze(1).expand(B, T, J, -1)
        h = self.in_proj(torch.cat([x_tau, c.to(dtype=x_tau.dtype), role_exp], dim=-1))

        chain_latents_list: list[Tensor] = []
        for blk in self.blocks:
            ct = static_ctx.chain_tensors if blk.chain_sidepath is not None else None
            h, c_lat = blk(h, cond, static_ctx.spatial_bias, ct)
            if return_chain_latents and c_lat is not None:
                chain_latents_list.append(c_lat)

        shift_out, scale_out = self.final_adaLN(cond).unsqueeze(2).chunk(2, dim=-1)
        h = _modulate(self.final_norm(h), shift_out, scale_out)
        v_pred = self.out_proj(h)

        if joint_mask is not None:
            v_pred = v_pred * joint_mask.to(dtype=v_pred.dtype).unsqueeze(1).unsqueeze(-1)

        if return_chain_latents:
            # (B, L_even, T, C, d_chain)
            stacked = torch.stack(chain_latents_list, dim=1)
            return v_pred, stacked
        return v_pred

    @torch.no_grad()
    def sample_euler(
        self,
        c: Tensor,
        d_geo: Tensor,
        d_euc: Tensor,
        rel_type: Tensor,
        chain_ids: Tensor,
        joint_mask: Tensor | None = None,
        num_steps: int = 4,
        x_init: Tensor | None = None,
        tau_start: float = 0.0,
        clamp_keyframes: bool = True,
        max_chains: int | None = None,
        rig_morphology_id: Tensor | None = None,
        rig_build_id: Tensor | None = None,
        anim_tags: Tensor | None = None,
        joint_role_ids: Tensor | None = None,
        target_root_vel: Tensor | None = None,
        mask_root_vel: Tensor | None = None,
        static_ctx: RigStaticContext | None = None,
    ) -> Tensor:
        """Fast Euler Rectified Flow sampler for Auto-Poser (4-6 steps cold / 2-3 warm-started).

        CFG is intentionally disabled here to stay well below the <33ms live budget.
        """
        B, T, J, _ = c.shape
        device = c.device
        dtype = c.dtype

        if static_ctx is None:
            eff_max_chains = (
                max_chains if max_chains is not None else (J if self._blocks_compiled else None)
            )
            static_ctx = self.precompute_static_context(
                rest_feat=c[:, 0, :, COND_REST_SLICE].contiguous(),
                d_geo=d_geo,
                d_euc=d_euc,
                rel_type=rel_type,
                chain_ids=chain_ids,
                joint_mask=joint_mask,
                joint_role_ids=joint_role_ids,
                max_chains=eff_max_chains,
            )

        eps_0 = (
            torch.randn((B, T, J, self.cfg.state_dim), device=device, dtype=dtype)
            if x_init is None
            else x_init.clone()
        )
        if joint_mask is not None:
            eps_0 = eps_0 * joint_mask.view(B, 1, J, 1).to(dtype=dtype)
        x = eps_0.clone()

        mask_pos = c[..., COND_MASK_POS_IDX : COND_MASK_POS_IDX + 1]
        mask_rot = c[..., COND_MASK_ROT_IDX : COND_MASK_ROT_IDX + 1]
        mask_kf = c[..., COND_MASK_KF_IDX : COND_MASK_KF_IDX + 1]
        target_pos = c[..., COND_TARGET_POS_SLICE].to(dtype=dtype)
        target_rot = c[..., COND_TARGET_ROT_SLICE].to(dtype=dtype)
        kf_p = (mask_kf * mask_pos) > 0.5
        kf_r = (mask_kf * mask_rot) > 0.5

        dt = (1.0 - tau_start) / float(num_steps)
        for step in range(num_steps):
            tau_val = tau_start + step * dt
            tau_next = tau_start + (step + 1) * dt
            tau = torch.full((B,), tau_val, device=device, dtype=torch.float32)
            v = self.forward(
                x, c, tau, d_geo, d_euc, rel_type, chain_ids, joint_mask,
                max_chains=max_chains,
                rig_morphology_id=rig_morphology_id,
                rig_build_id=rig_build_id,
                anim_tags=anim_tags,
                joint_role_ids=joint_role_ids,
                target_root_vel=target_root_vel,
                mask_root_vel=mask_root_vel,
                static_ctx=static_ctx,
            )
            x = x + dt * v
            if clamp_keyframes and T > 1:
                bridge_pos = (1.0 - tau_next) * eps_0[..., POS_SLICE] + tau_next * target_pos
                bridge_rot = (1.0 - tau_next) * eps_0[..., ROT_SLICE] + tau_next * target_rot
                x[..., POS_SLICE] = torch.where(kf_p, bridge_pos, x[..., POS_SLICE])
                x[..., ROT_SLICE] = torch.where(kf_r, bridge_rot, x[..., ROT_SLICE])

        if T == 1:
            x[:, 0, ROOT_JOINT_IDX, POS_SLICE] = 0.0
        if joint_mask is not None:
            x = x * joint_mask.view(B, 1, J, 1).to(dtype=x.dtype)
        return x

    @torch.no_grad()
    def sample_heun(
        self,
        c: Tensor,
        d_geo: Tensor,
        d_euc: Tensor,
        rel_type: Tensor,
        chain_ids: Tensor,
        joint_mask: Tensor | None = None,
        num_steps: int = 30,
        x_init: Tensor | None = None,
        clamp_keyframes: bool = True,
        clamp_sparse_pins: bool = False,
        max_chains: int | None = None,
        rig_morphology_id: Tensor | None = None,
        rig_build_id: Tensor | None = None,
        anim_tags: Tensor | None = None,
        joint_role_ids: Tensor | None = None,
        target_root_vel: Tensor | None = None,
        mask_root_vel: Tensor | None = None,
        cfg_scale: float = 1.0,
        static_ctx: RigStaticContext | None = None,
    ) -> Tensor:
        """2nd-order Heun Rectified Flow sampler for offline In-Betweener (30-50 steps).

        Supports exact Rectified Flow bridge replacement hard-clamping on keyframes/pins
        and optional Classifier-Free Guidance (CFG) over rig/anim/root_vel tags (`cfg_scale=1.0`
        uses a single forward pass with exact equivalence).
        """
        B, T, J, _ = c.shape
        device = c.device
        dtype = c.dtype

        if static_ctx is None:
            eff_max_chains = (
                max_chains if max_chains is not None else (J if self._blocks_compiled else None)
            )
            static_ctx = self.precompute_static_context(
                rest_feat=c[:, 0, :, COND_REST_SLICE].contiguous(),
                d_geo=d_geo,
                d_euc=d_euc,
                rel_type=rel_type,
                chain_ids=chain_ids,
                joint_mask=joint_mask,
                joint_role_ids=joint_role_ids,
                max_chains=eff_max_chains,
            )

        eps_0 = (
            torch.randn((B, T, J, self.cfg.state_dim), device=device, dtype=dtype)
            if x_init is None
            else x_init.clone()
        )
        if joint_mask is not None:
            eps_0 = eps_0 * joint_mask.view(B, 1, J, 1).to(dtype=dtype)
        x = eps_0.clone()

        mask_pos = c[..., COND_MASK_POS_IDX : COND_MASK_POS_IDX + 1]
        mask_rot = c[..., COND_MASK_ROT_IDX : COND_MASK_ROT_IDX + 1]
        mask_kf = c[..., COND_MASK_KF_IDX : COND_MASK_KF_IDX + 1]
        target_pos = c[..., COND_TARGET_POS_SLICE].to(dtype=dtype)
        target_rot = c[..., COND_TARGET_ROT_SLICE].to(dtype=dtype)

        if clamp_sparse_pins:
            clamp_p = mask_pos > 0.5
            clamp_r = mask_rot > 0.5
        else:
            clamp_p = (mask_kf * mask_pos) > 0.5
            clamp_r = (mask_kf * mask_rot) > 0.5

        use_cfg = abs(cfg_scale - 1.0) > 1e-6 and T > 1

        def _predict_v(state: Tensor, tau_t: Tensor) -> Tensor:
            v_cond = self.forward(
                state, c, tau_t, d_geo, d_euc, rel_type, chain_ids, joint_mask,
                max_chains=max_chains,
                rig_morphology_id=rig_morphology_id,
                rig_build_id=rig_build_id,
                anim_tags=anim_tags,
                joint_role_ids=joint_role_ids,
                target_root_vel=target_root_vel,
                mask_root_vel=mask_root_vel,
                static_ctx=static_ctx,
            )
            if not use_cfg:
                return v_cond
            # Unconditional pass drops rig/anim/root_vel tags while preserving rig geometry & pins
            v_uncond = self.forward(
                state, c, tau_t, d_geo, d_euc, rel_type, chain_ids, joint_mask,
                max_chains=max_chains,
                rig_morphology_id=None,
                rig_build_id=None,
                anim_tags=None,
                joint_role_ids=joint_role_ids,
                target_root_vel=None,
                mask_root_vel=None,
                static_ctx=static_ctx,
            )
            return v_uncond + cfg_scale * (v_cond - v_uncond)

        def _clamp_bridge(state: Tensor, tau_t: float) -> Tensor:
            if not ((clamp_keyframes or clamp_sparse_pins) and T > 1):
                return state
            out = state.clone()
            bridge_pos = (1.0 - tau_t) * eps_0[..., POS_SLICE] + tau_t * target_pos
            bridge_rot = (1.0 - tau_t) * eps_0[..., ROT_SLICE] + tau_t * target_rot
            out[..., POS_SLICE] = torch.where(clamp_p, bridge_pos, out[..., POS_SLICE])
            out[..., ROT_SLICE] = torch.where(clamp_r, bridge_rot, out[..., ROT_SLICE])
            return out

        dt = 1.0 / float(num_steps)
        for step in range(num_steps):
            t0 = step * dt
            t1 = (step + 1) * dt
            tau0 = torch.full((B,), t0, device=device, dtype=torch.float32)
            v0 = _predict_v(x, tau0)
            x_pred = _clamp_bridge(x + dt * v0, t1)
            if step < num_steps - 1:
                tau1 = torch.full((B,), t1, device=device, dtype=torch.float32)
                v1 = _predict_v(x_pred, tau1)
                x = _clamp_bridge(x + 0.5 * dt * (v0 + v1), t1)
            else:
                x = x_pred

        if T == 1:
            x[:, 0, ROOT_JOINT_IDX, POS_SLICE] = 0.0
        if joint_mask is not None:
            x = x * joint_mask.view(B, 1, J, 1).to(dtype=x.dtype)
        return x
