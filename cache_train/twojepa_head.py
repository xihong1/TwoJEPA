# TwoJEPA: hierarchical ThinkJEPA (top) + inverse-dynamics JEPA (bottom)
# Copyright (c) 2026. New research prototype built on the ThinkJEPA release.
# SPDX-style identifier: LicenseRef-ThinkJEPA-Attribution
#
# The bottom head is the ONLY trainable module.  It consumes frozen V-JEPA
# frame latents (precomputed in the causal cache) and implements a per-step
# latent transition model:
#
#   state_t   = StateProj( mean_patch( z_t ) )        (z_t = frozen V-JEPA latent)
#   guide_t   = StateProj( mean_patch( z_t ) )        (the "future frame" signal)
#   [h_{t+1}, a_t] = Predictor( h_t ; FiLM( [h_t, guide_t, |h_t-guide_t|, h_t*guide_t] ) )
#
# where ``a_t`` is a compact 32-dim action code that a (linear) pose decoder
# maps onto a per-joint 3D residual (the "action change").  The residual is
# added to the previous pose to obtain the next absolute pose.  The FiLM
# injection mirrors ThinkJEPA's VLM->predictor FiLM (same 4-way fusion
# signature and per-layer scale/shift), except the conditioning signal is
# [current observed latent, future frame latent] instead of the VLM tokens.
#
# Action pathway (spatially aware):
#   The 256-dim *state* uses a frozen global mean projection (safe, no
#   collapse).  The *action* head additionally receives a frozen patch-level
#   projection coarse-pooled onto a 4x4 spatial grid, plus the difference
#   between the future frame's and the previous frame's spatial grid.  Mean
#   pooling alone discards *where* the hand is and moves; the coarse grid keeps
#   that location/motion cue so the inverse-dynamics head can resolve the pose
#   residual instead of collapsing to "always predict zero motion".
#
# Both projections (state_proj, patch_proj) are FROZEN (orthogonal random),
# and the next-state target is the same frozen state projection of the
# ground-truth next frame, so the latent prediction cannot collapse by
# co-adapting a trainable encoder.

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _FiLMResidualBlock(nn.Module):
    """Pre-norm residual MLP block with FiLM (scale/shift) modulation."""

    def __init__(self, hidden: int, mlp_ratio: float = 2.0):
        super().__init__()
        inner = int(hidden * mlp_ratio)
        self.norm = nn.LayerNorm(hidden, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, inner),
            nn.GELU(),
            nn.Linear(inner, hidden),
        )

    def forward(self, x, scale, shift):
        h = self.norm(x) * (1.0 + scale) + shift
        return x + self.mlp(h)


class TwoJEPABottomHead(nn.Module):
    """Inverse-dynamics / latent-transition bottom JEPA.

    Forward contract
    ----------------
    ``guide_feats``: [B, T, P, D] frozen V-JEPA latents of the frames to be
        predicted.  For the observed-window phase these are ground-truth
        frames; for the joint phase these are the top (ThinkJEPA) predictor's
        predicted future latents.
    ``init_feats``: [B, 1, P, D] latent of the frame *before* the sequence
        (the last observed frame, or frame 0 within the context window).

    Returns ``(next_h [B,T,H], pose_residual [B,T,pose_dim], raw_action
    [B,T,action_dim], guide_h [B,T,H])``.
    """

    def __init__(
        self,
        latent_dim: int = 1024,
        patch_count: int = 256,
        hidden: int = 256,
        action_dim: int = 32,
        pose_dim: int = 156,
        depth: int = 4,
        mlp_ratio: float = 2.0,
        gate_init: float = 0.0,
        spatial_token_dim: int = 64,
        spatial_grid: int = 4,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.patch_count = int(patch_count)
        self.hidden = int(hidden)
        self.action_dim = int(action_dim)
        self.pose_dim = int(pose_dim)
        self.depth = int(depth)
        self.spatial_token_dim = int(spatial_token_dim)
        self.spatial_grid = int(spatial_grid)
        self.spatial_dim = self.spatial_token_dim * self.spatial_grid * self.spatial_grid

        # Frozen orthogonal projection: frozen V-JEPA latent -> bottom state.
        self.state_proj = nn.Linear(self.latent_dim, self.hidden, bias=False)
        nn.init.orthogonal_(self.state_proj.weight)
        for param in self.state_proj.parameters():
            param.requires_grad_(False)

        # Frozen patch-level projection + coarse spatial grid pool for the
        # (spatially aware) action pathway.  Keeps *where* activations are.
        self.patch_proj = nn.Linear(self.latent_dim, self.spatial_token_dim, bias=False)
        nn.init.orthogonal_(self.patch_proj.weight)
        for param in self.patch_proj.parameters():
            param.requires_grad_(False)
        grid = int(round(math.sqrt(self.patch_count)))
        self.patch_grid = grid
        if grid * grid != self.patch_count:
            raise ValueError(
                f"patch_count={self.patch_count} is not a perfect square; "
                "cannot build the 2D spatial grid for the action pathway"
            )

        # Per-layer FiLM fusion, identical 4-way signature to ThinkJEPA.
        fusion_width = 4 * self.hidden
        self.film_norms = nn.ModuleList(
            [nn.LayerNorm(fusion_width, eps=1e-6) for _ in range(self.depth)]
        )
        self.film_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(fusion_width, self.hidden),
                    nn.GELU(),
                    nn.Linear(self.hidden, 2 * self.hidden),
                )
                for _ in range(self.depth)
            ]
        )
        # Learnable residual gate on the FiLM signal (0 => identity at init).
        self.film_gate = nn.Parameter(torch.full((self.depth,), float(gate_init)))

        self.blocks = nn.ModuleList(
            [_FiLMResidualBlock(self.hidden, mlp_ratio=mlp_ratio) for _ in range(self.depth)]
        )
        self.out_norm = nn.LayerNorm(self.hidden, eps=1e-6)
        self.hidden_out = nn.Linear(self.hidden, self.hidden)

        # Spatially aware action head: [state, future grid, (future-prev) grid].
        action_in_dim = self.hidden + 2 * self.spatial_dim
        action_hidden = max(256, self.hidden)
        self.action_norm = nn.LayerNorm(action_in_dim, eps=1e-6)
        self.action_mlp = nn.Sequential(
            nn.Linear(action_in_dim, action_hidden),
            nn.GELU(),
            nn.Linear(action_hidden, self.action_dim),
        )

        # Decode the (possibly compact) action code into a per-joint 3D pose
        # residual.  When action_dim == pose_dim this is an identity map, so
        # the model directly predicts the physical action residual.
        if self.action_dim == self.pose_dim:
            self.pose_decoder = nn.Identity()
        else:
            self.pose_decoder = nn.Linear(self.action_dim, self.pose_dim)

        self._init_trainable()

    def _init_trainable(self):
        for module in self.modules():
            if module is self.state_proj or module is self.patch_proj:
                continue
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        # Initialize the next-state head to identity so the rollout starts from
        # a persistence prior (h_{t+1} ~ h_t) and FiLM learns the delta.  The
        # action head starts near zero (no motion prior) and is driven mainly
        # by the frozen spatial-motion cue.
        nn.init.zeros_(self.hidden_out.bias)
        nn.init.eye_(self.hidden_out.weight)
        nn.init.zeros_(self.action_mlp[-1].bias)
        nn.init.trunc_normal_(self.action_mlp[-1].weight, std=0.01)
        if isinstance(self.pose_decoder, nn.Linear):
            nn.init.trunc_normal_(self.pose_decoder.weight, std=0.01)
            nn.init.zeros_(self.pose_decoder.bias)

    # ------------------------------------------------------------------ #
    # Encoding helpers
    # ------------------------------------------------------------------ #
    def encode(self, feats):
        """[B,T,P,D] or [B,P,D] -> [B,T,H] frozen-projection global state."""
        if feats.ndim == 4:
            pooled = feats.mean(dim=2)
        elif feats.ndim == 3:
            pooled = feats
        elif feats.ndim == 2:
            pooled = feats.unsqueeze(1)
        else:
            raise ValueError(f"unexpected feature rank {feats.ndim}: {tuple(feats.shape)}")
        with torch.no_grad():
            # Cache / top-predicted latents may arrive as fp16 under AMP; the
            # frozen projection is fp32, so normalise dtype here.
            proj_weight = self.state_proj.weight.float()
            out = F.linear(pooled.float(), proj_weight)
        return out

    @torch.no_grad()
    def spatial_encode(self, feats):
        """[B,T,P,D] -> [B,T, spatial_dim] coarse spatial-grid features.

        Each patch is projected by a frozen 1024->64 map, reshaped to the
        16x16 patch grid, and average-pooled onto a 4x4 grid.  This keeps a
        coarse *location* signal (which grid cell the hand activates) instead
        of collapsing it into a single global mean.
        """
        if feats.ndim != 4:
            raise ValueError(f"spatial_encode expects [B,T,P,D], got {tuple(feats.shape)}")
        b, t, p, _ = feats.shape
        z = F.linear(feats.float(), self.patch_proj.weight.float())  # [B,T,P,Cs]
        cs = self.spatial_token_dim
        gh = self.patch_grid
        z = z.reshape(b * t, p, cs).transpose(1, 2)  # [B*T, Cs, P]
        z = z.reshape(b * t, cs, gh, gh)  # [B*T, Cs, gh, gh]
        z = F.adaptive_avg_pool2d(z, (self.spatial_grid, self.spatial_grid))
        z = z.flatten(2)  # [B*T, Cs, G*G]
        z = z.transpose(1, 2).reshape(b, t, -1)  # [B,T, Cs*G*G]
        return z

    def _film(self, cur, guide, layer_index):
        signature = torch.cat(
            [
                cur,
                guide,
                (cur - guide).abs(),
                cur * guide,
            ],
            dim=-1,
        )
        signature = self.film_norms[layer_index](signature)
        scale_shift = self.film_mlps[layer_index](signature)
        scale, shift = scale_shift.chunk(2, dim=-1)
        gate = torch.tanh(self.film_gate[layer_index]).reshape(1, 1)
        return scale * gate, shift * gate

    def _step(self, cur, guide, spatial_cue):
        """One adjacent transition: (h_t, guide_t, spatial_t) -> (h_{t+1}, pose_res)."""
        x = cur
        for layer_index, block in enumerate(self.blocks):
            scale, shift = self._film(cur, guide, layer_index)
            x = block(x, scale, shift)
        x = self.out_norm(x)
        next_hidden = self.hidden_out(x)
        action_in = self.action_norm(torch.cat([x, spatial_cue], dim=-1))
        raw_action = self.action_mlp(action_in)
        pose_residual = self.pose_decoder(raw_action)
        return next_hidden, pose_residual, raw_action

    # ------------------------------------------------------------------ #
    # Rollout
    # ------------------------------------------------------------------ #
    def forward(self, guide_feats, init_feats, free_running: bool = True):
        # The bottom head is tiny; run it in fp32 regardless of the outer AMP
        # context so the latent codes and the (0.004 m scale) pose residuals
        # keep full precision and consistent dtypes across the rollout.
        device_type = guide_feats.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            guide_h = self.encode(guide_feats)  # [B,T,H]
            cur = self.encode(init_feats)
            if cur.ndim == 3:
                cur = cur[:, 0]  # [B,H]
            # Frozen spatial-motion cues: future grid + (future - previous) grid.
            spatial_guide = self.spatial_encode(guide_feats)  # [B,T,S]
            if init_feats.ndim == 3:
                prev_feats = torch.cat(
                    [init_feats.unsqueeze(1), guide_feats[:, :-1]], dim=1
                )
            else:
                prev_feats = torch.cat([init_feats, guide_feats[:, :-1]], dim=1)
            spatial_prev = self.spatial_encode(prev_feats)  # [B,T,S]
            spatial_motion = spatial_guide - spatial_prev
            steps = guide_h.shape[1]
            hidden_seq = []
            pose_seq = []
            raw_seq = []
            for t in range(steps):
                spatial_cue = torch.cat(
                    [spatial_guide[:, t], spatial_motion[:, t]], dim=-1
                )
                next_hidden, pose_residual, raw_action = self._step(
                    cur, guide_h[:, t], spatial_cue
                )
                hidden_seq.append(next_hidden)
                pose_seq.append(pose_residual)
                raw_seq.append(raw_action)
                cur = next_hidden  # free-running latent rollout
            next_hidden = torch.stack(hidden_seq, dim=1)
            pose_residual = torch.stack(pose_seq, dim=1)
            raw_action = torch.stack(raw_seq, dim=1)
        return next_hidden, pose_residual, raw_action, guide_h
