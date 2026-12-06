"""
JEPA-family observation objectives (no pixel reconstruction in the latent loss).

Targets are embeddings of an EMA copy of the encoder (+ projector), never
gradients (stop-grad), as in BYOL / I-JEPA / V-JEPA.  Two modes:

  'jepa'  Joint-Embedding Predictive Architecture
          - posterior predictor:  (h_t, z_t)  → ē_t   (context = latent state)
          - prior predictor:      h_t          → ē_t   (one-step-ahead, before o_t)
  'nepa'  Next-Embedding Prediction (autoregressive, multi-step)
          - from every posterior state (h_t, z_t) roll the RSSM prior K steps
            with the real actions and predict ē_{t+1..t+K}; gradients train the
            GRU/prior so that *future* embeddings (enemy motion) become predictable.

Collapse guards: EMA target + stop-grad + predictor (BYOL) and a VICReg-style
variance hinge on the online projection.  The task heads (reward / continue /
hazard) also shape the encoder.  An auxiliary decoder trained on detached
features keeps dream videos available without influencing the representation.
"""
import copy
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import MLP, CNNDecoder
from .representation import RepresentationObjective, register_representation


def _pred_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """2 - 2cos on L2-normalised vectors, per element (…,)."""
    return (F.normalize(pred, dim=-1) - F.normalize(target, dim=-1)).pow(2).sum(-1)


class JEPAObjective(RepresentationObjective):
    def __init__(self, cfg, encoder: nn.Module, rssm: nn.Module, obs_channels: int,
                 mode: str = 'jepa'):
        super().__init__()
        assert mode in ('jepa', 'nepa')
        self.name  = mode
        self.mode  = mode
        self.cfg   = cfg
        # shared modules owned by the agent: keep them out of this module's registry
        object.__setattr__(self, 'rssm', rssm)             # used for NEPA rollouts
        object.__setattr__(self, 'online_encoder', encoder)
        P = cfg.jepa_proj_dim
        self.online_proj = nn.Sequential(nn.Linear(encoder.embed_dim, P), nn.LayerNorm(P))
        self.target_encoder = copy.deepcopy(encoder)
        self.target_proj    = copy.deepcopy(self.online_proj)
        for p in list(self.target_encoder.parameters()) + list(self.target_proj.parameters()):
            p.requires_grad_(False)
        self.post_pred  = MLP(rssm.feat_dim, P, cfg.units, 2)
        self.prior_pred = MLP(rssm.deter, P, cfg.units, 2)
        self.steps      = 1 if mode == 'jepa' else cfg.nepa_steps
        self.aux_decoder = CNNDecoder(rssm.feat_dim, obs_channels, cfg.cnn_depth) if cfg.aux_decoder else None

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]   # targets are frozen

    # ── targets ───────────────────────────────────────────────────────────────
    @torch.no_grad()
    def targets(self, obs: torch.Tensor) -> torch.Tensor:
        return self.target_proj(self.target_encoder(obs))          # (B,T,P)

    @torch.no_grad()
    def update_target(self) -> None:
        tau = self.cfg.jepa_tau
        for on, tg in ((self.online_encoder, self.target_encoder), (self.online_proj, self.target_proj)):
            for p, tp in zip(on.parameters(), tg.parameters()):
                tp.lerp_(p, tau)

    # ── loss ──────────────────────────────────────────────────────────────────
    def loss(self, obs: torch.Tensor, embeds: torch.Tensor, hs: torch.Tensor,
             zs: torch.Tensor, feats: torch.Tensor, act_oh: torch.Tensor,
             is_first: Optional[torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        cfg = self.cfg
        B, T, _ = embeds.shape
        tgt = self.targets(obs)                                           # (B,T,P) no grad
        first = torch.zeros(B, T, device=obs.device) if is_first is None else is_first

        # variance hinge on the online projection (collapse guard)
        p_on = self.online_proj(embeds).reshape(B * T, -1)
        std  = (p_on.var(0) + 1e-4).sqrt()
        var_loss = F.relu(1.0 - std).mean()

        # posterior-side prediction (jepa only)
        if self.mode == 'jepa':
            post_loss = _pred_loss(self.post_pred(feats), tgt).mean()
        else:
            post_loss = torch.zeros((), device=obs.device)

        # prior-side / next-embedding prediction, K open-loop steps through the RSSM
        K = self.steps
        if K == 1:
            pred_loss = _pred_loss(self.prior_pred(hs), tgt)                   # (B,T)
            valid = torch.ones_like(pred_loss)
            pred_loss = (pred_loss * valid).mean()
        else:
            n_start = T - K
            h = hs[:, :n_start].reshape(B * n_start, -1)
            z = zs[:, :n_start].reshape(B * n_start, -1)
            losses, masks = [], []
            alive = torch.ones(B * n_start, device=obs.device)
            for k in range(1, K + 1):
                a = act_oh[:, k:k + n_start].reshape(B * n_start, -1)         # action that produced o_{t+k}
                h = self.rssm.seq_step(z, a, h)
                alive = alive * (1.0 - first[:, k:k + n_start].reshape(-1))   # stop at episode boundary
                target_k = tgt[:, k:k + n_start].reshape(B * n_start, -1)
                losses.append(_pred_loss(self.prior_pred(h), target_k))
                masks.append(alive)
                z = self.rssm.st_sample(self.rssm.prior_logits(h))
            losses = torch.stack(losses, 1); masks = torch.stack(masks, 1)     # (N,K)
            pred_loss = (losses * masks).sum() / masks.sum().clamp(min=1.0)

        obj = cfg.jepa_scale * (pred_loss + 0.5 * post_loss) + cfg.jepa_var_scale * var_loss
        metrics = {'wm_jepa': pred_loss.item(), 'wm_var': var_loss.item(),
                   'wm_tstd': tgt.reshape(B * T, -1).std(0).mean().item()}
        if self.mode == 'jepa':
            metrics['wm_jepa_post'] = post_loss.item()

        # auxiliary decoder for visualisation only (detached features)
        if self.aux_decoder is not None:
            recon = self.aux_decoder(feats.detach())
            recon_loss = ((recon - obs) ** 2).sum((-3, -2, -1)).mean()
            obj = obj + recon_loss
            metrics['wm_recon'] = recon_loss.item()
        return obj, metrics

    def decode(self, feat: torch.Tensor) -> Optional[torch.Tensor]:
        return None if self.aux_decoder is None else self.aux_decoder(feat)


@register_representation('jepa')
def _make_jepa(cfg, encoder, rssm, obs_channels) -> JEPAObjective:
    return JEPAObjective(cfg, encoder, rssm, obs_channels, mode='jepa')


@register_representation('nepa')
def _make_nepa(cfg, encoder, rssm, obs_channels) -> JEPAObjective:
    return JEPAObjective(cfg, encoder, rssm, obs_channels, mode='nepa')
