"""
Auxiliary world-model losses (v14).

object_loss
    Supervises an object head with privileged NES-RAM targets (Mario height,
    enemy slots: active / dx / dy).  The policy never sees these features; they
    only force the latent state to encode the 4-6 px enemies that a 64x64
    reconstruction / embedding loss barely weights.

overshoot_loss
    Open-loop multi-step supervision (PlaNet "latent overshooting", applied to
    the heads).  From every posterior state (h_t, z_t) the prior is rolled K
    steps with the REAL actions; reward / continue / hazard / object heads are
    trained on those prior features against the real targets at t+k.  Actor
    imagination runs on prior features only, so this directly trains the
    quantities imagination consumes (reward, death, enemy positions) to stay
    accurate several steps into the dream.
"""
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .env_wrappers import N_ENEMIES


def object_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-element object loss (...,).  pred are raw head outputs (..., OBJ_DIM)."""
    lead = pred.shape[:-1]
    mario = (pred[..., 0] - target[..., 0]) ** 2
    p = pred[..., 1:].reshape(*lead, N_ENEMIES, 3)
    t = target[..., 1:].reshape(*lead, N_ENEMIES, 3)
    active = t[..., 0]
    bce = F.binary_cross_entropy_with_logits(p[..., 0], active, reduction='none').sum(-1)
    pos = (((p[..., 1:] - t[..., 1:]) ** 2).sum(-1) * active).sum(-1)
    return mario + bce + pos


def head_losses(feats: torch.Tensor, heads: Dict[str, Optional[nn.Module]], twohot,
                rewards: torch.Tensor, dones: torch.Tensor, hazard: torch.Tensor,
                objects: Optional[torch.Tensor], hazard_scale: float,
                obj_scale: float, rew_scale: float = 1.0,
                cont_scale: float = 1.0) -> torch.Tensor:
    """Per-element head losses on `feats` (...,F) → (...), weighted like the main WM loss."""
    loss = -rew_scale * twohot.log_prob(heads['rew'](feats), rewards)
    loss = loss + cont_scale * F.binary_cross_entropy_with_logits(
        heads['con'](feats).squeeze(-1), 1.0 - dones, reduction='none')
    loss = loss + hazard_scale * F.binary_cross_entropy_with_logits(
        heads['haz'](feats).squeeze(-1), hazard, reduction='none')
    if obj_scale > 0.0 and objects is not None and heads.get('obj') is not None:
        loss = loss + obj_scale * object_loss(heads['obj'](feats), objects)
    return loss


def overshoot_loss(rssm: nn.Module, heads: Dict[str, Optional[nn.Module]], twohot,
                   hs: torch.Tensor, zs: torch.Tensor, act_oh: torch.Tensor,
                   is_first: Optional[torch.Tensor], rewards: torch.Tensor,
                   dones: torch.Tensor, hazard: torch.Tensor,
                   objects: Optional[torch.Tensor], k_steps: int,
                   hazard_scale: float, obj_scale: float,
                   rew_scale: float = 1.0, cont_scale: float = 1.0
                   ) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Mean head loss on K-step open-loop prior predictions (masked at episode ends).

    hs, zs:  (B,T,·) posterior states (gradients allowed: they train the encoder too)
    act_oh:  (B,T,A) one-hot a_{t-1};   is_first (B,T);   targets (B,T[,OBJ_DIM])
    """
    B, T, _ = hs.shape
    n = T - k_steps
    if k_steps <= 0 or n <= 0:
        return torch.zeros((), device=hs.device), {}
    first = torch.zeros(B, T, device=hs.device) if is_first is None else is_first
    h = hs[:, :n].reshape(B * n, -1)
    z = zs[:, :n].reshape(B * n, -1)
    alive = torch.ones(B * n, device=hs.device)
    total = torch.zeros((), device=hs.device)
    denom = torch.zeros((), device=hs.device)
    per_k: Dict[str, float] = {}

    def window(x: torch.Tensor, k: int) -> torch.Tensor:
        return x[:, k:k + n].reshape(B * n, *x.shape[2:])

    for k in range(1, k_steps + 1):
        h = rssm.seq_step(z, window(act_oh, k), h)          # a_{t+k-1} produced o_{t+k}
        z = rssm.st_sample(rssm.prior_logits(h))
        alive = alive * (1.0 - window(first, k))             # stop once the episode ended
        feat = torch.cat([h, z], -1)
        lk = head_losses(feat, heads, twohot, window(rewards, k), window(dones, k),
                         window(hazard, k), None if objects is None else window(objects, k),
                         hazard_scale, obj_scale, rew_scale, cont_scale)
        total = total + (lk * alive).sum()
        denom = denom + alive.sum()
        per_k[f'wm_os{k}'] = ((lk * alive).sum() / alive.sum().clamp(min=1.0)).item()
    return total / denom.clamp(min=1.0), per_k
