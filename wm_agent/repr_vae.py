"""Reconstruction ('VAE'-style) observation objective: decode pixels from (h, z)."""
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .models import CNNDecoder
from .representation import RepresentationObjective, register_representation


class ReconstructionObjective(RepresentationObjective):
    """Sum-of-squares pixel reconstruction (DreamerV3 image loss)."""

    name = 'vae'

    def __init__(self, cfg, feat_dim: int, obs_channels: int):
        super().__init__()
        self.scale   = cfg.recon_scale
        self.decoder = CNNDecoder(feat_dim, obs_channels, cfg.cnn_depth)

    def loss(self, obs: torch.Tensor, embeds: torch.Tensor, hs: torch.Tensor,
             zs: torch.Tensor, feats: torch.Tensor, act_oh: torch.Tensor,
             is_first: Optional[torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        recon = self.decoder(feats)
        recon_loss = ((recon - obs) ** 2).sum((-3, -2, -1)).mean()
        return self.scale * recon_loss, {'wm_recon': recon_loss.item()}

    def decode(self, feat: torch.Tensor) -> Optional[torch.Tensor]:
        return self.decoder(feat)


@register_representation('vae')
def _make_vae(cfg, encoder: nn.Module, rssm: nn.Module, obs_channels: int) -> ReconstructionObjective:
    return ReconstructionObjective(cfg, rssm.feat_dim, obs_channels)
