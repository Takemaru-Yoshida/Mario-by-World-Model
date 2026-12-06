"""
Observation-representation objectives for the world model (registry + factory).

The RSSM latent (h_t, z_t) must be trained to carry information about o_t.
Two families are provided, selected by ``DreamerConfig.repr``:

  'vae'   reconstruction (pixel decoder)                 → dreamer/repr_vae.py
  'jepa'  joint-embedding prediction of an EMA target    → dreamer/repr_jepa.py
  'nepa'  next-embedding prediction (multi-step, prior)  → dreamer/repr_jepa.py

Every objective is an ``nn.Module`` implementing :class:`RepresentationObjective`.
"""
import importlib
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn


class RepresentationObjective(nn.Module):
    """Interface every observation objective implements."""

    name: str = 'base'

    def loss(self, obs: torch.Tensor, embeds: torch.Tensor, hs: torch.Tensor,
             zs: torch.Tensor, feats: torch.Tensor, act_oh: torch.Tensor,
             is_first: Optional[torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Return (scaled loss, metrics). Shapes: obs (B,T,C,H,W), embeds (B,T,E),
        hs (B,T,deter), zs (B,T,stoch_dim), feats (B,T,F), act_oh (B,T,A)."""
        raise NotImplementedError

    def update_target(self) -> None:
        """Called after each world-model optimizer step (EMA targets)."""

    def decode(self, feat: torch.Tensor) -> Optional[torch.Tensor]:
        """Image from features for visualisation, or None if unavailable."""
        return None

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]


REPRESENTATION_REGISTRY: Dict[str, Callable[..., RepresentationObjective]] = {}


def register_representation(name: str):
    def decorator(factory: Callable[..., RepresentationObjective]):
        REPRESENTATION_REGISTRY[name] = factory
        return factory
    return decorator


def make_representation(cfg, encoder: nn.Module, rssm: nn.Module,
                        obs_channels: int) -> RepresentationObjective:
    """Instantiate the objective named by ``cfg.repr``."""
    for mod in ('repr_vae', 'repr_jepa'):            # importing registers the objectives
        importlib.import_module(f'{__package__}.{mod}')
    if cfg.repr not in REPRESENTATION_REGISTRY:
        raise ValueError(f'unknown repr {cfg.repr!r}; choose from {sorted(REPRESENTATION_REGISTRY)}')
    return REPRESENTATION_REGISTRY[cfg.repr](cfg, encoder, rssm, obs_channels)
