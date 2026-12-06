"""
DreamerV3 neural-network components (v10).

  - symlog / symexp helpers
  - TwoHot distribution for reward / value regression
  - Adaptive gradient clipping (AGC)
  - CNNEncoder / CNNDecoder (64x64)
  - MLP with LayerNorm + SiLU
  - RSSM with straight-through categorical latents, unimix, imagination
"""
import logging
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ── Utility ───────────────────────────────────────────────────────────────────

def symlog(x: torch.Tensor) -> torch.Tensor:
    """Symmetric log: sign(x) * log(|x|+1)."""
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x: torch.Tensor) -> torch.Tensor:
    """Inverse of symlog: sign(x) * (exp(|x|) - 1)."""
    return torch.sign(x) * (x.abs().exp() - 1.0)


def get_device(prefer: str = 'auto') -> torch.device:
    """Pick a device. prefer='cpu' forces CPU (used by collector workers)."""
    if prefer != 'auto':
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def unimix_probs(logits: torch.Tensor, mix: float) -> torch.Tensor:
    """softmax(logits) blended with (mix) uniform along the last dim."""
    probs = F.softmax(logits, dim=-1)
    if mix > 0.0:
        probs = (1.0 - mix) * probs + mix / probs.shape[-1]
    return probs


# ── TwoHot Distribution ───────────────────────────────────────────────────────

class TwoHot:
    """Two-hot encoding over symlog-spaced bins (DreamerV3 reward/value head)."""

    def __init__(self, low: float = -20.0, high: float = 20.0, num_bins: int = 255):
        self.num_bins = num_bins
        self.low      = low
        self.high     = high
        self._bins: dict = {}

    def _get_bins(self, device: torch.device) -> torch.Tensor:
        key = str(device)
        if key not in self._bins:
            self._bins[key] = torch.linspace(self.low, self.high, self.num_bins,
                                             device=device)
        return self._bins[key]

    def twohot_encode(self, x: torch.Tensor) -> torch.Tensor:
        bins = self._get_bins(x.device)
        x_sl = symlog(x).clamp(self.low, self.high)
        k    = torch.searchsorted(bins.contiguous(), x_sl.contiguous(), right=True) - 1
        k    = k.clamp(0, self.num_bins - 2)
        lo, hi = bins[k], bins[k + 1]
        w_hi = (x_sl - lo) / (hi - lo + 1e-8)
        w_lo = 1.0 - w_hi
        target = torch.zeros(*x.shape, self.num_bins, device=x.device)
        target.scatter_(-1, k.unsqueeze(-1), w_lo.unsqueeze(-1))
        target.scatter_(-1, (k + 1).unsqueeze(-1), w_hi.unsqueeze(-1))
        return target

    def log_prob(self, logits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """sum( twohot(x) * log_softmax(logits) ) along the bin dim."""
        target    = self.twohot_encode(x)
        log_probs = F.log_softmax(logits, dim=-1)
        return (target * log_probs).sum(-1)

    def mean(self, logits: torch.Tensor) -> torch.Tensor:
        bins  = self._get_bins(logits.device)
        probs = F.softmax(logits, dim=-1)
        return symexp((probs * bins).sum(-1))


# ── Adaptive Gradient Clipping ────────────────────────────────────────────────

def agc_clip_(parameters, clip: float = 0.3, eps: float = 1e-3) -> None:
    """Adaptive Gradient Clipping (Brock et al. 2021), in place."""
    for p in parameters:
        if p.grad is None:
            continue
        p_norm   = p.detach().norm(2).clamp(min=eps)
        g_norm   = p.grad.detach().norm(2)
        max_norm = clip * p_norm
        p.grad.mul_((max_norm / (g_norm + 1e-6)).clamp(max=1.0))   # branchless: no device sync


# ── CNN Encoder / Decoder ─────────────────────────────────────────────────────

class CNNEncoder(nn.Module):
    """(C, 64, 64) → embed_dim vector via 4 strided convolutions."""

    def __init__(self, in_ch: int = 1, depth: int = 32):
        super().__init__()
        d = depth
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, d,   4, 2), nn.ReLU(inplace=True),
            nn.Conv2d(d,   d*2,  4, 2), nn.ReLU(inplace=True),
            nn.Conv2d(d*2, d*4,  4, 2), nn.ReLU(inplace=True),
            nn.Conv2d(d*4, d*8,  4, 2), nn.ReLU(inplace=True),
        )
        self.embed_dim = d * 8 * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 5:
            B, T = x.shape[:2]
            e = self.net(x.reshape(B * T, *x.shape[2:])).flatten(1)
            return e.reshape(B, T, -1)
        return self.net(x).flatten(1)


class CNNDecoder(nn.Module):
    """feat_dim → (C, 64, 64), mirror of CNNEncoder."""

    def __init__(self, feat_dim: int, out_ch: int = 1, depth: int = 32):
        super().__init__()
        d = depth
        self.feat_dim = feat_dim
        self.d = d
        self.fc = nn.Linear(feat_dim, d * 8 * 4)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(d*8, d*4, 4, 2), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(d*4, d*2, 4, 2), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(d*2, d,   4, 2), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(d, out_ch, 5, 2, output_padding=1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        shape = feat.shape[:-1]
        x = self.fc(feat.reshape(-1, self.feat_dim))
        x = self.net(x.reshape(-1, self.d * 8, 2, 2))
        return x.reshape(*shape, *x.shape[1:])


# ── MLP ───────────────────────────────────────────────────────────────────────

class MLP(nn.Module):
    """Linear → LayerNorm → SiLU, repeated `depth` times, then Linear."""

    def __init__(self, in_dim: int, out_dim: int, units: int = 256, depth: int = 2):
        super().__init__()
        dims = [in_dim] + [units] * depth
        layers: List[nn.Module] = []
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i+1]), nn.LayerNorm(dims[i+1]), nn.SiLU()]
        layers.append(nn.Linear(units, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── RSSM ─────────────────────────────────────────────────────────────────────

class RSSM(nn.Module):
    """
    Recurrent State-Space Model.
      h_t = GRU(Linear(z_{t-1} ⊕ a_{t-1}), h_{t-1})
      prior  p(z_t | h_t),   posterior q(z_t | h_t, e_t)
    z is a stoch×classes straight-through one-hot (unimix-blended probs).
    """

    def __init__(self, embed_dim: int, action_dim: int, deter: int = 512,
                 stoch: int = 32, classes: int = 32, units: int = 512,
                 unimix: float = 0.01):
        super().__init__()
        self.deter, self.stoch, self.classes = deter, stoch, classes
        self.stoch_dim = stoch * classes
        self.feat_dim  = deter + self.stoch_dim
        self.unimix    = unimix
        self.inp_proj  = nn.Sequential(
            nn.Linear(self.stoch_dim + action_dim, deter), nn.LayerNorm(deter), nn.SiLU())
        self.cell      = nn.GRUCell(deter, deter)
        self.posterior = nn.Sequential(
            nn.Linear(deter + embed_dim, units), nn.LayerNorm(units), nn.SiLU(),
            nn.Linear(units, self.stoch_dim))
        self.prior = nn.Sequential(
            nn.Linear(deter, units), nn.LayerNorm(units), nn.SiLU(),
            nn.Linear(units, self.stoch_dim))

    def initial(self, B: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        return (torch.zeros(B, self.deter, device=device),
                torch.zeros(B, self.stoch_dim, device=device))

    @staticmethod
    def get_feat(h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return torch.cat([h, z], dim=-1)

    def seq_step(self, z: torch.Tensor, a: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return self.cell(self.inp_proj(torch.cat([z, a], -1)), h)

    def prior_logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.prior(h).reshape(-1, self.stoch, self.classes)

    def post_logits(self, h: torch.Tensor, embed: torch.Tensor) -> torch.Tensor:
        return self.posterior(torch.cat([h, embed], -1)).reshape(-1, self.stoch, self.classes)

    def mixed_probs(self, logits: torch.Tensor) -> torch.Tensor:
        return unimix_probs(logits, self.unimix)

    def st_sample(self, logits: torch.Tensor) -> torch.Tensor:
        """Straight-through categorical sample, (B,S,C) → (B, S*C)."""
        B, S, C = logits.shape
        probs   = self.mixed_probs(logits)
        idx     = torch.distributions.Categorical(probs=probs.detach()).sample()
        one_hot = F.one_hot(idx, C).float()
        return (one_hot + probs - probs.detach()).reshape(B, S * C)

    def observe(self, embeds: torch.Tensor, prev_actions: torch.Tensor,
                is_first: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        embeds:       (B, T, E)   encoded o_t
        prev_actions: (B, T, A)   one-hot a_{t-1} (the action that led to o_t)
        is_first:     (B, T)      1 where o_t starts a new episode (state reset)
        Returns hs (B,T,deter), zs (B,T,stoch_dim), prior_logits, post_logits.
        """
        B, T, _ = embeds.shape
        h, z = self.initial(B, embeds.device)
        hs, zs, pr, po = [], [], [], []
        for t in range(T):
            a = prev_actions[:, t]
            if is_first is not None:
                keep = (1.0 - is_first[:, t]).unsqueeze(-1)
                h, z, a = h * keep, z * keep, a * keep
            h    = self.seq_step(z, a, h)
            pr_l = self.prior_logits(h)
            po_l = self.post_logits(h, embeds[:, t])
            z    = self.st_sample(po_l)
            hs.append(h); zs.append(z); pr.append(pr_l); po.append(po_l)
        return torch.stack(hs, 1), torch.stack(zs, 1), torch.stack(pr, 1), torch.stack(po, 1)

    def imagine(self, actor: nn.Module, h0: torch.Tensor, z0: torch.Tensor,
                horizon: int, action_dim: int, actor_unimix: float = 0.01
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Roll the actor forward through the learned prior.  WM dynamics run
        under no_grad so the actor loss only updates the actor.

        Returns
          feats   (B, H+1, feat_dim)  feats[:,0] is the (detached) start state
          actions (B, H)              int64 actions taken at feats[:, :H]
        """
        h, z = h0.detach(), z0.detach()
        feats = [self.get_feat(h, z)]
        actions = []
        with torch.no_grad():
            for _ in range(horizon):
                probs = unimix_probs(actor(feats[-1]), actor_unimix)
                a_idx = torch.distributions.Categorical(probs=probs).sample()
                a_oh  = F.one_hot(a_idx, action_dim).float()
                h     = self.seq_step(z, a_oh, h)
                z     = self.st_sample(self.prior_logits(h))
                feats.append(self.get_feat(h, z))
                actions.append(a_idx)
        return torch.stack(feats, 1), torch.stack(actions, 1)
