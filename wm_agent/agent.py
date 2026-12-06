"""
DreamerV3 world-model agent (v14; v10 pipeline + object head + open-loop head supervision).

Pipeline
  1. Real experience → replay buffer (aligned: obs_t, a_{t-1}, r_{t-1}, d_t)
  2. World model:  recon(sum over pixels) + twohot(reward) + cont
                   + dyn KL(sg(post)||prior)*0.5 + rep KL(post||sg(prior))*0.1
                   with free bits on the KL summed over the stoch variables
  3. Actor-critic in imagination (horizon H) from every posterior state of
     the WM batch:  λ-returns, percentile-normalised advantages, REINFORCE,
     entropy bonus, discount-weighted losses, EMA target critic + slow reg.
"""
import logging
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .aux_losses import object_loss, overshoot_loss
from .config import DreamerConfig
from .env_wrappers import OBJ_DIM
from .models import (CNNEncoder, MLP, RSSM, TwoHot, agc_clip_,
                     get_device, unimix_probs)
from .representation import make_representation
from .repr_vae import ReconstructionObjective

logger = logging.getLogger(__name__)


def _kl_categorical(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """KL(p || q) for probs (..., S, C) → summed over C and S → (...)."""
    return (p * (p.log() - q.log())).sum(-1).sum(-1)


class DreamerV3Agent:
    """World model + actor-critic. All hyper-parameters come from `cfg`."""

    def __init__(self, cfg: DreamerConfig, action_dim: int, device: str = 'auto'):
        self.cfg        = cfg
        self.device     = get_device(device)
        self.action_dim = action_dim
        C, _, _         = cfg.obs_shape

        self.twohot   = TwoHot(-20.0, 20.0, cfg.num_bins)
        self.encoder  = CNNEncoder(C, cfg.cnn_depth).to(self.device)
        self.rssm     = RSSM(self.encoder.embed_dim, action_dim, cfg.deter,
                             cfg.stoch, cfg.classes, cfg.units, cfg.unimix).to(self.device)
        feat_dim      = self.rssm.feat_dim
        self.repr     = make_representation(cfg, self.encoder, self.rssm, C).to(self.device)
        self.rew_head = MLP(feat_dim, cfg.num_bins, cfg.units, 2).to(self.device)
        self.con_head = MLP(feat_dim, 1, cfg.units, 2).to(self.device)
        self.haz_head = MLP(feat_dim, 1, cfg.units, 2).to(self.device)   # death within k steps
        self.obj_head = MLP(feat_dim, OBJ_DIM, cfg.units, 2).to(self.device)  # privileged RAM targets
        self.actor    = MLP(feat_dim, action_dim, cfg.units, 2).to(self.device)
        self.critic   = MLP(feat_dim, cfg.num_bins, cfg.units, 2).to(self.device)
        self.target_critic = MLP(feat_dim, cfg.num_bins, cfg.units, 2).to(self.device)
        self.target_critic.load_state_dict(self.critic.state_dict())
        for p in self.target_critic.parameters():
            p.requires_grad_(False)

        self._wm_params = (list(self.encoder.parameters()) + list(self.rssm.parameters())
                           + list(self.repr.trainable_parameters()) + list(self.rew_head.parameters())
                           + list(self.con_head.parameters()) + list(self.haz_head.parameters())
                           + list(self.obj_head.parameters()))
        self._actor_params  = list(self.actor.parameters())
        self._critic_params = list(self.critic.parameters())
        self.wm_opt     = torch.optim.Adam(self._wm_params, lr=cfg.wm_lr, eps=cfg.adam_eps)
        self.actor_opt  = torch.optim.Adam(self._actor_params, lr=cfg.actor_lr, eps=cfg.adam_eps)
        self.critic_opt = torch.optim.Adam(self._critic_params, lr=cfg.critic_lr, eps=cfg.adam_eps)

        self._ret_scale: Optional[float] = None   # EMA of return percentile range
        self._h = self._z = self._prev_a = None
        self.reset()

    # ── Online inference ──────────────────────────────────────────────────────

    def reset(self) -> None:
        self._h, self._z = self.rssm.initial(1, self.device)
        self._prev_a = torch.zeros(1, self.action_dim, device=self.device)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False,
            epsilon: float = 0.0, action: Optional[int] = None) -> Tuple[int, None]:
        """Update the RSSM posterior with `obs` and sample an action.
        action: if given, execute this action instead (exploration options); the RSSM
        state is still updated and `action` becomes the next step's previous action."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        embed = self.encoder(obs_t)
        h     = self.rssm.seq_step(self._z, self._prev_a, self._h)
        z     = self.rssm.st_sample(self.rssm.post_logits(h, embed))
        self._h, self._z = h, z

        if action is not None:
            action = int(action)
            self._prev_a = F.one_hot(torch.tensor([action], device=self.device),
                                     self.action_dim).float()
            return action, None
        probs = unimix_probs(self.actor(self.rssm.get_feat(h, z)), self.cfg.actor_unimix)
        if epsilon > 0.0 and np.random.random() < epsilon:
            action = int(np.random.randint(self.action_dim))
        elif deterministic:
            action = int(probs.argmax(-1).item())
        else:
            action = int(torch.distributions.Categorical(probs=probs).sample().item())
        self._prev_a = F.one_hot(torch.tensor([action], device=self.device),
                                 self.action_dim).float()
        return action, None

    # ── World model ───────────────────────────────────────────────────────────

    def train_world_model(self, obs: torch.Tensor, prev_actions: torch.Tensor,
                          rewards: torch.Tensor, dones: torch.Tensor,
                          hazard: Optional[torch.Tensor] = None,
                          is_first: Optional[torch.Tensor] = None,
                          objects: Optional[torch.Tensor] = None
                          ) -> Tuple[Dict[str, float], torch.Tensor, torch.Tensor]:
        """
        obs (B,T,C,H,W); prev_actions (B,T) int64 = action that produced obs;
        rewards (B,T) = reward received on arriving at obs; dones (B,T);
        hazard (B,T) = 1 if a death occurs within hazard_k steps (aux target);
        objects (B,T,OBJ_DIM) privileged RAM features (aux target, used iff cfg.obj_scale > 0).
        Returns losses and detached posterior states (hs, zs) on device.
        """
        cfg = self.cfg
        obs     = obs.to(self.device)
        act_oh  = F.one_hot(prev_actions.to(self.device), self.action_dim).float()
        rewards = rewards.to(self.device)
        dones   = dones.to(self.device)
        hazard  = (torch.zeros_like(dones) if hazard is None else hazard.to(self.device))
        first   = (None if is_first is None else is_first.to(self.device))
        objs    = (objects.to(self.device) if objects is not None and cfg.obj_scale > 0 else None)

        embeds = self.encoder(obs)
        hs, zs, prior_l, post_l = self.rssm.observe(embeds, act_oh, first)
        feats  = torch.cat([hs, zs], -1)

        obs_loss, obs_metrics = self.repr.loss(obs, embeds, hs, zs, feats, act_oh, first)
        rew_loss   = -self.twohot.log_prob(self.rew_head(feats), rewards).mean()
        con_loss   = F.binary_cross_entropy_with_logits(
            self.con_head(feats).squeeze(-1), 1.0 - dones)
        haz_loss   = F.binary_cross_entropy_with_logits(
            self.haz_head(feats).squeeze(-1), hazard)

        p_post  = self.rssm.mixed_probs(post_l)
        p_prior = self.rssm.mixed_probs(prior_l)
        kl_dyn  = _kl_categorical(p_post.detach(), p_prior)
        kl_rep  = _kl_categorical(p_post, p_prior.detach())
        kl_loss = (cfg.dyn_scale * kl_dyn.clamp(min=cfg.kl_free).mean()
                   + cfg.rep_scale * kl_rep.clamp(min=cfg.kl_free).mean())

        loss = (obs_loss + cfg.rew_scale * rew_loss
                + cfg.cont_scale * con_loss + cfg.hazard_scale * haz_loss + kl_loss)
        extra: Dict[str, float] = {}
        if objs is not None:
            obj_loss = object_loss(self.obj_head(feats), objs).mean()
            loss = loss + cfg.obj_scale * obj_loss
            extra['wm_obj'] = obj_loss.item()
        if cfg.overshoot_k > 0:
            heads = {'rew': self.rew_head, 'con': self.con_head, 'haz': self.haz_head,
                     'obj': self.obj_head}
            os_loss, os_metrics = overshoot_loss(
                self.rssm, heads, self.twohot, hs, zs, act_oh, first, rewards, dones,
                hazard, objs, cfg.overshoot_k, cfg.hazard_scale, cfg.obj_scale,
                cfg.rew_scale, cfg.cont_scale)
            loss = loss + cfg.overshoot_scale * os_loss
            extra['wm_os'] = os_loss.item()
            extra.update(os_metrics)
        self.wm_opt.zero_grad(set_to_none=True)
        loss.backward()
        agc_clip_(self._wm_params, cfg.agc_clip)
        self.wm_opt.step()
        self.repr.update_target()

        metrics = {'wm_obs': obs_loss.item(), 'wm_rew': rew_loss.item(),
                   'wm_kl': kl_dyn.mean().item(), 'wm_con': con_loss.item(),
                   'wm_haz': haz_loss.item(), 'wm_total': loss.item()}
        metrics.update(obs_metrics)
        metrics.update(extra)
        return metrics, hs.detach(), zs.detach()

    # ── Actor-critic (imagination) ────────────────────────────────────────────

    def train_actor_critic(self, h0: torch.Tensor, z0: torch.Tensor,
                           start_mask: Optional[torch.Tensor] = None) -> Dict[str, float]:
        """start_mask (N,): 0 for start states that are terminal (excluded from the loss)."""
        cfg = self.cfg
        H   = cfg.horizon
        feats, actions = self.rssm.imagine(self.actor, h0, z0, H,
                                           self.action_dim, cfg.actor_unimix)
        # feats (N,H+1,F); actions (N,H)
        with torch.no_grad():
            rew   = self.twohot.mean(self.rew_head(feats[:, 1:]))            # (N,H)
            haz   = torch.sigmoid(self.haz_head(feats[:, 1:]).squeeze(-1))  # (N,H)
            if cfg.hazard_penalty > 0.0:                                     # risk-aware imagination
                rew = rew - cfg.hazard_penalty * haz
            cont  = torch.sigmoid(self.con_head(feats).squeeze(-1))         # (N,H+1)
            disc  = cfg.gamma * cont[:, 1:]                                  # (N,H)
            vals  = self.twohot.mean(self.critic(feats))                     # (N,H+1)
            tgt_v = self.twohot.mean(self.target_critic(feats[:, :H]))       # (N,H)
            returns = self._lambda_returns(rew, disc, vals)                  # (N,H)
            weight  = torch.cat([torch.ones_like(disc[:, :1]),
                                 torch.cumprod(disc[:, :-1], 1)], 1)         # (N,H)
            if start_mask is not None:
                weight = weight * start_mask.to(weight.device).unsqueeze(-1)
            lo = returns.quantile(0.05).item(); hi = returns.quantile(0.95).item()
            rng = hi - lo
            self._ret_scale = rng if self._ret_scale is None else (
                cfg.ret_norm_decay * self._ret_scale + (1 - cfg.ret_norm_decay) * rng)
            scale = max(1.0, self._ret_scale)
            adv   = (returns - vals[:, :H]) / scale

        # Critic
        c_logits = self.critic(feats[:, :H].detach())
        critic_loss = (-(self.twohot.log_prob(c_logits, returns) * weight).mean()
                       - cfg.slow_reg * (self.twohot.log_prob(c_logits, tgt_v) * weight).mean())
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        agc_clip_(self._critic_params, cfg.agc_clip)
        self.critic_opt.step()

        # Actor
        probs   = unimix_probs(self.actor(feats[:, :H].detach()), cfg.actor_unimix)
        log_pi  = probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1).log()
        entropy = -(probs * probs.log()).sum(-1)
        actor_loss = (-(log_pi * adv * weight).mean()
                      - cfg.entropy_coef * (entropy * weight).mean())
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        agc_clip_(self._actor_params, cfg.agc_clip)
        self.actor_opt.step()

        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.target_critic.parameters()):
                tp.lerp_(p, cfg.ema_tau)

        return {'ac_critic': critic_loss.item(), 'ac_actor': actor_loss.item(),
                'ac_ent': entropy.mean().item(), 'ac_ret': returns.mean().item(),
                'ac_scale': scale, 'ac_cont': cont.mean().item(),
                'ac_haz': haz.mean().item()}

    def _lambda_returns(self, rew: torch.Tensor, disc: torch.Tensor,
                        vals: torch.Tensor) -> torch.Tensor:
        """G_t = r_t + disc_t [(1-λ) V_{t+1} + λ G_{t+1}], G_H = V_H.  → (N,H)"""
        lam = self.cfg.lambda_
        G   = vals[:, -1]
        out = []
        for t in reversed(range(rew.shape[1])):
            G = rew[:, t] + disc[:, t] * ((1 - lam) * vals[:, t + 1] + lam * G)
            out.insert(0, G)
        return torch.stack(out, 1)

    # ── Weight transfer / persistence ─────────────────────────────────────────

    def policy_state(self) -> Dict[str, Dict[str, torch.Tensor]]:
        """CPU copies of the modules needed for acting (encoder, rssm, actor)."""
        return {name: {k: v.detach().cpu() for k, v in mod.state_dict().items()}
                for name, mod in (('encoder', self.encoder), ('rssm', self.rssm),
                                  ('actor', self.actor))}

    def load_policy_state(self, state: Dict[str, Dict[str, torch.Tensor]]) -> None:
        self.encoder.load_state_dict(state['encoder'])
        self.rssm.load_state_dict(state['rssm'])
        self.actor.load_state_dict(state['actor'])

    def decode(self, feat: torch.Tensor) -> torch.Tensor:
        """Image from features (real decoder for 'vae', auxiliary decoder for jepa/nepa)."""
        img = self.repr.decode(feat)
        if img is None:
            raise RuntimeError(f'representation {self.repr.name!r} has no decoder '
                               f'(set aux_decoder=True to visualise dreams)')
        return img

    def _modules(self) -> Dict[str, nn.Module]:
        return {'encoder': self.encoder, 'rssm': self.rssm, 'repr': self.repr,
                'rew_head': self.rew_head, 'con_head': self.con_head,
                'haz_head': self.haz_head, 'obj_head': self.obj_head,
                'actor': self.actor, 'critic': self.critic,
                'target_critic': self.target_critic}

    def save(self, path: str, best_x: float = -1.0) -> None:
        """Atomic checkpoint write (tmp + os.replace)."""
        ck = {k: m.state_dict() for k, m in self._modules().items()}
        ck['config'] = self.cfg.to_dict()
        ck['ret_scale'] = self._ret_scale
        ck['best_x'] = float(best_x)
        tmp = path + '.tmp'
        torch.save(ck, tmp)
        os.replace(tmp, path)

    def load(self, path: str) -> float:
        """Load weights; returns the stored best eval mean_x (-1 if absent)."""
        ck = torch.load(path, map_location=self.device, weights_only=False)
        for k, m in self._modules().items():
            if k in ck:
                m.load_state_dict(ck[k])
            elif k == 'repr' and 'decoder' in ck and isinstance(self.repr, ReconstructionObjective):
                self.repr.decoder.load_state_dict(ck['decoder'])      # pre-v13 checkpoint layout
            elif k == 'obj_head' and self.cfg.obj_scale == 0.0:
                continue                                              # pre-v14 checkpoint, head unused
            else:
                logger.warning('checkpoint %s has no %r — keeping fresh init', path, k)
        self._ret_scale = ck.get('ret_scale')
        return float(ck.get('best_x', -1.0))
