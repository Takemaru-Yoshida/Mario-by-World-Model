"""
Episode replay buffer for DreamerV3 (v10).

Storage:  observations are stored as uint8 (0..255) to allow ~600k steps in
          <3 GB; they are converted back to float32 in [-0.5, 0.5] on sample.

Alignment (DreamerV3 convention):
  A sampled window of length T returns, for i = 0..T-1
      obs[i]     = o_{t+i+1}   observation AFTER action act[i]
      act[i]     = a_{t+i}     action that produced obs[i]
      rew[i]     = r_{t+i}     reward received when arriving at obs[i]
      done[i]    = d_{t+i}     1 if obs[i] is terminal
      hazard[i]  = 1 if the episode ends by death within hazard_k steps of obs[i]
      objs[i]    = privileged object features of obs[i] (zeros if not recorded)
  The RSSM step h_i = f(h_{i-1}, z_{i-1}, act[i]) then z_i ~ q(z | h_i, obs[i]),
  which matches DreamerV3Agent.act() (previous action fed to the sequence model).
"""
import logging
from collections import deque
from typing import NamedTuple, Optional, Tuple

import numpy as np

from .env_wrappers import OBJ_DIM

logger = logging.getLogger(__name__)


class ReplayBatch(NamedTuple):
    """Aligned (B, T) training windows (see module docstring)."""
    obs:      np.ndarray   # (B,T,C,H,W) float32 in [-0.5, 0.5]
    actions:  np.ndarray   # (B,T) int64, action that produced obs
    rewards:  np.ndarray   # (B,T)
    dones:    np.ndarray   # (B,T)
    hazard:   np.ndarray   # (B,T)
    is_first: np.ndarray   # (B,T) 1 = first obs of an episode (state reset)
    objects:  np.ndarray   # (B,T,OBJ_DIM)


def obs_to_uint8(obs: np.ndarray) -> np.ndarray:
    """float32 [-0.5, 0.5] → uint8 [0, 255]."""
    return np.clip((obs + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def obs_to_float(obs_u8: np.ndarray) -> np.ndarray:
    """uint8 [0, 255] → float32 [-0.5, 0.5]."""
    return obs_u8.astype(np.float32) / 255.0 - 0.5


class EpisodeBuffer:
    """Stores complete episodes; samples aligned (B, T) windows."""

    def __init__(self, capacity_steps: int = 600_000,
                 obs_shape: Tuple[int, int, int] = (1, 64, 64),
                 hazard_k: int = 8):
        self.capacity_steps = capacity_steps
        self.hazard_k       = hazard_k
        self.expect_objects = False      # set by the trainer when obj_scale > 0 (warn on missing)
        self.obs_shape      = obs_shape
        self.episodes: deque = deque()
        self._steps         = 0
        self._obs:   list = []
        self._acts:  list = []
        self._rews:  list = []
        self._dones: list = []

    # ── Episode building (used by synchronous collection) ─────────────────────

    def start_episode(self, first_obs: np.ndarray) -> None:
        self._obs   = [obs_to_uint8(first_obs)]
        self._acts  = []
        self._rews  = []
        self._dones = []

    def add_step(self, action: int, reward: float,
                 next_obs: np.ndarray, done: bool) -> None:
        self._acts.append(int(action))
        self._rews.append(float(reward))
        self._dones.append(float(done))
        self._obs.append(obs_to_uint8(next_obs))

    def end_episode(self) -> None:  # synchronous path records no object features
        if len(self._acts) < 1:
            return
        self.add_episode(
            obs_u8=np.stack(self._obs),
            acts=np.array(self._acts, dtype=np.int64),
            rews=np.array(self._rews, dtype=np.float32),
            dones=np.array(self._dones, dtype=np.float32),
        )

    # ── Direct insertion (used by async collector) ────────────────────────────

    def add_episode(self, obs_u8: np.ndarray, acts: np.ndarray,
                    rews: np.ndarray, dones: np.ndarray,
                    death: Optional[bool] = None,
                    objs: Optional[np.ndarray] = None) -> None:
        """obs_u8: (T+1, C, H, W) uint8; acts/rews/dones: (T,); objs: (T+1, OBJ_DIM) or None.
        death: whether the terminal is a death (default: terminal with reward<0)."""
        T = len(acts)
        if T < 1 or obs_u8.shape[0] != T + 1:
            logger.warning('Skipping malformed episode: T=%d obs=%s', T, obs_u8.shape)
            return
        if death is None:
            death = bool(dones[-1] > 0.5 and rews[-1] < 0.0)
        hazard = np.zeros(T + 1, dtype=np.float32)          # indexed like obs
        if death:
            hazard[max(0, T - self.hazard_k):] = 1.0
        if objs is not None and objs.shape != (T + 1, OBJ_DIM):
            logger.warning('Episode objects have shape %s, expected %s; storing zeros',
                           objs.shape, (T + 1, OBJ_DIM))
            objs = None
        if objs is None:
            objs = np.zeros((T + 1, OBJ_DIM), np.float32)
        self.episodes.append({
            'obs': obs_u8, 'acts': acts,
            'rews': rews.astype(np.float32), 'dones': dones.astype(np.float32),
            'hazard': hazard, 'objs': objs.astype(np.float32),
        })
        self._steps += T
        while self._steps > self.capacity_steps and len(self.episodes) > 1:
            old = self.episodes.popleft()
            self._steps -= len(old['acts'])

    # ── Sampling ──────────────────────────────────────────────────────────────

    def sample(self, batch_size: int, seq_len: int) -> Optional[ReplayBatch]:
        """
        Sample (B, T) windows.  A window starts at a uniformly random step of
        an episode (chosen ∝ length) and, if it reaches the episode end, chains
        into another random episode (DreamerV3 style) so terminal steps are
        sampled at their true frequency and short episodes are used.

        Returns a ReplayBatch (obs, actions, rewards, dones, hazard, is_first, objects):
          obs (B,T,C,H,W) f32, actions (B,T) i64, rewards/dones/hazard/is_first (B,T) f32,
          objects (B,T,OBJ_DIM) f32.
          is_first[i]=1 marks the first observation of an episode (prev action,
          reward and done are zero there; the RSSM state must be reset).
        """
        if not self.episodes:
            return None
        eps     = list(self.episodes)
        lengths = np.array([len(ep['acts']) for ep in eps], dtype=np.float64)
        probs   = lengths / lengths.sum()
        cols = {k: [] for k in ('obs', 'act', 'rew', 'don', 'haz', 'first', 'obj')}
        for _ in range(batch_size):
            ep  = eps[np.random.choice(len(eps), p=probs)]
            t   = np.random.randint(0, len(ep['acts']))
            seg = self._segment(ep, t)
            while len(seg['act']) < seq_len:
                nxt = eps[np.random.randint(len(eps))]
                seg = {k: np.concatenate([seg[k], v]) for k, v in self._segment(nxt, -1).items()}
            for k in cols:
                cols[k].append(seg[k][:seq_len])
        return ReplayBatch(obs_to_float(np.stack(cols['obs'])), np.stack(cols['act']),
                           np.stack(cols['rew']), np.stack(cols['don']), np.stack(cols['haz']),
                           np.stack(cols['first']), np.stack(cols['obj']))

    @staticmethod
    def _segment(ep: dict, t: int) -> dict:
        """Aligned arrays from step t (t=-1: include the episode's first obs)."""
        if t < 0:
            n = len(ep['acts'])
            return {'obs': ep['obs'], 'act': np.concatenate([[0], ep['acts']]),
                    'rew': np.concatenate([[0.0], ep['rews']]).astype(np.float32),
                    'don': np.concatenate([[0.0], ep['dones']]).astype(np.float32),
                    'haz': ep['hazard'], 'obj': ep['objs'],
                    'first': np.concatenate([[1.0], np.zeros(n, np.float32)]).astype(np.float32)}
        n = len(ep['acts']) - t
        return {'obs': ep['obs'][t + 1:], 'act': ep['acts'][t:], 'rew': ep['rews'][t:],
                'don': ep['dones'][t:], 'haz': ep['hazard'][t + 1:], 'obj': ep['objs'][t + 1:],
                'first': np.zeros(n, np.float32)}

    # ── Stats ─────────────────────────────────────────────────────────────────

    @property
    def num_episodes(self) -> int:
        return len(self.episodes)

    @property
    def total_steps(self) -> int:
        return self._steps
