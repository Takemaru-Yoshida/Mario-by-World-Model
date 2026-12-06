"""Environment wrappers for Super Mario Bros.

Reward design  (v4 — symlog with floor clip + scale):

  v1 design:  clip(Δx + death, -15, 15) / 15
    Problem:   standing-still episodes → R ≈ -30.33 attractor.

  v2 design:  forward_reward + progress_bonus + death_penalty (decomposed)
    Fixed attractor but double-counted movement and discarded game signals.

  v3 design:  symlog(raw_total) + flag_get bonus
    Better: preserved all game signals.
    Problem (discovered in practice):
      • On death Mario RESPAWNS: x_pos resets 900 → 40 → Δx = -860
        → raw_total ≈ -860 → symlog(-860) ≈ -6.77 per respawn step
      • Over a 2005-step episode with 3 deaths: R ≈ -216
        → catastrophic negative attractor identical to v1 in effect
      • Imagined returns blew up to ret=55-65 (4x overestimation)
        because per-step symlog ≈ 3-4 vs imagination horizon × reward = 60

  v4 design (current):  symlog(clip(raw, -15)) / SCALE + flag_get bonus
    ──────────────────────────────────────────────────────────────────────
    raw_clipped = max(raw_total, -15.0)   ← floor at one death's penalty
    norm_reward = symlog(raw_clipped) / REWARD_SCALE  +  flag_bonus

    REWARD_SCALE = 3.0 brings per-step reward to [-1, +1.3] range,
    keeping imagined returns in a reasonable range (ret ≈ 15-25).

    Typical per-step scales (after /3.0):
      standing still          →   0.00
      moderate rightward move →  +1.01  (symlog(20)/3)
      fast run                →  +1.31  (symlog(50)/3)
      single death (floor)    →  -0.92  (symlog(-15)/3)
      3-death timeout episode →  ≈ -2.8 (not -216)
      flag / level clear      →  +2.30 + 2.0 bonus ≈ +4.3

    Why the floor at -15:
      • Respawn penalty (Δx=-860) is NOT rightward progress signal.
      • It's purely an artifact of the gym resetting x_pos on death.
      • Capping at -15 keeps the death penalty meaningful (≈ -1 per death)
        while preventing the catastrophic -216 per episode collapse signal.
"""
import math
import warnings
from typing import Any, Optional

import numpy as np
import cv2

# ── Privileged object features (training-only auxiliary targets) ─────────────
# NES RAM addresses (SMB1 disassembly): 5 enemy slots.
HUD_ROWS:   int = 32            # score / coins / world / timer strip at the top
N_ENEMIES:  int = 5
OBJ_DIM:    int = 1 + 3 * N_ENEMIES   # mario_y + (active, dx, dy) per enemy slot


TIME_LIMIT: float = 400.0       # in-game clock of 1-1 at the start (ticks every 5 agent steps)


def shape_reward(raw_total: float, flag_get: bool, done: bool, time_left: float,
                 flag_bonus: float, death_penalty: float, time_bonus_scale: float = 0.0,
                 raw_floor: float = -15.0, reward_scale: float = 3.0,
                 time_slope: float = 0.0, time_ref: float = 325.0,
                 flag_min: float = 1.0, linear_scale: float = 0.0,
                 step_penalty: float = 0.0) -> float:
    """Per-agent-step reward.

    symlog(max(raw, floor)) / scale
      + on a clear:   flag_bonus + time_bonus_scale * time_left / TIME_LIMIT     (v15)
                      or, if time_slope > 0 (v16, mean-preserving):
                      max(flag_min, flag_bonus + time_slope * (time_left - time_ref))
      + on a death:   death_penalty
    Time terms are paid only at the flag, so dying early can never collect them
    (no suicide incentive, unlike a per-step penalty).  time_ref is set near the
    typical clear time so the AVERAGE flag reward stays ≈ flag_bonus while each
    saved clock tick is worth time_slope; flag_min keeps a slow clear better than death.

    Progress term: symlog(·)/reward_scale (default) or, if linear_scale > 0 (v17),
    max(raw, floor)/linear_scale — linear in Δx, so running (12 px/step → 1.0) is worth
    1.7x walking (7 px → 0.58) instead of 1.23x under symlog.
    """
    if linear_scale > 0.0:
        r = max(raw_total, raw_floor) / linear_scale
    else:
        r = _symlog(max(raw_total, raw_floor)) / reward_scale
    t = max(0.0, float(time_left))
    if flag_get and time_slope > 0.0:
        r += max(flag_min, flag_bonus + time_slope * (t - time_ref))
    elif flag_get:
        r += flag_bonus + time_bonus_scale * t / TIME_LIMIT
    elif done:
        r += death_penalty
    # v18: explicit time cost paid EVERY step, so a stalled step lowers the undiscounted
    # return (with linear progress the progress sum is speed-invariant).  Keep
    # step_penalty / (1 - gamma) below |death cost| so dying never beats being stuck.
    return r - step_penalty


def ram_object_features(ram: np.ndarray) -> np.ndarray:
    """Mario height + enemy positions relative to Mario, from NES RAM.

    Layout (float32, OBJ_DIM):
      [0]         mario_y  = (viewport_page*256 + y)/256 - 1   (~0..0.9 on screen, >1 falling in a pit)
      [1+3i]      enemy i active (0/1)
      [2+3i]      (enemy_x - mario_x)/256, clipped to [-2, 2]   (0 if inactive)
      [3+3i]      (enemy_y - mario_y)/256                       (0 if inactive)
    Used only as a world-model training target, never as a policy input.
    """
    ram = ram.astype(np.int64)
    out = np.zeros(OBJ_DIM, np.float32)
    mx = ram[0x6D] * 256 + ram[0x86]
    my = ram[0xCE]
    out[0] = (ram[0xB5] * 256 + my) / 256.0 - 1.0
    for i in range(N_ENEMIES):
        if ram[0x0F + i] == 0:
            continue
        ex = ram[0x6E + i] * 256 + ram[0x87 + i]
        out[1 + 3 * i] = 1.0
        out[2 + 3 * i] = np.clip((ex - mx) / 256.0, -2.0, 2.0)
        out[3 + 3 * i] = (ram[0xCF + i] - my) / 256.0
    return out


def _symlog(x: float) -> float:
    """Symmetric log for scalar Python floats: sign(x)·log(|x|+1)."""
    return math.copysign(math.log1p(abs(x)), x)


class MarioEnv:
    """
    Wrapped Super Mario Bros 1-1.
    Output: (1, H, W) float32 grayscale in [-0.5, 0.5].
    """

    # Death floor: gym raw can be ≈ -860 on respawn (x_pos reset); cap at -15
    # so the signal stays "one death worth of penalty" not "flew backwards 860px".
    RAW_FLOOR:    float = -15.0
    REWARD_SCALE: float = 3.0    # symlog(50)/3 ≈ 1.31 per fast-run step
    FLAG_BONUS:   float = 2.0    # added when flag_get fires (≈ 1.5 good steps)

    def __init__(self, skip: int = 4, img_size: int = 64,
                 record_frames: bool = False, flag_bonus: Optional[float] = None,
                 death_penalty: float = 0.0, crop_hud: bool = False,
                 time_bonus_scale: float = 0.0, time_slope: float = 0.0,
                 time_ref: float = 325.0, linear_scale: float = 0.0,
                 step_penalty: float = 0.0):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            import gym_super_mario_bros
            from nes_py.wrappers import JoypadSpace
            from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
            self._env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
            self._env = JoypadSpace(self._env, SIMPLE_MOVEMENT)

        self.skip          = skip
        self.img_size      = img_size
        if flag_bonus is not None:
            self.FLAG_BONUS = float(flag_bonus)
        self.death_penalty = float(death_penalty)
        self.crop_hud      = bool(crop_hud)
        self.time_bonus_scale = float(time_bonus_scale)
        self.time_slope    = float(time_slope)
        self.time_ref      = float(time_ref)
        self.linear_scale  = float(linear_scale)
        self.step_penalty  = float(step_penalty)
        self.record_frames = record_frames
        self.collected_frames: list = []

        class _Space:
            def __init__(self, n: int): self.n = n
            def sample(self) -> int: return np.random.randint(self.n)

        self.action_space = _Space(self._env.action_space.n)

    # ── Image processing ──────────────────────────────────────────────────────

    def _process(self, obs: np.ndarray) -> np.ndarray:
        gray    = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        if self.crop_hud:
            gray = gray[HUD_ROWS:]          # drop score/timer digits: no dynamics, pure noise
        resized = cv2.resize(gray, (self.img_size, self.img_size),
                             interpolation=cv2.INTER_AREA)
        return (resized.astype(np.float32) / 255.0 - 0.5)[np.newaxis]

    # ── Episode interface ─────────────────────────────────────────────────────

    def reset(self) -> np.ndarray:
        obs = self._env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
        if self.record_frames:
            self.collected_frames = []
            frame = self._env.render(mode='rgb_array')
            if frame is not None:
                self.collected_frames.append(frame)
        return self._process(obs)

    def step(self, action: int):
        raw_total  = 0.0
        done       = False
        info       = {}
        last_obs   = None
        flag_get   = False

        for _ in range(self.skip):
            result   = self._env.step(action)
            obs, raw, done = result[0], result[1], (
                result[2] if len(result) == 4 else (result[2] or result[3])
            )
            info     = result[-1]
            last_obs = obs
            raw_total += raw
            if info.get('flag_get', False):
                flag_get = True
            if self.record_frames:
                frame = self._env.render(mode='rgb_array')
                if frame is not None:
                    self.collected_frames.append(frame)
            if done:
                break

        # ── Reward: symlog(clip(raw, floor)) / scale + flag bonus ────────────
        # Floor prevents respawn Δx (-860) from dominating; scale keeps
        # imagined returns in a tractable range (ret ≈ 15-25 not 55-65).
        norm_reward = shape_reward(raw_total, flag_get, done, info.get('time', 0),
                                   self.FLAG_BONUS, self.death_penalty,
                                   self.time_bonus_scale, self.RAW_FLOOR, self.REWARD_SCALE,
                                   self.time_slope, self.time_ref,
                                   linear_scale=self.linear_scale,
                                   step_penalty=self.step_penalty)

        return self._process(last_obs), norm_reward, done, info

    def objects(self) -> np.ndarray:
        """Privileged object features of the current state (see ram_object_features)."""
        return ram_object_features(self._env.unwrapped.ram)

    def render(self, mode: str = 'rgb_array'):
        return self._env.render(mode=mode)

    def close(self) -> None:
        self._env.close()


def make_mario_env(skip: int = 4, img_size: int = 64,
                   record_frames: bool = False,
                   flag_bonus: Optional[float] = None,
                   death_penalty: float = 0.0,
                   crop_hud: bool = False,
                   time_bonus_scale: float = 0.0,
                   time_slope: float = 0.0, time_ref: float = 325.0,
                   linear_scale: float = 0.0, step_penalty: float = 0.0) -> MarioEnv:
    return MarioEnv(skip=skip, img_size=img_size,
                    record_frames=record_frames, flag_bonus=flag_bonus,
                    death_penalty=death_penalty, crop_hud=crop_hud,
                    time_bonus_scale=time_bonus_scale,
                    time_slope=time_slope, time_ref=time_ref,
                    linear_scale=linear_scale, step_penalty=step_penalty)


def make_env_from_config(cfg: Any, record_frames: bool = False) -> MarioEnv:
    """Env matching a DreamerConfig (so eval/collect always see training's preprocessing)."""
    return make_mario_env(skip=cfg.frame_skip, img_size=cfg.img_size,
                          record_frames=record_frames, flag_bonus=cfg.flag_bonus,
                          death_penalty=cfg.death_penalty,
                          crop_hud=getattr(cfg, 'crop_hud', False),
                          time_bonus_scale=getattr(cfg, 'time_bonus_scale', 0.0),
                          time_slope=getattr(cfg, 'time_slope', 0.0),
                          time_ref=getattr(cfg, 'time_ref', 325.0),
                          linear_scale=getattr(cfg, 'linear_scale', 0.0),
                          step_penalty=getattr(cfg, 'step_penalty', 0.0))
