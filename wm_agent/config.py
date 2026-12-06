"""Frozen hyper-parameter configuration for the world-model Mario agent.

New fields default to the legacy (v12) behaviour so that configs stored in old
checkpoints reproduce exactly; the improved recipe is the ``'v14'`` preset.
"""
from dataclasses import dataclass, asdict, replace
from typing import Any, Callable, Dict


@dataclass(frozen=True)
class DreamerConfig:
    """All hyper-parameters shared by train / evaluate / collector."""

    # Observation / env
    img_size:     int = 64
    # img_size:     int = 128
    frame_skip:   int = 4
    flag_bonus:   float = 10.0
    death_penalty: float = 0.0       # extra reward added on a non-flag terminal
    crop_hud:     bool = False       # drop the 32-row score/timer strip before resizing
    time_bonus_scale: float = 0.0    # clear bonus += scale * time_left / 400 (0 = off)
    time_slope:   float = 0.0        # v16: flag = max(1, flag_bonus + slope*(time_left - time_ref))
    time_ref:     float = 325.0      # ≈ time left at a typical v14 clear (371 steps)
    linear_scale: float = 0.0        # v17: progress reward = max(raw,-15)/scale (0 = symlog/3)
    step_penalty: float = 0.0        # v18: reward -= step_penalty every step (time cost)

    # RSSM
    deter:        int = 512
    stoch:        int = 32
    classes:      int = 32
    units:        int = 512
    cnn_depth:    int = 32
    unimix:       float = 0.01

    # Two-hot
    num_bins:     int = 255

    # World-model loss
    kl_free:      float = 1.0
    dyn_scale:    float = 0.5
    rep_scale:    float = 0.1
    rew_scale:    float = 1.0
    cont_scale:   float = 1.0
    recon_scale:  float = 1.0
    # Observation representation: 'vae' (pixel reconstruction) | 'jepa' | 'nepa'
    repr:         str = 'vae'
    jepa_scale:   float = 2.0        # weight of the embedding-prediction loss
    jepa_var_scale: float = 1.0      # VICReg-style variance hinge (collapse guard)
    jepa_tau:     float = 0.01       # EMA rate of the target encoder / projector
    jepa_proj_dim: int = 256
    nepa_steps:   int = 3            # open-loop prediction steps (nepa mode)
    aux_decoder:  bool = True        # detached decoder for dream videos (jepa/nepa)
    hazard_k:     int = 8            # aux target: terminal within next k steps
    hazard_scale: float = 2.0
    hazard_penalty: float = 0.0     # imagination: r -= hazard_penalty * p(hazard)
    obj_scale:    float = 0.0        # aux head on privileged RAM object targets (0 = off)
    overshoot_k:  int = 0            # open-loop prior steps supervising the heads (0 = off)
    overshoot_scale: float = 1.0

    # Imagination / actor-critic
    horizon:      int = 15
    gamma:        float = 0.99
    lambda_:      float = 0.95
    entropy_coef: float = 3e-4
    actor_unimix: float = 0.01
    ema_tau:      float = 0.02
    slow_reg:     float = 1.0
    ret_norm_decay: float = 0.99

    # Optimisation
    wm_lr:        float = 1e-4
    actor_lr:     float = 3e-5
    critic_lr:    float = 3e-5
    agc_clip:     float = 0.3
    adam_eps:     float = 1e-8

    # Replay / schedule
    batch_size:   int = 16
    seq_len:      int = 64
    buffer_steps: int = 600_000
    prefill_steps: int = 10_000     # random env steps before training
    train_ratio:  int = 32          # replayed steps per env step (max)
    wm_warmup_updates: int = 500     # WM-only updates before actor-critic starts
    total_env_steps: int = 3_000_000
    epsilon_start: float = 0.3
    epsilon_end_step: int = 200_000  # env steps at which epsilon reaches 0
    epsilon_hold_steps: int = 0      # keep epsilon_start this long before decaying
    explore_repeat_min: int = 1      # v19: ε-z-greedy option length k ~ U[min, max] (1 = plain ε)
    explore_repeat_max: int = 1
    num_workers:  int = 1
    device:       str = 'auto'       # trainer device: auto | mps | cpu
    cpu_threads:  int = 8
    worker_threads: int = 2

    # Eval / checkpoint
    eval_every_updates: int = 500
    ckpt_every_updates: int = 2000
    eval_episodes: int = 5
    sync_every_updates: int = 25
    save_dir:     str = 'outputs_dreamer_v10'
    seed:         int = 42

    @property
    def obs_shape(self) -> tuple:
        return (1, self.img_size, self.img_size)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


DEFAULT_CONFIG = DreamerConfig()


# ── Presets ───────────────────────────────────────────────────────────────────

PRESET_REGISTRY: Dict[str, Callable[[], DreamerConfig]] = {}


def register_preset(name: str):
    def decorator(fn: Callable[[], DreamerConfig]):
        PRESET_REGISTRY[name] = fn
        return fn
    return decorator


@register_preset('v12')
def _preset_v12() -> DreamerConfig:
    """Baseline: pixel reconstruction, full frame (the recipe of REPORT_worldmodel_mario.md)."""
    return replace(DEFAULT_CONFIG, death_penalty=-3.0, save_dir='outputs_v12_scratch')


@register_preset('v14')
def _preset_v14() -> DreamerConfig:
    """Improved world model: HUD crop + NEPA latent + object head + open-loop head supervision."""
    return replace(DEFAULT_CONFIG, death_penalty=-3.0, crop_hud=True, repr='nepa',
                   obj_scale=1.0, overshoot_k=3, overshoot_scale=1.0, save_dir='outputs_v14')


@register_preset('v15')
def _preset_v15() -> DreamerConfig:
    """v14 + remaining-time bonus at the flag (rewards faster clears)."""
    return replace(_preset_v14(), time_bonus_scale=10.0, save_dir='outputs_v15')


@register_preset('v16')
def _preset_v16() -> DreamerConfig:
    """v14 + mean-preserving time weighting of the flag reward (1 clock tick = 1.0)."""
    return replace(_preset_v14(), time_slope=1.0, time_ref=325.0, save_dir='outputs_v16')


@register_preset('v17')
def _preset_v17() -> DreamerConfig:
    """v14 + linear (uncompressed) per-step progress reward; flag stays a constant +10."""
    return replace(_preset_v14(), linear_scale=12.0, save_dir='outputs_v17')


@register_preset('v18')
def _preset_v18() -> DreamerConfig:
    """v17 + per-step time cost 0.03 (0.03/(1-0.99)=3 < death cost 3.9) + longer exploration
    (eps 0.1 held 150k steps, 0 at 350k).  Intended for fine-tuning a trained v17 agent."""
    return replace(_preset_v17(), step_penalty=0.03, epsilon_start=0.1,
                   epsilon_hold_steps=150_000, epsilon_end_step=350_000,
                   save_dir='outputs_v18')


@register_preset('v19')
def _preset_v19() -> DreamerConfig:
    """v18 + temporally-extended exploration: random actions repeated 4-8 steps
    (same random-step budget as v18, ε≈0.1)."""
    return replace(_preset_v18(), explore_repeat_min=4, explore_repeat_max=8,
                   save_dir='outputs_v19')


def get_preset(name: str) -> DreamerConfig:
    if name not in PRESET_REGISTRY:
        raise ValueError(f'unknown preset {name!r}; choose from {sorted(PRESET_REGISTRY)}')
    return PRESET_REGISTRY[name]()
