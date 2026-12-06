"""Tests for the v14 world-model additions: object targets, open-loop head
supervision, HUD crop, presets, and backward compatibility (CPU only)."""
import logging
from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from wm_agent.agent import DreamerV3Agent
from wm_agent.aux_losses import object_loss, overshoot_loss
from wm_agent.collector import run_episode
from wm_agent.config import DEFAULT_CONFIG, DreamerConfig, get_preset
from wm_agent.env_wrappers import N_ENEMIES, OBJ_DIM, ram_object_features
from wm_agent.replay import EpisodeBuffer, ReplayBatch, obs_to_uint8

SMALL = DreamerConfig(deter=32, stoch=4, classes=4, units=32, cnn_depth=4,
                      num_bins=31, horizon=3, batch_size=2, seq_len=6)
V14_SMALL = replace(SMALL, repr='nepa', nepa_steps=2, obj_scale=1.0, overshoot_k=2)


def _batch(cfg: DreamerConfig, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    B, T = cfg.batch_size, cfg.seq_len
    obs = torch.rand(B, T, 1, 64, 64, generator=g) - 0.5
    act = torch.randint(0, 7, (B, T), generator=g)
    rew = torch.randn(B, T, generator=g)
    dn = torch.zeros(B, T); hz = torch.zeros(B, T)
    fst = torch.zeros(B, T); fst[0, 3] = 1.0
    obj = torch.rand(B, T, OBJ_DIM, generator=g)
    obj[..., 1::3] = (obj[..., 1::3] > 0.5).float()            # active flags are 0/1
    return obs, act, rew, dn, hz, fst, obj


# ── object features / loss ────────────────────────────────────────────────────

def test_ram_object_features_layout():
    ram = np.zeros(2048, np.uint8)
    ram[0x6D], ram[0x86], ram[0xCE], ram[0xB5] = 1, 44, 176, 1    # mario x=300, y=176
    ram[0x0F + 2] = 1                                             # enemy slot 2 active
    ram[0x6E + 2], ram[0x87 + 2], ram[0xCF + 2] = 1, 172, 184     # enemy x=428, y=184
    f = ram_object_features(ram)
    assert f.shape == (OBJ_DIM,) and f.dtype == np.float32
    assert abs(f[0] - 176 / 256) < 1e-6
    assert f[1 + 3 * 2] == 1.0 and abs(f[2 + 3 * 2] - 128 / 256) < 1e-6
    assert abs(f[3 + 3 * 2] - 8 / 256) < 1e-6
    others = [i for i in range(N_ENEMIES) if i != 2]
    assert all(f[1 + 3 * i: 4 + 3 * i].sum() == 0 for i in others), 'inactive slots are zero'
    ram[0xB5] = 2                                                 # fell below the screen (pit)
    assert ram_object_features(ram)[0] > 1.0


def test_object_loss_masks_inactive_positions():
    tgt = torch.zeros(4, OBJ_DIM)
    tgt[:, 1] = 1.0; tgt[:, 2] = 0.5                              # slot 0 active at dx=0.5
    pred = torch.zeros(4, OBJ_DIM)
    pred[:, 1::3] = -30.0; pred[:, 1] = 30.0; pred[:, 2] = 0.5    # confident + exact
    assert object_loss(pred, tgt).max() < 1e-6
    noisy = pred.clone(); noisy[:, 5] = 9.0                       # dx of INACTIVE slot 1
    assert torch.allclose(object_loss(noisy, tgt), object_loss(pred, tgt))
    wrong = pred.clone(); wrong[:, 2] = -0.5                      # dx of the active slot
    assert (object_loss(wrong, tgt) > 0.9).all()


# ── replay ────────────────────────────────────────────────────────────────────

def test_replay_objects_aligned_with_obs():
    T = 30
    obs = np.full((T + 1, 1, 64, 64), -0.5, np.float32)
    objs = np.zeros((T + 1, OBJ_DIM), np.float32)
    for i in range(T + 1):
        obs[i, 0, 0, 0] = i / 255.0 - 0.5
        objs[i, 0] = i
    buf = EpisodeBuffer(10_000, (1, 64, 64))
    buf.add_episode(obs_to_uint8(obs), np.zeros(T, np.int64), np.zeros(T, np.float32),
                    np.r_[np.zeros(T - 1), 1.0].astype(np.float32), objs=objs)
    b = buf.sample(8, 12)
    assert isinstance(b, ReplayBatch) and b.objects.shape == (8, 12, OBJ_DIM)
    idx = np.rint((b.obs[:, :, 0, 0, 0] + 0.5) * 255).astype(int)
    assert np.array_equal(idx, b.objects[..., 0].astype(int)), 'objects[i] must describe obs[i]'


def test_replay_without_objects_gives_zeros():
    buf = EpisodeBuffer(10_000, (1, 64, 64))
    buf.add_episode(np.zeros((11, 1, 64, 64), np.uint8), np.zeros(10, np.int64),
                    np.zeros(10, np.float32), np.zeros(10, np.float32))
    assert buf.sample(2, 5).objects.sum() == 0.0


# ── open-loop (overshoot) supervision ─────────────────────────────────────────

def test_overshoot_respects_episode_boundaries():
    torch.manual_seed(0)
    ag = DreamerV3Agent(V14_SMALL, 7, device='cpu')
    obs, act, rew, dn, hz, fst, obj = _batch(V14_SMALL)
    act_oh = F.one_hot(act, 7).float()
    with torch.no_grad():
        hs, zs, _, _ = ag.rssm.observe(ag.encoder(obs), act_oh, fst)
    heads = {'rew': ag.rew_head, 'con': ag.con_head, 'haz': ag.haz_head, 'obj': ag.obj_head}

    def run(r):
        torch.manual_seed(1)
        return overshoot_loss(ag.rssm, heads, ag.twohot, hs, zs, act_oh, fst, r, dn, hz,
                              obj, 2, 2.0, 1.0)[0]
    # index 3 is the first obs of a new episode: no rollout started BEFORE it may use it
    poisoned = rew.clone(); poisoned[0, 3] = 1e4
    assert torch.allclose(run(rew), run(rew.clone())), 'deterministic under a fixed seed'
    assert torch.allclose(run(rew), run(poisoned)), \
        'targets beyond an episode boundary must not enter the loss'
    inside = rew.clone(); inside[0, 4] = 1e4            # reachable from the post-reset start t=3
    assert not torch.allclose(run(rew), run(inside)), 'mask must not be vacuous'
    assert overshoot_loss(ag.rssm, heads, ag.twohot, hs, zs, act_oh, fst, rew, dn, hz,
                          obj, 0, 2.0, 1.0)[0].item() == 0.0


def test_overshoot_trains_the_prior():
    ag = DreamerV3Agent(V14_SMALL, 7, device='cpu')
    obs, act, rew, dn, hz, fst, obj = _batch(V14_SMALL)
    act_oh = F.one_hot(act, 7).float()
    hs, zs, _, _ = ag.rssm.observe(ag.encoder(obs), act_oh, fst)
    heads = {'rew': ag.rew_head, 'con': ag.con_head, 'haz': ag.haz_head, 'obj': ag.obj_head}
    loss, per_k = overshoot_loss(ag.rssm, heads, ag.twohot, hs, zs, act_oh, fst, rew, dn,
                                 hz, obj, 2, 2.0, 1.0)
    loss.backward()
    assert set(per_k) == {'wm_os1', 'wm_os2'}
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in ag.rssm.prior.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in ag.obj_head.parameters())


# ── agent integration ─────────────────────────────────────────────────────────

def test_v14_agent_train_step_and_isolation():
    torch.manual_seed(0)
    ag = DreamerV3Agent(V14_SMALL, 7, device='cpu')
    obs, act, rew, dn, hz, fst, obj = _batch(V14_SMALL)
    obj_before = [p.detach().clone() for p in ag.obj_head.parameters()]
    m, hs, zs = ag.train_world_model(obs, act, rew, dn, hz, fst, obj)
    for k in ('wm_obj', 'wm_os', 'wm_os1', 'wm_os2', 'wm_jepa'):
        assert k in m and np.isfinite(m[k]), k
    assert any(not torch.equal(a, b) for a, b in zip(obj_before, ag.obj_head.parameters()))
    wm_before = [p.detach().clone() for p in ag._wm_params]
    B, T = V14_SMALL.batch_size, V14_SMALL.seq_len
    ag.train_actor_critic(hs.reshape(B * T, -1), zs.reshape(B * T, -1))
    assert all(torch.equal(a, b) for a, b in zip(wm_before, ag._wm_params))


def test_object_head_off_ignores_objects():
    ag = DreamerV3Agent(SMALL, 7, device='cpu')                  # obj_scale = 0, overshoot_k = 0
    obs, act, rew, dn, hz, fst, obj = _batch(SMALL)
    m, _, _ = ag.train_world_model(obs, act, rew, dn, hz, fst, obj)
    assert 'wm_obj' not in m and 'wm_os' not in m


# ── config / presets / compatibility ──────────────────────────────────────────

def test_presets():
    v12, v14 = get_preset('v12'), get_preset('v14')
    assert not v12.crop_hud and v12.repr == 'vae' and v12.obj_scale == 0 and v12.overshoot_k == 0
    assert v14.crop_hud and v14.repr == 'nepa' and v14.obj_scale > 0 and v14.overshoot_k == 3
    assert v12.death_penalty == v14.death_penalty == -3.0
    shared = ('deter', 'stoch', 'classes', 'units', 'train_ratio', 'batch_size', 'seq_len',
              'img_size', 'horizon', 'gamma', 'total_env_steps', 'epsilon_start')
    assert all(getattr(v12, k) == getattr(v14, k) for k in shared), 'fair comparison'
    with pytest.raises(ValueError):
        get_preset('nope')


def test_legacy_checkpoint_loads_silently(tmp_path, caplog):
    old = DreamerV3Agent(SMALL, 7, device='cpu')
    old.save(str(tmp_path / 'old.pt'))
    ck = torch.load(str(tmp_path / 'old.pt'), weights_only=False)
    ck.pop('obj_head')                                          # pre-v14 layout
    for k in ('crop_hud', 'obj_scale', 'overshoot_k', 'overshoot_scale'):
        ck['config'].pop(k)                                     # pre-v14 config dict
    torch.save(ck, str(tmp_path / 'legacy.pt'))
    cfg = DreamerConfig(**ck['config'])
    assert not cfg.crop_hud and cfg.obj_scale == 0 and cfg.overshoot_k == 0
    with caplog.at_level(logging.WARNING):
        DreamerV3Agent(cfg, 7, device='cpu').load(str(tmp_path / 'legacy.pt'))
    assert 'obj_head' not in caplog.text


# ── collector ─────────────────────────────────────────────────────────────────

class _FakeEnv:
    def __init__(self, T: int = 5):
        self.T, self.t = T, 0

    def reset(self):
        self.t = 0
        return np.zeros((1, 64, 64), np.float32)

    def step(self, a):
        self.t += 1
        return (np.zeros((1, 64, 64), np.float32), 1.0, self.t >= self.T,
                {'x_pos': 40 + self.t, 'flag_get': False})

    def objects(self):
        f = np.zeros(OBJ_DIM, np.float32); f[0] = self.t
        return f


def test_run_episode_records_objects():
    ag = DreamerV3Agent(SMALL, 7, device='cpu')
    ep = run_episode(_FakeEnv(5), ag, epsilon=0.0, record_objects=True)
    assert ep['objs'].shape == (6, OBJ_DIM) and list(ep['objs'][:, 0]) == [0, 1, 2, 3, 4, 5]
    assert run_episode(_FakeEnv(5), ag, epsilon=0.0)['objs'] is None


# ── real emulator (integration) ───────────────────────────────────────────────

@pytest.mark.integration
def test_real_env_crop_and_objects():
    pytest.importorskip('gym_super_mario_bros')
    from wm_agent.env_wrappers import make_env_from_config
    env = make_env_from_config(get_preset('v14'))
    full = make_env_from_config(get_preset('v12'))
    try:
        o_crop, o_full = env.reset(), full.reset()
        assert o_crop.shape == o_full.shape == (1, 64, 64)
        assert not np.allclose(o_crop, o_full), 'HUD crop must change the frame'
        dx = []
        for _ in range(40):                                     # walk right into the first goomba
            _, _, done, _ = env.step(1)
            f = env.objects()
            if f[1] == 1.0:
                dx.append(f[2])
            if done:
                break
        assert len(dx) > 3 and dx[-1] < dx[0], 'the goomba must approach Mario'
    finally:
        env.close(); full.close()


def test_malformed_objects_warn_and_store_zeros(caplog):
    buf = EpisodeBuffer(10_000, (1, 64, 64))
    with caplog.at_level(logging.WARNING):
        buf.add_episode(np.zeros((11, 1, 64, 64), np.uint8), np.zeros(10, np.int64),
                        np.zeros(10, np.float32), np.zeros(10, np.float32),
                        objs=np.ones((5, OBJ_DIM), np.float32))
    assert 'expected' in caplog.text and buf.sample(2, 5).objects.sum() == 0.0


# ── v15: remaining-time bonus at the flag ─────────────────────────────────────

def test_shape_reward_time_bonus():
    import math
    from wm_agent.env_wrappers import shape_reward
    base = math.log1p(8.0) / 3.0                                   # symlog(8)/3
    kw = dict(flag_bonus=10.0, death_penalty=-3.0)
    # off by default → identical to the pre-v15 formula
    assert abs(shape_reward(8.0, True, True, 300, **kw) - (base + 10.0)) < 1e-9
    fast = shape_reward(8.0, True, True, 320, time_bonus_scale=10.0, **kw)
    slow = shape_reward(8.0, True, True, 280, time_bonus_scale=10.0, **kw)
    assert abs(fast - (base + 10.0 + 10.0 * 320 / 400)) < 1e-9 and fast > slow
    # the bonus is paid only on a clear: deaths and ordinary steps are unchanged
    assert shape_reward(-25.0, False, True, 320, time_bonus_scale=10.0, **kw) == \
        shape_reward(-25.0, False, True, 320, **kw) == -math.log1p(15.0) / 3.0 - 3.0
    assert shape_reward(8.0, False, False, 320, time_bonus_scale=10.0, **kw) == base


def test_v15_preset_is_v14_plus_time_bonus():
    v14, v15 = get_preset('v14'), get_preset('v15')
    assert v15.time_bonus_scale > 0 and v14.time_bonus_scale == 0
    assert replace(v15, time_bonus_scale=0.0, save_dir=v14.save_dir) == v14


def test_shape_reward_mean_preserving_time_slope():
    import math
    from wm_agent.env_wrappers import shape_reward
    base = math.log1p(8.0) / 3.0
    kw = dict(flag_bonus=10.0, death_penalty=-3.0, time_slope=1.0, time_ref=325.0)
    assert abs(shape_reward(8.0, True, True, 325, **kw) - (base + 10.0)) < 1e-9   # typical clear
    assert abs(shape_reward(8.0, True, True, 330, **kw) - (base + 15.0)) < 1e-9   # 1 tick = 1.0
    slow = shape_reward(8.0, True, True, 250, **kw)
    assert abs(slow - (base + 1.0)) < 1e-9, 'flag_min floor'
    assert slow > shape_reward(-25.0, False, True, 250, **kw), 'a slow clear still beats death'
    assert shape_reward(8.0, False, False, 330, **kw) == base


def test_v16_preset_is_v14_plus_time_slope():
    v14, v16 = get_preset('v14'), get_preset('v16')
    assert v16.time_slope == 1.0 and v16.time_bonus_scale == 0.0
    assert replace(v16, time_slope=0.0, save_dir=v14.save_dir) == v14


def test_shape_reward_linear_progress():
    import math
    from wm_agent.env_wrappers import shape_reward
    kw = dict(flag_bonus=10.0, death_penalty=-3.0, linear_scale=12.0)
    run, walk = shape_reward(12.0, False, False, 300, **kw), shape_reward(7.0, False, False, 300, **kw)
    assert abs(run - 1.0) < 1e-9 and abs(run / walk - 12 / 7) < 1e-9, 'linear in Δx'
    sym = dict(flag_bonus=10.0, death_penalty=-3.0)
    assert shape_reward(12.0, False, False, 300, **sym) / shape_reward(7.0, False, False, 300, **sym) < 1.3
    assert abs(shape_reward(-25.0, False, True, 300, **kw) - (-15 / 12 - 3.0)) < 1e-9   # floor + penalty
    assert abs(shape_reward(8.0, True, True, 300, **kw) - (8 / 12 + 10.0)) < 1e-9       # constant flag
    assert abs(shape_reward(8.0, False, False, 300, **sym) - math.log1p(8) / 3) < 1e-9  # default unchanged


def test_v17_preset_is_v14_plus_linear_progress():
    v14, v17 = get_preset('v14'), get_preset('v17')
    assert v17.linear_scale == 12.0 and v17.time_slope == 0.0 and v17.time_bonus_scale == 0.0
    assert replace(v17, linear_scale=0.0, save_dir=v14.save_dir) == v14


def test_step_penalty_and_suicide_safety():
    from wm_agent.env_wrappers import shape_reward
    kw = dict(flag_bonus=10.0, death_penalty=-3.0, linear_scale=12.0)
    assert abs(shape_reward(12.0, False, False, 300, step_penalty=0.03, **kw) - 0.97) < 1e-9
    assert shape_reward(0.0, False, False, 300, step_penalty=0.03, **kw) == -0.03
    v18 = get_preset('v18')
    death = -shape_reward(-25.0, False, True, 300, **kw)          # ≈ 4.25 incl. the floor term
    assert v18.step_penalty / (1 - v18.gamma) < death, 'being stuck must cost less than dying'


def test_epsilon_hold_schedule():
    from wm_agent.collector import epsilon_for
    assert epsilon_for(100_000, 0.1, 350_000, 150_000) == 0.1
    assert abs(epsilon_for(250_000, 0.1, 350_000, 150_000) - 0.05) < 1e-9
    assert epsilon_for(400_000, 0.1, 350_000, 150_000) == 0.0
    assert epsilon_for(500, 0.3, 1000) == 0.15                    # legacy behaviour unchanged


def test_v18_preset_is_v17_plus_time_cost_and_exploration():
    v17, v18 = get_preset('v17'), get_preset('v18')
    assert replace(v18, step_penalty=0.0, epsilon_start=v17.epsilon_start,
                   epsilon_hold_steps=0, epsilon_end_step=v17.epsilon_end_step,
                   save_dir=v17.save_dir) == v17


def test_act_with_forced_action_updates_state():
    ag = DreamerV3Agent(SMALL, 7, device='cpu'); ag.reset()
    h0 = ag._h.clone()
    a, _ = ag.act(np.zeros((1, 64, 64), np.float32), action=5)
    assert a == 5 and ag._prev_a.argmax().item() == 5 and not torch.equal(h0, ag._h)


def test_extended_exploration_repeats_actions_and_keeps_budget():
    class Env(_FakeEnv):
        pass
    ag = DreamerV3Agent(SMALL, 7, device='cpu')
    np.random.seed(0)
    acts, forced = [], 0
    orig = ag.act

    flags: list = []

    def spy(obs, deterministic=False, epsilon=0.0, action=None):
        nonlocal forced
        forced += action is not None
        flags.append((action is not None, action))
        return orig(obs, deterministic, epsilon, action)
    ag.act = spy
    for _ in range(40):
        flags.append((False, 'episode-end'))
        acts.append(run_episode(Env(100), ag, epsilon=0.1, repeat_min=4, repeat_max=8)['acts'])
    flags.append((False, 'episode-end'))
    runs, cur = [], []                       # consecutive forced steps with one repeated action
    for is_forced, a in flags:
        if is_forced and (not cur or cur[-1] == a):
            cur.append(a)
        else:
            if cur:
                runs.append((len(cur), a == 'episode-end'))
            cur = [a] if is_forced else []
    assert runs and all(4 <= n for n, cut in runs if not cut), 'options must last >= 4 steps'
    frac = forced / sum(len(a) for a in acts)
    assert 0.05 < frac < 0.16, f'random-step fraction {frac:.3f} should stay ≈ epsilon'
    np.random.seed(0); ag.act = orig
    plain = run_episode(Env(30), ag, epsilon=0.0, repeat_min=4, repeat_max=8)
    assert len(plain['acts']) == 30


def test_v19_preset_is_v18_plus_extended_exploration():
    v18, v19 = get_preset('v18'), get_preset('v19')
    assert (v19.explore_repeat_min, v19.explore_repeat_max) == (4, 8)
    assert replace(v19, explore_repeat_min=1, explore_repeat_max=1, save_dir=v18.save_dir) == v18
