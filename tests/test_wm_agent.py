"""Unit tests for the wm_agent world-model components (CPU only, small configs)."""
import numpy as np
import torch
import torch.nn.functional as F

from wm_agent.agent import DreamerV3Agent
from wm_agent.collector import epsilon_for
from wm_agent.config import DreamerConfig
from wm_agent.models import TwoHot, symexp, symlog
from wm_agent.replay import EpisodeBuffer, obs_to_float, obs_to_uint8

SMALL = DreamerConfig(deter=32, stoch=4, classes=4, units=32, cnn_depth=4,
                      num_bins=31, horizon=3, batch_size=2, seq_len=5)


def _fake_episode(T: int):
    """obs[i] encodes its index i in pixel (0,0,0); acts[i]=i; rews[i]=i."""
    obs = np.full((T + 1, 1, 64, 64), -0.5, np.float32)
    for i in range(T + 1):
        obs[i, 0, 0, 0] = i / 255.0 - 0.5
    return obs, np.arange(T, dtype=np.int64), np.arange(T, dtype=np.float32), \
        np.array([0.0] * (T - 1) + [1.0], np.float32)


def test_uint8_roundtrip():
    x = np.random.uniform(-0.5, 0.5, (1, 64, 64)).astype(np.float32)
    assert np.abs(obs_to_float(obs_to_uint8(x)) - x).max() < 1 / 255


def test_replay_alignment():
    buf = EpisodeBuffer(10_000, (1, 64, 64))
    obs, acts, rews, dones = _fake_episode(40)
    buf.add_episode(obs_to_uint8(obs), acts, rews, dones)
    o, a, r, d, hz, f, ob = buf.sample(8, 8)
    assert o.shape == (8, 8, 1, 64, 64) and a.shape == (8, 8)
    idx = np.rint((o[:, :, 0, 0, 0] + 0.5) * 255).astype(int)
    inner = f == 0                                      # inside an episode
    assert np.array_equal(idx[inner], a[inner] + 1), 'obs[i] must be the frame AFTER act[i]'
    assert np.array_equal(r[inner].astype(int), a[inner]), 'rew[i] must be reward of act[i]'
    assert (d[a == 39] == 1.0).all() and (d[(a != 39) & inner] == 0.0).all()
    assert (idx[f == 1] == 0).all() and (a[f == 1] == 0).all(), 'is_first rows are obs_0 with dummy action'
    # every chained window that contains a terminal continues with a first frame
    for b in range(8):
        for i in range(7):
            if d[b, i] == 1.0:
                assert f[b, i + 1] == 1.0


def test_replay_terminal_frequency_and_short_episodes():
    buf = EpisodeBuffer(100_000, (1, 64, 64))
    for _ in range(20):
        obs, acts, rews, dones = _fake_episode(30)          # shorter than seq_len
        buf.add_episode(obs_to_uint8(obs), acts, rews, dones)
    o, a, r, d, hz, f, ob = buf.sample(32, 64)
    assert d.mean() > 0.5 / 30 and f.mean() > 0.5 / 30, 'terminals/firsts must appear ~1/30 steps'


def test_hazard_targets():
    buf = EpisodeBuffer(10_000, (1, 64, 64), hazard_k=8)
    obs, acts, rews, dones = _fake_episode(40)
    rews[-1] = -1.0                                   # death terminal
    buf.add_episode(obs_to_uint8(obs), acts, rews, dones)
    o, a, r, d, hz, f, ob = buf.sample(6, 20)
    idx = np.rint((o[:, :, 0, 0, 0] + 0.5) * 255).astype(int)   # obs index 0..40
    assert np.array_equal(hz, (idx >= 40 - 8).astype(np.float32))
    buf2 = EpisodeBuffer(10_000, (1, 64, 64), hazard_k=8)
    buf2.add_episode(obs_to_uint8(obs), acts, rews, dones, death=False)   # e.g. flag
    assert buf2.sample(2, 20)[4].sum() == 0.0


def test_replay_eviction():
    buf = EpisodeBuffer(100, (1, 64, 64))
    for _ in range(5):
        obs, acts, rews, dones = _fake_episode(40)
        buf.add_episode(obs_to_uint8(obs), acts, rews, dones)
    assert buf.total_steps <= 100 + 40 and buf.num_episodes <= 3


def test_twohot_roundtrip():
    th = TwoHot(-20, 20, 255)
    x  = torch.tensor([-30.0, -1.0, 0.0, 0.7, 5.0, 100.0])
    logits = th.twohot_encode(x).clamp(min=1e-12).log()  # softmax(log w) == w
    assert ((th.mean(logits) - x).abs() <= 0.01 * (1 + x.abs())).all()
    assert torch.allclose(symexp(symlog(x)), x, atol=1e-4)


def test_agent_updates_and_gradient_isolation():
    torch.manual_seed(0)
    ag  = DreamerV3Agent(SMALL, action_dim=7, device='cpu')
    B, T = SMALL.batch_size, SMALL.seq_len
    obs = torch.rand(B, T, 1, 64, 64) - 0.5
    act = torch.randint(0, 7, (B, T)); rew = torch.randn(B, T); dn = torch.zeros(B, T)
    hz = torch.zeros(B, T); hz[:, -3:] = 1.0
    fst = torch.zeros(B, T); fst[:, 2] = 1.0
    losses, hs, zs = ag.train_world_model(obs, act, rew, dn, hz, fst)
    assert 'wm_haz' in losses
    assert hs.shape == (B, T, SMALL.deter) and zs.shape == (B, T, SMALL.stoch * SMALL.classes)
    assert all(np.isfinite(v) for v in losses.values())

    wm_before = [p.detach().clone() for p in ag._wm_params]
    ac = ag.train_actor_critic(hs.reshape(B * T, -1), zs.reshape(B * T, -1))
    assert all(np.isfinite(v) for v in ac.values())
    assert all(torch.equal(a, b) for a, b in zip(wm_before, ag._wm_params)), \
        'actor-critic update must not touch world-model weights'
    assert 0.0 < ac['ac_ent'] <= np.log(7) + 1e-4


def test_hazard_penalty_lowers_imagined_returns():
    torch.manual_seed(0)
    from dataclasses import replace
    ag = DreamerV3Agent(SMALL, action_dim=7, device='cpu')
    h0, z0 = torch.randn(8, SMALL.deter), torch.randn(8, SMALL.stoch * SMALL.classes)
    base = ag.train_actor_critic(h0, z0)['ac_ret']
    ag.cfg = replace(SMALL, hazard_penalty=50.0)
    torch.manual_seed(0)
    assert ag.train_actor_critic(h0, z0)['ac_ret'] < base


def test_act_and_policy_transfer():
    ag  = DreamerV3Agent(SMALL, action_dim=7, device='cpu')
    ag2 = DreamerV3Agent(SMALL, action_dim=7, device='cpu')
    ag2.load_policy_state(ag.policy_state())
    o = np.zeros((1, 64, 64), np.float32)
    for a in (ag, ag2):
        a.reset()
        act, _ = a.act(o, deterministic=True)
        assert 0 <= act < 7
    assert torch.equal(ag._h, ag2._h), 'same weights + same input → same RSSM state'


def test_epsilon_schedule():
    assert epsilon_for(0, 0.3, 1000) == 0.3
    assert abs(epsilon_for(500, 0.3, 1000) - 0.15) < 1e-9
    assert epsilon_for(5000, 0.3, 1000) == 0.0


def test_is_first_resets_rssm_state():
    torch.manual_seed(0)
    ag = DreamerV3Agent(SMALL, action_dim=7, device='cpu')
    T = 6
    obs = torch.rand(1, T, 1, 64, 64) - 0.5
    acts = F.one_hot(torch.randint(0, 7, (1, T)), 7).float()
    first = torch.zeros(1, T); first[0, 3] = 1.0
    emb = ag.encoder(obs)
    with torch.no_grad():
        _, _, pr_full, _ = ag.rssm.observe(emb, acts, first)
        _, _, pr_frag, _ = ag.rssm.observe(emb[:, 3:], acts[:, 3:], first[:, 3:])
        _, _, pr_nore, _ = ag.rssm.observe(emb, acts, None)
    # after the reset row the prior must match a freshly started sequence ...
    assert torch.allclose(pr_full[:, 3], pr_frag[:, 0], atol=1e-6)
    # ... and differ from the un-reset run, which still carries history
    assert not torch.allclose(pr_full[:, 3], pr_nore[:, 3], atol=1e-6)


def test_save_load_roundtrip(tmp_path):
    ag = DreamerV3Agent(SMALL, action_dim=7, device='cpu')
    ag.save(str(tmp_path / 'ck.pt'), best_x=1234.0)
    ag2 = DreamerV3Agent(SMALL, action_dim=7, device='cpu')
    assert ag2.load(str(tmp_path / 'ck.pt')) == 1234.0
    for a, b in zip(ag._wm_params + ag._actor_params, ag2._wm_params + ag2._actor_params):
        assert torch.equal(a, b)


def test_lambda_returns_hand_computed():
    ag = DreamerV3Agent(SMALL, action_dim=7, device='cpu')
    rew  = torch.tensor([[1.0, 2.0]]); disc = torch.tensor([[0.5, 0.5]])
    vals = torch.tensor([[10.0, 20.0, 30.0]])
    lam = SMALL.lambda_
    g1 = 2.0 + 0.5 * ((1 - lam) * 30.0 + lam * 30.0)
    g0 = 1.0 + 0.5 * ((1 - lam) * 20.0 + lam * g1)
    out = ag._lambda_returns(rew, disc, vals)
    assert torch.allclose(out, torch.tensor([[g0, g1]]))


def _small(**kw):
    from dataclasses import replace
    return replace(SMALL, **kw)


def test_repr_factory_and_modes():
    from wm_agent.repr_jepa import JEPAObjective
    from wm_agent.repr_vae import ReconstructionObjective
    assert isinstance(DreamerV3Agent(SMALL, 7, device='cpu').repr, ReconstructionObjective)
    for mode in ('jepa', 'nepa'):
        ag = DreamerV3Agent(_small(repr=mode), 7, device='cpu')
        assert isinstance(ag.repr, JEPAObjective) and ag.repr.mode == mode
    import pytest
    with pytest.raises(ValueError):
        DreamerV3Agent(_small(repr='nope'), 7, device='cpu')


def test_jepa_nepa_train_step():
    torch.manual_seed(0)
    for mode in ('jepa', 'nepa'):
        ag = DreamerV3Agent(_small(repr=mode, nepa_steps=2), 7, device='cpu')
        B, T = SMALL.batch_size, SMALL.seq_len
        obs = torch.rand(B, T, 1, 64, 64) - 0.5
        act = torch.randint(0, 7, (B, T)); rew = torch.randn(B, T); dn = torch.zeros(B, T)
        fst = torch.zeros(B, T); fst[0, 3] = 1.0
        enc_before = [p.detach().clone() for p in ag.encoder.parameters()]
        tgt_before = [p.detach().clone() for p in ag.repr.target_encoder.parameters()]
        m, hs, zs = ag.train_world_model(obs, act, rew, dn, None, fst)
        assert all(np.isfinite(v) for v in m.values()) and 'wm_jepa' in m and 'wm_recon' in m
        assert any(not torch.equal(a, b) for a, b in zip(enc_before, ag.encoder.parameters()))
        assert any(not torch.equal(a, b) for a, b in zip(tgt_before, ag.repr.target_encoder.parameters()))
        assert not any(p.requires_grad for p in ag.repr.target_encoder.parameters())
        keys = ag.repr.state_dict().keys()
        assert not any(k.startswith(('rssm.', 'online_encoder.')) for k in keys)
        assert ag.decode(torch.cat([hs, zs], -1)[:, 0]).shape == (B, 1, 64, 64)


def test_jepa_save_load_and_legacy_layout(tmp_path):
    ag = DreamerV3Agent(_small(repr='nepa'), 7, device='cpu')
    ag.save(str(tmp_path / 'n.pt'))
    ag2 = DreamerV3Agent(_small(repr='nepa'), 7, device='cpu'); ag2.load(str(tmp_path / 'n.pt'))
    for a, b in zip(ag.repr.parameters(), ag2.repr.parameters()):
        assert torch.equal(a, b)
    # pre-v13 checkpoints stored the decoder under 'decoder'
    v = DreamerV3Agent(SMALL, 7, device='cpu')
    ck = torch.load(str(tmp_path / 'n.pt'), weights_only=False)
    v.save(str(tmp_path / 'v.pt')); ck = torch.load(str(tmp_path / 'v.pt'), weights_only=False)
    ck['decoder'] = {k[len('decoder.'):]: t for k, t in ck.pop('repr').items()}
    torch.save(ck, str(tmp_path / 'legacy.pt'))
    v2 = DreamerV3Agent(SMALL, 7, device='cpu'); v2.load(str(tmp_path / 'legacy.pt'))
    for a, b in zip(v.repr.decoder.parameters(), v2.repr.decoder.parameters()):
        assert torch.equal(a, b)
