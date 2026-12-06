"""
Visualise the learned world model: open-loop "dreams".

For a real episode prefix (context), the RSSM is conditioned with the
posterior; afterwards it imagines `horizon` steps with the learned prior,
either replaying the real actions (open-loop prediction) or using the actor.
Writes a side-by-side video: real frame | reconstruction / dream.

Usage:
  python dream_dreamer.py --checkpoint outputs_dreamer_v12/checkpoints/agent_clear.pt
                          [--context 30] [--horizon 60] [--episodes 3]
"""
import argparse
import os
import warnings

import cv2
import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings('ignore')

from wm_agent.models import unimix_probs
from evaluate_dreamer import load_agent, load_config, make_env_for


def to_img(x: torch.Tensor, scale: int = 4) -> np.ndarray:
    img = ((x.squeeze().clamp(-0.5, 0.5).cpu().numpy() + 0.5) * 255).astype(np.uint8)
    return cv2.resize(img, (64 * scale, 64 * scale), interpolation=cv2.INTER_NEAREST)


@torch.no_grad()
def dream_episode(env, agent, context: int, horizon: int, use_actor: bool):
    """Returns list of (real_img, model_img, label) frames."""
    obs = env.reset(); agent.reset()
    dev = agent.device
    real_obs, actions = [obs], []
    # roll a real trajectory with the actor for context+horizon steps
    for _ in range(context + horizon):
        a, _ = agent.act(obs)
        obs, _, done, _ = env.step(a)
        real_obs.append(obs); actions.append(a)
        if done:
            break
    n = len(actions)
    frames = []
    h, z = agent.rssm.initial(1, dev)
    prev_a = torch.zeros(1, agent.action_dim, device=dev)
    for t in range(min(context, n)):
        o = torch.as_tensor(real_obs[t], device=dev).unsqueeze(0)
        h = agent.rssm.seq_step(z, prev_a, h)
        z = agent.rssm.st_sample(agent.rssm.post_logits(h, agent.encoder(o)))
        prev_a = F.one_hot(torch.tensor([actions[t]], device=dev), agent.action_dim).float()
        rec = agent.decode(agent.rssm.get_feat(h, z))
        frames.append((to_img(o), to_img(rec), f'posterior t={t}'))
    for t in range(context, n):
        h = agent.rssm.seq_step(z, prev_a, h)
        z = agent.rssm.st_sample(agent.rssm.prior_logits(h))
        feat = agent.rssm.get_feat(h, z)
        if use_actor:
            a = int(torch.distributions.Categorical(
                probs=unimix_probs(agent.actor(feat), 0.01)).sample().item())
        else:
            a = actions[t]
        prev_a = F.one_hot(torch.tensor([a], device=dev), agent.action_dim).float()
        rew  = agent.twohot.mean(agent.rew_head(feat)).item()
        cont = torch.sigmoid(agent.con_head(feat)).item()
        real = torch.as_tensor(real_obs[t], device=dev).unsqueeze(0)   # state t predicts obs_t
        frames.append((to_img(real), to_img(agent.decode(feat)),
                       f'DREAM +{t - context + 1}  r={rew:+.2f} cont={cont:.2f}'))
    return frames


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='checkpoints/agent_final.pt')
    p.add_argument('--context', type=int, default=30)
    p.add_argument('--horizon', type=int, default=60)
    p.add_argument('--episodes', type=int, default=3)
    p.add_argument('--use_actor', action='store_true',
                   help='dream with actor actions instead of replaying real actions')
    p.add_argument('--fps', type=int, default=10)
    p.add_argument('--out_dir', default='')
    p.add_argument('--device', default='auto', help='auto | mps | cpu')
    args = p.parse_args()

    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.dirname(args.checkpoint)), 'dreams')
    os.makedirs(out_dir, exist_ok=True)
    cfg = load_config(args.checkpoint)
    env = make_env_for(cfg)
    agent = load_agent(args.checkpoint, env.action_space.n, device=args.device, cfg=cfg)
    for ep in range(1, args.episodes + 1):
        frames = dream_episode(env, agent, args.context, args.horizon, args.use_actor)
        path = os.path.join(out_dir, f'dream_ep{ep:02d}.mp4')
        H, W = frames[0][0].shape
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (2 * W + 8, H + 24))
        for real, model, label in frames:
            canvas = np.zeros((H + 24, 2 * W + 8), np.uint8)
            canvas[24:, :W] = real; canvas[24:, W + 8:] = model
            canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
            cv2.putText(canvas, 'real', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.putText(canvas, label, (W + 12, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            writer.write(canvas)
        writer.release()
        print(f'  [dream] {len(frames)} frames → {path}')
    env.close()


if __name__ == '__main__':
    main()
