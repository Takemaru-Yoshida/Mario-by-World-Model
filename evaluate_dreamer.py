"""
Evaluate a DreamerV3 (v10) checkpoint and record gameplay videos.
Usage:
  python evaluate_dreamer.py --checkpoint outputs_dreamer_v12/checkpoints/agent_clear.pt
                             [--episodes 10] [--fps 30] [--deterministic]
"""
import argparse
import os
import warnings
from typing import Optional

import cv2
import numpy as np
import torch

warnings.filterwarnings('ignore')

from wm_agent.agent import DreamerV3Agent
from wm_agent.config import DreamerConfig
from wm_agent.env_wrappers import make_env_from_config

ACTION_NAMES = ['NOOP', 'right', 'right+A', 'right+B', 'right+A+B', 'A', 'left']


def add_hud(frame: np.ndarray, step: int, total_r: float, x_pos: int,
            action: int, done: bool = False, flag: bool = False) -> np.ndarray:
    f = frame.copy()
    color = (80, 255, 80) if flag else ((80, 80, 255) if done else (0, 255, 255))
    lines = [f'Step:   {step}', f'Reward: {total_r:+.1f}', f'X pos:  {x_pos}',
             f'Action: {ACTION_NAMES[action] if action < len(ACTION_NAMES) else action}']
    if flag:
        lines.append('** LEVEL CLEAR **')
    elif done:
        lines.append('** DONE **')
    for i, txt in enumerate(lines):
        cv2.putText(f, txt, (5, 18 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return f


def run_episode(env, agent: DreamerV3Agent, deterministic: bool, max_steps: int,
                epsilon: float = 0.0):
    obs = env.reset(); agent.reset()
    frames, total_r, x_pos, action, flag = [], 0.0, 40, 0, False
    for step in range(max_steps):
        frames.append(add_hud(env.render(mode='rgb_array'), step, total_r, x_pos, action))
        action, _ = agent.act(obs, deterministic=deterministic, epsilon=epsilon)
        obs, reward, done, info = env.step(action)
        total_r += reward
        x_pos = int(info.get('x_pos', x_pos))
        flag  = flag or bool(info.get('flag_get', False))
        if done:
            break
    frames.append(add_hud(env.render(mode='rgb_array'), step + 1, total_r, x_pos, action,
                          done=True, flag=flag))
    return frames, total_r, x_pos, step + 1, flag


def save_video(frames: list, path: str, fps: int) -> None:
    H, W = frames[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()
    print(f'  [video] → {path}  ({len(frames)} frames, {os.path.getsize(path) / 1e6:.1f} MB)')


def load_config(checkpoint: str) -> DreamerConfig:
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    return DreamerConfig(**ck['config']) if 'config' in ck else DreamerConfig()


def make_env_for(cfg: DreamerConfig):
    """Build the evaluation env with exactly the training MDP (skip, size, reward terms)."""
    return make_env_from_config(cfg)


def load_agent(checkpoint: str, n_act: int, device: str = 'auto',
               cfg: Optional[DreamerConfig] = None) -> DreamerV3Agent:
    cfg = cfg or load_config(checkpoint)
    agent = DreamerV3Agent(cfg, n_act, device=device)
    agent.load(checkpoint)
    return agent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='checkpoints/agent_final.pt')
    p.add_argument('--episodes', type=int, default=10)
    p.add_argument('--fps', type=int, default=30)
    p.add_argument('--deterministic', action='store_true')
    p.add_argument('--max_steps', type=int, default=4000)
    p.add_argument('--out_dir', default='')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='auto', help='auto | mps | cpu')
    p.add_argument('--epsilon', type=float, default=0.0, help='ε-greedy random-action rate')
    args = p.parse_args()
    np.random.seed(args.seed); torch.manual_seed(args.seed)

    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.dirname(args.checkpoint)), 'videos')
    os.makedirs(out_dir, exist_ok=True)
    cfg   = load_config(args.checkpoint)
    env   = make_env_for(cfg)
    agent = load_agent(args.checkpoint, env.action_space.n, device=args.device, cfg=cfg)
    print(f'Checkpoint: {args.checkpoint}  device={agent.device}  '
          f'{"deterministic" if args.deterministic else "sampling"}  epsilon={args.epsilon}')

    xs, rs, flags = [], [], 0
    for ep in range(1, args.episodes + 1):
        frames, r, x, steps, flag = run_episode(env, agent, args.deterministic, args.max_steps,
                                                epsilon=args.epsilon)
        xs.append(x); rs.append(r); flags += int(flag)
        print(f'  Episode {ep:2d}: R={r:7.2f}  x={x:4d}  steps={steps:4d}  flag={flag}')
        save_video(frames, os.path.join(out_dir, f'ep{ep:02d}_x{x}{"_FLAG" if flag else ""}.mp4'), args.fps)
    print(f'\nmean x={np.mean(xs):.0f}  max x={np.max(xs)}  mean R={np.mean(rs):.2f}  '
          f'flags={flags}/{args.episodes}  videos → {out_dir}/')
    env.close()


if __name__ == '__main__':
    main()
