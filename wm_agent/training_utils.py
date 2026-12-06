"""Logging, plotting, seeding and evaluation helpers for train_dreamer.py."""
import csv
import logging
import os
import random
import time
from typing import Any, Dict, List

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

logger = logging.getLogger('train')


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def evaluate(env, agent, episodes: int, max_steps: int = 4000) -> Dict[str, float]:
    """Run `episodes` policy-sampling episodes (no epsilon)."""
    rs, xs, flags = [], [], 0
    for _ in range(episodes):
        obs = env.reset(); agent.reset(); r = 0.0; x = 40
        for _ in range(max_steps):
            a, _ = agent.act(obs)
            obs, rew, done, info = env.step(a)
            r += rew; x = int(info.get('x_pos', x))
            if info.get('flag_get', False):
                flags += 1
            if done:
                break
        rs.append(r); xs.append(x)
    return {'mean_r': float(np.mean(rs)), 'mean_x': float(np.mean(xs)),
            'max_x': float(np.max(xs)), 'min_x': float(np.min(xs)), 'flags': flags,
            'episodes': episodes}


class TrainLogger:
    """Collects per-episode / per-update statistics, writes CSV + plots."""

    def __init__(self, save_dir: str, replayed_per_update: int = 1024):
        self.save_dir = save_dir
        self.replayed_per_update = replayed_per_update
        self.ep: Dict[str, List[float]] = {k: [] for k in ('r', 'x', 'len', 'step', 'env_steps', 'flag')}
        self.upd: Dict[str, List[float]] = {}
        self.upd_step: List[int] = []
        self.eval: Dict[str, List[float]] = {'step': [], 'env_steps': [], 'mean_x': [], 'mean_r': [], 'flags': []}
        self.best_x = -1.0
        self.n_eps = 0
        self.n_flags = 0
        self._csv = open(f'{save_dir}/episodes.csv', 'a', newline='')
        self._w = csv.writer(self._csv)
        if self._csv.tell() == 0:
            self._w.writerow(['episode', 'env_steps', 'train_step', 'reward', 'x_pos', 'length',
                              'flag', 'epsilon', 'version', 'worker', 'elapsed'])

    def log_episode(self, ep: Dict[str, Any], step: int, buf: Any,
                    env_steps: int, t0: float) -> None:
        self.n_eps += 1
        self.n_flags += int(ep['flag'])
        for k, v in (('r', ep['total_r']), ('x', ep['x_pos']), ('len', ep['length']),
                     ('step', step), ('env_steps', env_steps), ('flag', float(ep['flag']))):
            self.ep[k].append(v)
        self._w.writerow([self.n_eps, env_steps, step, f"{ep['total_r']:.2f}", ep['x_pos'],
                          ep['length'], int(ep['flag']), f"{ep['epsilon']:.3f}", ep['version'],
                          ep['worker'], int(time.time() - t0)])
        self._csv.flush()
        flag = '  FLAG' if ep['flag'] else ''
        logger.info('Ep %5d  R=%7.2f  x=%4d  len=%4d  eps=%.2f  v=%d  buf=%dk  upd=%d  t=%ds%s',
                    self.n_eps, ep['total_r'], ep['x_pos'], ep['length'], ep['epsilon'],
                    ep['version'], buf.total_steps // 1000, step, int(time.time() - t0), flag)

    def log_update(self, step: int, env_steps: int, buf: Any, wm: Dict[str, float],
                   ac: Dict[str, float], n: int, t0: float) -> None:
        if n == 0:
            return
        self.upd_step.append(step)
        for k, v in list(wm.items()) + list(ac.items()):
            self.upd.setdefault(k, []).append(v / n)

        def g(k: str) -> float:
            return self.upd[k][-1] if k in self.upd else float('nan')
        recent_x = np.mean(self.ep['x'][-20:]) if self.ep['x'] else 0
        v14 = ''.join(f' {k[3:]}={g(k):.3f}' for k in ('wm_obj', 'wm_os1', 'wm_os3') if k in self.upd)
        logger.info('  [upd %6d] env=%dk ratio=%.1f | obs=%.2f rew=%.3f kl=%.2f con=%.3f haz=%.3f%s | '
                    'ent=%.2f ret=%.1f cont=%.2f scale=%.1f | x20=%.0f flags=%d | %.2fs/upd',
                    step, env_steps // 1000,
                    step * self.replayed_per_update / max(1, env_steps), g('wm_obs'), g('wm_rew'), g('wm_kl'),
                    g('wm_con'), g('wm_haz'), v14, g('ac_ent'), g('ac_ret'), g('ac_cont'), g('ac_scale'),
                    recent_x, self.n_flags, (time.time() - t0) / max(1, step))

    def log_eval(self, step: int, env_steps: int, res: Dict[str, float]) -> None:
        for k in ('mean_x', 'mean_r', 'flags'):
            self.eval[k].append(res[k])
        self.eval['step'].append(step); self.eval['env_steps'].append(env_steps)
        logger.info('  >>> EVAL upd=%d env=%dk  mean_x=%.0f  max_x=%.0f  min_x=%.0f  '
                    'mean_R=%.2f  flags=%d/%d', step, env_steps // 1000, res['mean_x'],
                    res['max_x'], res['min_x'], res['mean_r'], res['flags'], res['episodes'])

    def close(self) -> None:
        self._csv.close()

    def save_plots(self) -> None:
        try:
            self._save_plots()
        except Exception as exc:  # plotting must never kill training
            logger.warning('save_plots failed: %s', exc)

    def _save_plots(self) -> None:
        def smooth(a, w=30):
            a = np.asarray(a, float)
            return np.convolve(a, np.ones(w) / w, 'valid') if len(a) >= w else a

        fig, axes = plt.subplots(3, 4, figsize=(22, 12))
        fig.suptitle(f'World-model agent — Mario 1-1 ({os.path.basename(self.save_dir)})', fontsize=13)

        def series(ax, x, y, title, c):
            y = np.asarray(y, float); x = np.asarray(x, float)[-len(y):]
            if len(y) == 0:
                ax.set_title(title); return
            ax.plot(x, y, alpha=0.2, c=c, lw=1)
            s = smooth(y)
            if len(s):
                ax.plot(x[len(y) - len(s):], s, c=c, lw=2)
            ax.set_title(title, fontsize=10); ax.grid(alpha=0.3)

        es = self.ep['env_steps']
        series(axes[0, 0], es, self.ep['r'], 'Episode reward', 'steelblue')
        series(axes[0, 1], es, self.ep['x'], 'Episode max x (flag≈3160)', 'seagreen')
        axes[0, 1].axhline(3160, ls='--', c='red', alpha=0.5)
        series(axes[0, 2], es, self.ep['len'], 'Episode length', 'darkorange')
        if self.eval['step']:
            axes[0, 3].plot(self.eval['env_steps'], self.eval['mean_x'], 'o-', c='red')
            axes[0, 3].axhline(3160, ls='--', c='red', alpha=0.5)
        axes[0, 3].set_title('Eval mean x'); axes[0, 3].grid(alpha=0.3)
        for ax, k, c in ((axes[1, 0], 'wm_obs', 'crimson'), (axes[1, 1], 'wm_rew', 'brown'),
                         (axes[1, 2], 'wm_kl', 'purple'), (axes[1, 3], 'wm_con', 'teal'),
                         (axes[2, 0], 'ac_actor', 'hotpink'), (axes[2, 1], 'ac_critic', 'slategray'),
                         (axes[2, 2], 'ac_ent', 'olive'), (axes[2, 3], 'ac_ret', 'navy')):
            series(ax, self.upd_step, self.upd.get(k, []), k, c)
        axes[2, 2].axhline(np.log(7), ls='--', c='green', alpha=0.4)
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/training_progress.png', dpi=120, bbox_inches='tight')
        plt.close()
