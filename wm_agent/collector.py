"""
Asynchronous episode collector for the world-model agent.

A worker process owns one Mario env and a CPU copy of the policy
(encoder + RSSM + actor).  It
  * pulls the newest policy weights from `weight_q` at episode boundaries,
  * waits while the replay is "ahead" of training (train-ratio gate),
  * collects one episode and pushes it to `episode_q` as uint8 arrays.
"""
import logging
import multiprocessing as mp
import queue
import time
from typing import Any, Dict, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


def epsilon_for(env_steps: int, eps_start: float, eps_end_step: int,
                hold_steps: int = 0) -> float:
    """eps_start for the first hold_steps env steps, then linear decay to 0 at eps_end_step."""
    if env_steps < hold_steps:
        return float(eps_start)
    if eps_end_step <= hold_steps:
        return 0.0
    frac = (env_steps - hold_steps) / (eps_end_step - hold_steps)
    return float(eps_start * max(0.0, 1.0 - frac))


def run_episode(env: Any, agent: Any, epsilon: float, max_steps: int = 4000,
                record_objects: bool = False, repeat_min: int = 1,
                repeat_max: int = 1) -> Dict[str, Any]:
    """Collect one episode; returns uint8 obs + aligned arrays + stats.
    record_objects: also store privileged RAM object features per obs (aux WM targets).
    repeat_max > 1: temporally-extended ε-greedy (ε-z-greedy, Dabney et al. 2021): an
    exploration option repeats one uniform random action for k ~ U[repeat_min, repeat_max]
    steps.  Options start with prob epsilon/E[k] so the random-step fraction stays ≈ epsilon."""
    from .replay import obs_to_uint8
    obs = env.reset()
    agent.reset()
    obs_l, act_l, rew_l, done_l = [obs_to_uint8(obs)], [], [], []
    obj_l = [env.objects()] if record_objects else None
    total_r, x_pos, flag = 0.0, 40, False
    extended = repeat_max > 1 and epsilon > 0.0
    p_start = epsilon / (0.5 * (repeat_min + repeat_max)) if extended else 0.0
    opt_a, opt_left = 0, 0
    for _ in range(max_steps):
        if not extended:
            a, _ = agent.act(obs, epsilon=epsilon)
        elif opt_left > 0 or np.random.random() < p_start:
            if opt_left == 0:
                opt_a = int(np.random.randint(agent.action_dim))
                opt_left = int(np.random.randint(repeat_min, repeat_max + 1))
            opt_left -= 1
            a, _ = agent.act(obs, action=opt_a)
        else:
            a, _ = agent.act(obs)
        obs, r, done, info = env.step(a)
        obs_l.append(obs_to_uint8(obs)); act_l.append(a)
        rew_l.append(r); done_l.append(float(done))
        if obj_l is not None:
            obj_l.append(env.objects())
        total_r += r
        x_pos = int(info.get('x_pos', x_pos))
        flag  = flag or bool(info.get('flag_get', False))
        if done:
            break
    return {'obs': np.stack(obs_l), 'acts': np.array(act_l, np.int64),
            'rews': np.array(rew_l, np.float32), 'dones': np.array(done_l, np.float32),
            'objs': None if obj_l is None else np.stack(obj_l).astype(np.float32),
            'total_r': total_r, 'x_pos': x_pos, 'flag': flag, 'length': len(act_l),
            'timeout': bool(len(act_l) >= max_steps and not done)}


def collector_worker(worker_id: int, cfg_dict: Dict[str, Any], action_dim: int,
                     episode_q: mp.Queue, weight_q: mp.Queue,
                     env_steps: Any, train_steps: Any, stop_event: Any,
                     seed: int) -> None:
    """Entry point of a collector process (spawn-safe)."""
    import warnings
    warnings.filterwarnings('ignore')
    np.random.seed(seed); torch.manual_seed(seed)

    from .env_wrappers import make_env_from_config
    from .agent import DreamerV3Agent
    from .config import DreamerConfig

    cfg   = DreamerConfig(**cfg_dict)
    torch.set_num_threads(cfg.worker_threads)
    env   = make_env_from_config(cfg)
    agent = DreamerV3Agent(cfg, action_dim, device='cpu')
    try:
        _collect_loop(worker_id, cfg, env, agent, episode_q, weight_q,
                      env_steps, train_steps, stop_event)
    except Exception:                       # never die silently: the trainer would stall
        logger.exception('collector %d died', worker_id)
        stop_event.set()
    finally:
        env.close()


def _collect_loop(worker_id: int, cfg: Any, env: Any, agent: Any,
                  episode_q: mp.Queue, weight_q: mp.Queue,
                  env_steps: Any, train_steps: Any, stop_event: Any) -> None:
    version = -1
    replayed_per_update = cfg.batch_size * cfg.seq_len
    while not stop_event.is_set():
        # newest weights (drain the queue, keep the last)
        latest: Optional[Any] = None
        while True:
            try:
                latest = weight_q.get_nowait()
            except queue.Empty:
                break
        if latest is not None:
            version, state = latest
            agent.load_policy_state(state)

        # train-ratio gate: allowed env steps = prefill + trained_replayed / ratio
        while not stop_event.is_set():
            allowed = cfg.prefill_steps + train_steps.value * replayed_per_update / cfg.train_ratio
            if env_steps.value < allowed:
                break
            time.sleep(0.05)
        if stop_event.is_set():
            break

        steps_now = env_steps.value
        eps = 1.0 if steps_now < cfg.prefill_steps else epsilon_for(
            steps_now, cfg.epsilon_start, cfg.epsilon_end_step, cfg.epsilon_hold_steps)
        ep = run_episode(env, agent, eps, record_objects=cfg.obj_scale > 0,
                         repeat_min=cfg.explore_repeat_min, repeat_max=cfg.explore_repeat_max)
        ep['worker'] = worker_id; ep['version'] = version; ep['epsilon'] = eps
        with env_steps.get_lock():
            env_steps.value += ep['length']
        episode_q.put(ep)
