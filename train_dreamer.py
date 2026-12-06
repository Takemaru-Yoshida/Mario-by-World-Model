"""
World-model agent (DreamerV3-style) — Super Mario Bros 1-1 training script
==========================================================================

Implementation: wm_agent/.

Presets (wm_agent/config.py):
  v12  previous recipe: pixel reconstruction, full 64x64 frame, death penalty -3
  v14  improved world model:
         - HUD crop: the 32-row score/timer strip is removed before resizing
         - NEPA latent objective (multi-step next-embedding prediction)
         - object head: training-only NES-RAM targets (Mario y, enemy dx/dy)
         - open-loop head supervision: reward/continue/hazard/object heads also
           trained on K=3-step prior rollouts (what imagination actually uses)
  v17  v14 + linear per-step progress reward max(raw,-15)/12 (default; faster, more
       reliable clears than v14 — see REPORT_worldmodel_mario.md).  v15/v16: flag time
       bonuses (kept for reproducibility, no speed-up)

Asynchronous design (unchanged since v10): a CPU worker process plays the game
while the MPS trainer updates; a train-ratio gate keeps replay/updates balanced.

Usage:
  python train_dreamer.py [--preset v17|v14|v12] [--total_env_steps N] [--resume CKPT]
                          [--set KEY=VALUE ...]
"""
import argparse
import logging
import multiprocessing as mp
import os
import queue
import signal
import time
import warnings
from dataclasses import replace
from typing import Any, Dict, List, Tuple

import torch

warnings.filterwarnings('ignore')

from wm_agent.agent import DreamerV3Agent
from wm_agent.collector import collector_worker
from wm_agent.config import DreamerConfig, PRESET_REGISTRY, get_preset
from wm_agent.env_wrappers import make_env_from_config
from wm_agent.replay import EpisodeBuffer
from wm_agent.training_utils import TrainLogger, evaluate, set_seed

logger = logging.getLogger('train')


def parse_args() -> Tuple[DreamerConfig, str]:
    p = argparse.ArgumentParser()
    p.add_argument('--preset', default='v17', choices=sorted(PRESET_REGISTRY),
                   help='v17 = v14 world model + linear progress reward (default); '
                        'v14 = improved world model; v12 = previous recipe')
    p.add_argument('--total_env_steps', type=int, default=None)
    p.add_argument('--num_workers', type=int, default=None)
    p.add_argument('--train_ratio', type=int, default=None)
    p.add_argument('--save_dir', default=None)
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--resume', default='')
    p.add_argument('--device', default=None, help='auto | mps | cpu')
    p.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                   help='override any DreamerConfig field, e.g. --set prefill_steps=2000')
    a = p.parse_args()
    cfg = get_preset(a.preset)
    overrides = {k: v for k, v in (('total_env_steps', a.total_env_steps),
                                   ('num_workers', a.num_workers), ('train_ratio', a.train_ratio),
                                   ('save_dir', a.save_dir), ('seed', a.seed),
                                   ('device', a.device)) if v is not None}
    cfg = replace(cfg, **overrides)
    for kv in a.set:
        key, val = kv.split('=', 1)
        cur = getattr(cfg, key)                       # raises AttributeError if unknown
        if isinstance(cur, bool):
            cfg = replace(cfg, **{key: val.lower() in ('1', 'true', 'yes')})
        else:
            cfg = replace(cfg, **{key: type(cur)(val)})
    return cfg, a.resume


def setup_logging(save_dir: str) -> None:
    os.makedirs(f'{save_dir}/checkpoints', exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S',
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(f'{save_dir}/train_log.txt', mode='a')])


def main() -> None:
    cfg, resume = parse_args()
    setup_logging(cfg.save_dir)
    set_seed(cfg.seed)
    logger.info('World-model agent — Mario 1-1   config=%s', cfg.to_dict())

    ctx        = mp.get_context('spawn')
    episode_q  = ctx.Queue(maxsize=64)
    weight_qs  = [ctx.Queue(maxsize=2) for _ in range(cfg.num_workers)]
    env_steps  = ctx.Value('i', 0)
    train_steps = ctx.Value('i', 0)
    stop_event = ctx.Event()

    if cfg.device == 'cpu':
        torch.set_num_threads(cfg.cpu_threads)
    eval_env = make_env_from_config(cfg)
    n_act    = eval_env.action_space.n
    agent    = DreamerV3Agent(cfg, n_act, device=cfg.device)
    resumed_best_x = -1.0
    if resume:
        resumed_best_x = agent.load(resume)
        logger.info('Resumed weights from %s (best_x=%.0f)', resume, resumed_best_x)
    logger.info('device=%s  actions=%d', agent.device, n_act)

    workers = [ctx.Process(target=collector_worker, daemon=True,
                           args=(i, cfg.to_dict(), n_act, episode_q, weight_qs[i],
                                 env_steps, train_steps, stop_event, cfg.seed + 100 * (i + 1)))
               for i in range(cfg.num_workers)]
    for w in workers:
        w.start()
    _broadcast(weight_qs, (0, agent.policy_state()))

    buf   = EpisodeBuffer(cfg.buffer_steps, cfg.obs_shape, hazard_k=cfg.hazard_k)
    buf.expect_objects = cfg.obj_scale > 0
    tlog  = TrainLogger(cfg.save_dir, cfg.batch_size * cfg.seq_len)
    tlog.best_x = resumed_best_x
    t0    = time.time()
    B, T  = cfg.batch_size, cfg.seq_len
    wm_acc: Dict[str, float] = {}
    ac_acc: Dict[str, float] = {}
    n_acc = 0

    def _on_term(signum: int, frame: Any) -> None:   # graceful stop (nohup ignores SIGINT)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)  # a 2nd SIGTERM must not corrupt the save
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _on_term)

    try:
        while env_steps.value < cfg.total_env_steps:
            _drain_episodes(episode_q, buf, tlog, train_steps.value, env_steps.value, t0)
            if not any(w.is_alive() for w in workers):
                logger.error('All collector workers died — stopping.')
                break
            if buf.total_steps < cfg.prefill_steps:
                time.sleep(0.2)
                continue
            batch = buf.sample(B, T)
            if batch is None:
                time.sleep(0.2)
                continue
            obs_b, act_b, rew_b, don_b, haz_b, fst_b, obj_b = (torch.as_tensor(x) for x in batch)
            wm, hs, zs = agent.train_world_model(obs_b, act_b, rew_b, don_b, haz_b, fst_b, obj_b)
            _accumulate(wm_acc, wm)
            step = train_steps.value + 1
            if step > cfg.wm_warmup_updates:
                ac = agent.train_actor_critic(hs.reshape(B * T, -1), zs.reshape(B * T, -1),
                                              start_mask=(1.0 - don_b.reshape(B * T)))
                _accumulate(ac_acc, ac)
            n_acc += 1
            with train_steps.get_lock():
                train_steps.value = step

            if step % cfg.sync_every_updates == 0:
                _broadcast(weight_qs, (step, agent.policy_state()))
            if step % 100 == 0:
                tlog.log_update(step, env_steps.value, buf, wm_acc, ac_acc, n_acc, t0)
                wm_acc, ac_acc, n_acc = {}, {}, 0
            if step % cfg.eval_every_updates == 0:
                res = evaluate(eval_env, agent, cfg.eval_episodes)
                tlog.log_eval(step, env_steps.value, res)
                if res['mean_x'] > tlog.best_x:
                    tlog.best_x = res['mean_x']
                    agent.save(f'{cfg.save_dir}/checkpoints/agent_best.pt', best_x=tlog.best_x)
                    logger.info('  [best] mean_x=%.0f → agent_best.pt', res['mean_x'])
                if res['flags'] > 0:
                    agent.save(f'{cfg.save_dir}/checkpoints/agent_flag_step{step}.pt')
                tlog.save_plots()
            if step % cfg.ckpt_every_updates == 0:
                agent.save(f'{cfg.save_dir}/checkpoints/agent_step{step}.pt', best_x=tlog.best_x)
    except KeyboardInterrupt:
        logger.info('Interrupted — saving.')
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        stop_event.set()
        agent.save(f'{cfg.save_dir}/checkpoints/agent_final.pt', best_x=tlog.best_x)
        tlog.save_plots()
        tlog.close()
        for w in workers:
            w.join(timeout=5)
            if w.is_alive():
                w.terminate()
        eval_env.close()
        logger.info('Done. env_steps=%d train_steps=%d elapsed=%.0fs',
                    env_steps.value, train_steps.value, time.time() - t0)


def _broadcast(weight_qs: List[Any], item: Any) -> None:
    for q in weight_qs:
        try:
            q.put_nowait(item)
        except queue.Full:
            pass


def _accumulate(acc: Dict[str, float], new: Dict[str, float]) -> None:
    for k, v in new.items():
        acc[k] = acc.get(k, 0.0) + v


def _drain_episodes(episode_q: Any, buf: EpisodeBuffer, tlog: TrainLogger,
                    step: int, env_steps: int, t0: float) -> None:
    while True:
        try:
            ep = episode_q.get_nowait()
        except queue.Empty:
            return
        death = bool(ep['dones'][-1] > 0.5 and not ep['flag'] and not ep.get('timeout', False))
        if ep.get('objs') is None and buf.expect_objects:
            logger.warning('episode without object targets while obj_scale > 0 (zeros stored)')
        buf.add_episode(ep['obs'], ep['acts'], ep['rews'], ep['dones'], death=death,
                        objs=ep.get('objs'))
        tlog.log_episode(ep, step, buf, env_steps, t0)


if __name__ == '__main__':
    main()
