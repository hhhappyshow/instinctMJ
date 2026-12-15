"""Headless throughput benchmark for the InstinctMJ navigation task.

Mirrors InstinctLab's ``scripts/benchmarks/navigation_throughput.py``
protocol exactly: construct the registered environment, step it with zero
residual actions (the frozen 50 Hz ONNX low-level policy still runs inside
every 0.1 s env step), warm up, then time a fixed number of steps.
"""

from __future__ import annotations

import argparse
import time

import torch

import instinct_mj.tasks  # noqa: F401  (registers the tasks)
from instinct_mj.tasks.registry import load_env_cls, load_env_cfg

TASK_ID = "Instinct-G1-RayCaster-Obstacle-Avoidance-Unitree-v0"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the InstinctMJ navigation environment throughput.")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    import os

    os.environ.setdefault("MUJOCO_GL", "egl")

    env_cfg = load_env_cfg(TASK_ID, play=False)
    env_cfg.scene.num_envs = args.num_envs
    env_cls = load_env_cls(TASK_ID)
    env = env_cls(cfg=env_cfg, device=args.device, render_mode=None)
    env.reset()
    device = getattr(env, "device", args.device)
    try:
        action = torch.zeros(env.action_space.shape, device=device)
    except Exception:
        action = torch.zeros(args.num_envs, 3, device=device)

    for _ in range(args.warmup):
        env.step(action)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(args.steps):
        env.step(action)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    env_steps_per_s = args.num_envs * args.steps / elapsed
    decim = getattr(getattr(env, "cfg", None), "decimation", 20)
    sim_steps_per_s = args.num_envs * args.steps * decim / elapsed
    print(f"benchmark: num_envs={args.num_envs} steps={args.steps} wall={elapsed:.2f}s")
    print(f"benchmark: env_steps/s={env_steps_per_s:.1f} sim_steps/s={sim_steps_per_s:.1f}")
    env.close()


if __name__ == "__main__":
    main()