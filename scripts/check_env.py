"""Sanity check for the LOM reproduction environment.

Usage:
    pixi run check              # imports + env creation + rollout (no dataset download)
    pixi run check-data         # additionally downloads one D4RL dataset and loads it
"""
import argparse
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--with-dataset", action="store_true",
                    help="also download/load the halfcheetah-medium-v2 dataset")
args = parser.parse_args()

print(f"python      : {sys.version.split()[0]}")

import numpy as np
print(f"numpy       : {np.__version__}")

import torch
print(f"torch       : {torch.__version__}  (cuda available: {torch.cuda.is_available()})")
if torch.cuda.is_available():
    print(f"gpus        : {torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}")

import mujoco_py
print(f"mujoco-py   : {mujoco_py.__version__}")

import gym
print(f"gym         : {gym.__version__}")

import d4rl  # noqa: F401  (registers the D4RL environments)
print(f"d4rl dataset dir: {os.environ.get('D4RL_DATASET_DIR', '~/.d4rl/datasets (default)')}")

env = gym.make("halfcheetah-medium-v2")
obs = env.reset()
for _ in range(5):
    obs, reward, done, info = env.step(env.action_space.sample())
print(f"env rollout : OK (obs dim {obs.shape[0]}, reward {reward:.3f})")

if args.with_dataset:
    dataset = d4rl.qlearning_dataset(env)
    print(f"dataset     : OK ({dataset['observations'].shape[0]} transitions)")

print("\nAll checks passed.")
