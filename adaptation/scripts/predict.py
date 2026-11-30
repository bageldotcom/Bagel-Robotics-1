"""Prediction on a saved observation; never connects to a robot.

Request NPZ: images=[9,240,416,3] uint8, state=[8] or [16] floats.
See docs/DATA.md for history timing and pose conventions.
"""
import argparse
import numpy as np
from br1_adapt.io import config
from br1_adapt.runtime import TaskPolicy

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--request", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--seed", type=int, default=1)
args = parser.parse_args()
with np.load(args.request, allow_pickle=False) as request:
    images, state = request["images"], request["state"]
policy = TaskPolicy(config(args.config), args.checkpoint)
actions = policy.predict(images, state, seed=args.seed)
with open(args.output, "xb") as stream:
    np.save(stream, actions)
print(f"Saved raw {actions.shape} action predictions to {args.output}")
