"""Fix the original model one problem at a time and measure each fix over several seeds.

Finished runs are skipped, so this can be interrupted and restarted.
Example: python -m sentimentscope.ablation --seeds 0 1 2
"""

import argparse
from pathlib import Path

from sentimentscope.model import ModelConfig
from sentimentscope.train import run

ORIGINAL = {"max_length": 128, "causal": True, "mask_padding": False}
# name -> (model settings, split validation by film?)
EXPERIMENTS = {
    "1-original": (ORIGINAL, True),
    "2-padding-mask": (ORIGINAL | {"mask_padding": True}, True),
    "3-bidirectional": ({"max_length": 128}, True),
    "4-256-tokens": ({"max_length": 256}, True),
    "5-512-tokens": ({"max_length": 512}, True),
    "original-random-split": (ORIGINAL, False),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--only", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    args = parser.parse_args()
    for seed in args.seeds:
        for name in args.only:
            if not Path(f"results/runs/{name}-seed{seed}.json").exists():
                settings, by_film = EXPERIMENTS[name]
                run(name, ModelConfig(**settings), by_film, seed=seed)


if __name__ == "__main__":
    main()
