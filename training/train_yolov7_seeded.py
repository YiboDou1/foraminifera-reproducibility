"""Select the per-rank seed without editing upstream train.py."""

import argparse
from pathlib import Path
import runpy
import sys


parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--seed', type=int, required=True)
options, upstream_args = parser.parse_known_args()
train = Path.cwd() / 'train.py'
sys.path.insert(0, str(train.parent))
from utils import general

upstream_seed = general.init_seeds


def init_seeds(seed):
    actual = options.seed + seed - 2
    print(f'Base seed {options.seed}; process seed {actual}', flush=True)
    upstream_seed(actual)


general.init_seeds = init_seeds
sys.argv = [str(train), *upstream_args]
runpy.run_path(str(train), run_name='__main__')
