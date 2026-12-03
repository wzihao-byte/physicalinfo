"""Run an official mmNorm stage script with a fixed torch/numpy seed (stage 3 draws its 50
loss antennas with an unseeded torch.randperm). Usage: run_seeded.py <seed> <script.py> args..."""
import runpy
import sys

import numpy as np
import torch

seed = int(sys.argv[1])
torch.manual_seed(seed)
np.random.seed(seed)
script = sys.argv[2]
sys.argv = [script] + sys.argv[3:]
runpy.run_path(script, run_name='__main__')
