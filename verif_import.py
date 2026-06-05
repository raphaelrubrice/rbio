#!/usr/bin/env python

import os
from pathlib import Path
os.environ["WANDB_MODE"] = "disabled"
os.environ["DISABLE_MLFLOW_INTEGRATION"] = "true"
os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"
os.environ["TRANSFORMERS_IMAGE_TRANSFORMS"] = "0"

PATH = Path(__file__).resolve().parent
RESULTS_PATH = PATH / "results"
os.makedirs(str(RESULTS_PATH), exist_ok=True)
os.environ["OUTPUT_DIR"] = str(RESULTS_PATH)

import sys
sys.path.insert(0, str(PATH / 'training'))

import warnings
warnings.filterwarnings("ignore", message=".*Caching is incompatible with gradient checkpointing.*")

import time
_t = time.time()
def _p(name):
    global _t; now = time.time(); print(f"  [{now - _t:.1f}s] {name}", flush=True); _t = now

print("Importing libraries...", flush=True)
from typing import List; _p("typing")
import numpy as np; _p("numpy")
import pandas as pd; _p("pandas")
from torch import __version__ as TORCH_VERSION; _p("torch")
from torch.cuda import is_available; _p("torch.cuda")
from sklearn.model_selection import train_test_split; _p("sklearn")
print(f"  torch {TORCH_VERSION}  |  CUDA: {is_available()}", flush=True)

print("Importing HuggingFace stack...", flush=True)
from datasets import Dataset; _p("datasets")
from trl import GRPOTrainer; _p("trl.GRPOTrainer")

print("Importing training package...", flush=True)
from rewards import *; _p("rewards")
from utils import (
    set_random_seeds,
    load_mlp_classifier,
    setup_model_and_tokenizer,
    create_training_config,
    mlp_classifier_inference,
    MLPClassifier,
); _p("utils")
from dual_utils import load_kg_data, add_dual, build_dual_prompt; _p("dual_utils")
print("Imports done.", flush=True)