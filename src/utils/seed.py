"""Seeding for reproducibility.

``torch`` and ``numpy`` are imported lazily so that config validation and the
Stage 1 dummy pipeline run on a laptop without the GPU stack installed.
"""

from __future__ import annotations

import os
import random


def set_seed(seed: int, deterministic_torch: bool = True) -> None:
    """Seed Python, NumPy and (if installed) PyTorch, including CUDA."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        # Matmul nondeterminism is small but the direction-selection step picks
        # an argmax over layers, where a tiny numeric wobble can flip the choice.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
