"""Satu fungsi seed yang dipakai semua skrip (Fase 0)."""
import os
import random


def set_seed(seed: int = 1) -> int:
    """Set seed Python, NumPy, dan PyTorch (kalau terpasang). Mengembalikan seed."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed
