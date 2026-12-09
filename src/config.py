import os
import random

import numpy as np

RANDOM_STATE = 42
LABEL_NAMES = {0: "không phàn nàn", 1: "phàn nàn"}


def set_seed(seed: int = RANDOM_STATE) -> None:
    """Gọi 1 lần ở đầu notebook để cố định ngẫu nhiên."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)