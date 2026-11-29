import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent

def pd():
    d = np.load(f"{ROOT}/data/mnist.npz")
    x_train = d["x_train"].reshape(-1, 784, 1) / 255
    x_test = d["x_test"].reshape(-1, 784, 1) / 255
    TRAIN = (x_train, d["y_train"])
    TEST = (x_test, d["y_test"])
    return TRAIN, TEST 