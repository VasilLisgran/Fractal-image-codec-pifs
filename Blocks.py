import numpy as np


def get_isometries(block):
    isometries = []
    for k in range(4):
        isometries.append(np.rot90(block, k))

    flipped = np.fliplr(block)

    for k in range(4):
        isometries.append(np.rot90(flipped, k))

    return np.array(isometries)