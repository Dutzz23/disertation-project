import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.stats import spearmanr
import matplotlib.pyplot as plt

rng = np.random.default_rng(2312)


def znorm(x):
    """Zero mean, unit std, so DTW compares shape instead of absolute mm values."""
    x = np.asarray(x, float)
    s = x.std()
    return (x - x.mean()) / s if s > 0 else x - x.mean()


def dtw_distance(a, b, window=12, normalize=True, return_path=False):
    """DTW with a Sakoe-Chiba band of `window` samples (Fakhri 2026: 12 steps).
    Cost = |a_i - b_j|. With normalize=True the inputs are z-normalised and the total
    cost is divided by the path length, so the 0.2 threshold is independent of length."""
    if normalize:
        a, b = znorm(a), znorm(b)
    n, m = len(a), len(b)
    w = max(window, abs(n - m))                     # the band must reach the corner
    C = np.full((n + 1, m + 1), np.inf)
    C[0, 0] = 0.0
    for i in range(1, n + 1):
        j0, j1 = max(1, i - w), min(m, i + w)
        cost = np.abs(a[i - 1] - b[j0 - 1:j1])
        for j, c in zip(range(j0, j1 + 1), cost):
            C[i, j] = c + min(C[i - 1, j], C[i, j - 1], C[i - 1, j - 1])
    # backtrack the warping path (needed for its length and for plotting)
    i, j, path = n, m, [(n - 1, m - 1)]
    while (i, j) != (1, 1):
        steps = [(i - 1, j - 1), (i - 1, j), (i, j - 1)]
        i, j = min(steps, key=lambda s: C[s])
        path.append((i - 1, j - 1))
    path = path[::-1]
    dist = C[n, m] / len(path) if normalize else C[n, m]
    return (dist, path) if return_path else dist


DTW_WINDOW = 12        # Sakoe-Chiba band (samples), as in Fakhri 2026
DTW_THRESHOLD = 0.2    # "realistic" if the distance is below this (Fakhri 2026)

