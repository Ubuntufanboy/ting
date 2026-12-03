"""Small shared DSP helpers."""
import numpy as np


def moving_sum(x, w):
    """Sum over every length-w window (same as np.convolve(x, ones(w), 'valid')) in O(n)."""
    c = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    return c[w:] - c[:-w]
