"""The limit covariance of the fluctuation field for periodic starts, d = distance, t1 <= t2."""
import math

import numpy as np


def limit(w, var0, d, t1, t2):
    u, wt = np.polynomial.legendre.leggauss(200)
    a = 0.5 * math.sqrt(t1) * (u + 1)            # s = a^2 removes the square root at 0
    weights = 0.5 * math.sqrt(t1) * wt
    s = a ** 2
    span = t1 + t2 - 2 * s
    vals = 2 * np.exp(-d * d / (4 * span)) / np.sqrt(span)
    return w * var0 / (2 * math.sqrt(2) * math.pi) * float(weights @ vals)
