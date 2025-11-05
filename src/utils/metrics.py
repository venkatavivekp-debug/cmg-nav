import numpy as np
def moving_average(xs, k=20):
    xs = np.array(xs, dtype=float)
    k = max(1, int(k))
    if xs.size == 0: return xs
    w = np.ones(k) / k
    return np.convolve(xs, w, mode='same')

def proxy_exploitability(collisions, fair_gaps):
    c = np.array(collisions, dtype=float)
    f = np.array(fair_gaps, dtype=float)
    c = (c - c.min()) / (c.max() - c.min() + 1e-8)
    f = (f - f.min()) / (f.max() - f.min() + 1e-8)
    return 0.6 * c + 0.4 * f
