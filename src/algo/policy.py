import numpy as np

class TabularPolicy:
    def __init__(self, N):
        self.N = N
        self.num_states = N * N
        self.num_actions = 3
        self.logits = np.zeros((self.num_states, self.num_actions), dtype=float)

    def _sid(self, s):
        p0, p1 = s
        return p0 * self.N + p1

    def probs(self, sid):
        z = self.logits[sid]
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    def act(self, s, rng):
        sid = self._sid(s)
        p = self.probs(sid)
        a = rng.choice([-1, 0, 1], p=p)
        return a, p

    def grad_logp(self, sid, aidx):
        p = self.probs(sid)
        g = -p.copy()
        g[aidx] += 1.0
        return g
