import numpy as np
from src.envs.corridor import Corridor1D
from src.algo.policy import TabularPolicy

class BaselinePGTrainer:
    def __init__(self, N=7, seed=0, gamma=0.98, lr=0.1, max_steps=40):
        self.env = Corridor1D(N=N, max_steps=max_steps, seed=seed)
        self.rng = np.random.RandomState(seed)
        self.gamma = gamma
        self.lr = lr
        self.N = N
        self.p0 = TabularPolicy(N)
        self.p1 = TabularPolicy(N)

    def _a_to_idx(self, a): return {-1:0, 0:1, 1:2}[a]

    def _discounted(self, rs, gamma):
        G = np.zeros(len(rs), dtype=float)
        c = 0.0
        for t in reversed(range(len(rs))):
            c = rs[t] + gamma * c
            G[t] = c
        return G

    def run_episode(self):
        s = self.env.reset()
        states, aidx0, aidx1, r0s, r1s = [], [], [], [], []
        done = False
        while not done:
            a0, _ = self.p0.act((s[0], s[1]), self.rng)
            a1, _ = self.p1.act((s[1], s[0]), self.rng)
            step = self.env.step(a0, a1)
            states.append(s)
            aidx0.append(self._a_to_idx(a0))
            aidx1.append(self._a_to_idx(a1))
            r0s.append(step.reward[0]); r1s.append(step.reward[1])
            s = step.obs; done = step.done
        G0 = self._discounted(r0s, self.gamma)
        G1 = self._discounted(r1s, self.gamma)
        for st, ai0, ai1, g0, g1 in zip(states, aidx0, aidx1, G0, G1):
            sid0 = st[0] * self.N + st[1]
            sid1 = st[1] * self.N + st[0]
            self.p0.logits[sid0] += self.lr * self.p0.grad_logp(sid0, ai0) * g0
            self.p1.logits[sid1] += self.lr * self.p1.grad_logp(sid1, ai1) * g1
        return self.env.episode_stats()
