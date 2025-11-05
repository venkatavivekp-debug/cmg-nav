import numpy as np
from src.envs.corridor import Corridor1D
from src.algo.policy import TabularPolicy

class CMGTrainer:
    def __init__(self, N=7, seed=0, gamma=0.98, lr=0.1, max_steps=40, alpha=1.5, beta=0.3, gamma_f=0.3):
        self.env = Corridor1D(N=N, max_steps=max_steps, seed=seed)
        self.rng = np.random.RandomState(seed)
        self.gamma = gamma
        self.lr = lr
        self.N = N
        self.alpha = alpha
        self.beta = beta
        self.gamma_f = gamma_f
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
        states, aidx0, aidx1 = [], [], []
        dense_u0, dense_u1 = [], []
        done = False
        while not done:
            a0, _ = self.p0.act((s[0], s[1]), self.rng)
            a1, _ = self.p1.act((s[1], s[0]), self.rng)
            step = self.env.step(a0, a1)
            states.append(s)
            aidx0.append(self._a_to_idx(a0))
            aidx1.append(self._a_to_idx(a1))
            progress0 = 1.0 if step.obs[0] == self.env.goal0 else -0.01
            progress1 = 1.0 if step.obs[1] == self.env.goal1 else -0.01
            coll_pen = 1.0 if step.info.get("collision", False) else 0.0
            dense_u0.append(progress0 - self.alpha * (coll_pen**2))
            dense_u1.append(progress1 - self.alpha * (coll_pen**2))
            s = step.obs; done = step.done

        est = self.env.episode_stats()
        util_pen = self.alpha*(est["collisions"]**2) + self.beta*(est["center_imbalance"]**2) + self.gamma_f*(est["arrival_gap"]**2)
        L = max(1, len(dense_u0))
        dense_u0 = np.array(dense_u0) - util_pen / L
        dense_u1 = np.array(dense_u1) - util_pen / L

        G0 = self._discounted(dense_u0, self.gamma)
        G1 = self._discounted(dense_u1, self.gamma)

        for st, ai0, ai1, g0, g1 in zip(states, aidx0, aidx1, G0, G1):
            sid0 = st[0] * self.N + st[1]
            sid1 = st[1] * self.N + st[0]
            grad0 = self.p0.grad_logp(sid0, ai0) * g0; grad0 = grad0 - grad0.mean()
            grad1 = self.p1.grad_logp(sid1, ai1) * g1; grad1 = grad1 - grad1.mean()
            self.p0.logits[sid0] += self.lr * grad0
            self.p1.logits[sid1] += self.lr * grad1

        return self.env.episode_stats()
