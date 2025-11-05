from dataclasses import dataclass
import numpy as np

@dataclass
class StepResult:
    obs: tuple
    reward: tuple
    done: bool
    info: dict

class Corridor1D:
    def __init__(self, N=7, max_steps=40, seed=0):
        assert N >= 5 and N % 2 == 1, "Use odd N >= 5"
        self.N = N
        self.max_steps = max_steps
        self.rng = np.random.RandomState(seed)
        self.reset()

    def reset(self):
        self.t = 0
        self.pos0 = 0
        self.pos1 = self.N - 1
        self.goal0 = self.N - 1
        self.goal1 = 0
        self.done0 = False
        self.done1 = False
        self.collisions = 0
        self.center_visits = [0, 0]
        self.arrival_times = [None, None]
        return (self.pos0, self.pos1)

    def step(self, a0, a1):
        a0 = int(np.clip(a0, -1, 1))
        a1 = int(np.clip(a1, -1, 1))
        np0 = int(np.clip(self.pos0 + (a0 if not self.done0 else 0), 0, self.N - 1))
        np1 = int(np.clip(self.pos1 + (a1 if not self.done1 else 0), 0, self.N - 1))
        collision = (np0 == np1) and ((np0 != self.pos0) or (np1 != self.pos1))
        if collision:
            self.collisions += 1
            np0, np1 = self.pos0, self.pos1
        self.pos0, self.pos1 = np0, np1
        self.t += 1
        center = self.N // 2
        if self.pos0 == center: self.center_visits[0] += 1
        if self.pos1 == center: self.center_visits[1] += 1
        if (not self.done0) and (self.pos0 == self.goal0):
            self.done0 = True
            self.arrival_times[0] = self.t
        if (not self.done1) and (self.pos1 == self.goal1):
            self.done1 = True
            self.arrival_times[1] = self.t
        done = (self.done0 and self.done1) or (self.t >= self.max_steps)
        r0 = (1.0 if self.pos0 == self.goal0 else -0.01) - (1.0 if collision else 0.0)
        r1 = (1.0 if self.pos1 == self.goal1 else -0.01) - (1.0 if collision else 0.0)
        return StepResult((self.pos0, self.pos1), (r0, r1), done, {"collision": collision})

    def episode_stats(self):
        center_imbalance = abs(self.center_visits[0] - self.center_visits[1])
        a0 = self.arrival_times[0] if self.arrival_times[0] is not None else self.max_steps + 1
        a1 = self.arrival_times[1] if self.arrival_times[1] is not None else self.max_steps + 1
        return {"collisions": self.collisions,
                "center_imbalance": center_imbalance,
                "arrival_gap": abs(a0 - a1)}
