"""Crafter (Hafner, arXiv:2109.06780): 64x64 RGB, 17 actions, death is terminal. The environment reward (achievement
unlocks +1, health changes +-0.1) is the return used for every exploitation metric; achievement counts are logged
separately and never substituted for it."""
import numpy as np

N_ACTIONS = 17


class CrafterEnv:
    """reset() -> obs (64, 64, 3) uint8; step(a) -> (obs, reward, terminated, done). `steps` counts real environment
    steps; `achievements` = number of distinct achievements unlocked in the current episode."""
    act_dim = N_ACTIONS

    def __init__(self, seed: int, length: int):
        import crafter  # VERIFY: crafter.Env(area, view, size, reward, length, seed) signature (crafter 1.8)
        self.env = crafter.Env(size=(64, 64), reward=True, length=length, seed=seed)
        self.steps, self.achievements = 0, 0

    def reset(self) -> np.ndarray:
        self.achievements = 0
        return self.env.reset()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool]:
        # VERIFY: old gym API (obs, reward, done, info); info["discount"] == 0 iff the player died;
        # info["achievements"] maps achievement name -> count in this episode.
        obs, reward, done, info = self.env.step(int(action))
        self.steps += 1
        self.achievements = sum(v > 0 for v in info.get("achievements", {}).values())
        return obs, float(reward), info["discount"] == 0, bool(done)
