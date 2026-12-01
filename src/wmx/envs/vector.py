"""Gymnasium environments with vector observations (Pendulum, Hopper, HalfCheetah). Box actions are rescaled to
[-1, 1]. Termination (env) and truncation (time limit) are reported separately."""
import gymnasium as gym
import numpy as np


class VectorEnv:
    """reset() -> obs (O,) float32; step(a) -> (obs, reward, terminated, done) with done = terminated or truncated.
    `steps` counts real environment steps."""

    def __init__(self, env_id: str, env_kwargs: dict, episode_length: int, seed: int):
        self.env = gym.wrappers.RescaleAction(gym.make(env_id, max_episode_steps=episode_length, **env_kwargs), -1.0, 1.0)
        self.obs_dim, self.act_dim = self.env.observation_space.shape[0], self.env.action_space.shape[0]
        self.seed, self.steps = seed, 0

    def reset(self) -> np.ndarray:
        obs, _ = self.env.reset(seed=self.seed)
        self.seed = None   # seed only the first reset; later resets continue the env's RNG stream
        return obs.astype(np.float32)

    def step(self, action) -> tuple[np.ndarray, float, bool, bool]:
        obs, r, term, trunc, _ = self.env.step(np.asarray(action, np.float32))
        self.steps += 1
        return obs.astype(np.float32), float(r), bool(term), bool(term or trunc)


def make_env(cfg, seed: int) -> VectorEnv:
    return VectorEnv(cfg.env_id, cfg.env_kwargs, cfg.episode_length, seed)
