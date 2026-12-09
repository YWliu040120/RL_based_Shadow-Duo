"""PettingZoo Parallel API for Shadow Duo."""
from functools import lru_cache

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from shadow_duo.game.world import World


class ShadowDuoParallelEnv(ParallelEnv):
    metadata = {"name": "shadow_duo_v0", "render_modes": ["human", "rgb_array"]}
    possible_agents = ["light", "shadow"]

    OBS_DIM = 96

    def __init__(self, level_id="D01", render_mode=None, observation_mode="global",
                 reward_mode="dense", reward_gamma=0.99):
        if observation_mode != "global" or reward_mode not in ("dense", "sparse", "potential"):
            raise ValueError("Only global observations and dense/sparse/potential rewards are supported")
        self.level_id = level_id
        self.render_mode = render_mode
        self.observation_mode = observation_mode
        self.reward_mode = reward_mode
        self.reward_gamma = reward_gamma
        self.world = World(level_id)
        self.agents = []
        self._screen = None
        self._seed = None

    @lru_cache(maxsize=None)
    def observation_space(self, agent):
        if agent not in self.possible_agents:
            raise ValueError(agent)
        return spaces.Box(-1.0, 1.0, shape=(self.OBS_DIM,), dtype=np.float32)

    @lru_cache(maxsize=None)
    def action_space(self, agent):
        return spaces.Discrete({"light": 9, "shadow": 6}[agent])

    def reset(self, seed=None, options=None):
        self._seed = seed
        self.world.seed = seed
        self.world.reset()
        self.agents = self.possible_agents[:]
        return self._observations(), self._infos(0.0)

    def set_level(self, level_id, level_override=None):
        """Select a level for the next reset, including curriculum stages."""
        if self.agents:
            raise RuntimeError("Change levels only between episodes")
        self.level_id = level_id
        self.world = World(level_id, level_override=level_override)

    def _vector(self, agent, full=False):
        from .diverse_observation import diverse_vector
        return diverse_vector(self.world, agent)

    def _observations(self):
        return {agent: self._vector(agent) for agent in self.agents}

    def state(self):
        return self._vector("light", full=True)

    @property
    def state_space(self):
        return spaces.Box(-1.0, 1.0, shape=(self.OBS_DIM,), dtype=np.float32)

    def _infos(self, reward):
        w = self.world
        info = {"success": w.success, "death_reason": w.death_reason, "team_reward": reward,
                "gems_collected": len(w.collected), "switches_completed": len(w.completed_switches),
                "episode_step": w.episode_step, "level_id": self.level_id, "seed": self._seed}
        return {agent: info.copy() for agent in self.possible_agents}

    def step(self, actions):
        if not self.agents:
            raise RuntimeError("Episode ended; reset before stepping")
        if set(actions) != set(self.agents):
            raise ValueError("Both agent actions are required")
        for agent in self.agents:
            if not self.action_space(agent).contains(actions[agent]):
                raise ValueError(f"Invalid {agent} action")
        old_potential = self.world.potential() if self.reward_mode == "potential" else 0.0
        events = self.world.step(int(actions["light"]), int(actions["shadow"]))
        w = self.world
        reward = 20.0 * w.success - 5.0 * w.dead - 0.005
        if self.reward_mode == "dense":
            reward += 2.0 * events["gems"] + events["switches"] - 0.01 * events["invalid"]
            reward += 0.5 * events["mount"] + 1.0 * events["cross"]
        elif self.reward_mode == "potential":
            if w.success:
                reward -= old_potential
            elif not w.dead:
                reward += self.reward_gamma * w.potential() - old_potential
            # Death gets no shaping: the -5 penalty must never be offset by
            # forgiveness of the remaining cost-to-go.
        terminated = w.success or w.dead
        truncated = w.episode_step >= w.level["max_steps"] and not terminated
        obs = self._observations()
        rewards = {agent: reward for agent in self.agents}
        terminations = {agent: terminated for agent in self.agents}
        truncations = {agent: truncated for agent in self.agents}
        infos = self._infos(reward)
        if terminated or truncated:
            self.agents = []
        return obs, rewards, terminations, truncations, infos

    def render(self):
        from shadow_duo.game.renderer import render
        return render(self)

    def close(self):
        if self._screen is not None:
            import pygame
            pygame.display.quit()
            self._screen = None
