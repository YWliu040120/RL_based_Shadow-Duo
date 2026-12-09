"""PettingZoo Parallel API for Shadow Duo."""
from functools import lru_cache

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from shadow_duo.game.world import World


class ShadowDuoParallelEnv(ParallelEnv):
    metadata = {"name": "shadow_duo_v0", "render_modes": ["human", "rgb_array"]}
    possible_agents = ["light", "shadow"]

    OBS_DIM = 48

    def __init__(self, level_id="L01", render_mode=None, observation_mode="global",
                 reward_mode="dense", reward_gamma=0.99):
        if observation_mode not in ("global", "local") or reward_mode not in ("dense", "sparse", "potential"):
            raise ValueError("Unknown observation or reward mode")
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
        w = self.world
        lv = w.level
        if lv.get("sections"):
            lv = lv.copy()
            index = min(int(w.shadow_x // 960), len(lv["sections"]) - 1)
            prefix = f"Z{index}_"
            for key in ("receivers", "gems", "switches", "gates"):
                lv[key] = [item for item in lv[key] if item["id"].startswith(prefix)]
            lv["solids"] = w.level["solids"][2 * index:2 * index + 2]
        width, height = lv["world_size"]
        gates = lv.get("gates", [])
        values = [w.light_x / width, w.light_y / height, w.theta / np.deg2rad(20),
                  w.shadow_x / width, w.shadow_y / height, np.clip(w.shadow_vy / 400, -1, 1),
                  float(w.grounded), float(w.support in w.platforms)]
        for receiver in lv["receivers"][:2]:
            p = w.platforms.get(receiver["id"])
            values.extend([p[0] / width if p else 0, p[1] / width if p else 0,
                           float(p is not None), p[2] / height if p else 0])
        while len(values) < 16:
            values.append(0.0)
        values.extend([lv["light"]["exit"][0] / width, lv["shadow"]["exit"][0] / width,
                       w.episode_step / lv["max_steps"], float(all(w.gate_open(g) for g in gates))])
        for gem in lv["gems"][:2]:
            values.extend([gem["position"][0] / width, float(gem["id"] not in w.collected)])
        while len(values) < 24:
            values.append(0.0)
        for switch in lv["switches"][:2]:
            values.extend([switch["position"][0] / width, float(switch["id"] in w.completed_switches)])
        while len(values) < 28:
            values.append(0.0)
        for solid in lv["solids"][:2]:
            values.extend([solid[0] / width, (solid[0] + solid[2]) / width])
        while len(values) < 32:
            values.append(0.0)
        for receiver in lv["receivers"][:2]:
            values.extend([receiver["x_min"] / width, receiver["x_max"] / width])
        while len(values) < 36:
            values.append(0.0)
        phase = next((w.episode_step % g["period"] / g["period"] for g in gates if g.get("kind") == "timed"), 0)
        values.extend([phase, len(gates) / 2, float(agent == "light"), float(agent == "shadow")])
        arr = np.asarray(values, dtype=np.float32)
        if self.observation_mode == "local" and not full:
            own_x = w.light_x if agent == "light" else w.shadow_x
            other_x = w.shadow_x if agent == "light" else w.light_x
            if abs(own_x - other_x) > 260:
                if agent == "light":
                    arr[3:8] = 0
                else:
                    arr[0:3] = 0
            for idx, size in ((8, 4), (12, 4), (20, 2), (22, 2), (24, 2), (26, 2),
                              (28, 2), (30, 2), (32, 2), (34, 2)):
                if arr[idx + size - 2] == 0 and idx in (8, 12):
                    continue
                midpoint = arr[idx] * width
                if abs(midpoint - own_x) > 260:
                    arr[idx:idx + size] = 0
        if w.level.get("sections") and not full:
            # Keep bridge/jump geometry at the same scale on 1/2/4/7-section maps.
            origin = index * 960
            for field in (0, 3, 8, 9, 12, 13, 16, 17, 20, 22, 24, 26,
                          28, 29, 30, 31, 32, 33, 34, 35):
                if arr[field] != 0:
                    arr[field] = (arr[field] * width - origin) / 960
        precision = np.zeros(8, dtype=np.float32)
        if w.level.get("sections"):
            section = w.level["sections"][index]
            solids = w.level["solids"][2 * index:2 * index + 2]
            start = solids[0][0] + solids[0][2]
            end = solids[1][0]
            precision[:] = [(w.light_x - section["light_anchor"]) / 32,
                            (w.shadow_x - start) / 128,
                            (w.shadow_x - end) / 192,
                            (w.shadow_x - w.level["shadow"]["exit"][0]) / 128,
                            (w.light_x - w.level["light"]["exit"][0]) / 64,
                            (w.shadow_x - start + 60) / 64,
                            index / max(1, len(w.level["sections"]) - 1),
                            float(index == len(w.level["sections"]) - 1)]
            if self.observation_mode == "local" and not full and abs(w.light_x - w.shadow_x) > 260:
                precision[[0, 4] if agent == "shadow" else [1, 2, 3, 5]] = 0
        return np.clip(np.concatenate((arr, precision)), -1, 1)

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
