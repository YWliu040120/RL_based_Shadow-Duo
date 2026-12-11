"""Fixed-step game simulation; no rendering or RL dependencies."""
import copy
import json
import math
from pathlib import Path

from .levels import load_level
from .lighting import project
from .planning_dynamics import PlanningDynamics


class World(PlanningDynamics):
    def __init__(self, level_id="D01", seed=None, config=None, level_override=None):
        self.level_id = level_id
        self.level_override = level_override
        self.level = copy.deepcopy(level_override) if level_override is not None else load_level(level_id, seed)
        path = Path(__file__).resolve().parents[3] / "configs" / "env.json"
        self.config = json.loads(path.read_text()) if config is None else config
        self.seed = seed
        self.reset()

    def reset(self):
        if self.level_override is None and (self.level_id.split("@")[0] in ("D08", "D14")
                or (self.level_id.startswith("D") and "@" in self.level_id)):
            self.level = load_level(self.level_id, self.seed)
        lv = self.level
        self.light_x = float(lv["light"]["spawn"][0])
        self.light_y = float(lv["light"]["track_y"])
        self.theta = math.radians(lv["light"].get("theta_deg", 0))
        self.shadow_x, self.shadow_y = map(float, lv["shadow"]["spawn"])
        self.shadow_vy = 0.0
        self.grounded = True
        self.support = "solid"
        self.physics_tick = 0
        self.route_index = 1
        if lv.get("planning_version"):
            self.reset_planning()
        self.platforms = self._project()
        self.moving_platforms = self._moving_platforms()
        self.collected = set()
        self.completed_switches = set()
        self.mounted = False
        self.crossed = False
        solids = sorted(lv["solids"])
        self.gaps = [(a[0] + a[2], b[0], a[1]) for a, b in zip(solids, solids[1:]) if a[0] + a[2] < b[0]]
        self.episode_step = 0
        self.dead = False
        self.success = False
        self.death_reason = None
        self.events = {"gems": 0, "switches": 0, "invalid": 0, "mount": 0, "cross": 0}
        return self

    @property
    def width(self):
        return self.config["character_width"]

    @property
    def height(self):
        return self.config["character_height"]

    def _project(self, ignore_energy=False):
        platforms = {}
        if self.level.get("planning_version") and not ignore_energy and self.light_energy <= 0:
            return platforms
        receivers = {receiver["id"]: receiver for receiver in self.level["receivers"]}
        for index, occluder in enumerate(self.level["occluders"]):
            receiver = receivers.get(occluder.get("receiver_id")) or self.level["receivers"][index]
            if receiver.get("blocked"):
                continue
            if "control_x" in receiver and (receiver["route_index"] != self.route_index
                    or (not receiver.get("dynamic") and abs(self.light_x - receiver["control_x"]) > 20)
                    or abs(self.theta) > .04):
                continue
            endpoints = copy.deepcopy(occluder["endpoints"])
            if receiver.get("dynamic"):
                endpoints = [[x+self.light_x-receiver["control_x"], y] for x, y in endpoints]
            motion = occluder.get("motion")
            if motion:
                shift = motion["amplitude"] * math.sin(2 * math.pi * self.physics_tick / motion["period"])
                endpoints = [[x + shift, y] for x, y in endpoints]
            p = project((self.light_x, self.light_y), endpoints, receiver["y"],
                        self.theta, (receiver["x_min"], receiver["x_max"]),
                        self.config["minimum_platform_width"])
            if p is not None:
                platforms[receiver["id"]] = p
        return platforms

    def _moving_platforms(self):
        result = {}
        for platform in self.level.get("moving_platforms", []):
            x, y = platform["center"]
            shift = platform["amplitude"] * math.sin(
                2*math.pi*self.physics_tick/platform["period"] + platform.get("phase", 0))
            result[platform["id"]] = (x+shift-platform["width"]/2,
                                       x+shift+platform["width"]/2, y)
        return result

    def platform_velocity(self, platform_id):
        """Public physical shuttle velocity, in world units per second."""
        for p in self.level.get("moving_platforms", []):
            if p["id"] == platform_id:
                angle = 2*math.pi*self.physics_tick/p["period"] + p.get("phase", 0)
                return p["amplitude"]*math.cos(angle)*2*math.pi/p["period"]*self.config["physics_hz"]
        return 0.

    def _overlap(self, a, b):
        return a[0] < b[0] + b[2] and a[0] + a[2] > b[0] and a[1] < b[1] + b[3] and a[1] + a[3] > b[1]

    def _on_solid(self):
        feet = self.shadow_y + self.height
        return any(abs(feet - y) < 1.0 and self.shadow_x + self.width > x and self.shadow_x < x + w
                   for x, y, w, _ in self.level["solids"])

    def _substep(self, lm, lt, sm, jump):
        cfg = self.config
        dt = 1 / cfg["physics_hz"]
        track = self.level["light"]["track"]
        old_light_x = self.light_x
        self.light_x = min(track[1], max(track[0], self.light_x + lm * cfg["light_speed"] * dt))
        for gate in self.level.get("gates", []):
            if gate.get("agent") != "light" or self.gate_open(gate):
                continue
            if lm > 0 and old_light_x <= gate["x"] and self.light_x >= gate["x"]:
                self.light_x = gate["x"]
            elif lm < 0 and old_light_x >= gate["x"]+gate["width"] and self.light_x <= gate["x"]+gate["width"]:
                self.light_x = gate["x"]+gate["width"]
        limit = math.radians(cfg["max_angle_deg"])
        self.theta = min(limit, max(-limit, self.theta + lt * math.radians(cfg["angular_speed_deg"]) * dt))
        if self.level.get("planning_version"):
            self.select_planning_target()
            self.update_energy(dt)
        old_platforms = self.platforms
        old_moving = self.moving_platforms
        self.physics_tick += 1
        self.platforms = self._project()
        self.moving_platforms = self._moving_platforms()
        if self.support in old_moving and self.grounded:
            old = old_moving[self.support]
            new = self.moving_platforms[self.support]
            self.shadow_x += (new[0]+new[1]-old[0]-old[1])/2
            self.shadow_y = new[2]-self.height
        if self.support in old_platforms and self.support in self.platforms and self.grounded:
            old = old_platforms[self.support]
            new = self.platforms[self.support]
            dynamic = any(r["id"] == self.support and r.get("dynamic") for r in self.level["receivers"])
            if not dynamic:
                self.shadow_x += (new[0] + new[1] - old[0] - old[1]) / 2
            self.shadow_y = new[2] - self.height
            self.grounded = self.shadow_x + self.width > new[0] and self.shadow_x < new[1]
            if not self.grounded:
                self.support = None
        elif self.support in old_platforms and self.support not in self.platforms:
            self.grounded = False
            self.support = None
        if jump:
            if self.grounded:
                self.shadow_vy = -cfg["jump_speed"]
                self.grounded = False
                self.support = None
            else:
                self.events["invalid"] += 1
        self.shadow_x = min(self.level["world_size"][0] - self.width,
                            max(0, self.shadow_x + sm * cfg["shadow_speed"] * dt))
        for gate in self.level.get("gates", []):
            if gate.get("agent") == "light":
                continue
            if "y" in gate and not (self.shadow_y < gate["y"] + gate["height"]
                                    and self.shadow_y + self.height > gate["y"]):
                continue
            if not self.gate_open(gate) and self.shadow_x < gate["x"] + gate["width"] and self.shadow_x + self.width > gate["x"]:
                if sm > 0:
                    self.shadow_x = gate["x"] - self.width
                elif sm < 0:
                    self.shadow_x = gate["x"] + gate["width"]
        if self.grounded and self.support == "solid" and not self._on_solid():
            self.grounded = False
            self.support = None
        if self.grounded and self.support in self.moving_platforms:
            p = self.moving_platforms[self.support]
            if not (self.shadow_x+self.width > p[0] and self.shadow_x < p[1]):
                self.grounded = False
                self.support = None
        if not self.grounded:
            old_bottom = self.shadow_y + self.height
            self.shadow_vy += cfg["gravity"] * dt
            new_y = self.shadow_y + self.shadow_vy * dt
            new_bottom = new_y + self.height
            if self.shadow_vy >= 0:
                surfaces = [(y, "solid") for x, y, w, _ in self.level["solids"]
                            if self.shadow_x + self.width > x and self.shadow_x < x + w]
                surfaces += [(p[2], key) for key, p in self.platforms.items()
                             if self.shadow_x + self.width > p[0] and self.shadow_x < p[1]]
                surfaces += [(p[2], key) for key, p in self.moving_platforms.items()
                             if self.shadow_x+self.width > p[0] and self.shadow_x < p[1]]
                hits = [(y, key) for y, key in surfaces if old_bottom <= y + 1e-6 and new_bottom >= y]
                if hits:
                    y, key = min(hits)
                    new_y = y - self.height
                    self.shadow_vy = 0.0
                    self.grounded = True
                    self.support = key
            self.shadow_y = new_y
        self._events()

    def _events(self):
        body = (self.shadow_x, self.shadow_y, self.width, self.height)
        for gem in self.level["gems"]:
            gx, gy = gem["position"]
            if gem["id"] not in self.collected and self._overlap(body, (gx - 10, gy - 10, 20, 20)):
                self.collected.add(gem["id"])
                if self.level.get("planning_version"):
                    gain=min(self.level["energy"]["capacity"]-self.light_energy,gem.get("energy",0.))
                    self.light_energy+=gain
                    self.energy_from_gems+=gain
                if gem.get("required", True):
                    self.events["gems"] += 1
        for switch in self.level["switches"]:
            if switch.get("kind") == "checkpoint":
                continue
            sx, sy = switch["position"]
            if switch.get("kind") == "light":
                activated = abs(self.light_x - sx) <= switch.get("radius", 14)
            else:
                activated = self._overlap(body, (sx - 14, sy - 10, 28, 10))
                if self.level.get("mechanics_version"):
                    activated &= self.grounded and abs(self.shadow_y+self.height-sy) < 2
            if switch["id"] not in self.completed_switches and activated:
                self.completed_switches.add(switch["id"])
                if switch.get("required", True):
                    self.events["switches"] += 1
        if not self.mounted and self.support in self.platforms:
            self.mounted = True
            self.events["mount"] = 1
        if not self.crossed and self.gaps:
            _, end, top = self.gaps[0]
            feet = self.shadow_y + self.height
            if self.shadow_x > end and (self.grounded or feet <= top + 1.0):
                self.crossed = True
                self.events["cross"] = 1
        if self.shadow_y > self.level["world_size"][1] or any(self._overlap(body, h) for h in self.level["hazards"]):
            self.dead = True
            self.death_reason = "hazard_or_fall"
            return
        if self.level.get("planning_version"):
            self.planning_events()
            return
        if self.route_index < len(self.level["route"]):
            node = self.level["route"][self.route_index]
            x, y = node["position"]
            if (abs(self.shadow_x - x) <= node["radius"] and self.grounded
                    and abs(self.shadow_y + self.height - y) < 2
                    and abs(self.light_x - node["light_target"]) <= 20):
                switch_id = f"S{self.route_index}"
                if any(s["id"] == switch_id for s in self.level["switches"]):
                    self.completed_switches.add(switch_id)
                    self.events["switches"] += 1
                self.route_index += 1
        self.success = (self.route_index == len(self.level["route"])
                        and len(self.collected) == len(self.level["gems"]))
        return

    def gate_open(self, gate):
        if gate.get("kind") == "timed":
            return (self.episode_step % gate["period"]) < gate["open_steps"]
        return all(switch in self.completed_switches for switch in gate.get("requires", []))

    def potential(self):
        """Remaining mission checkpoints plus bounded local approach costs."""
        if self.level.get("planning_version"):
            return self.planning_potential()
        route = self.level["route"]
        if self.route_index == len(route):
            return 0.
        node = route[self.route_index]
        x, y = node["position"]
        distance = math.hypot(x - self.shadow_x, y - self.shadow_y - self.height)
        return -(2.5 * (len(route) - self.route_index) / len(route)
                 + .3 * min(1., distance / 600)
                 + .2 * min(1., abs(self.light_x - node["control_x"]) / 600))

    def step(self, light_action, shadow_action):
        if self.dead or self.success:
            raise RuntimeError("Episode ended; reset before stepping")
        lm, lt = light_action // 3 - 1, light_action % 3 - 1
        sm, jump = shadow_action // 2 - 1, bool(shadow_action % 2)
        self.events = {"gems": 0, "switches": 0, "invalid": 0, "mount": 0, "cross": 0}
        for sub in range(self.config["decision_repeat"]):
            self._substep(lm, lt, sm, jump and sub == 0)
            if self.dead or self.success:
                break
        self.episode_step += 1
        return copy.copy(self.events)

    def snapshot(self):
        state = (round(self.light_x, 6), round(self.theta, 8), round(self.shadow_x, 6),
                round(self.shadow_y, 6), round(self.shadow_vy, 6), self.support,
                tuple(sorted(self.collected)), tuple(sorted(self.completed_switches)),
                self.episode_step, self.physics_tick, self.dead, self.success)
        state = state + (self.route_index,)
        if self.level.get("planning_version"):
            state += (round(self.light_energy,6),tuple(self.target_choices),self.branch_locked,
                      tuple(self.visited_nodes),round(self.graph_progress,8),
                      round(self.energy_used,6),round(self.energy_recharged,6),round(self.energy_from_gems,6))
        return state
