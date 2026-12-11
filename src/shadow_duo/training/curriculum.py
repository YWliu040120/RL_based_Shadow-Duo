"""Simple validation-gated curriculum with rehearsal of earlier stages."""
from dataclasses import dataclass
import random


DEFAULT_STAGES = ((1,), (2,), (4,), (7,))


@dataclass
class Curriculum:
    stages: tuple = DEFAULT_STAGES
    threshold: float = 0.8
    rehearsal_fraction: float = 0.2
    stage: int = 0
    family: str = "D"
    levels: tuple = tuple(f"D{i:02d}" for i in range(1, 9))
    intro_levels: tuple = ("D01",)

    def __post_init__(self):
        if self.family != "D":
            raise ValueError("Unknown curriculum family")
        from shadow_duo.game.levels import ALL_LEVELS
        if not self.levels or len(set(self.levels)) != len(self.levels) or any(l not in ALL_LEVELS for l in self.levels):
            raise ValueError("Curriculum levels must be unique supported level IDs")
        if not self.intro_levels or not set(self.intro_levels) <= set(self.levels):
            raise ValueError("intro_levels must be a nonempty subset of levels")
        if not self.stages or any(len(s) != 1 or s[0] not in (1, 2, 4, 7) for s in self.stages):
            raise ValueError("Curriculum stages must contain route lengths: [1], [2], [4], [7]")
        if self.stages[-1][0] != 7:
            raise ValueError("The final curriculum stage must use full routes (@7)")

    @property
    def section_count(self):
        return self.stages[self.stage][0]

    def current_levels(self):
        levels = self.intro_levels if self.section_count == 1 else self.levels
        return tuple(f"{name}@{self.section_count}" for name in levels)

    def final_levels(self):
        return tuple(f"{name}@7" for name in self.levels)

    def choose(self):
        if self.stage and random.random() < self.rehearsal_fraction:
            count = random.choice([s[0] for s in self.stages[:self.stage]])
            name = random.choice(self.levels if count > 1 else self.intro_levels)
            return f"{name}@{count}"
        return random.choice(self.current_levels())

    @staticmethod
    def parse_level(value, seed=0):
        from shadow_duo.game.levels import load_level
        return load_level(value, seed)

    def update(self, validation_rate):
        if validation_rate >= self.threshold and self.stage < len(self.stages) - 1:
            self.stage += 1
            return True
        return False
