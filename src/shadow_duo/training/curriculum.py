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

    def __post_init__(self):
        if self.family != "D":
            raise ValueError("Unknown curriculum family")
        if not self.stages or any(len(s) != 1 or s[0] not in (1, 2, 4, 7) for s in self.stages):
            raise ValueError("Curriculum stages must contain route lengths: [1], [2], [4], [7]")
        if self.stages[-1][0] != 7:
            raise ValueError("The final curriculum stage must use seven sections")

    @property
    def section_count(self):
        return self.stages[self.stage][0]

    def current_levels(self):
        if self.section_count == 1:
            return ("D01@1",)
        return tuple(f"D{i:02d}@{self.section_count}" for i in range(1, 9))

    def choose(self):
        if self.stage and random.random() < self.rehearsal_fraction:
            count = random.choice([s[0] for s in self.stages[:self.stage]])
            name = f"D{random.randint(1,8):02d}" if count > 1 else "D01"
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
