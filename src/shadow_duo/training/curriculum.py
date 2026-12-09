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

    def __post_init__(self):
        if not self.stages or any(len(s) != 1 or s[0] not in (1, 2, 4, 7) for s in self.stages):
            raise ValueError("Curriculum stages must contain route lengths: [1], [2], [4], [7]")
        if self.stages[-1][0] != 7:
            raise ValueError("The final curriculum stage must use seven sections")

    @property
    def section_count(self):
        return self.stages[self.stage][0]

    def current_levels(self):
        return (f"L01@{self.section_count}",) if self.section_count < 7 else tuple(
            f"L{i:02d}@7" for i in range(1, 8)) + ("L08@7",)

    def choose(self):
        if self.stage and random.random() < self.rehearsal_fraction:
            earlier = [count for stage in self.stages[:self.stage] for count in stage]
            return f"L01@{random.choice(earlier)}"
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
