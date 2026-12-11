"""Diverse-only level loader. @1/@2/@4 select seeded short route windows."""
import copy
from .diverse_levels import witnessed_diverse
from .mechanics_levels import MECHANICS_LEVELS, mechanics_level
from .planning_levels import PLANNING_LEVELS, witnessed_planning

FIXED_LEVELS = tuple(f"D{i:02d}" for i in range(1, 8))
LEGACY_LEVELS = FIXED_LEVELS + ("D08",)
ALL_LEVELS = LEGACY_LEVELS + MECHANICS_LEVELS + PLANNING_LEVELS


def load_level(level_id="D01", seed=None):
    base, separator, count = level_id.partition("@")
    if base not in ALL_LEVELS:
        raise ValueError(f"Unknown level: {level_id}; supported levels are D01–D14")
    length = int(count) if separator else 7
    generator = witnessed_planning if base in PLANNING_LEVELS else mechanics_level if base in MECHANICS_LEVELS else witnessed_diverse
    return copy.deepcopy(generator(base, 0 if seed is None else seed, length))
