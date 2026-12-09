"""Diverse-only level loader. @1/@2/@4 select seeded short route windows."""
import copy
from .diverse_levels import witnessed_diverse

FIXED_LEVELS = tuple(f"D{i:02d}" for i in range(1, 8))
ALL_LEVELS = FIXED_LEVELS + ("D08",)


def load_level(level_id="D01", seed=None):
    base, separator, count = level_id.partition("@")
    if base not in ALL_LEVELS:
        raise ValueError(f"Unknown level: {level_id}; supported levels are D01–D08")
    length = int(count) if separator else 7
    return copy.deepcopy(witnessed_diverse(base, 0 if seed is None else seed, length))
