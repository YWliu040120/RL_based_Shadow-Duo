import json
import copy
from pathlib import Path
import random
from functools import lru_cache

LEVEL_DIR = Path(__file__).resolve().parents[3] / "levels"


FIXED_LEVELS = tuple(f"L{i:02d}" for i in range(1, 8))


def load_template(level_id):
    with (LEVEL_DIR / f"{level_id}.json").open(encoding="utf-8") as file:
        return json.load(file)


def long_level(level_id, seed=0, section_count=7):
    """Compose seven traversal sections into a scrolling cooperative route."""
    if section_count not in (1, 2, 4, 7):
        raise ValueError("section_count must be 1, 2, 4 or 7")
    rng = random.Random(seed)
    number = int(level_id[1:])
    modules = ([rng.choice(FIXED_LEVELS) for _ in range(section_count)] if number == 8 else
               [level_id] * section_count)
    level = copy.deepcopy(load_template(modules[0]))
    for key in ("solids", "occluders", "receivers", "gems", "switches", "hazards", "gates"):
        level[key] = []
    level.update(id=level_id, name=f"Long Route {level_id}", world_size=[section_count * 960, 540],
                 max_steps=2400, layout_version=2, sections=[])
    level["light"].update(track=[80, section_count * 960 - 80],
                          exit=[section_count * 960 - 160, 80])
    level["shadow"]["exit"] = [section_count * 960 - 120, 414]
    for index, module_id in enumerate(modules):
        module = load_template(module_id)
        offset = index * 960
        prefix = f"Z{index}_"
        level["sections"].append({"offset": offset, "template": module_id,
                                  "light_anchor": offset + 460})
        for key in ("solids", "hazards"):
            for rect in module[key]:
                rect = rect.copy(); rect[0] += offset
                level[key].append(rect)
        for key in ("occluders", "receivers", "gems", "switches", "gates"):
            for item in copy.deepcopy(module.get(key, [])):
                item["id"] = prefix + item["id"]
                if "motion" in item:
                    item["motion"]["amplitude"] = 1
                if "receiver_id" in item:
                    item["receiver_id"] = prefix + item["receiver_id"]
                if "requires" in item:
                    item["requires"] = [prefix + s for s in item["requires"]]
                for endpoint in item.get("endpoints", []):
                    endpoint[0] += offset
                if "position" in item:
                    item["position"][0] += offset
                for field in ("x", "x_min", "x_max"):
                    if field in item:
                        item[field] += offset
                level[key].append(item)
    return level


def load_level(level_id="L01", seed=None):
    if "@" in level_id:
        base, count = level_id.split("@", 1)
        count = int(count)
        if base == "L08":
            return copy.deepcopy(random_level(0 if seed is None else seed, section_count=count))
        if base not in FIXED_LEVELS:
            raise ValueError(f"Unknown level: {level_id}")
        return long_level(base, section_count=count)
    if level_id == "L08":
        return copy.deepcopy(random_level(0 if seed is None else seed))
    if level_id not in FIXED_LEVELS:
        raise ValueError(f"Unknown level: {level_id}")
    return long_level(level_id, section_count=7)


@lru_cache(maxsize=128)
def random_level(seed, max_retries=30, section_count=7):
    """Sample module sequences and reject candidates without a scripted witness."""
    from shadow_duo.agents.scripted_agent import scripted_actions
    from .world import World

    for attempt in range(max_retries):
        template = long_level("L08", seed + attempt * 100003, section_count)
        witness = []
        world = World(level_override=template, seed=seed)
        for _ in range(template["max_steps"]):
            actions = scripted_actions(world)
            witness.append((actions["light"], actions["shadow"]))
            world.step(*witness[-1])
            if world.success or world.dead:
                break
        if world.success:
            template["generation"] = {"seed": seed, "rejected_before_accept": attempt,
                                      "witness": witness}
            return template
    raise RuntimeError(f"Could not generate a witnessed level after {max_retries} tries")
