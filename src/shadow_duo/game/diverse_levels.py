"""Checkpoint missions on two-dimensional platform graphs (D01–D08)."""
import random
from functools import lru_cache


NAMES = ("Rolling Hills", "Sky Staircase", "Two Branches", "Island Relay",
         "Return with the Key", "Clockwork Passage", "Crossed Galleries", "Random Ruins")


@lru_cache(maxsize=128)
def witnessed_diverse(level_id, seed=0, length=7):
    if level_id != "D08":
        return diverse_level(level_id, seed, length)
    from .world import World
    for attempt in range(30):
        level = diverse_level(level_id, seed + attempt * 100003, length)
        world = World(level_id, seed, level_override=level)
        actions = []
        while not (world.success or world.dead) and world.episode_step < level["max_steps"]:
            action = diverse_actions(world)
            actions.append((action["light"], action["shadow"]))
            world.step(*actions[-1])
        if world.success:
            level["generation"] = {"seed": seed, "rejected_before_accept": attempt, "witness": actions}
            return level
    raise RuntimeError("No witnessed D08 layout within 30 attempts")


def diverse_level(level_id, seed=0, length=7):
    base = level_id.split("@")[0]
    number = int(base[1:])
    if base not in tuple(f"D{i:02d}" for i in range(1, 9)) or length not in (1, 2, 4, 7):
        raise ValueError(level_id)
    rng = random.Random(seed)
    kind = rng.randint(1, 7) if number == 8 else number
    if kind == 1:
        points = [(160 + 400 * i, (700, 735, 770, 735)[i % 4]) for i in range(13)]
    elif kind == 2:
        points = [(160 + 340 * i, 1100 - 40 * i) for i in range(15)]
    elif kind == 3:
        points = [(160 + 400 * i, 650) for i in range(5)]
        points += [(2160, 610), (2560, 570), (2960, 610), (3360, 650)]
        points += [(2960 - 400 * i, 950) for i in range(4)]
    elif kind == 4:
        points = [(160 + 360 * i, (700, 725, 750, 725)[i % 4]) for i in range(16)]
    elif kind == 5:
        points = [(160 + 400 * i, 650) for i in range(6)]
        points += [(2560, 950)] + [(2160 - 400 * i, 950) for i in range(6)]
    elif kind == 6:
        points = [(160 + 400 * i, (750, 720, 690, 720)[i % 4]) for i in range(12)]
    else:
        points = [(160 + 400 * i, 650 - 30 * i) for i in range(6)]
        points += [(2560, 700)] + [(2160 - 400 * i, 700 + 30 * i) for i in range(6)]
    # Randomize geometry as well as template identity, without changing jump limits.
    if number == 8:
        points = [(x + (rng.randint(-18, 18) if i else 0), y) for i, (x, y) in enumerate(points)]
    if length != 7:
        # Train short tasks from different portions of the full route, including
        # the leftward return corridor; taking only the prefix never teaches it.
        start = rng.randrange(len(points) - length)
        points = points[start:start + length + 1]
    width = max(x for x, _ in points) + 240
    height = max(y for _, y in points) + 200
    platform_width = 90 if kind == 4 else 180
    lv = dict(id=level_id, name=NAMES[number - 1], suite="diverse", layout_version=3,
              world_size=[width, height], max_steps=2400, solids=[], hazards=[],
              occluders=[], receivers=[], gates=[], gems=[], switches=[], route=[])
    lv["light"] = dict(spawn=[points[0][0], 80], track=[20, width - 20], track_y=80,
                        exit=[points[-1][0], 80], theta_deg=0)
    lv["shadow"] = dict(spawn=[points[0][0], points[0][1] - 36],
                         exit=[points[-1][0], points[-1][1] - 36])
    for i, (x, y) in enumerate(points):
        lv["solids"].append([x - platform_width / 2, y, platform_width, 18])
        node = dict(id=f"C{i}", position=[x, y], radius=6, light_target=x)
        lv["route"].append(node)
        if not i:
            continue
        px, py = points[i - 1]
        left = min(px, x) + platform_width / 2
        right = max(px, x) - platform_width / 2
        anchor = (left + right) / 2
        receiver_y = min(py, y)
        node.update(control_x=anchor, source=[px, py], direction=1 if x > px else -1,
                    gap=[left, right], receiver=f"R{i}")
        # Endpoint projection has the same magnification at every floor height.
        magnification = 370 / 150
        half = (right - left + 48) / (2 * magnification)
        lv["occluders"].append(dict(id=f"O{i}", receiver_id=f"R{i}",
            endpoints=[[anchor - half, 80 + (receiver_y - 80) / magnification],
                       [anchor + half, 80 + (receiver_y - 80) / magnification]]))
        lv["receivers"].append(dict(id=f"R{i}", y=receiver_y,
            x_min=left - 24, x_max=right + 24, control_x=anchor, route_index=i))
        lv["gems"].append(dict(id=f"G{i}", position=[x, y - 24], required=True))
        if kind == 5:
            node["light_target"] = min(width - 30, x + 140)
        if kind in (5, 7):
            lv["switches"].append(dict(id=f"S{i}", kind="checkpoint", position=[x, y],
                                       route_index=i, required=True))
            if i > 1:
                lv["gates"].append(dict(id=f"Door{i}", x=x - 60 if x > px else x + 40,
                    y=y - 100, height=100, width=12, requires=[f"S{i-1}"]))
        if (kind == 6 and i % 3 == 0) or (number == 8 and kind != 6 and i % 6 == 0):
            lv["gates"].append(dict(id=f"Clock{i}", kind="timed", x=x - 60 if x > px else x + 40,
                y=y - 100, height=100, width=12,
                period=rng.choice((90, 100, 110)) if number == 8 else 100, open_steps=45))
    lv["light"]["exit"][0] = lv["route"][-1]["light_target"]
    return lv


def diverse_actions(w):
    """Geometric witness: align light, cross to the objective, confirm together."""
    if w.level.get("planning_version"):
        from .planning_levels import planning_actions
        return planning_actions(w)
    if w.level.get("mechanics_version"):
        from .mechanics_levels import mechanics_actions
        if w.route_index < len(w.level["route"]):
            node = w.level["route"][w.route_index]
            if node.get("dynamic_bridge") or node.get("moving_platform"):
                return mechanics_actions(w)
    return geometric_actions(w)


def geometric_actions(w):
    """Controller for one static crossing; no high-level route selection."""
    if w.route_index >= len(w.level["route"]):
        return {"light": 4, "shadow": 2}
    node = w.level["route"][w.route_index]
    x, y = node["position"]
    arrived = abs(w.shadow_x - x) <= node["radius"] and abs(w.shadow_y + w.height - y) < 2 and w.grounded
    target = node["light_target"] if arrived else node["control_x"]
    move = 1 if w.light_x < target - 3 else -1 if w.light_x > target + 3 else 0
    turn = -1 if w.theta > .015 else 1 if w.theta < -.015 else 0
    direction = node["direction"]
    distance = direction * (x - w.shadow_x)
    ready = node["receiver"] in w.platforms
    if arrived:
        shadow = 2
    elif distance < -node["radius"]:
        shadow = 0 if direction == 1 else 4
    else:
        near_edge = direction * (w.shadow_x - node["source"][0]) >= 5
        shadow = (direction + 1) * 2
        if w.grounded and near_edge and not ready:
            shadow = 2
        elif w.grounded and near_edge and y < w.shadow_y + w.height - 5:
            shadow += 1
    return {"light": (move + 1) * 3 + turn + 1, "shadow": shadow}
