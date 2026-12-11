"""Stage-one cooperative mechanics, using the ordinary fixed-step physics."""
import math
import random


MECHANICS_LEVELS = ("D09", "D10", "D11")


def mechanics_level(level_id, seed=0, length=7):
    if length not in (1, 2, 4, 7):
        raise ValueError("Route length must be 1, 2, 4 or 7")
    rng = random.Random(seed)
    full_count = 16 if level_id == "D09" else 12
    count = full_count if length == 7 else length
    start = 0 if length == 7 else rng.randrange(full_count+1-length)
    points = [(160 + 400 * i, 700) for i in range(start, start + count + 1)]
    width = points[-1][0] + 240
    names = {"D09": "Moving Shadow", "D10": "Mutual Rescue", "D11": "Shuttle Islands"}
    lv = dict(id=level_id, name=names[level_id], suite="diverse", mechanics_version=1,
              layout_version=4, world_size=[width, 900], max_steps=3600,
              solids=[], hazards=[], occluders=[], receivers=[], gates=[], gems=[],
              switches=[], route=[], moving_platforms=[])
    lv["light"] = dict(spawn=[points[0][0], 80], track=[20, width-20], track_y=80,
                       exit=[points[-1][0], 80], theta_deg=0)
    lv["shadow"] = dict(spawn=[points[0][0], 664], exit=[points[-1][0], 664])
    for i, (x, y) in enumerate(points):
        lv["solids"].append([x-90, y, 180, 18])
        node = dict(id=f"C{i}", position=[x, y], radius=6, light_target=x)
        lv["route"].append(node)
        if not i:
            continue
        px, py = points[i-1]
        anchor = (px+x)/2
        node.update(control_x=anchor, source=[px, py], direction=1,
                    gap=[px+90, x-90], receiver=f"R{i}")
        receiver = dict(id=f"R{i}", y=y, x_min=px+66, x_max=x-66,
                        control_x=anchor, route_index=i)
        if level_id == "D11" and i % 2:
            node["moving_platform"] = f"M{i}"
            lv["moving_platforms"].append(dict(id=f"M{i}", center=[anchor, y],
                width=110, amplitude=120, period=360, phase=-math.pi/2, route_index=i))
        else:
            magnification = 370/150
            half = (100 if level_id == "D09" else 268) / (2*magnification)
            if level_id == "D09":
                receiver["dynamic"] = True
                # The occluder moves with Light: the projected footprint follows
                # Light continuously instead of switching on at a control point.
                node["dynamic_bridge"] = True
            lv["receivers"].append(receiver)
            lv["occluders"].append(dict(id=f"O{i}", receiver_id=f"R{i}",
                endpoints=[[anchor-half, 80+(y-80)/magnification],
                           [anchor+half, 80+(y-80)/magnification]]))
        lv["gems"].append(dict(id=f"G{i}", position=[x, y-24], required=True))
        if level_id == "D10":
            switch_id = f"Unlock{i}"
            node["unlock_switch"] = switch_id
            lv["switches"].append(dict(id=switch_id, kind="shadow", position=[x-40, y],
                                       radius=14, required=True))
            lv["gates"].append(dict(id=f"Rail{i}", agent="light", x=anchor+60,
                y=55, width=12, height=50, requires=[switch_id]))
    return lv


def mechanics_actions(w):
    """Witness controller using public bridge, platform and switch geometry."""
    from .diverse_levels import diverse_actions
    if w.route_index >= len(w.level["route"]):
        return {"light": 4, "shadow": 2}
    node = w.level["route"][w.route_index]
    if not (node.get("dynamic_bridge") or node.get("moving_platform")):
        return diverse_actions(w)
    x, y = node["position"]
    arrived = abs(w.shadow_x-x) <= node["radius"] and w.grounded and abs(w.shadow_y+w.height-y) < 2
    if arrived:
        target, sm = node["light_target"], 0
    elif node.get("dynamic_bridge"):
        target = min(node["gap"][1], max(node["gap"][0], w.shadow_x+w.width/2+35))
        p = w.platforms.get(node["receiver"])
        # Light must keep the footprint ahead of Shadow; no horizontal carrying
        # is applied to a projected shadow (unlike a physical shuttle).
        sm = 1 if w.shadow_x < x-6 else -1 if w.shadow_x > x+6 else 0
        if sm > 0 and w.shadow_x+w.width > node["gap"][0] and w.shadow_x+w.width < node["gap"][1]:
            if p is None or w.shadow_x+w.width/2+16 > p[1]:
                sm = 0
    else:
        target = node["control_x"]
        p = w.moving_platforms[node["moving_platform"]]
        if w.support == node["moving_platform"]:
            sm = 1 if (w.shadow_x+w.width >= node["gap"][1]
                       or (p[1] >= node["gap"][1]+24 and w.platform_velocity(node["moving_platform"]) >= 0)) else 0
        elif w.shadow_x >= node["gap"][1]-w.width:
            sm = 1 if w.shadow_x < x-6 else -1 if w.shadow_x > x+6 else 0
        elif w.shadow_x < node["gap"][0]-w.width:
            sm = 1
        else:
            # Wait for the shuttle to dock rather than walking into the gap.
            sm = 1 if p[0] <= w.shadow_x+w.width+4 and p[1] > w.shadow_x+w.width+24 else 0
    move = 1 if w.light_x < target-3 else -1 if w.light_x > target+3 else 0
    turn = -1 if w.theta > .015 else 1 if w.theta < -.015 else 0
    return {"light": (move+1)*3+turn+1, "shadow": (sm+1)*2}
