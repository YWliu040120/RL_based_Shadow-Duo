"""Transparent geometric baseline and level solvability witness policy."""


def scripted_actions(world):
    if world.level.get("sections"):
        return long_actions(world)
    gap_start = world.level["solids"][0][2]
    gap_end = world.level["solids"][1][0]
    shadow_goal = world.level["shadow"]["exit"][0]
    light_goal = world.level["light"]["exit"][0]
    x = world.shadow_x
    if len(world.level["occluders"]) > 1 and world.support == "R1" and x > 520:
        shadow = 5  # jump to the second shadow platform
    elif x < gap_start - 60:
        shadow = 4  # right
    elif x < gap_start + 3 and world.grounded and world.support == "solid":
        shadow = 5  # right + jump
    elif x < shadow_goal - 8:
        shadow = 4
    elif x > shadow_goal + 8:
        shadow = 0
    else:
        shadow = 2  # wait
    if x > gap_start + 20 and x < gap_end + 30 and world.theta < 0.32:
        light = 5  # turn right; carry platform
    elif x >= gap_end + 30 and world.light_x < light_goal - 5:
        light = 7  # move right, hold angle
    elif world.light_x > light_goal + 5:
        light = 1
    else:
        light = 4
    return {"light": light, "shadow": shadow}


def long_actions(w):
    from shadow_duo.game.levels import load_template
    last = len(w.level["sections"]) - 1
    index = min(int(w.shadow_x // 960), last)
    section = w.level["sections"][index]
    offset = section["offset"]
    module = load_template(section["template"])
    x = w.shadow_x - offset
    start = module["solids"][0][2]
    end = module["solids"][1][0]
    anchor = offset + 460
    # Prepare the next bridge while Shadow waits on safe approach ground.
    if x < start + 3 and w.support == "solid":
        move = 1 if w.light_x < anchor - 4 else -1 if w.light_x > anchor + 4 else 0
        turn = -1 if w.theta > 0.015 else 1 if w.theta < -0.015 else 0
        ready = move == 0 and turn == 0
        shadow = 4 if x < start - 60 else 5 if ready else 2
        return {"light": (move + 1) * 3 + turn + 1, "shadow": shadow}
    shadow = 4
    if section["template"] == "L04" and w.support == f"Z{index}_R1" and x > 520:
        shadow = 5
    if x < end + 30:
        light = 5 if x > start + 20 and w.theta < 0.32 else 4
    else:
        target = offset + (800 if index == last else 1000)
        # Visit mandatory light switches before progressing to the next region.
        pending = [s for s in w.level["switches"] if s.get("kind") == "light"
                   and s["id"].startswith(f"Z{index}_") and s["id"] not in w.completed_switches]
        if pending:
            target = pending[0]["position"][0]
        light = 7 if w.light_x < target - 4 else 1 if w.light_x > target + 4 else 4
    if index == last and x >= 832:
        shadow = 2 if x <= 848 else 0
    return {"light": light, "shadow": shadow}
