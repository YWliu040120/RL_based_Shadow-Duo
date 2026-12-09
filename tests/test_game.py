from shadow_duo.agents.scripted_agent import scripted_actions
from shadow_duo.game.world import World as LongWorld
from shadow_duo.game.levels import load_template


def World(level="L01", seed=None):
    # Keep isolated physics regression tests on the original one-section fixtures.
    return LongWorld(level, seed, level_override=load_template(level)) if level != "L08" else LongWorld(level, seed)


def test_long_routes_have_minute_witnesses():
    for level in (f"L{i:02d}" for i in range(1, 9)):
        world = LongWorld(level, seed=0)
        while world.episode_step < world.level["max_steps"] and not (world.dead or world.success):
            actions = scripted_actions(world)
            world.step(actions["light"], actions["shadow"])
        assert world.success, (level, world.snapshot())
        assert 45 <= world.episode_step / 15 <= 75


def test_scripted_witnesses():
    for level in (f"L{i:02d}" for i in range(1, 8)):
        world = World(level)
        for _ in range(900):
            actions = scripted_actions(world)
            world.step(actions["light"], actions["shadow"])
            if world.success or world.dead:
                break
        assert world.success and not world.dead, (level, world.snapshot())
        assert len(world.collected) == len(world.level["gems"])


def test_deterministic_trajectory_and_platform_carry():
    worlds = [World("L01", seed=42) for _ in range(2)]
    carried = False
    for _ in range(90):
        action = scripted_actions(worlds[0])
        before = worlds[0].shadow_x
        support = worlds[0].support
        for world in worlds:
            if not world.success:
                world.step(action["light"], action["shadow"])
        assert worlds[0].snapshot() == worlds[1].snapshot()
        carried |= support == "R1" and action["light"] == 5 and worlds[0].shadow_x - before > 12
    assert carried


def test_random_generation_has_reproducible_witnesses():
    for seed in range(20):
        a, b = World("L08", seed), World("L08", seed)
        assert a.level == b.level
        assert a.level["generation"]["seed"] == seed
        for light, shadow in a.level["generation"]["witness"]:
            a.step(light, shadow)
        assert a.success


def test_milestone_events_fire_once_per_episode():
    world = World("L01")
    mounts = crosses = 0
    for _ in range(900):
        actions = scripted_actions(world)
        events = world.step(actions["light"], actions["shadow"])
        mounts += events["mount"]
        crosses += events["cross"]
        if world.success or world.dead:
            break
    assert world.success
    assert mounts == 1 and crosses == 1


def test_milestones_not_awarded_without_crossing():
    world = World("L01")
    world.light_x = 80.0  # no platform over the gap
    mounts = crosses = 0
    for _ in range(200):
        events = world.step(4, 4)
        mounts += events["mount"]
        crosses += events["cross"]
        if world.dead:
            break
    assert world.dead
    assert mounts == 0 and crosses == 0


def test_potential_guides_scripted_solution():
    for level in (f"L{i:02d}" for i in range(1, 8)):
        world = World(level)
        values = [world.potential()]
        for _ in range(900):
            actions = scripted_actions(world)
            world.step(actions["light"], actions["shadow"])
            values.append(world.potential())
            if world.success or world.dead:
                break
        assert world.success, level
        assert values[-1] > values[0] + 1.0, level
        assert min(values) >= -3.4, level
        worst_drop = min(b - a for a, b in zip(values, values[1:]))
        assert worst_drop > -0.05, (level, worst_drop)


def test_potential_never_rewards_falling():
    reference = World("L01")
    reference.light_x = 80.0  # projection misses the receiver: no platform over the gap
    reference.shadow_x = 300.0  # grounded at the gap edge
    edge = reference.potential()
    world = World("L01")
    world.light_x = 80.0
    fell = False
    for _ in range(200):
        world.step(4, 4)
        if world.shadow_x >= 300:
            fell = fell or not world.grounded
            assert world.potential() <= edge + 1e-6
        if world.dead:
            break
    assert fell and world.dead


def test_potential_bounded():
    import random
    rng = random.Random(0)
    for level in ("L01", "L04", "L05", "L08"):
        world = World(level, seed=0)
        for _ in range(300):
            world.step(rng.randrange(9), rng.randrange(6))
            assert -3.4 - 1e-6 <= world.potential() <= 0.0
            if world.dead or world.success:
                break


def test_light_switch_and_timed_gate():
    world = World("L05")
    assert not world.gate_open(world.level["gates"][0])
    world.shadow_x = world.level["gates"][0]["x"] - world.width - 1
    world.step(4, 4)
    assert world.shadow_x <= world.level["gates"][0]["x"] - world.width
    world.light_x = 700
    world._events()
    assert "S2" in world.completed_switches
    world.completed_switches.add("S1")
    assert world.gate_open(world.level["gates"][0])
    timed = World("L06")
    gate = timed.level["gates"][0]
    assert timed.gate_open(gate)
    timed.episode_step = gate["open_steps"]
    assert not timed.gate_open(gate)
