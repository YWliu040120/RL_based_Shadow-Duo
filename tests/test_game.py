"""Physics and reward regressions for diverse missions."""
import random
from shadow_duo.game.world import World
from shadow_duo.agents.scripted_agent import scripted_actions


def test_deterministic_trajectory():
    a, b = World("D01", seed=42), World("D01", seed=42)
    while not (a.success or a.dead):
        actions = scripted_actions(a)
        for world in (a, b):
            world.step(actions["light"], actions["shadow"])
        assert a.snapshot() == b.snapshot()
    assert a.success


def test_projection_requires_correct_control_point():
    w = World("D01")
    node = w.level["route"][1]
    w.light_x = node["control_x"]
    w.platforms = w._project()
    assert node["receiver"] in w.platforms
    w.light_x += 32
    assert node["receiver"] not in w._project()
    w.light_x = node["control_x"]
    w.theta = .2
    assert node["receiver"] not in w._project()


def test_milestones_fire_once_per_episode():
    w = World("D01")
    mounts = crosses = 0
    while not (w.success or w.dead):
        a = scripted_actions(w)
        events = w.step(a["light"], a["shadow"])
        mounts += events["mount"]
        crosses += events["cross"]
    assert w.success and mounts == 1 and crosses == 1


def test_required_switch_and_gate_height():
    w = World("D05")
    gate = w.level["gates"][0]
    assert not w.gate_open(gate)
    w.shadow_x = gate["x"] - w.width - 1
    w.shadow_y = gate["y"] - 100
    w.grounded = False
    w.support = None
    w.step(4, 4)
    assert w.shadow_x > gate["x"] - w.width  # A door on another floor must not block.
    w.shadow_x = gate["x"] - w.width - 1
    w.shadow_y = gate["y"] + 20
    w.step(4, 4)
    assert w.shadow_x <= gate["x"] - w.width
    w.completed_switches.update(gate["requires"])
    assert w.gate_open(gate)


def test_potential_bounded_and_goals_improve_it():
    for level in ("D01", "D03", "D05", "D08"):
        w = World(level, seed=0)
        initial = w.potential()
        while not (w.success or w.dead) and w.episode_step < w.level["max_steps"]:
            a = scripted_actions(w)
            w.step(a["light"], a["shadow"])
            assert -3.4 <= w.potential() <= 0
        assert w.success
        assert w.potential() == 0 and initial < -1
    rng = random.Random(0)
    w = World("D01")
    for _ in range(200):
        w.step(rng.randrange(9), rng.randrange(6))
        assert -3.4 <= w.potential() <= 0
        if w.dead or w.success:
            break
