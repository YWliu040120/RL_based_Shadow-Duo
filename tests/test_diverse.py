import json

import pytest

from shadow_duo.agents.scripted_agent import scripted_actions
from shadow_duo.envs import ShadowDuoParallelEnv
from shadow_duo.game.world import World
from shadow_duo.training.curriculum import Curriculum


@pytest.mark.parametrize("level", [f"D{i:02d}" for i in range(1, 9)])
def test_diverse_witnesses(level):
    w = World(level, seed=0)
    while not (w.dead or w.success) and w.episode_step < w.level["max_steps"]:
        action = scripted_actions(w)
        w.step(action["light"], action["shadow"])
    assert w.success, (level, w.snapshot())
    assert 45 <= w.episode_step / 15 <= 75
    assert len(w.collected) == len(w.level["gems"])
    assert abs(w.light_x - w.level["light"]["exit"][0]) <= 24
    assert abs(w.shadow_y + w.height - w.level["shadow"]["exit"][1] - w.height) < 2


def test_random_diverse_has_different_replayable_layouts():
    layouts = set()
    for seed in range(10):
        w = World("D08", seed=seed)
        layouts.add(json.dumps(w.level["route"]))
        assert w.level == World("D08", seed=seed).level
        for action in w.level["generation"]["witness"]:
            w.step(*action)
        assert w.success
    assert len(layouts) == 10


def test_foldback_and_vertical_geometry():
    for level in ("D03", "D05", "D07"):
        route = World(level).level["route"]
        assert any(n["direction"] == -1 for n in route[1:])
        assert len({n["position"][1] for n in route}) > 1
    ys = [n["position"][1] for n in World("D02").level["route"]]
    assert max(ys) - min(ys) > 500


def test_short_tasks_include_leftward_return_segments():
    seen_left = False
    for seed in range(10):
        w = World("D05@2", seed=seed)
        seen_left |= any(n["direction"] < 0 for n in w.level["route"][1:])
        while not (w.dead or w.success) and w.episode_step < w.level["max_steps"]:
            a = scripted_actions(w)
            w.step(a["light"], a["shadow"])
        assert w.success, seed
    assert seen_left
    schedule = Curriculum(family="D", stage=1)
    assert len(schedule.current_levels()) == 8


def test_diverse_observations_camera_and_gate_height():
    env = ShadowDuoParallelEnv("D05", render_mode="rgb_array")
    obs, _ = env.reset(seed=0)
    assert env.state_space.contains(env.state())
    assert all(env.observation_space(a).contains(v) for a, v in obs.items())
    before = env.world.snapshot()
    assert env.render().shape == (540, 960, 3)
    assert env.world.snapshot() == before
    env.close()
    with pytest.raises(ValueError, match="global"):
        ShadowDuoParallelEnv("D01", observation_mode="local")


def test_diverse_curriculum_and_model_input():
    from shadow_duo.agents.networks import PolicyBundle
    import torch
    schedule = Curriculum(family="D")
    assert schedule.current_levels() == ("D01@1",)
    for _ in range(3):
        schedule.update(1.)
    assert set(schedule.current_levels()) == {f"D{i:02d}@7" for i in range(1, 9)}
    env = ShadowDuoParallelEnv("D01@1")
    obs, _ = env.reset()
    m = PolicyBundle(observation_dim=96)
    assert m.light(torch.as_tensor(obs["light"])).shape == (9,)
    env.close()
