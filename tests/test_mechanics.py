"""Physical interaction and training integration for the first mechanics stage."""
import json

import numpy as np
import pytest

from shadow_duo.agents.scripted_agent import scripted_actions
from shadow_duo.envs import ShadowDuoParallelEnv
from shadow_duo.game.world import World
from shadow_duo.training.curriculum import Curriculum


@pytest.mark.parametrize("level", ("D09", "D10", "D11"))
@pytest.mark.parametrize("length", (1, 2, 4, 7))
def test_mechanics_complete_witness_and_observations(level, length):
    env = ShadowDuoParallelEnv(f"{level}@{length}", reward_mode="potential")
    obs, _ = env.reset(seed=17)
    assert all(v.shape == (128,) for v in obs.values())
    while env.agents:
        obs, rewards, _, _, _ = env.step(scripted_actions(env.world))
        assert env.state_space.contains(env.state())
        assert all(env.observation_space(a).contains(v) for a, v in obs.items())
        assert np.isfinite(rewards["light"])
    assert env.world.success, env.world.snapshot()
    if length == 7:
        assert 50 <= env.world.episode_step/15 <= 80
    env.close()


def test_dynamic_shadow_follows_light_but_does_not_carry_shadow():
    w = World("D09@1")
    node = w.level["route"][1]
    w.light_x = node["control_x"]
    w.platforms = w._project()
    old = w.platforms[node["receiver"]]
    w.light_x += 8
    new = w._project()[node["receiver"]]
    assert new[0]-old[0] == pytest.approx(8)
    assert new[1]-old[1] == pytest.approx(8)
    w.platforms = w._project()
    w.shadow_x = w.light_x-12
    w.shadow_y = new[2]-w.height
    w.support = node["receiver"]
    before = w.shadow_x
    w.step(7, 2)
    assert w.shadow_x == before
    # Moving the light away cannot magically keep supporting Shadow.
    for _ in range(12):
        w.step(7, 2)
    assert not w.grounded
    assert w.shadow_y > new[2]-w.height


def test_shuttle_carries_and_jump_detaches():
    w = World("D11@1")
    key, p = next(iter(w.moving_platforms.items()))
    w.physics_tick = 90
    w.moving_platforms = w._moving_platforms()
    p = w.moving_platforms[key]
    w.shadow_x = (p[0]+p[1])/2-12
    w.shadow_y = p[2]-w.height
    w.support = key
    before = w.shadow_x
    w.step(4, 2)
    assert w.grounded and w.support == key and w.shadow_x > before
    w.step(4, 3)
    assert not w.grounded and w.support is None and w.shadow_vy < 0


def test_shadow_unlocks_light_rail_and_switch_is_not_automatic():
    w = World("D10@1")
    gate = w.level["gates"][0]
    w.light_x = gate["x"]-2
    w.step(7, 2)
    assert w.light_x == gate["x"] and not w.gate_open(gate)
    switch = w.level["switches"][0]
    w.shadow_x, feet = switch["position"]
    w.shadow_y = feet-w.height
    w.support = "solid"
    w.grounded = True
    w.step(4, 2)
    assert w.gate_open(gate)
    w.step(7, 2)
    assert w.light_x > gate["x"]
    assert w.route_index == 1  # Unlocking precedes the joint checkpoint.


def test_mechanics_replay_and_render(tmp_path):
    from shadow_duo.evaluation.replay import save_replay, replay
    env = ShadowDuoParallelEnv("D11@1", render_mode="rgb_array")
    env.reset(seed=7)
    before = env.world.snapshot()
    assert env.render().shape == (540, 960, 3)
    assert env.world.snapshot() == before
    actions = []
    while env.agents:
        action = scripted_actions(env.world)
        actions.append(action)
        env.step(action)
    path = tmp_path/"shuttle.json"
    save_replay(path, "D11@1", 7, actions, json.dumps(env.world.snapshot()))
    assert replay(path)["level"] == "D11@1"
    env.close()


def test_mechanics_curriculum_bc_and_model():
    import torch
    from shadow_duo.agents.networks import PolicyBundle
    from shadow_duo.training.behavior_clone import collect_witness
    schedule = Curriculum(levels=("D09", "D10", "D11"), intro_levels=("D09", "D10", "D11"))
    assert schedule.current_levels() == ("D09@1", "D10@1", "D11@1")
    assert schedule.final_levels() == ("D09@7", "D10@7", "D11@7")
    data, episodes = collect_witness(schedule.current_levels(), 1, 0, "mechanics", "potential", .999)
    assert episodes == 3
    assert np.asarray(data["ol"]).shape[1] == 128
    model = PolicyBundle(observation_dim=128)
    assert model.light(torch.as_tensor(data["ol"][0])).shape == (9,)
    with pytest.raises(ValueError, match="mechanics"):
        ShadowDuoParallelEnv("D09", observation_mode="global")


def test_mechanics_checkpoint_selection_uses_configured_suite(tmp_path, monkeypatch):
    import torch
    import shadow_duo.training.ppo as ppo
    monkeypatch.setattr(ppo, "validation_success", lambda *a, **kw: 1.)
    curriculum = dict(levels=["D09", "D10", "D11"], intro_levels=["D09", "D10", "D11"])
    ppo.train(level="D09", observation_mode="mechanics", total_steps=32, num_envs=1,
              rollout_steps=8, epochs=1, minibatch_size=8, validation_interval=8,
              curriculum=curriculum, device="cpu", checkpoint_dir=tmp_path)
    rows = [json.loads(s) for s in (tmp_path/"train.jsonl").read_text().splitlines()]
    assert rows[-1]["validation_levels"] == ["D09@7", "D10@7", "D11@7"]
    saved = torch.load(tmp_path/"best.pt", weights_only=False, map_location="cpu")
    assert saved["model"]["light.0.weight"].shape[1] == 128
    assert saved["step"] == 32
    assert saved["config"]["curriculum_spec"] == curriculum
