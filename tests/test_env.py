import numpy as np
from shadow_duo.envs import ShadowDuoParallelEnv
from shadow_duo.agents.scripted_agent import scripted_actions


def test_api_and_reward():
    env = ShadowDuoParallelEnv("L03")
    obs, info = env.reset(seed=42)
    assert set(obs) == set(env.possible_agents)
    assert env.state_space.contains(env.state())
    total = 0
    while env.agents:
        actions = scripted_actions(env.world)
        obs, rewards, terms, truncs, info = env.step(dict(reversed(list(actions.items()))))
        for agent in env.possible_agents:
            assert env.observation_space(agent).contains(obs[agent])
            assert rewards[agent] == rewards["light"]
        total += rewards["light"]
    assert env.world.success
    assert total > 20
    assert all(terms.values()) and not any(truncs.values())
    env.close()


def test_timeout_and_seed():
    env = ShadowDuoParallelEnv()
    env.reset(seed=7)
    env.world.level["max_steps"] = 1
    _, _, term, trunc, _ = env.step({"light": 4, "shadow": 2})
    assert not any(term.values()) and all(trunc.values()) and not env.agents
    env.close()


def test_parallel_api():
    from pettingzoo.test import parallel_api_test
    for level in [f"L{i:02d}" for i in range(1, 9)]:
        parallel_api_test(ShadowDuoParallelEnv(level), num_cycles=100)


def test_render_does_not_change_simulation():
    env = ShadowDuoParallelEnv(render_mode="rgb_array")
    env.reset(seed=3)
    before = env.world.snapshot()
    frame = env.render()
    assert frame.shape == (540, 960, 3)
    assert env.world.snapshot() == before
    env.close()


def test_all_levels_observations_and_potential():
    for level in [f"L{i:02d}" for i in range(1, 9)]:
        env = ShadowDuoParallelEnv(level, observation_mode="local", reward_mode="potential")
        obs, _ = env.reset(seed=17)
        assert all(env.observation_space(agent).contains(obs[agent]) for agent in env.agents)
        assert env.state_space.contains(env.state())
        _, rewards, _, _, _ = env.step({"light": 4, "shadow": 2})
        assert np.isfinite(rewards["light"])
        env.close()


def test_replay_round_trip(tmp_path):
    import json
    from shadow_duo.evaluation.replay import save_replay, replay
    env = ShadowDuoParallelEnv("L04")
    env.reset(seed=3)
    actions = []
    while env.agents:
        action = scripted_actions(env.world)
        actions.append(action)
        env.step(action)
    path = tmp_path / "witness.json"
    save_replay(path, "L04", 3, actions, json.dumps(env.world.snapshot()))
    assert replay(path)["level"] == "L04"
    env.close()


def test_local_observation_hides_distant_teammate():
    env = ShadowDuoParallelEnv("L01", observation_mode="local")
    obs, _ = env.reset(seed=1)
    assert np.all(obs["shadow"][0:3] == 0)
    assert env.state()[0] > 0
    env.close()


def test_dense_reward_includes_first_time_milestones():
    sparse = ShadowDuoParallelEnv("L01", reward_mode="sparse")
    dense = ShadowDuoParallelEnv("L01", reward_mode="dense")
    sparse.reset(seed=1)
    dense.reset(seed=1)
    totals = {"sparse": 0.0, "dense": 0.0}
    while sparse.agents:
        actions = scripted_actions(sparse.world)
        _, rs, _, _, _ = sparse.step(actions)
        _, rd, _, _, _ = dense.step(actions)
        totals["sparse"] += rs["light"]
        totals["dense"] += rd["light"]
    # Every required gem plus the episode's first mount/cross milestones.
    expected = 2 * len(dense.world.level["gems"]) + 1.5
    assert abs((totals["dense"] - totals["sparse"]) - expected) < 1e-5
    sparse.close()
    dense.close()


def test_potential_death_keeps_full_penalty():
    env = ShadowDuoParallelEnv("L01", reward_mode="potential")
    env.reset(seed=1)
    env.world.light_x = 80.0  # no platform: shadow walks off the edge and dies
    while env.agents:
        _, rewards, _, _, _ = env.step({"light": 4, "shadow": 4})
    assert env.world.dead
    assert rewards["light"] < -4.9
    env.close()


def test_potential_reward_telescopes_on_termination():
    sparse = ShadowDuoParallelEnv("L01", reward_mode="sparse")
    shaped = ShadowDuoParallelEnv("L01", reward_mode="potential")
    sparse.reset(seed=1)
    shaped.reset(seed=1)
    initial_potential = sparse.world.potential()
    difference = 0.0
    discount = 1.0
    while sparse.agents:
        actions = scripted_actions(sparse.world)
        _, base_reward, _, _, _ = sparse.step(actions)
        _, shaped_reward, _, _, _ = shaped.step(actions)
        difference += discount * (shaped_reward["light"] - base_reward["light"])
        discount *= 0.99
    assert abs(difference + initial_potential) < 1e-5
    sparse.close()
    shaped.close()
