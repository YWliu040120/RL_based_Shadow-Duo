import random
import numpy as np

from shadow_duo.training.curriculum import Curriculum
from shadow_duo.envs import ShadowDuoParallelEnv


def test_actor_geometry_has_same_scale_across_route_lengths():
    short = ShadowDuoParallelEnv("L01@1")
    long = ShadowDuoParallelEnv("L01@7")
    a, _ = short.reset(seed=1)
    b, _ = long.reset(seed=1)
    for agent in short.possible_agents:
        np.testing.assert_allclose(a[agent][:16], b[agent][:16], atol=1e-6)
    assert not np.allclose(short.state()[:16], long.state()[:16])
    short.close()
    long.close()


def test_final_curriculum_samples_all_validation_levels():
    schedule = Curriculum(stage=3, rehearsal_fraction=0)
    random.seed(123)
    assert {schedule.choose() for _ in range(200)} == set(schedule.current_levels())
    schedule = Curriculum()
    assert schedule.current_levels() == ("L01@1",)
    for length in (2, 4, 7):
        assert schedule.update(1.0)
        assert schedule.section_count == length


def test_random_stage_reset_uses_episode_seed():
    env = ShadowDuoParallelEnv("L08@1")
    env.reset(seed=10000)
    assert env.world.level["generation"]["seed"] == 10000
    env.reset(seed=10001)
    assert env.world.level["generation"]["seed"] == 10001
    assert env.world.level_override is None
    env.close()


def test_bc_keeps_full_episode_for_small_budget():
    from shadow_duo.training.behavior_clone import collect_witness
    data, episodes = collect_witness(("L01@1",), 1, 0, "global", "potential", .99)
    assert episodes == 1
    assert len(data["al"]) == 84
    assert all(len(v) == 84 for v in data.values())


def test_failed_bc_stops_before_ppo(tmp_path, monkeypatch):
    import pytest
    import shadow_duo.training.ppo as ppo
    import shadow_duo.training.behavior_clone as bc
    monkeypatch.setattr(bc, "behavior_clone", lambda *args, **kwargs: {"transitions": 1})
    monkeypatch.setattr(ppo, "validation_success", lambda *args, **kwargs: 0.0)
    with pytest.raises(RuntimeError, match="PPO was not started"):
        ppo.train(total_steps=8, num_envs=1, bc_steps=1, device="cpu", checkpoint_dir=tmp_path)
    assert (tmp_path / "bc.pt").exists()
    assert (tmp_path / "bc.json").exists()
    assert not (tmp_path / "latest.pt").exists()


def test_bc_restores_best_validation_round(monkeypatch):
    import torch
    import shadow_duo.training.behavior_clone as bc
    from shadow_duo.agents.networks import PolicyBundle
    model = PolicyBundle()
    initial = next(model.light.parameters()).detach().clone()
    def collect(*args, **kwargs):
        return {"ol": [np.zeros(48)], "os": [np.zeros(48)], "state": [np.zeros(48)],
                "al": [0], "as": [0], "ret": [0.]}, 1
    def fit(*args, **kwargs):
        with torch.no_grad():
            next(model.light.parameters()).add_(1)
        return [(0., 0.)]
    monkeypatch.setattr(bc, "collect_witness", collect)
    monkeypatch.setattr(bc, "_fit", fit)
    scores = iter((.8, 1., .2, .1))
    stats = bc.behavior_clone(model, None, ("L01",), 1, validation_fn=lambda: next(scores))
    torch.testing.assert_close(next(model.light.parameters()), initial + 2)
    assert stats["round_validation_success"] == [.8, 1., .2, .1]


def test_best_checkpoint_uses_final_eight_level_validation(tmp_path, monkeypatch):
    import json
    import torch
    import shadow_duo.training.ppo as ppo
    # Controlled scores exercise promotion/checkpoint selection, not policy quality.
    monkeypatch.setattr(ppo, "validation_success", lambda *args, **kwargs: 1.0)
    ppo.train(total_steps=32, num_envs=1, rollout_steps=8, epochs=1,
              minibatch_size=8, validation_interval=8, device="cpu",
              checkpoint_dir=tmp_path, curriculum={})
    rows = [json.loads(s) for s in (tmp_path / "train.jsonl").read_text().splitlines()]
    assert [len(row["validation_levels"]) for row in rows] == [1, 1, 1, 8]
    saved = torch.load(tmp_path / "best.pt", map_location="cpu", weights_only=False)
    assert saved["step"] == 32
    assert saved["config"]["best_stage"] == 3
