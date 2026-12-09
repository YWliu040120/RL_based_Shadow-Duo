import json

import pytest
import torch

from shadow_duo.agents.networks import PolicyBundle
from shadow_duo.training.ppo import train
from shadow_duo.training.ppo_safety import snapshot_actors, restore_actors, policy_kl


def test_restore_actors_preserves_critic_update():
    model = PolicyBundle()
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    snapshot = snapshot_actors(model, optimizer)
    critic = next(model.critic.parameters()).detach().clone()
    loss = sum(p.sum() for p in model.parameters())
    loss.backward()
    optimizer.step()
    restore_actors(model, optimizer, snapshot)
    torch.testing.assert_close(next(model.light.parameters()), snapshot[0][0])
    assert not torch.equal(next(model.critic.parameters()), critic)
    assert next(model.light.parameters()) not in optimizer.state


def test_exact_kl_detects_policy_shift():
    model = PolicyBundle()
    obs = torch.randn(5, 96)
    old = (model.light(obs).detach(), model.shadow(obs).detach())
    assert max(policy_kl(model, (obs, obs), old)) < 1e-6
    with torch.no_grad():
        model.light[-1].bias[0] += 4
    assert policy_kl(model, (obs, obs), old)[0] > .1


@pytest.mark.parametrize("guard", ["warmup", "validation", "kl"])
def test_rejected_actor_update_and_bc_baseline(tmp_path, monkeypatch, guard):
    import shadow_duo.training.ppo as ppo
    torch.manual_seed(0)
    initial = PolicyBundle(observation_dim=96)
    source = tmp_path / "input.pt"
    torch.save({"model": initial.state_dict()}, source)
    # Baseline, baseline-final, guard-before, guard-after, regular validation.
    scores = iter([1., 1., 1., 0., 1.]) if guard == "validation" else None
    monkeypatch.setattr(ppo, "validation_success",
                        lambda *args, **kwargs: next(scores) if scores else 1.)
    options = dict(level="D01", total_steps=8, num_envs=1, rollout_steps=8,
                   epochs=1, minibatch_size=8, device="cpu", warm_start=source,
                   checkpoint_dir=tmp_path / "run", validation_episodes=1,
                   actor_learning_rate=1., critic_learning_rate=.001)
    if guard == "warmup":
        options["critic_warmup_steps"] = 8
    elif guard == "validation":
        options["validation_guard"] = True
    else:
        options["target_kl"] = 1e-12
    model = train(**options)
    for name, p in initial.state_dict().items():
        if name.startswith(("light.", "shadow.")):
            torch.testing.assert_close(model.state_dict()[name], p, rtol=0, atol=0)
    assert not torch.equal(model.critic[0].weight, initial.critic[0].weight)
    row = json.loads((tmp_path / "run/train.jsonl").read_text().splitlines()[-1])
    assert row["actor_updates"] == 0
    assert row["guard_rejected"] if guard == "validation" else True
    assert row["kl_rejections"] > 0 if guard == "kl" else True
    best = torch.load(tmp_path / "run/best.pt", map_location="cpu", weights_only=False)
    assert best["step"] == 0 and best["config"]["best_success"] == 1.
