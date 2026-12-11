"""BC entrance admission, full-suite tie breaking and selected-model metrics."""
import json

import numpy as np
import pytest
import torch

from shadow_duo.agents.networks import PolicyBundle
import shadow_duo.training.behavior_clone as bc


def run_candidates(monkeypatch, entrance, final):
    model = PolicyBundle()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
    calls = 0

    def collect(*args, **kwargs):
        return {"ol": [np.zeros(96)], "os": [np.zeros(96)], "state": [np.zeros(96)],
                "al": [0], "as": [0], "ret": [0.]}, 1

    def fit(*args, **kwargs):
        nonlocal calls
        calls += 1
        with torch.no_grad():
            model.light[-1].bias[0] = calls
            model.shadow[-1].bias[0] = calls
            model.critic[-1].bias.fill_(calls)
        # Deliberately unrelated fit-tail losses catch the old reporting bug.
        return [(1000.+calls, 2000.+calls)]

    monkeypatch.setattr(bc, "collect_witness", collect)
    monkeypatch.setattr(bc, "_fit", fit)
    entries, scores = iter(entrance), iter(final)
    stats = bc.behavior_clone(model, None, ("D01",), 1, epochs=1,
        dagger_rounds=len(final)-1, validation_fn=lambda: next(scores),
        entrance_validation_fn=lambda: next(entries), min_success=.8)
    return model, stats


def test_qualified_entrance_beats_higher_final_score(monkeypatch):
    model, stats = run_candidates(monkeypatch,
        [{"a":1., "b":1.}, {"a":1., "b":.6}, {"a":1., "b":1.}],
        [{"full":.4}, {"full":1.}, {"full":.3}])
    assert stats["selected_round"] == 0
    assert model.light[-1].bias[0] == 1
    assert [r["entrance_passed"] for r in stats["round_validations"]] == [True, False, True]
    assert [r["selected"] for r in stats["round_validations"]] == [True, False, False]


def test_full_suite_breaks_ties_only_among_qualified_models(monkeypatch):
    _, stats = run_candidates(monkeypatch,
        [{"a":.6}, {"a":.8}, {"a":.6}, {"a":.9}], [.9, .2, 1., .3])
    assert stats["selected_round"] == 3
    assert stats["round_validation_success"] == [.9, .2, 1., .3]
    assert stats["round_entrance_success"] == [.6, .8, .6, .9]


def test_equal_full_score_replaces_failed_entrance_candidate(monkeypatch):
    model, stats = run_candidates(monkeypatch,
        [{"D12@1":1., "D13@1":0., "D14@1":.8},
         {"D12@1":1., "D13@1":1., "D14@1":.8}], [1/3, 1/3])
    assert stats["selected_round"] == 1
    assert model.light[-1].bias[0] == 2


def test_no_qualified_model_keeps_best_minimum_for_diagnostics(monkeypatch):
    _, stats = run_candidates(monkeypatch,
        [{"a":.2, "b":1.}, {"a":.7, "b":.7}, {"a":.6, "b":1.}], [1., .2, .9])
    assert stats["selected_round"] == 1
    assert not any(r["entrance_passed"] for r in stats["round_validations"])


def test_losses_describe_restored_model_not_last_fit(monkeypatch):
    model, stats = run_candidates(monkeypatch, [{"a":1.}, {"a":.6}], [.5, 1.])
    logits_l = model.light(torch.zeros(96)).unsqueeze(0)
    logits_s = model.shadow(torch.zeros(96)).unsqueeze(0)
    labels = torch.tensor([0])
    expected = (torch.nn.functional.cross_entropy(logits_l, labels)
                + torch.nn.functional.cross_entropy(logits_s, labels)).item()
    assert stats["policy_loss"] == pytest.approx(expected)
    assert stats["value_loss"] == pytest.approx(1.)
    assert stats["last_fit_policy_loss"] == 1002.
    assert stats["last_fit_value_loss"] == 2002.
    assert stats["diagnostic_round"] == stats["selected_round"] == 0
    assert stats["action_accuracy"] == {"light":{"0":1.}, "shadow":{"0":1.}}


def test_entry_uses_each_level_not_only_the_average(tmp_path, monkeypatch):
    import shadow_duo.training.ppo as ppo
    monkeypatch.setattr(bc, "behavior_clone", lambda *a, **kw: {"transitions":1, "selected_round":2})
    monkeypatch.setattr(ppo, "validation_success", lambda model, level, *a, **kw:
                        .6 if level.startswith("D14") else 1.)
    curriculum = dict(levels=["D12","D13","D14"], intro_levels=["D12","D13","D14"])
    with pytest.raises(RuntimeError, match="D14@1.*PPO was not started"):
        ppo.train(level="D12", observation_mode="planning", curriculum=curriculum,
                  bc_steps=1, total_steps=8, num_envs=1, device="cpu", checkpoint_dir=tmp_path)
    stats = json.loads((tmp_path/"bc.json").read_text())
    assert stats["validation_success_rate"] > .8
    assert stats["validation_min_success_rate"] == .6
    assert not stats["gate_passed"]
    assert not (tmp_path/"latest.pt").exists()
    checkpoint = torch.load(tmp_path/"bc.pt", map_location="cpu", weights_only=False)
    assert checkpoint["config"]["bc_selected_round"] == 2
    assert not checkpoint["config"]["bc_gate_passed"]
    with pytest.raises(ValueError, match="failed entrance validation"):
        ppo.train(level="D12", observation_mode="planning", curriculum=curriculum,
                  total_steps=8, num_envs=1, device="cpu", resume=tmp_path/"bc.pt",
                  checkpoint_dir=tmp_path/"resume")
