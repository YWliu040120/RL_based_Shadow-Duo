import os
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tensorboard")

from shadow_duo.training.ppo import train


@pytest.mark.skipif(os.environ.get("SHADOW_DUO_TEST_TRAINING") != "1",
                    reason="Run explicitly with SHADOW_DUO_TEST_TRAINING=1")
def test_checkpoint_resume_matches_uninterrupted_training(tmp_path):
    options = dict(num_envs=2, rollout_steps=8, epochs=1, minibatch_size=16,
                   validation_episodes=1, device="cpu",
                   curriculum={"stages": [[1], [7]], "threshold": 0.8})
    full = tmp_path / "full"
    split = tmp_path / "split"
    train(total_steps=32, checkpoint_dir=full, **options)
    train(total_steps=16, checkpoint_dir=split, **options)
    train(total_steps=32, checkpoint_dir=split, resume=split / "latest.pt", **options)
    a = torch.load(full / "latest.pt", map_location="cpu", weights_only=False)
    b = torch.load(split / "latest.pt", map_location="cpu", weights_only=False)
    assert a["step"] == b["step"] == 32
    assert all(torch.equal(a["model"][key], b["model"][key]) for key in a["model"])
