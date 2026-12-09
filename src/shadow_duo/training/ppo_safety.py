"""Policy-only snapshots preserve critic learning when an actor update is rejected."""
import copy

import torch
from torch.distributions import Categorical, kl_divergence


def actor_parameters(model):
    return list(model.light.parameters()) + list(model.shadow.parameters())


def snapshot_actors(model, optimizer):
    return [(p.detach().clone(), copy.deepcopy(optimizer.state.get(p)))
            for p in actor_parameters(model)]


def restore_actors(model, optimizer, snapshot):
    with torch.no_grad():
        for p, (value, state) in zip(actor_parameters(model), snapshot):
            p.copy_(value)
            if state is None:
                optimizer.state.pop(p, None)
            else:
                optimizer.state[p] = copy.deepcopy(state)


@torch.no_grad()
def policy_kl(model, observations, old_logits):
    """Exact categorical KL on the rollout, separately for each role."""
    return tuple(float(kl_divergence(Categorical(logits=old),
                                    Categorical(logits=actor(obs))).mean().clamp_min(0))
                 for actor, obs, old in zip((model.light, model.shadow), observations, old_logits))
