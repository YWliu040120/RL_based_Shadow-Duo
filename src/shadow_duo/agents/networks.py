import torch
from torch import nn


def mlp(input_dim, output_dim, hidden=(128, 128)):
    layers = []
    size = input_dim
    for width in hidden:
        layers += [nn.Linear(size, width), nn.Tanh()]
        size = width
    layers.append(nn.Linear(size, output_dim))
    return nn.Sequential(*layers)


class PolicyBundle(nn.Module):
    def __init__(self, algorithm="mappo", observation_dim=96):
        super().__init__()
        if observation_dim not in (96, 128, 192):
            raise ValueError("Supported observation dimensions: 96 (global), 128 (mechanics), 192 (planning)")
        self.algorithm = algorithm
        self.observation_dim = observation_dim
        self.light = mlp(observation_dim, 9)
        self.shadow = mlp(observation_dim, 6)
        if algorithm != "mappo":
            raise ValueError(algorithm)
        self.critic = mlp(observation_dim, 1, (256, 128))

    def values(self, obs_light, obs_shadow, state):
        value = self.critic(state).squeeze(-1)
        return value, value
