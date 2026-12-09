import math

from shadow_duo.game.lighting import project


def test_known_projection_and_invalid():
    assert project((2, 1), ((5, 3), (7, 3)), 5, min_width=0) == (8.0, 12.0, 5.0)
    assert project((2, 4), ((5, 3), (7, 3)), 5) is None
    assert project((2, 1), ((5, 3), (7, 3)), 5, bounds=(9, 10)) is None
    assert project((2, 1), ((5, 3), (7, 3)), 5, theta=math.nan) is None
