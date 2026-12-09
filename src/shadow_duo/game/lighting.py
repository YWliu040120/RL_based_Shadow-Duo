"""Deterministic, game-style endpoint projection."""
import math


def project(light, endpoints, receiver_y, theta=0.0, bounds=None, min_width=36.0):
    """Return (left, right, y), or None for invalid/too narrow projection."""
    try:
        lx, ly = map(float, light)
        yr = float(receiver_y)
        theta = float(theta)
        if not all(map(math.isfinite, (lx, ly, yr, theta))) or abs(theta) > math.radians(20) + 1e-8:
            return None
        xs = []
        for px, py in endpoints:
            px, py = float(px), float(py)
            if not all(map(math.isfinite, (px, py))) or not ly < py < yr or py - ly < 1e-6:
                return None
            t = (yr - ly) / (py - ly)
            xs.append(lx + t * (px - lx) + (yr - ly) * math.tan(theta))
        if len(xs) != 2:
            return None
        left, right = sorted(xs)
        if bounds is not None:
            left, right = max(left, float(bounds[0])), min(right, float(bounds[1]))
        if right - left < min_width or not all(map(math.isfinite, (left, right))):
            return None
        return left, right, yr
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        return None
