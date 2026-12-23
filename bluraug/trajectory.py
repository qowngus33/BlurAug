"""Global and local translation in pixels over normalized exposure time (Eqs. 1–6)."""

import torch
import torch.nn.functional as F

from ._precision import promote


def integrate(v, t):
    # Composite trapezoidal rule, including the initial zero displacement.
    return torch.cat(
        (torch.zeros_like(v[..., :1]), torch.cumulative_trapezoid(v, t, dim=-1)), -1
    )


def trajectory(p, n=15):
    """Return [..., n, 2] translations relative to the middle exposure sample."""
    if n < 3 or n % 2 == 0:
        raise ValueError("Choose an odd sample count >= 3 to include the midpoint")
    p = promote(p)
    t = torch.linspace(0, 1, n, device=p.device, dtype=p.dtype)
    m, x, y, a, c, s, tau = p[..., :7].split(1, -1)
    norm = (x.square() + y.square() + 1e-8).sqrt()
    x, y = x / norm, y / norm
    forward = m + a * t
    side = c * t + integrate(s * torch.tanh(6 * (t - tau)), t)
    xy = torch.stack(
        (integrate(x * forward - y * side, t), integrate(y * forward + x * side, t)), -1
    )
    return xy - xy[..., n // 2 : n // 2 + 1, :]


def physical(raw):
    raw = promote(raw)
    return torch.cat(
        (
            F.softplus(raw[..., :1]),
            raw[..., 1:6],
            raw[..., 6:7].sigmoid(),
            raw[..., 7:],
        ),
        -1,
    )
