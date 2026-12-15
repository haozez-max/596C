"""Input variants and orientation perturbations (torch, works on CPU or GPU).

Input specs:
    any combination of letters B (body_acc), G (gyro), T (total_acc), e.g. "B", "BG", "BGT"
    "INV": orientation-invariant channels built from the gravity estimate g = total_acc - body_acc:
        a_v = body_acc . g_hat          (vertical motion acceleration)
        a_h = |body_acc - a_v g_hat|    (horizontal motion acceleration magnitude)
        w_v = gyro . g_hat              (rotation about the vertical)
        w_h = |gyro - w_v g_hat|        (rotation about horizontal axes, magnitude)
"""
import math

import numpy as np
import torch

TRIAD = {"B": slice(0, 3), "G": slice(3, 6), "T": slice(6, 9)}
INPUT_SPECS = ["B", "G", "T", "BG", "BT", "GT", "BGT", "INV"]
INVARIANT = {"INV": 4}


def center_crop(x, length):
    """Keep the same examples and labels."""
    if not 0 < length <= x.shape[1]:
        raise ValueError(f"Invalid window length {length} for {x.shape[1]} samples")
    start = (x.shape[1] - length) // 2
    return x[:, start:start + length]


def n_channels(spec):
    return INVARIANT.get(spec, 3 * len(spec))


def derive(x, spec):
    """x: [N, L, 9] raw windows -> [N, L, C] model input (unnormalised)."""
    if spec in INVARIANT:
        body, gyro, total = x[..., 0:3], x[..., 3:6], x[..., 6:9]
        g = total - body
        g_hat = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        a_v = (body * g_hat).sum(-1, keepdim=True)
        a_h = (body - a_v * g_hat).norm(dim=-1, keepdim=True)
        w_v = (gyro * g_hat).sum(-1, keepdim=True)
        w_h = (gyro - w_v * g_hat).norm(dim=-1, keepdim=True)
        return torch.cat([a_v, a_h, w_v, w_h], dim=-1)
    return torch.cat([x[..., TRIAD[c]] for c in spec], dim=-1)


def _rodrigues(axis, angle):
    """axis [N,3] unit, angle [N] -> rotation matrices [N,3,3]."""
    kx, ky, kz = axis[:, 0], axis[:, 1], axis[:, 2]
    zero = torch.zeros_like(kx)
    K = torch.stack([zero, -kz, ky, kz, zero, -kx, -ky, kx, zero], dim=-1).view(-1, 3, 3)
    eye = torch.eye(3, device=axis.device, dtype=axis.dtype).expand_as(K)
    s, c = torch.sin(angle)[:, None, None], torch.cos(angle)[:, None, None]
    return eye + s * K + (1 - c) * (K @ K)


def random_rotations(n, max_deg=None, fixed_deg=None, generator=None, device="cpu"):
    """Random rotation per window about a uniformly random axis.

    fixed_deg: every rotation has exactly this angle (test-time stress test).
    max_deg:   angle ~ U(0, max_deg); max_deg=180 with a uniform axis is used as "any orientation".
    """
    axis = torch.randn(n, 3, generator=generator, device=device)
    axis = axis / axis.norm(dim=-1, keepdim=True)
    if fixed_deg is not None:
        angle = torch.full((n,), math.radians(fixed_deg), device=device)
    else:
        angle = torch.rand(n, generator=generator, device=device) * math.radians(max_deg)
    return _rodrigues(axis, angle)


def rotate(x, R):
    """Apply the same device rotation R[n] to every sensor triad of window n. x: [N, L, 9]."""
    out = torch.empty_like(x)
    for sl in TRIAD.values():
        out[..., sl] = torch.einsum("nij,nlj->nli", R, x[..., sl])
    return out


def rotate_np(x, deg, seed):
    """Numpy convenience: rotate every window by `deg` degrees about a random axis (deterministic per seed)."""
    g = torch.Generator().manual_seed(seed)
    xt = torch.from_numpy(np.ascontiguousarray(x))
    R = random_rotations(len(x), fixed_deg=deg, generator=g)
    return rotate(xt, R).numpy()


def augment_np(x, max_deg, seed):
    g = torch.Generator().manual_seed(seed)
    xt = torch.from_numpy(np.ascontiguousarray(x))
    R = random_rotations(len(x), max_deg=max_deg, generator=g)
    return rotate(xt, R).numpy()
