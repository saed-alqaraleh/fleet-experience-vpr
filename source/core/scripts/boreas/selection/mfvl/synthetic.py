"""Synthetic route traversals for testing before real data arrives.

A route is a 1-D path of length `length_m`. Each place along it has a smooth
random descriptor; a few stretches copy another stretch (perceptual aliasing,
e.g. repetitive streets). Each traversal samples the route at a varying
speed, applies its own appearance change (a random near-identity linear map,
standing in for lighting/season), adds noise, and has bursts of heavy
corruption (occlusion by a bus or truck). A test traversal can include a
detour off the route, whose frames have no true match.
"""
from __future__ import annotations

import numpy as np


def route_field(length_m=3000, dim=64, corr_m=15.0, n_alias=3, alias_len=60, seed=0):
    rng = np.random.default_rng(seed)
    xs = np.arange(0, length_m + 1, 1.0)
    white = rng.normal(size=(xs.size, dim))
    k = np.exp(-0.5 * (np.arange(-4 * corr_m, 4 * corr_m + 1) / corr_m) ** 2)
    field = np.stack([np.convolve(white[:, d], k, mode="same") for d in range(dim)], axis=1)
    field /= field.std()
    for _ in range(n_alias):                       # copy one stretch onto another
        a, b = rng.integers(0, xs.size - alias_len, size=2)
        field[b:b + alias_len] = field[a:a + alias_len] + 0.15 * rng.normal(size=(alias_len, dim))
    return xs, field


def traverse(xs, field, fps=5, mean_speed=8.0, speed_var=0.4, appearance=0.5,
             noise=0.6, occl_rate=0.01, occl_len=15, detour=None, start_m=0.0,
             seed=1):
    """Returns (descriptors (T, dim), position along route (T,) in metres;
    NaN position = off route)."""
    rng = np.random.default_rng(seed)
    dim = field.shape[1]
    A = np.eye(dim) + appearance * rng.normal(size=(dim, dim)) / np.sqrt(dim)
    bias = appearance * rng.normal(size=dim)
    pos, s, t = [], start_m, 0
    speed = mean_speed
    while s < xs[-1]:
        speed = np.clip(speed + speed_var * rng.normal(), 0.3 * mean_speed, 1.7 * mean_speed)
        s += speed / fps
        pos.append(s)
        t += 1
    pos = np.clip(np.array(pos), 0, xs[-1])
    desc = field[np.rint(pos).astype(int)] @ A.T + bias
    desc += noise * rng.normal(size=desc.shape)
    T = len(pos)
    for st in np.flatnonzero(rng.random(T) < occl_rate):   # occlusion bursts
        desc[st:st + occl_len] = rng.normal(size=desc[st:st + occl_len].shape) * 1.5 + bias
    pos = pos.astype(float)
    if detour is not None:                         # (start_frame, n_frames): off route
        a, n = detour
        desc = np.concatenate([desc[:a], rng.normal(size=(n, dim)) * 1.2 + bias, desc[a:]])
        pos = np.concatenate([pos[:a], np.full(n, np.nan), pos[a:]])
    return desc.astype(np.float32), pos
