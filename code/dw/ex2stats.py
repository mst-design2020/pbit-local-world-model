"""Shared statistics for EX2 (plan v9). Arrays are (seed, rho) per-seed mean regrets (Rmean)."""
import numpy as np


def boot_idx(rng, n, B):
    return rng.randint(n, size=(B, n))


def boot_delta(DA, BS, TB, idx):
    """Bootstrap Delta and den for index matrix idx (B, n): seeds resampled jointly across rho."""
    a = DA[idx].mean(1); b = BS[idx].mean(1); t = TB[idx].mean(1)       # (B, rho)
    d = np.log(a / b).sum(1) - 0.5 * np.log(t / b).sum(1)
    den = np.log(b / t).sum(1)
    return d, den


def h1_decision(d_lo, d_hi, den_lo):
    if den_lo <= 0:
        return 'undetermined'
    if d_hi < 0:
        return 'supported'
    if d_lo > 0:
        return 'not supported'
    return 'inconclusive'
