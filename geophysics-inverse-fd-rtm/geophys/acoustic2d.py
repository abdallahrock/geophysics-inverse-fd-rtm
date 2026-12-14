"""Shared 2D constant/variable-density acoustic FD solver (2nd order in time and space).

Scheme (pressure formulation):
    p_tt = c(x,z)^2 * laplacian(p) + s(t) * delta(x - xs, z - zs)

Explicit update:
    p^{n+1} = 2 p^n - p^{n-1} + (c*dt)^2 * Lap(p^n) + dt^2 * s(t_n) / (dx*dz)

Used by the CFL, dispersion, analytical-validation, shot-gather and RTM scripts
so all of them share one (tested) kernel.
"""
import numpy as np


def ricker(t, f0, t0=None):
    """Ricker wavelet, peak frequency f0 (Hz), centered at t0 (default 1/f0)."""
    if t0 is None:
        t0 = 1.0 / f0
    a = (np.pi * f0 * (t - t0)) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def cerjan_sponge(nx, nz, n_abs, coeff=0.015):
    """Cerjan-style exponential damping mask, 1 in the interior, decaying to the edges.

    n_abs: absorbing-layer thickness in grid points on each side.
    coeff: damping strength; larger = stronger absorption (and more reflection if too abrupt).
    """
    mask = np.ones((nz, nx))
    if n_abs <= 0:
        return mask
    for i in range(n_abs):
        damp = np.exp(-(coeff * (n_abs - i)) ** 2)
        mask[i, :] *= damp               # top
        mask[nz - 1 - i, :] *= damp       # bottom
        mask[:, i] *= damp                 # left
        mask[:, nx - 1 - i] *= damp        # right
    return mask


def laplacian(p, dx, dz):
    """5-point 2nd-order Laplacian, zero-gradient at the array edges (edges are
    inside the sponge layer so their exact treatment barely matters)."""
    lap = np.zeros_like(p)
    lap[1:-1, :] += (p[2:, :] - 2 * p[1:-1, :] + p[:-2, :]) / dz ** 2
    lap[:, 1:-1] += (p[:, 2:] - 2 * p[:, 1:-1] + p[:, :-2]) / dx ** 2
    # one-sided (Neumann-like) fallback at the very edge rows/cols
    lap[0, :] += (p[1, :] - 2 * p[0, :] + p[0, :]) / dz ** 2
    lap[-1, :] += (p[-2, :] - 2 * p[-1, :] + p[-1, :]) / dz ** 2
    lap[:, 0] += (p[:, 1] - 2 * p[:, 0] + p[:, 0]) / dx ** 2
    lap[:, -1] += (p[:, -2] - 2 * p[:, -1] + p[:, -1]) / dx ** 2
    return lap


class Acoustic2D:
    def __init__(self, nx, nz, dx, dz, dt, nt, c, n_abs=20, sponge_coeff=0.015):
        self.nx, self.nz = nx, nz
        self.dx, self.dz, self.dt, self.nt = dx, dz, dt, nt
        self.c = np.full((nz, nx), c, dtype=float) if np.isscalar(c) else np.asarray(c, dtype=float)
        assert self.c.shape == (nz, nx)
        self.mask = cerjan_sponge(nx, nz, n_abs, sponge_coeff)
        self.t = np.arange(nt) * dt

    def run(self, src_ix, src_iz, src_wavelet, rec_ix=None, rec_iz=None, snapshot_every=None):
        """Propagate. Returns dict with 'seismograms' (nt x n_rec) if receivers given,
        and 'snapshots' (list of (n, p)) if snapshot_every is set."""
        nx, nz, dx, dz, dt, nt = self.nx, self.nz, self.dx, self.dz, self.dt, self.nt
        c2 = self.c ** 2
        p0 = np.zeros((nz, nx))
        p1 = np.zeros((nz, nx))
        seismograms = None
        if rec_ix is not None:
            rec_ix = np.atleast_1d(rec_ix)
            rec_iz = np.atleast_1d(rec_iz)
            seismograms = np.zeros((nt, len(rec_ix)))
        snapshots = []
        cell_area = dx * dz
        for n in range(nt):
            lap = laplacian(p1, dx, dz)
            p2 = 2 * p1 - p0 + (c2 * dt ** 2) * lap
            s = src_wavelet[n] if n < len(src_wavelet) else 0.0
            p2[src_iz, src_ix] += dt ** 2 * s / cell_area
            p2 *= self.mask
            if seismograms is not None:
                seismograms[n, :] = p2[rec_iz, rec_ix]
            if snapshot_every and n % snapshot_every == 0:
                snapshots.append((n, p2.copy()))
            p0, p1 = p1, p2
        out = {}
        if seismograms is not None:
            out["seismograms"] = seismograms
        if snapshots:
            out["snapshots"] = snapshots
        out["final"] = p1
        return out


def courant_limit(dx, dz):
    """Theoretical CFL limit c*dt/h <= 1/sqrt(1/dx^2+1/dz^2)^-1 ... i.e. max dt for given c=1."""
    return 1.0 / np.sqrt(1.0 / dx ** 2 + 1.0 / dz ** 2)
