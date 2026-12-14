"""Shared layered velocity model for the shot-gather / NMO-stack / RTM scripts
(a Python stand-in for a Madagascar SConstruct workflow: same synthetic-data ->
processing -> imaging pipeline, built on the project's own acoustic FD solver
instead of Madagascar's sfmodule chain)."""
import numpy as np


def layered_model(nx, nz, dx, dz, water_vel=1500.0):
    """Three flat layers plus a simple anticline on the deepest interface, a
    standard toy model for NMO/stacking and migration demos."""
    c = np.full((nz, nx), water_vel)
    z = np.arange(nz) * dz
    x = np.arange(nx) * dx

    top2 = 300.0
    top3 = 600.0
    anticline_amp = 60.0
    x_range = x.max() - x.min()
    anticline = top3 - anticline_amp * np.exp(-((x - x.mean()) ** 2) / (2 * (0.25 * x_range) ** 2))

    for ix in range(nx):
        c[z >= top2, ix] = 2200.0
        c[z >= anticline[ix], ix] = 3000.0
    return c
