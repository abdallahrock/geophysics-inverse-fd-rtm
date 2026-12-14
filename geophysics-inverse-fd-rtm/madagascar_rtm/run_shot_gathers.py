"""Generate synthetic common-shot gathers over a layered model with a surface
acquisition line (split-spread), using the project's 2D acoustic FD solver.
Saves shot gathers (and the velocity model) to .npz for the NMO/stack and RTM
scripts downstream.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt

from geophys.acoustic2d import Acoustic2D, ricker
from madagascar_rtm.model import layered_model

OUTDIR = Path(__file__).resolve().parents[1] / "results" / "rtm"
OUTDIR.mkdir(parents=True, exist_ok=True)
DATADIR = Path(__file__).resolve().parent / "data"
DATADIR.mkdir(parents=True, exist_ok=True)


def main():
    dx = dz = 10.0
    nx, nz = 300, 120
    c = layered_model(nx, nz, dx, dz)

    f0 = 18.0
    dt = 0.0008
    nt = 1500
    t = np.arange(nt) * dt
    src_wavelet = ricker(t, f0)

    src_iz = 2
    rec_iz = 2
    n_shots = 10
    shot_ix = np.linspace(30, nx - 30, n_shots).astype(int)
    rec_ix = np.arange(5, nx - 5, 2)

    # A receiver that happens to sit right on (or next to) the source cell
    # records a spurious near-field spike from the discretized point-source
    # injection, many orders of magnitude above any real arrival -- not
    # physical wave propagation. Mute the handful of nearest-offset traces per
    # shot, as real surveys do for the direct arrival/ground roll.
    mute_cells = 12

    gathers = np.zeros((n_shots, nt, len(rec_ix)))
    for i, six in enumerate(shot_ix):
        solver = Acoustic2D(nx, nz, dx, dz, dt, nt, c, n_abs=20)
        out = solver.run(six, src_iz, src_wavelet, rec_ix=rec_ix, rec_iz=rec_iz)
        seis = out["seismograms"]
        seis[:, np.abs(rec_ix - six) <= mute_cells] = 0.0
        gathers[i] = seis
        print(f"Shot {i+1}/{n_shots} at x={six*dx:.0f} m done.")

    np.savez(DATADIR / "shots.npz", gathers=gathers, shot_ix=shot_ix, rec_ix=rec_ix,
             dx=dx, dz=dz, dt=dt, nt=nt, nx=nx, nz=nz, f0=f0, c=c)
    print(f"Saved {n_shots} shot gathers to {DATADIR / 'shots.npz'}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    im = axes[0].imshow(c, cmap="viridis", extent=[0, nx * dx, nz * dz, 0], aspect="auto")
    axes[0].scatter(shot_ix * dx, np.full(n_shots, src_iz * dz), marker="v", color="red", s=20)
    axes[0].set_xlabel("x (m)"); axes[0].set_ylabel("z (m)")
    axes[0].set_title("Layered velocity model + shot locations")
    fig.colorbar(im, ax=axes[0], label="velocity (m/s)")

    # Per-trace normalization (a standard seismic display AGC) so that weak
    # reflections aren't invisible next to the much stronger direct arrival.
    mid = n_shots // 2
    trace_max = np.max(np.abs(gathers[mid]), axis=0, keepdims=True)
    display = gathers[mid] / (trace_max + 1e-30 * np.max(trace_max))
    clip = 0.5
    axes[1].imshow(display, cmap="gray", aspect="auto", vmin=-clip, vmax=clip,
                   extent=[rec_ix[0] * dx, rec_ix[-1] * dx, nt * dt, 0])
    axes[1].axvline(shot_ix[mid] * dx, color="r", linestyle="--", lw=1, label="shot position")
    axes[1].set_xlabel("receiver x (m)"); axes[1].set_ylabel("time (s)")
    axes[1].set_title(f"Shot gather #{mid+1} (x={shot_ix[mid]*dx:.0f} m)")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(OUTDIR / "shot_gathers.png", dpi=150)
    print(f"Saved plot to {OUTDIR / 'shot_gathers.png'}")


if __name__ == "__main__":
    main()
