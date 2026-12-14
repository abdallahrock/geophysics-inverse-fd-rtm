"""Basic reverse-time migration (RTM): forward-propagate each shot's source
wavefield, back-propagate its recorded data in reversed time, and apply the
zero-lag cross-correlation imaging condition, summed over shots.

This is deliberately the simplest version of RTM (true-velocity model used for
migration too, no source-illumination deconvolution beyond a simple
normalization, no low-wavenumber/backscatter-noise removal) -- enough to show
the core idea working on the same synthetic survey as the NMO/stack script.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt

from geophys.acoustic2d import Acoustic2D, ricker, laplacian, cerjan_sponge

OUTDIR = Path(__file__).resolve().parents[1] / "results" / "rtm"
DATADIR = Path(__file__).resolve().parent / "data"


def backward_propagate(c, dx, dz, dt, nt, rec_ix, rec_iz, rec_data_reversed,
                        store_steps, n_abs=20):
    """Inject every receiver's time-reversed trace simultaneously and
    propagate forward in local time (= backward in the original shot's time).
    store_steps: set of local step indices at which to keep a snapshot."""
    nz, nx = c.shape
    mask = cerjan_sponge(nx, nz, n_abs)
    c2 = c ** 2
    p0 = np.zeros((nz, nx))
    p1 = np.zeros((nz, nx))
    cell_area = dx * dz
    snapshots = {}
    for n in range(nt):
        lap = laplacian(p1, dx, dz)
        p2 = 2 * p1 - p0 + c2 * dt ** 2 * lap
        p2[rec_iz, rec_ix] += dt ** 2 * rec_data_reversed[n, :] / cell_area
        p2 *= mask
        if n in store_steps:
            snapshots[n] = p2.copy().astype(np.float32)
        p0, p1 = p1, p2
    return snapshots


def main():
    d = np.load(DATADIR / "shots.npz")
    gathers, shot_ix, rec_ix = d["gathers"], d["shot_ix"], d["rec_ix"]
    dx, dz, dt = float(d["dx"]), float(d["dz"]), float(d["dt"])
    nt, nx, nz, f0 = int(d["nt"]), int(d["nx"]), int(d["nz"]), float(d["f0"])
    c = d["c"]
    n_shots = gathers.shape[0]
    src_iz = rec_iz = 2

    stride = 5
    forward_steps = list(range(0, nt, stride))
    # exact steps the backward pass needs so n (forward) + m (backward) = nt-1
    required_backward_steps = {nt - 1 - n for n in forward_steps if 0 <= nt - 1 - n < nt}

    t = np.arange(nt) * dt
    src_wavelet = ricker(t, f0)

    image = np.zeros((nz, nx))
    illumination = np.zeros((nz, nx)) + 1e-6

    for i in range(n_shots):
        six = int(shot_ix[i])
        print(f"Migrating shot {i+1}/{n_shots} (x={six*dx:.0f} m)...")

        solver = Acoustic2D(nx, nz, dx, dz, dt, nt, c, n_abs=20)
        fwd_out = solver.run(six, src_iz, src_wavelet, snapshot_every=stride)
        forward_snaps = {n: p.astype(np.float32) for n, p in fwd_out["snapshots"]}

        rec_data_reversed = gathers[i][::-1, :]
        backward_snaps = backward_propagate(
            c, dx, dz, dt, nt, rec_ix, rec_iz, rec_data_reversed,
            required_backward_steps, n_abs=20)

        for n, fwd in forward_snaps.items():
            m = nt - 1 - n
            if m in backward_snaps:
                image += fwd * backward_snaps[m]
                illumination += fwd ** 2

    image_normalized = image / illumination

    # Laplacian filter suppresses the strong low-wavenumber "backscatter" noise
    # that raw cross-correlation RTM images are known to produce near/above
    # the source and receivers (a standard RTM imaging-condition artifact).
    image_filtered = laplacian(image_normalized, dx, dz)

    np.savez(DATADIR / "rtm_image.npz", image=image_normalized,
             image_filtered=image_filtered, dx=dx, dz=dz)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    im0 = axes[0].imshow(c, cmap="viridis", extent=[0, nx * dx, nz * dz, 0], aspect="auto")
    axes[0].set_title("True velocity model")
    fig.colorbar(im0, ax=axes[0], label="velocity (m/s)")

    # Scale the display from the amplitude *below* the shallow source-footprint
    # band (z > 250 m): raw RTM cross-correlation images are dominated near the
    # sources/receivers by strong low-wavenumber "backscatter" artifacts many
    # times stronger than the deeper reflector signal, which would otherwise be
    # invisible if the whole image were scaled together.
    deep_mask = (np.arange(nz) * dz) > 250
    clip1 = 3 * np.std(image_normalized[deep_mask])
    axes[1].imshow(image_normalized, cmap="gray", vmin=-clip1, vmax=clip1,
                    extent=[0, nx * dx, nz * dz, 0], aspect="auto")
    axes[1].set_title("RTM image (raw cross-correlation)")

    clip2 = 3 * np.std(image_filtered[deep_mask])
    axes[2].imshow(image_filtered, cmap="gray", vmin=-clip2, vmax=clip2,
                    extent=[0, nx * dx, nz * dz, 0], aspect="auto")
    axes[2].set_title("RTM image (Laplacian-filtered)")

    for ax in axes[1:]:
        ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)")
        ax.axhline(300, color="r", lw=0.5, linestyle="--")

    fig.tight_layout()
    fig.savefig(OUTDIR / "rtm_image.png", dpi=150)
    print(f"\nSaved plot to {OUTDIR / 'rtm_image.png'}")
    print("\nNote: this is a first-pass RTM, not a tuned production image. The "
          "strong V-shaped artifacts near z=0-250m are the well-known raw "
          "cross-correlation 'backscatter'/low-wavenumber noise around each "
          "source; below that, with only 10 shots and no illumination "
          "deconvolution or dip filtering beyond a basic Laplacian, the two "
          "reflectors are only weakly/partially visible above the migration "
          "noise floor -- consistent with 'beginning to explore RTM' rather "
          "than a finished imaging result.")


if __name__ == "__main__":
    main()
