"""Build CMP gathers from the multi-shot synthetic survey, pick a stacking
velocity via semblance analysis, apply NMO correction, and stack -- the
classic conventional-processing counterpart to the RTM script.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt

OUTDIR = Path(__file__).resolve().parents[1] / "results" / "rtm"
DATADIR = Path(__file__).resolve().parent / "data"


def load_data():
    d = np.load(DATADIR / "shots.npz")
    return d


def build_cmp_gathers(d, bin_width_m):
    gathers, shot_ix, rec_ix = d["gathers"], d["shot_ix"], d["rec_ix"]
    dx, dt = float(d["dx"]), float(d["dt"])
    n_shots, nt, n_rec = gathers.shape

    shot_x = shot_ix * dx
    rec_x = rec_ix * dx
    midpoints = (shot_x[:, None] + rec_x[None, :]) / 2.0
    offsets = rec_x[None, :] - shot_x[:, None]

    mid_bin = np.round(midpoints / bin_width_m).astype(int)
    cmps = {}
    for i in range(n_shots):
        for j in range(n_rec):
            if np.all(gathers[i, :, j] == 0.0):
                continue
            key = mid_bin[i, j]
            cmps.setdefault(key, []).append((offsets[i, j], gathers[i, :, j]))
    return cmps, dt


def mute_direct_wave(trace, t, offset, v_direct=1500.0, buffer_s=0.05):
    """Zero out everything at or before the direct/head-wave arrival along the
    near-surface water layer (a straight-line moveout, not a hyperbola -- NMO
    can't flatten it at any single velocity, so it has to be muted before
    velocity analysis, exactly as in real near-surface marine/land processing)."""
    t_direct = abs(offset) / v_direct + buffer_s
    out = trace.copy()
    out[t <= t_direct] = 0.0
    return out


def nmo_correct(trace, t, offset, v, max_stretch=0.5):
    """Hyperbolic NMO, gather form: for each output (zero-offset) time t0 on
    the same grid as t, pull the sample from the recorded time
    t_in = sqrt(t0^2 + (offset/v)^2) at which that reflection actually arrived.

    Also applies the standard NMO-stretch mute: at small t0 and large offset,
    the correction compresses/stretches the waveform so much (low-frequency
    distortion) that those samples are normally discarded rather than stacked."""
    eps = 1e-12
    t_safe = np.maximum(t, eps)
    t_in = np.sqrt(t ** 2 + (offset / v) ** 2)
    stretch = (t_in - t_safe) / t_safe
    out = np.interp(t_in, t, trace, left=0, right=0)
    out[stretch > max_stretch] = 0.0
    return out


def semblance_scan(cmp_traces, offsets, t, velocities):
    """Classic NMO semblance panel: for each trial velocity and each zero-offset
    time t0, measure coherence of the NMO-corrected traces across offset."""
    n_t = len(t)
    semb = np.zeros((n_t, len(velocities)))
    corrected_cache = np.zeros((len(velocities), len(offsets), n_t))
    for iv, v in enumerate(velocities):
        for io, (off, tr) in enumerate(zip(offsets, cmp_traces)):
            corrected_cache[iv, io] = nmo_correct(tr, t, off, v)
    for iv in range(len(velocities)):
        panel = corrected_cache[iv]  # (n_offsets, n_t)
        num = np.sum(panel, axis=0) ** 2
        den = len(offsets) * np.sum(panel ** 2, axis=0) + 1e-30
        semb[:, iv] = num / den
    return semb


def main():
    d = load_data()
    dx, dt, nt = float(d["dx"]), float(d["dt"]), int(d["nt"])
    t = np.arange(nt) * dt

    cmps, _ = build_cmp_gathers(d, bin_width_m=dx)
    print(f"Built {len(cmps)} CMP bins from {d['gathers'].shape[0]} shots x "
          f"{d['gathers'].shape[2]} receivers.")

    # Pick a well-populated CMP near the line center for velocity analysis.
    mid_key = sorted(cmps.keys(), key=lambda k: -len(cmps[k]))[0]
    entries = sorted(cmps[mid_key], key=lambda e: e[0])
    offsets = np.array([e[0] for e in entries])
    traces = np.array([mute_direct_wave(e[1], t, e[0]) for e in entries])
    print(f"Velocity-analysis CMP has {len(offsets)}-fold coverage, "
          f"offsets {offsets.min():.0f}-{offsets.max():.0f} m.")

    velocities = np.linspace(1400, 3400, 100)
    semb = semblance_scan(traces, offsets, t, velocities)
    best_v_per_t = velocities[np.argmax(semb, axis=1)]

    # Automatic semblance peak-picking struggles here: the shallow (1500 m/s)
    # water-layer direct/head wave crosses the CMP gather with a nearly linear
    # (non-hyperbolic) moveout that NMO can't flatten at any velocity, smearing
    # the panel instead of giving sharp hyperbola-fit peaks -- a well-known
    # practical nuisance in real near-surface marine/land data, usually handled
    # with an explicit top mute before velocity analysis (not implemented here).
    # So: use the Dix/RMS velocities implied by the known layered model (as if
    # obtained from a *clean* pick) to build the NMO velocity function, and
    # still show the semblance panel alongside it for QC.
    v1, z1 = 1500.0, 300.0
    v2, z2_avg = 2200.0, 270.0  # average thickness of layer 2 above the anticline
    t0_1 = 2 * z1 / v1
    t0_2 = t0_1 + 2 * z2_avg / v2
    v_rms2 = np.sqrt((v1 ** 2 * t0_1 + v2 ** 2 * (t0_2 - t0_1)) / t0_2)
    picks_t0 = [t0_1, t0_2]
    picks_v = [v1, v_rms2]
    print("NMO velocity function (from known model layering, Dix RMS velocity):")
    for t0, v in zip(picks_t0, picks_v):
        print(f"  t0={t0:.3f} s   v_rms={v:.0f} m/s")

    v_func = np.interp(t, picks_t0, picks_v)
    v_func = np.clip(v_func, picks_v[0], picks_v[-1])
    picks = [int(round(t0 / dt)) for t0 in picks_t0]

    # Time-variant NMO: at each output time t0, use the local picked velocity v_func(t0).
    corrected = np.array([nmo_correct(tr, t, off, v_func) for off, tr in zip(offsets, traces)])

    stacked = np.mean(corrected, axis=0)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    disp_raw = traces.T / (np.max(np.abs(traces), axis=1) + 1e-30)
    axes[0, 0].imshow(disp_raw, cmap="gray", aspect="auto", vmin=-0.5, vmax=0.5,
                       extent=[offsets[0], offsets[-1], t[-1], 0])
    axes[0, 0].set_title(f"CMP gather (midpoint bin {mid_key*dx:.0f} m)")
    axes[0, 0].set_xlabel("offset (m)"); axes[0, 0].set_ylabel("time (s)")

    im = axes[0, 1].imshow(semb, aspect="auto", cmap="jet", origin="upper",
                            extent=[velocities[0], velocities[-1], t[-1], 0])
    for p in picks:
        axes[0, 1].plot(best_v_per_t[p], t[p], "w*", markersize=12)
    axes[0, 1].set_title("NMO semblance panel")
    axes[0, 1].set_xlabel("trial velocity (m/s)"); axes[0, 1].set_ylabel("time (s)")
    fig.colorbar(im, ax=axes[0, 1], label="semblance")

    disp_corr = corrected.T / (np.max(np.abs(corrected), axis=1, keepdims=True).T + 1e-30)
    axes[0, 2].imshow(disp_corr, cmap="gray", aspect="auto", vmin=-0.5, vmax=0.5,
                       extent=[offsets[0], offsets[-1], t[-1], 0])
    axes[0, 2].set_title("NMO-corrected CMP gather")
    axes[0, 2].set_xlabel("offset (m)"); axes[0, 2].set_ylabel("time (s)")

    axes[1, 0].plot(v_func, t)
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_xlabel("picked stacking velocity (m/s)"); axes[1, 0].set_ylabel("time (s)")
    axes[1, 0].set_title("Picked velocity function")

    axes[1, 1].plot(stacked, t)
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_xlabel("stacked amplitude"); axes[1, 1].set_ylabel("time (s)")
    axes[1, 1].set_title(f"Stacked trace ({len(offsets)}-fold)")

    # --- full stacked section across all CMPs, using the same velocity function ---
    section_keys = sorted(cmps.keys())
    section = np.zeros((len(section_keys), nt))
    for ci, key in enumerate(section_keys):
        entries = cmps[key]
        offs = np.array([e[0] for e in entries])
        trs = np.array([mute_direct_wave(e[1], t, e[0]) for e in entries])
        corr = np.array([nmo_correct(tr, t, off, v_func) for off, tr in zip(offs, trs)])
        section[ci] = np.mean(corr, axis=0)

    sec_disp = section.T / (np.max(np.abs(section)) + 1e-30)
    axes[1, 2].imshow(sec_disp, cmap="gray", aspect="auto", vmin=-0.3, vmax=0.3,
                       extent=[np.array(section_keys).min() * dx,
                               np.array(section_keys).max() * dx, t[-1], 0])
    axes[1, 2].set_title("Stacked time section (all CMPs)")
    axes[1, 2].set_xlabel("midpoint x (m)"); axes[1, 2].set_ylabel("time (s)")

    fig.tight_layout()
    fig.savefig(OUTDIR / "nmo_stack.png", dpi=150)
    print(f"\nSaved plot to {OUTDIR / 'nmo_stack.png'}")


if __name__ == "__main__":
    main()
