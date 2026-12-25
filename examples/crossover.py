"""When does a truncated walk stop looking anomalous?"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ctrw

ALPHA, CUTOFF = 0.6, 1e4
times = np.geomspace(10, 1e6, 31)
fig, ax = plt.subplots(figsize=(7, 4.5))
for cutoff, label in [(np.inf, "no cutoff"), (CUTOFF, "cutoff at 10^4")]:
    pos = ctrw.simulate(20_000, times, ALPHA, cutoff=cutoff, seed=11)
    c, est, lo, hi = ctrw.bootstrap_exponent(times, pos)
    ax.plot(c, est, label=label)
    ax.fill_between(c, lo, hi, alpha=0.25)
    i = np.argmin(abs(c - CUTOFF / 10))
    print(f"{label:16s} exponent at t={c[i]:.0f}: {est[i]:.3f} [{lo[i]:.3f}, {hi[i]:.3f}]; "
          f"at t={c[-1]:.0f}: {est[-1]:.3f} [{lo[-1]:.3f}, {hi[-1]:.3f}]")
ax.axhline(ALPHA, ls=":", c="k"); ax.axhline(1, ls=":", c="k"); ax.axvline(CUTOFF, ls="--", c="grey")
ax.set(xscale="log", xlabel="time", ylabel="local MSD exponent")
ax.legend(); fig.tight_layout(); fig.savefig("crossover.png", dpi=150)
