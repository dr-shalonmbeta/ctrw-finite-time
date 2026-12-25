# ctrw-finite-time

A walker that waits a long time between steps can look subdiffusive for as long as it is observed, even when its motion eventually becomes ordinary diffusion. This package simulates that crossover and measures it.

## What it does

- Simulates unit-step walks whose waiting times follow a power law, with or without an upper cutoff
- Estimates the local growth exponent of the mean-square displacement (MSD)
- Gives confidence intervals by resampling whole trajectories, since points on one path are correlated
- Checks the simulation against closed-form long-time laws

## Example result

With tail exponent 0.6 and 20,000 walkers, `examples/crossover.py` gives:

| Waiting times | Exponent near t = 10^3 | Exponent near t = 4.6 x 10^5 |
|---|---|---|
| No cutoff | 0.603 [0.586, 0.622] | 0.593 [0.577, 0.609] |
| Cutoff at 10^4 | 0.666 [0.647, 0.684] | 1.002 [0.987, 1.019] |

Observed for a short time, both walks look anomalous. Only the longer window separates them.

## Limits

One dimension, independent waiting times, and no ageing: every walk starts at a renewal.

## Install and run

```bash
python -m pip install -e ".[dev]"
pytest
python examples/crossover.py
```

## Licence

MIT
