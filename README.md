# MoveCast

**MoveCast: a 633-parameter symmetry-constrained dynamical operator for urban mobility and evacuation flows under weather extremes**

This repository provides the clean PyTorch implementation of **MoveCast**, accompanying the manuscript *"MoveCast learns universal physical laws of urban mobility under weather extremes"* (submitted to *Nature Computational Science*).

## Overview

MoveCast maps six universal gridded meteorological variables (daily rainfall, wind speed, snowfall, freezing-rain ice, extreme cold, and extreme heat) paired with each city's 30-year local empirical cumulative distribution rank onto continuous multi-sector urban mobility trajectories and mass-conserving dynamic evacuation origin–destination (OD) flows—using **633 physically interpretable scalar parameters** and zero city identifiers, demographic surveys, or hurricane track labels.

### Modular Architecture (633 Parameters)

| Module | File | Parameters | Role |
|---|---|---:|---|
| Universal Stress Encoder | `movecast/stress_encoder.py` | 362 | Scale-free acclimatization law, pairwise compound-hazard tensor, and 6-scale $E(2)$-equivariant dual-moment synoptic envelopes |
| Phase-ODE & Horizon Memory | `movecast/horizon_memory.py` | 102 | Dual-band continuous-time anticipatory attention (0–1.5 d and 0–5 d), critical breakdown switch, and exact analytical exponential-integrator semigroups |
| Mass-Conserving Risk Routing | `movecast/risk_routing.py` | 7 | Risk-gradient tilting of equilibrium gravity shares under exact population mass conservation |
| Sector Readout & Sensor Gauge | `movecast/movecast.py` | 162 | Shared 6D dynamic signals projected onto 12 sectors, calibrated heteroscedastic uncertainty, and zero-label multiplicative sensor gauge |

### Six Exact Structural Invariants

1. **I1 (Zero-Forcing Equilibrium Identity)**: Under calm weather ($a_c = 0$), relative mobility reduces identically to $P \equiv 1$ and routing reduces to calm equilibrium gravity.
2. **I2 ($E(2)$ Spatial and Permutation Equivariance)**: Distance-only radial kernels guarantee exact invariance under 2D rotations, reflections, translations, and city permutations.
3. **I3 (Exact Population Mass Conservation)**: Row-stochastic dynamic routing satisfies $\sum_j m_j \Delta\rho_j(t) = 0$ identically ($< 10^{-7}$ in single precision).
4. **I4 (Exact Continuous-Time Semigroup Continuity)**: Closed-form analytical exponential integrators preserve $\Phi \in [0, 1]$ and exact step-size composition between daily ($\Delta t = 1\text{ d}$) and hourly ($\Delta t = 1/24\text{ d}$) grids.
5. **I5 (Missing-Channel Modality-Drop Invariance)**: Zero-anchored channel masking ensures absent weather sensors contribute exact zero stress.
6. **I6 (Zero-Label Sensor Gauge Scaling)**: Cross-sensor transfer calibrates purely from pre-event calm-day volatility ratios $g_0 = \mathrm{clip}(\tilde{\sigma}_{\mathrm{ord,target}} / \tilde{\sigma}_{\mathrm{ord,source}}, 0.1, 2.5)$ with zero target storm labels.

## Quick Start

### Installation

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run Zero-Private-Data Invariant & Smoke Verification

All six exact structural invariants, the 633-parameter breakdown, synthetic training/inference, fair baseline normalization, and the generalized Pareto climate-shift transform can be verified immediately without restricted data:

```bash
python tests/test_movecast_invariants.py
```

### Minimal Usage Example

```python
import torch
from movecast import MoveCast

model = MoveCast()
assert model.count_parameters() == 633

# Synthetic regional episode: B=1 episode, N=10 cities, T=14 days, C=6 weather channels (abs, rarity)
weather = torch.zeros(1, 10, 14, 6, 2)
dist_km = torch.zeros(1, 10, 10)
pop_mass = torch.full((1, 10), 1e5)

out = model(weather, dist_km, pop_mass, dt=1.0, sensor_gain=1.0)
print(out["p_hat"].shape)   # (1, 10, 14, 12) multi-sector relative activity trajectories
print(out["alpha"].shape)   # (1, 14, 10, 10) dynamic mass-conserving OD transition shares
```

## Public Data Sources and Licensing Notice

All meteorological forcing fields and external validation records used in the study are publicly available:

- **ERA5 and ERA5-Land reanalysis**: Copernicus Climate Data Store (https://cds.climate.copernicus.eu)
- **NASA POWER daily meteorology**: https://power.larc.nasa.gov
- **ORNL EAGLE-I US county electricity outages**: https://doi.org/10.1038/s41597-024-03095-5
- **Google COVID-19 Community Mobility Reports**: https://www.google.com/covid19/mobility/
- **US FHWA highway traffic counters (TMAS)**: https://www.fhwa.dot.gov/policyinformation/tables/tmasdata/
- **Seoul metropolitan subway daily ridership**: https://data.seoul.go.kr

Aggregated North American mobile-device mobility series from Advan Research are licensed commercial datasets and cannot be redistributed in raw form under vendor terms. De-identified evaluation tables, learned 633-parameter checkpoints, and source data reproducing all figures will be archived on Zenodo upon publication.

## License

This software is released under the MIT License. See `LICENSE` for details.
