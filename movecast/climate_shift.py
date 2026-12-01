"""Empirical-CDF + generalized Pareto tail rarity transform for climate-intensification counterfactuals.

Maps intensified daily meteorological magnitudes (1 + delta) * a_c through a city's
30-year empirical cumulative distribution function extended above the 98th percentile
by a peaks-over-threshold generalized Pareto distribution (GPD) with shape parameter xi.
"""

from __future__ import annotations

import numpy as np


def empirical_cdf_gpd_rarity(
    values: np.ndarray,
    baseline_samples: np.ndarray,
    tail_quantile: float = 0.98,
    xi: float = 0.1,
    r_max: float = 1.5,
) -> np.ndarray:
    """Compute dimensionless local climate-rarity index r(a) = -log10(1 - F_x(a)) / 2.

    Below the 98th-percentile threshold u, F_x(a) is evaluated by linear interpolation
    of the empirical 30-year CDF. Above u, exceedance probabilities follow a GPD tail
    fitted by method-of-moments scale sigma = mean(exceedances) * (1 - xi).
    """
    ref = np.sort(np.asarray(baseline_samples, dtype=np.float64))
    ref = ref[np.isfinite(ref)]
    if ref.size < 10:
        return np.zeros_like(values, dtype=np.float64)

    x = np.maximum(np.asarray(values, dtype=np.float64), 0.0)
    u = float(np.quantile(ref, tail_quantile))
    n = float(ref.size)
    probs = (np.arange(1, ref.size + 1, dtype=np.float64) - 0.5) / n
    cdf_emp = np.interp(x, ref, probs, left=0.0, right=tail_quantile)

    exceed = ref[ref > u] - u
    mean_ex = float(np.mean(exceed)) if exceed.size > 0 else max(float(np.std(ref)) * 0.25, 1e-4)
    sigma = max(mean_ex * max(1.0 - xi, 0.2), 1e-5)

    above = x > u
    cdf = cdf_emp.copy()
    if np.any(above):
        y = x[above] - u
        if abs(xi) < 1e-8:
            surv = (1.0 - tail_quantile) * np.exp(-y / sigma)
        else:
            base = np.maximum(1.0 + xi * y / sigma, 1e-12)
            surv = (1.0 - tail_quantile) * np.power(base, -1.0 / xi)
        cdf[above] = 1.0 - np.clip(surv, 1e-9, 1.0 - tail_quantile)

    tail_prob = np.clip(1.0 - cdf, 1e-9, 1.0)
    rarity = -np.log10(tail_prob) / 2.0
    rarity = np.where(x <= 0.0, 0.0, rarity)
    return np.clip(rarity, 0.0, r_max)
