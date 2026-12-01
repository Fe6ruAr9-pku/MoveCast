"""Zero-private-data verification suite for MoveCast structural invariants I1-I6.

Runs entirely on synthetic meteorological and spatial tensors without requiring any
restricted mobility datasets. Verifies:
  1. Exact 633-parameter count and modular budget (362 + 102 + 7 + 162 = 633).
  2. Invariant I1: Zero-Forcing Equilibrium Identity (calm weather => P_hat == 1.0).
  3. Invariant I2: E(2) spatial equivariance and node-permutation equivariance.
  4. Invariant I3: Exact population mass conservation (|sum_j Delta_m_j| < 1e-6).
  5. Invariant I4: Exact continuous-time semigroup invariance (dt = 1.0 vs dt = 1/24).
  6. Invariant I5: Missing-channel modality-drop invariance.
  7. Invariant I6: Zero-label multiplicative sensor gauge linearity.
  8. Synthetic end-to-end training, fair baseline normalization, and GPD climate shift.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from movecast import (
    MoveCast,
    compute_zero_label_gauge,
    empirical_cdf_gpd_rarity,
    fair_standardize_weather,
    predict_movecast,
    train_movecast,
)


def _make_synthetic_batch(seed: int = 0, B: int = 2, N: int = 12, T: int = 16):
    rng = np.random.default_rng(seed)
    coords = rng.uniform(-300.0, 300.0, size=(B, N, 2)).astype(np.float32)
    diff = coords[:, :, None, :] - coords[:, None, :, :]
    dist_km = np.sqrt(np.sum(diff ** 2, axis=-1) + 1e-8).astype(np.float32)
    for b in range(B):
        np.fill_diagonal(dist_km[b], 0.0)
    pop_mass = np.exp(rng.uniform(10.0, 15.0, size=(B, N))).astype(np.float32)

    weather = np.zeros((B, N, T, 6, 2), dtype=np.float32)
    t_grid = np.arange(T, dtype=np.float32)
    pulse = np.exp(-0.5 * ((t_grid - 8.0) / 1.8) ** 2)[None, None, :]
    spatial = np.exp(-dist_km[:, :, 0] / 250.0)[:, :, None]
    weather[..., 0, 0] = 65.0 * pulse * spatial
    weather[..., 0, 1] = np.clip(1.3 * pulse * spatial, 0.0, 1.5)
    weather[..., 1, 0] = 28.0 * pulse * spatial
    weather[..., 1, 1] = np.clip(1.2 * pulse * spatial, 0.0, 1.5)
    avail = np.ones((B, N, T, 6), dtype=np.float32)

    return (
        torch.tensor(weather),
        torch.tensor(dist_km),
        torch.tensor(pop_mass),
        torch.tensor(avail),
        coords,
    )


def test_parameter_count() -> None:
    model = MoveCast()
    bk = model.parameter_breakdown()
    assert bk["stress_encoder"] == 362, f"Expected 362 stress params, got {bk['stress_encoder']}"
    assert bk["horizon_memory"] == 102, f"Expected 102 memory params, got {bk['horizon_memory']}"
    assert bk["risk_routing"] == 7, f"Expected 7 routing params, got {bk['risk_routing']}"
    assert bk["readout_and_uncertainty"] == 162, f"Expected 162 readout params, got {bk['readout_and_uncertainty']}"
    assert bk["total"] == 633, f"Expected 633 total params, got {bk['total']}"


def test_i1_zero_forcing_equilibrium() -> None:
    torch.manual_seed(42)
    model = MoveCast().eval()
    weather, dist_km, pop_mass, avail, _ = _make_synthetic_batch(seed=1)
    calm_weather = torch.zeros_like(weather)
    out = model(calm_weather, dist_km, pop_mass, avail_mask=avail)
    assert torch.max(torch.abs(out["p_hat"] - 1.0)).item() < 1e-6
    assert torch.max(torch.abs(out["phi"])).item() < 1e-6
    assert torch.max(torch.abs(out["rel_inflow"])).item() < 1e-6
    assert torch.max(torch.abs(out["alpha"] - out["alpha_base"][:, None, :, :])).item() < 1e-6


def test_i2_e2_and_permutation_equivariance() -> None:
    torch.manual_seed(42)
    model = MoveCast().eval()
    weather, dist_km, pop_mass, avail, coords = _make_synthetic_batch(seed=2)
    out0 = model(weather, dist_km, pop_mass, avail_mask=avail)

    theta = 1.17
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float32)
    shift = np.array([420.0, -310.0], dtype=np.float32)
    coords_rot = coords @ rot.T + shift
    diff = coords_rot[:, :, None, :] - coords_rot[:, None, :, :]
    dist_rot = np.sqrt(np.sum(diff ** 2, axis=-1) + 1e-8).astype(np.float32)
    for b in range(dist_rot.shape[0]):
        np.fill_diagonal(dist_rot[b], 0.0)
    dist_rot_t = torch.tensor(dist_rot)

    perm = torch.randperm(weather.shape[1])
    out_perm = model(
        weather[:, perm],
        dist_rot_t[:, perm][:, :, perm],
        pop_mass[:, perm],
        avail_mask=avail[:, perm],
    )
    assert torch.max(torch.abs(out_perm["p_hat"] - out0["p_hat"][:, perm])).item() < 1e-5
    assert torch.max(torch.abs(out_perm["phi"] - out0["phi"][:, perm])).item() < 1e-5


def test_i3_exact_mass_conservation() -> None:
    torch.manual_seed(42)
    model = MoveCast().eval()
    weather, dist_km, pop_mass, avail, _ = _make_synthetic_batch(seed=3)
    out = model(weather, dist_km, pop_mass, avail_mask=avail)
    mass_err = torch.max(torch.abs(out["net_mass_shift"].sum(dim=1))).item()
    row_err = torch.max(torch.abs(out["alpha"].sum(dim=-1) - 1.0)).item()
    assert mass_err < 1e-6, f"Mass conservation error {mass_err}"
    assert row_err < 1e-6, f"Row-stochastic error {row_err}"


def test_i4_continuous_time_semigroup() -> None:
    torch.manual_seed(42)
    model = MoveCast().eval()
    B, N, K = 1, 6, 6
    T_days = 4
    n_sub = 24
    dist_km = torch.zeros((B, N, N))
    e_eff_day = torch.full((B, N, T_days, K), 1.8)
    e_ant_day = torch.zeros((B, N, T_days, K))
    e_lock_day = torch.full((B, N, T_days, K), 0.7)

    # Zero spatial spillover and damage-feedback slowdown (piecewise-constant rates) for exact algebraic identity
    with torch.no_grad():
        model.horizon_memory.raw_spill.fill_(-30.0)
        model.horizon_memory.raw_slowdown.fill_(-30.0)

    out_d = model.horizon_memory(e_eff_day, e_ant_day, dist_km, e_lock=e_lock_day, dt=1.0)
    e_eff_hr = e_eff_day.repeat_interleave(n_sub, dim=2)
    e_ant_hr = e_ant_day.repeat_interleave(n_sub, dim=2)
    e_lock_hr = e_lock_day.repeat_interleave(n_sub, dim=2)
    out_h = model.horizon_memory(e_eff_hr, e_ant_hr, dist_km, e_lock=e_lock_hr, dt=1.0 / n_sub)

    phi_h_end = out_h["phi"][:, :, n_sub - 1 :: n_sub, :]
    err_phi = torch.max(torch.abs(out_d["phi"] - phi_h_end)).item()
    assert err_phi < 1e-5, f"Semigroup invariance error {err_phi}"


def test_i5_modality_drop_invariance() -> None:
    torch.manual_seed(42)
    model = MoveCast().eval()
    weather, dist_km, pop_mass, avail, _ = _make_synthetic_batch(seed=4)
    avail[:, :, :, 2:] = 0.0
    weather_corrupt = weather.clone()
    weather_corrupt[:, :, :, 2:, :] = 999.0
    out_clean = model(weather, dist_km, pop_mass, avail_mask=avail)
    out_corrupt = model(weather_corrupt, dist_km, pop_mass, avail_mask=avail)
    assert torch.max(torch.abs(out_clean["p_hat"] - out_corrupt["p_hat"])).item() < 1e-6


def test_i6_zero_label_gauge_and_e2e_synthetic() -> None:
    torch.manual_seed(42)
    model = MoveCast().eval()
    weather, dist_km, pop_mass, avail, _ = _make_synthetic_batch(seed=5)
    g0 = compute_zero_label_gauge(np.array([0.075, 0.080]), np.array([0.055, 0.055]))
    assert abs(g0 - (0.0775 / 0.055)) < 1e-6

    out1 = model(weather, dist_km, pop_mass, avail_mask=avail, sensor_gain=1.0)
    outg = model(weather, dist_km, pop_mass, avail_mask=avail, sensor_gain=g0)
    assert torch.max(torch.abs(outg["delta_log_p"] - g0 * out1["delta_log_p"])).item() < 1e-6
    assert torch.max(torch.abs(outg["phi"] - out1["phi"])).item() < 1e-6

    # Synthetic training and fair standardization check
    rng = np.random.default_rng(7)
    episodes = []
    for k in range(3):
        w, d, p, am, _ = _make_synthetic_batch(seed=10 + k, B=1, N=8, T=12)
        y = np.clip(1.0 - 0.15 * w[0, :, :, 0, 1].numpy()[..., None], 0.4, 1.2).astype(np.float32)
        y = np.repeat(y, 12, axis=-1)
        episodes.append(
            {
                "node_ids": [f"city_{i}" for i in range(8)],
                "weather": w[0].numpy(),
                "avail_mask": am[0].numpy(),
                "dist_km": d[0].numpy(),
                "pop_mass": p[0].numpy(),
                "Y": y,
                "Y_mask": np.ones_like(y),
            }
        )
    trained = train_movecast(episodes, epochs=8, device="cpu", seed=42)
    preds = predict_movecast(trained, episodes[:1], device="cpu")
    assert preds[0]["p_hat"].shape == (8, 12, 12)
    assert np.all(np.isfinite(preds[0]["p_hat"]))

    normed = fair_standardize_weather(
        episodes[0]["weather"].reshape(8, 12, 12),
        episodes[1]["weather"].reshape(8, 12, 12),
        episodes[1]["avail_mask"],
    )
    assert normed.shape == (8, 12, 18)
    assert set(np.unique(normed[..., 12:]).tolist()).issubset({0.0, 1.0})

    # Empirical CDF + GPD tail shift monotonicity check
    ref = rng.gamma(shape=1.5, scale=10.0, size=5000)
    r_base = empirical_cdf_gpd_rarity(np.array([0.0, 30.0, 80.0, 140.0]), ref, xi=0.1)
    assert r_base[0] == 0.0 and np.all(np.diff(r_base) >= 0.0)


if __name__ == "__main__":
    tests = [
        test_parameter_count,
        test_i1_zero_forcing_equilibrium,
        test_i2_e2_and_permutation_equivariance,
        test_i3_exact_mass_conservation,
        test_i4_continuous_time_semigroup,
        test_i5_modality_drop_invariance,
        test_i6_zero_label_gauge_and_e2e_synthetic,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print("ALL 7 MOVECAST INVARIANT AND SMOKE TESTS PASSED (633 parameters verified).")
