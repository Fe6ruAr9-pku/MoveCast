"""Batched GPU/CPU training, inference, zero-label sensor gauge, and fair normalization for MoveCast."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

from movecast.movecast import MoveCast


def _collate_episodes(
    episodes: list[dict[str, Any]],
    device: str,
    sector_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Pad variable-size regional episodes into a contiguous batched tensor."""
    B = len(episodes)
    N_max = max(len(ep["node_ids"]) for ep in episodes)
    T = episodes[0]["weather"].shape[1]
    C = episodes[0]["weather"].shape[2]
    S_all = episodes[0]["Y"].shape[-1]
    s_idx = np.arange(S_all) if sector_indices is None else np.asarray(sector_indices, dtype=int)
    S = len(s_idx)

    W = np.zeros((B, N_max, T, C, 2), dtype=np.float32)
    AM = np.zeros((B, N_max, T, C), dtype=np.float32)
    D = np.full((B, N_max, N_max), 1e4, dtype=np.float32)
    P = np.ones((B, N_max), dtype=np.float32)
    Y = np.ones((B, N_max, T, S), dtype=np.float32)
    YM = np.zeros((B, N_max, T, S), dtype=np.float32)
    NM = np.zeros((B, N_max), dtype=np.float32)
    IW = np.zeros((B, N_max), dtype=np.float32)

    for b, ep in enumerate(episodes):
        n = len(ep["node_ids"])
        w_b = np.nan_to_num(ep["weather"], nan=0.0)
        am_b = ep["avail_mask"]
        W[b, :n] = w_b
        AM[b, :n] = am_b
        D[b, :n, :n] = ep["dist_km"]
        P[b, :n] = ep["pop_mass"]
        Y[b, :n] = ep["Y"][:, :, s_idx]
        YM[b, :n] = ep["Y_mask"][:, :, s_idx]
        NM[b, :n] = 1.0
        w_peak = (w_b[:, :, :, 0] * am_b).sum(axis=-1).max(axis=-1)
        r_peak = (w_b[:, :, :, 1] * am_b).max(axis=(-1, -2))
        ep_scale = 50.0 / max(float(n), 10.0)
        IW[b, :n] = ep_scale * (1.0 + 0.75 * np.tanh(0.5 * w_peak + 0.4 * r_peak))

    return {
        "weather": torch.tensor(W, device=device),
        "avail_mask": torch.tensor(AM, device=device),
        "dist_km": torch.tensor(D, device=device),
        "pop_mass": torch.tensor(P, device=device),
        "Y": torch.tensor(Y, device=device),
        "Y_mask": torch.tensor(YM, device=device),
        "node_mask": torch.tensor(NM, device=device),
        "input_weight": torch.tensor(IW, device=device),
        "sizes": [len(ep["node_ids"]) for ep in episodes],
    }


def train_movecast(
    train_episodes: list[dict[str, Any]],
    epochs: int = 240,
    lr: float = 0.035,
    modality_drop_p: float = 0.22,
    sector_indices: list[int] | None = None,
    nll_weight: float = 0.10,
    seed: int = 42,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    disable_lookahead: bool = False,
    disable_rarity: bool = False,
    disable_threshold: bool = False,
    disable_routing: bool = False,
) -> MoveCast:
    """Train MoveCast with input-covariate episode-balanced MSE and calibrated NLL."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_sec = len(sector_indices) if sector_indices is not None else train_episodes[0]["Y"].shape[-1]
    model = MoveCast(
        n_sectors=n_sec,
        modality_drop_p=modality_drop_p,
        disable_lookahead=disable_lookahead,
        disable_rarity=disable_rarity,
        disable_threshold=disable_threshold,
        disable_routing=disable_routing,
    ).to(device)

    batch = _collate_episodes(train_episodes, device, sector_indices=sector_indices)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.03)

    y_true = batch["Y"]
    ym = batch["Y_mask"] * batch["node_mask"][:, :, None, None]
    iw = batch["input_weight"][:, :, None, None]

    S = y_true.shape[-1]
    sec_w = torch.ones((S,), device=device)
    if S > 1:
        with torch.no_grad():
            sec_var = []
            for s in range(S):
                ms = ym[..., s] > 0.5
                v = float(y_true[..., s][ms].var().item()) if ms.sum() > 20 else 0.05
                sec_var.append(max(v, 0.015))
            inv_v = torch.tensor([1.0 / v for v in sec_var[1:]], device=device)
            inv_v = inv_v / (inv_v.sum() + 1e-6)
            sec_w[0] = 0.50
            sec_w[1:] = 0.50 * inv_v

    w_eff = ym * iw * sec_w[None, None, None, :]
    w_eff_sum = w_eff.sum() + 1e-6
    ym_sum = ym.sum() + 1e-6

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        out = model(
            batch["weather"],
            batch["dist_km"],
            batch["pop_mass"],
            avail_mask=batch["avail_mask"],
            node_mask=batch["node_mask"],
        )
        mse = (((out["p_hat"] - y_true) ** 2) * w_eff).sum() / w_eff_sum
        sig = out["sigma"].clamp(min=0.015, max=1.0)
        nll = ((0.5 * ((y_true - out["p_hat"].detach()) / sig) ** 2 + torch.log(sig)) * ym).sum() / ym_sum
        if not model.disable_rarity:
            rho_eff = torch.sigmoid(model.stress_encoder.eff_channel.raw_rho)
            reg_acclim = 1.2e-3 * ((1.0 - rho_eff) ** 2).mean()
        else:
            reg_acclim = 0.0
        loss = mse + nll_weight * nll + reg_acclim
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    model.eval()
    return model


@torch.no_grad()
def predict_movecast(
    model: MoveCast,
    episodes: list[dict[str, Any]],
    force_channel_mask: list[int] | None = None,
    sensor_gain: float = 1.0,
    sensor_bias: float = 0.0,
    device: str | None = None,
) -> list[dict[str, np.ndarray]]:
    """Run batched deterministic and probabilistic inference for MoveCast."""
    if device is None:
        device = str(next(model.parameters()).device)
    model.eval()
    batch = _collate_episodes(episodes, device)
    am = batch["avail_mask"]
    if force_channel_mask is not None:
        cm = torch.tensor(force_channel_mask, dtype=torch.float32, device=device)
        am = am * cm[None, None, None, :]

    out = model(
        batch["weather"],
        batch["dist_km"],
        batch["pop_mass"],
        avail_mask=am,
        node_mask=batch["node_mask"],
        sensor_gain=sensor_gain,
        sensor_bias=sensor_bias,
    )
    preds = []
    for b, n in enumerate(batch["sizes"]):
        preds.append(
            {
                "p_hat": out["p_hat"][b, :n].cpu().numpy(),
                "raw_delta": out["raw_delta"][b, :n].cpu().numpy(),
                "sigma": out["sigma"][b, :n].cpu().numpy(),
                "phi": out["phi"][b, :n].cpu().numpy(),
                "phi_heads": out["phi_heads"][b, :n].cpu().numpy(),
                "psi_loc": out["psi_loc"][b, :n].cpu().numpy(),
                "psi_reg": out["psi_reg"][b, :n].cpu().numpy(),
                "rebound": out["rebound"][b, :n].cpu().numpy(),
                "rel_inflow": out["rel_inflow"][b, :n].cpu().numpy(),
                "alpha": out["alpha"][b, :, :n, :n].cpu().numpy(),
                "alpha_base": out["alpha_base"][b, :n, :n].cpu().numpy(),
                "e_eff": out["e_eff"][b, :n].cpu().numpy(),
            }
        )
    return preds


def compute_zero_label_gauge(
    target_calm_volatility: np.ndarray,
    source_calm_volatility: np.ndarray,
    min_gain: float = 0.1,
    max_gain: float = 2.5,
) -> float:
    """Compute zero-label cross-sensor observation gauge g_0 from calm-day volatility ratios.

    Uses strictly pre-event ordinary-day median volatility ratios with zero target-domain
    storm observations: g_0 = clip(median(sigma_target) / median(sigma_source), 0.1, 2.5).
    """
    src_med = float(np.nanmedian(source_calm_volatility))
    tgt_med = float(np.nanmedian(target_calm_volatility))
    if not np.isfinite(src_med) or src_med <= 1e-8 or not np.isfinite(tgt_med):
        return 1.0
    return float(np.clip(tgt_med / src_med, min_gain, max_gain))


def fit_scalar_sensor_gauge(
    raw_deltas: np.ndarray,
    y_true: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    """Closed-form 1-scalar gauge gain minimizing ||log(y_true) - g * raw_delta||^2."""
    log_y = np.log(np.clip(y_true, 0.05, 4.0))
    if mask is not None:
        rd = raw_deltas[mask]
        ly = log_y[mask]
    else:
        rd = raw_deltas.ravel()
        ly = log_y.ravel()
    denom = float(np.sum(rd ** 2)) + 1e-8
    g = float(np.sum(rd * ly) / denom)
    return float(np.clip(g, 0.05, 3.0))


def fair_standardize_weather(
    train_continuous: np.ndarray,
    eval_continuous: np.ndarray,
    eval_avail_mask: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    """Fair cross-domain baseline normalization protocol.

    Standardizes ONLY continuous meteorological features (e.g., 12 channels: 6 absolute
    plus 6 climate rarity) using training-fold mean and standard deviation while keeping
    binary sensor-availability indicators strictly unscaled in {0, 1}.
    """
    mean = np.nanmean(train_continuous, axis=tuple(range(train_continuous.ndim - 1)), keepdims=True)
    std = np.nanstd(train_continuous, axis=tuple(range(train_continuous.ndim - 1)), keepdims=True)
    std = np.where(std < eps, 1.0, std)
    normed = (np.nan_to_num(eval_continuous, nan=0.0) - mean) / std
    mask_binary = np.clip(np.round(eval_avail_mask), 0.0, 1.0).astype(normed.dtype)
    return np.concatenate([normed, mask_binary], axis=-1)
