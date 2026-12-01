"""MoveCast universal E(2)-equivariant weather stress encoder (362 trainable parameters).

Maps six universal gridded meteorological channels (rain, wind, snow, ice, cold, heat)
and their 30-year local empirical cumulative distribution ranks onto scale-free
acclimatized channel stress, pairwise compound-hazard synergies, and dual-moment
radial synoptic envelopes (regional mean and smooth log-sum-exp maximum).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CHANNEL_NAMES = ("rain", "wind", "snow", "ice", "cold", "heat")
N_CHANNELS = len(CHANNEL_NAMES)


class ScaleFreeChannelStress(nn.Module):
    """Zero-anchored channel law blending absolute engineering force and local rarity.

    For each meteorological channel c with physical intensity a >= 0 and local
    30-year climate-rarity index r >= 0:
        phi_eng(a)    = log(1 + k_c * a)
        phi_rel(a, r) = tanh(a / a0_c) * (softplus(beta_c * (r - r0_c)) / beta_c)
                        * (1 + 0.7 * phi_eng(a))
        s_c(a, r)     = w_c * ((1 - rho_c) * phi_eng(a) + rho_c * phi_rel(a, r))
                        + w_sh * tanh(4 * a) * softplus(r - r0_sh)

    Guarantees exact zero stress under calm weather (a == 0 => s_c == 0) while
    learning a per-channel acclimatization elasticity rho_c in (0, 1).
    """

    def __init__(self, n_channels: int = N_CHANNELS):
        super().__init__()
        self.n_channels = n_channels
        self.raw_w_ch = nn.Parameter(torch.full((n_channels,), -0.3))
        self.raw_k_eng = nn.Parameter(torch.full((n_channels,), 0.4))
        self.raw_rho = nn.Parameter(torch.full((n_channels,), 0.8))
        self.raw_a0 = nn.Parameter(torch.full((n_channels,), -1.2))
        self.raw_r0 = nn.Parameter(torch.full((n_channels,), 0.4))
        self.raw_r_slope = nn.Parameter(torch.full((n_channels,), 1.0))

        self.raw_shared_rare_w = nn.Parameter(torch.tensor(-1.5))
        self.raw_shared_r0 = nn.Parameter(torch.tensor(0.8))

    def forward(
        self,
        abs_val: torch.Tensor,
        rarity: torch.Tensor,
        disable_rarity: bool = False,
    ) -> torch.Tensor:
        a = torch.clamp(abs_val, min=0.0)
        r = torch.zeros_like(a) if disable_rarity else torch.clamp(rarity, min=0.0)

        w_ch = F.softplus(self.raw_w_ch)
        k_eng = F.softplus(self.raw_k_eng) + 0.1
        phi_eng = torch.log1p(k_eng * a)

        if disable_rarity:
            return torch.clamp(w_ch * phi_eng, min=0.0)

        rho = torch.sigmoid(self.raw_rho)
        a0 = F.softplus(self.raw_a0) + 0.05
        r0 = F.softplus(self.raw_r0)
        r_sl = F.softplus(self.raw_r_slope) + 0.8

        active_c = torch.tanh(a / a0)
        phi_rare = active_c * (F.softplus(r_sl * (r - r0)) / r_sl)
        phi_rel = phi_rare * (1.0 + 0.7 * phi_eng)

        w_sh = F.softplus(self.raw_shared_rare_w)
        r0_sh = F.softplus(self.raw_shared_r0)
        shared_term = w_sh * torch.tanh(4.0 * a) * F.softplus(r - r0_sh)

        stress = w_ch * ((1.0 - rho) * phi_eng + rho * phi_rel) + shared_term
        return torch.clamp(stress, min=0.0)


class WeatherStressEncoder(nn.Module):
    """Multi-head E(2)-equivariant dual-moment synoptic weather encoder."""

    def __init__(self, n_channels: int = N_CHANNELS, n_heads: int = 6, modality_drop_p: float = 0.22):
        super().__init__()
        self.n_channels = n_channels
        self.n_heads = n_heads
        self.modality_drop_p = modality_drop_p

        self.eff_channel = ScaleFreeChannelStress(n_channels)

        n_pairs = n_channels * (n_channels - 1) // 2
        self.raw_head_pair = nn.Parameter(torch.full((n_heads, n_pairs), -1.6))
        idx_i, idx_j = torch.triu_indices(n_channels, n_channels, offset=1)
        self.register_buffer("pair_i", idx_i)
        self.register_buffer("pair_j", idx_j)

        self.raw_head_loc = nn.Parameter(torch.randn((n_heads, n_channels)) * 0.20 - 0.3)
        self.raw_head_syn_mean = nn.Parameter(torch.randn((n_heads, n_channels)) * 0.18 - 1.4)
        self.raw_head_syn_max = nn.Parameter(torch.randn((n_heads, n_channels)) * 0.18 - 1.4)
        self.raw_head_syn_mult = nn.Parameter(torch.full((n_heads,), -1.5))

        self.raw_ant_loc = nn.Parameter(torch.randn((n_heads, n_channels)) * 0.18 - 0.5)
        self.raw_ant_syn_max = nn.Parameter(torch.randn((n_heads, n_channels)) * 0.18 - 1.3)

        self.raw_lock_w = nn.Parameter(torch.full((n_heads, n_channels), -1.8))

        self.raw_syn_rad = nn.Parameter(torch.linspace(0.5, 5.5, n_heads))
        self.raw_lse_beta = nn.Parameter(torch.full((n_heads,), 1.0))

    def _apply_modality_dropout(self, avail_mask: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.modality_drop_p <= 0.0:
            return avail_mask
        if avail_mask.ndim >= 2:
            shape = (avail_mask.shape[0],) + (1,) * (avail_mask.ndim - 2) + (self.n_channels,)
        else:
            shape = avail_mask.shape
        keep = (torch.rand(shape, device=avail_mask.device) >= self.modality_drop_p).to(avail_mask.dtype)
        dropped = avail_mask * keep
        if avail_mask.ndim >= 2:
            rain_only_ep = (
                torch.rand((avail_mask.shape[0],) + (1,) * (avail_mask.ndim - 1), device=avail_mask.device) < 0.15
            )
            rain_mask = torch.zeros_like(avail_mask)
            rain_mask[..., 0] = avail_mask[..., 0]
            dropped = torch.where(rain_only_ep & (rain_mask.sum(dim=-1, keepdim=True) > 0), rain_mask, dropped)
        has_any = avail_mask.sum(dim=-1, keepdim=True) > 0
        surv_any = dropped.sum(dim=-1, keepdim=True) > 0
        return torch.where(has_any & (~surv_any), avail_mask, dropped)

    def _dual_moment_synoptic(
        self,
        s_field: torch.Tensor,
        dist_km: torch.Tensor | None,
        node_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute E(2)-equivariant regional mean and smooth log-sum-exp maximum fields."""
        B, N, T, C = s_field.shape
        device, dtype = s_field.device, s_field.dtype

        if dist_km is None or N <= 1:
            exp_s = s_field[:, :, :, None, :].expand(B, N, T, self.n_heads, C)
            return exp_s, exp_s

        n_m = torch.ones((B, N), device=device, dtype=dtype) if node_mask is None else node_mask.to(dtype)
        pair_ok = n_m[:, :, None] * n_m[:, None, :]
        rads = F.softplus(self.raw_syn_rad) * 80.0 + 30.0
        kern = torch.exp(-dist_km[:, None, :, :] / rads[None, :, None, None]) * pair_ok[:, None, :, :]
        kern = kern / (kern.sum(dim=-1, keepdim=True) + 1e-8)

        syn_mean = torch.einsum("bkij,bjtc->bitkc", kern, s_field)

        beta = F.softplus(self.raw_lse_beta) + 0.5
        s_cap = torch.clamp(s_field, max=15.0)
        s_shift = (s_cap * n_m[:, :, None, None]).max(dim=1, keepdim=True).values
        exp_terms = torch.exp(
            beta[None, None, None, :, None] * (s_cap[:, :, :, None, :] - s_shift[:, :, :, None, :])
        )
        w_exp = torch.einsum("bkij,bjtkc->bitkc", kern, exp_terms).clamp(min=1e-12)
        syn_max = s_shift[:, :, :, None, :] + torch.log(w_exp) / beta[None, None, None, :, None]
        syn_max = torch.clamp(syn_max, min=0.0) * n_m[:, :, None, None, None]
        return syn_mean, syn_max

    def forward(
        self,
        weather: torch.Tensor,
        dist_km: torch.Tensor | None = None,
        avail_mask: torch.Tensor | None = None,
        node_mask: torch.Tensor | None = None,
        disable_rarity: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dtype = weather.dtype
        abs_val = torch.nan_to_num(weather[..., 0], nan=0.0)
        rarity = torch.nan_to_num(weather[..., 1], nan=0.0)
        mask = torch.isfinite(weather[..., 0]).to(dtype) if avail_mask is None else avail_mask.to(dtype)
        mask = self._apply_modality_dropout(mask)

        s_eff = self.eff_channel(abs_val, rarity, disable_rarity=disable_rarity) * mask

        eps_p = 1e-5
        si, sj = s_eff[..., self.pair_i], s_eff[..., self.pair_j]
        pair_gmean = (torch.sqrt(si * sj + eps_p * eps_p) - eps_p).clamp(min=0.0)
        w_pair = F.softplus(self.raw_head_pair)
        pair_proj = torch.einsum("bntp,kp->bntk", pair_gmean, w_pair)

        syn_mean, syn_max = self._dual_moment_synoptic(s_eff, dist_km, node_mask)

        w_hl = F.softplus(self.raw_head_loc)
        w_hsm = F.softplus(self.raw_head_syn_mean)
        w_hsx = F.softplus(self.raw_head_syn_max)
        w_hm = F.softplus(self.raw_head_syn_mult)

        loc_proj = torch.einsum("bntc,kc->bntk", s_eff, w_hl)
        syn_m_proj = torch.einsum("bntkc,kc->bntk", syn_mean, w_hsm)
        syn_x_proj = torch.einsum("bntkc,kc->bntk", syn_max, w_hsx)

        foot_amp = w_hm[None, None, None, :] * (
            torch.sqrt(loc_proj * (syn_m_proj + syn_x_proj) + eps_p * eps_p) - eps_p
        ).clamp(min=0.0)

        e_eff = loc_proj + syn_m_proj + syn_x_proj + foot_amp + pair_proj

        w_al = F.softplus(self.raw_ant_loc)
        w_asx = F.softplus(self.raw_ant_syn_max)
        e_ant = torch.einsum("bntc,kc->bntk", s_eff, w_al) + torch.einsum("bntkc,kc->bntk", syn_max, w_asx)

        w_lk = F.softplus(self.raw_lock_w)
        e_lock = torch.einsum("bntc,kc->bntk", s_eff, w_lk)

        return (
            torch.clamp(e_eff, min=0.0),
            torch.clamp(e_ant, min=0.0),
            torch.clamp(e_lock, min=0.0),
            s_eff,
        )
