"""MoveCast continuous-time Phase-ODE and multi-head horizon memory (102 parameters).

Combines:
  1. Dual-band continuous-time anticipatory look-ahead attention:
     - Imminent pre-impact band (0 to 1.5 days) and oncoming wave-front ramp.
     - Medium-range local preparation field and widening E(2) spatial forecast cone (0 to 5 days).
  2. Weather-locked critical breakdown-recovery ODE integrated via exact analytical
     exponential-integrator semigroups guaranteeing Phi in [0, 1] and step-size invariance.
  3. Linear deferred-demand rebound reservoir with bounded readout saturation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class HorizonMemoryCell(nn.Module):
    """Multi-head continuous-time anticipatory attention, breakdown ODE, and rebound cell."""

    def __init__(self, n_heads: int = 6, max_horizon_days: float = 5.0, disable_threshold: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.max_horizon_days = max_horizon_days
        self.imminent_horizon_days = 1.5
        self.disable_threshold = disable_threshold

        self.raw_lam_imm = nn.Parameter(torch.linspace(1.8, 0.6, n_heads))
        self.raw_lam_t_loc = nn.Parameter(torch.linspace(0.9, -0.6, n_heads))
        self.raw_lam_t_reg = nn.Parameter(torch.linspace(0.5, -0.8, n_heads))
        self.raw_space_r0 = nn.Parameter(torch.linspace(1.8, 5.2, n_heads))
        self.raw_cone_speed = nn.Parameter(torch.full((n_heads,), 2.0))
        self.raw_ant_sat = nn.Parameter(torch.zeros((n_heads,)))

        self.raw_e_crit = nn.Parameter(torch.linspace(0.3, 2.2, n_heads))
        self.raw_kappa = nn.Parameter(torch.linspace(0.5, 1.8, n_heads))
        self.raw_brk_rate = nn.Parameter(torch.full((n_heads,), 1.2))
        self.raw_rec_rate = nn.Parameter(torch.linspace(1.4, -1.4, n_heads))
        self.raw_slowdown = nn.Parameter(torch.linspace(-1.0, 0.7, n_heads))
        self.raw_lock_slow = nn.Parameter(torch.full((n_heads,), -0.6))
        self.raw_spill = nn.Parameter(torch.full((n_heads,), -2.0))
        self.raw_spill_len = nn.Parameter(torch.linspace(1.5, 4.0, n_heads))

        self.raw_alpha_def = nn.Parameter(torch.full((n_heads,), -1.0))
        self.raw_beta_rel = nn.Parameter(torch.linspace(0.3, -1.2, n_heads))
        self.raw_alpha_pull = nn.Parameter(torch.full((n_heads,), -2.0))

    def compute_horizon_attention(
        self,
        e_ant: torch.Tensor,
        dist_km: torch.Tensor,
        dt: float = 1.0,
        node_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute dual-band continuous-time anticipatory risk fields."""
        B, N, T, K = e_ant.shape
        device, dtype = e_ant.device, e_ant.dtype

        sat_scale = F.softplus(self.raw_ant_sat) + 0.1
        threat = torch.tanh(sat_scale[None, None, None, :] * e_ant)

        t_idx = torch.arange(T, device=device, dtype=dtype)
        lead = (t_idx[None, :] - t_idx[:, None]) * dt
        lead_pos = torch.clamp(lead, min=0.0)

        imm_mask = ((lead >= 0.0) & (lead <= self.imminent_horizon_days + 1e-6)).to(dtype)
        lam_imm = F.softplus(self.raw_lam_imm) + 0.6
        w_imm = torch.exp(-lam_imm[:, None, None] * lead_pos[None, :, :]) * imm_mask[None, :, :]
        w_imm = w_imm / (w_imm.sum(dim=-1, keepdim=True) + 1e-8)
        psi_imm = torch.einsum("kts,bnsk->bntk", w_imm, threat)
        psi_ramp = F.relu(psi_imm - threat)

        future_mask = ((lead >= 0.0) & (lead <= self.max_horizon_days + 1e-6)).to(dtype)
        lam_loc = F.softplus(self.raw_lam_t_loc) + 0.05
        w_t_loc = torch.exp(-lam_loc[:, None, None] * lead_pos[None, :, :]) * future_mask[None, :, :]
        w_t_loc = w_t_loc / (w_t_loc.sum(dim=-1, keepdim=True) + 1e-8)
        psi_loc = torch.einsum("kts,bnsk->bntk", w_t_loc, threat)

        lam_reg = F.softplus(self.raw_lam_t_reg) + 0.05
        r0_km = F.softplus(self.raw_space_r0) * 25.0 + 15.0
        v_cone = F.softplus(self.raw_cone_speed) * 50.0

        n_mask = torch.ones((B, N), device=device, dtype=dtype) if node_mask is None else node_mask.to(dtype)
        pair_valid = n_mask[:, :, None] * n_mask[:, None, :]

        max_k = min(T - 1, int(round(self.max_horizon_days / dt)))
        psi_reg = torch.zeros_like(threat)
        w_sum = torch.zeros((T, K), device=device, dtype=dtype)
        for lag in range(max_k + 1):
            tau_k = lag * dt
            wt_k = torch.exp(-lam_reg * tau_k) * dt
            rad_k = r0_km + v_cone * tau_k
            ks = torch.exp(-dist_km[:, None, :, :] / rad_k[None, :, None, None]) * pair_valid[:, None, :, :]
            ks = ks / (ks.sum(dim=-1, keepdim=True) + 1e-8)
            th_future = threat[:, :, lag:, :]
            sp_agg = torch.einsum("bkij,bjtk->bitk", ks, th_future)
            psi_reg[:, :, : T - lag, :] = psi_reg[:, :, : T - lag, :] + wt_k[None, None, None, :] * sp_agg
            w_sum[: T - lag, :] = w_sum[: T - lag, :] + wt_k[None, :]

        psi_reg = psi_reg / (w_sum[None, None, :, :] + 1e-8)
        return psi_imm, psi_ramp, psi_loc, psi_reg

    def forward(
        self,
        e_eff: torch.Tensor,
        e_ant: torch.Tensor,
        dist_km: torch.Tensor,
        e_lock: torch.Tensor | None = None,
        dt: float = 1.0,
        node_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run K-head integration with exact analytical exponential-integrator semigroups."""
        B, N, T, K = e_eff.shape
        device, dtype = e_eff.device, e_eff.dtype
        if e_lock is None:
            e_lock = torch.zeros_like(e_eff)

        psi_imm, psi_ramp, psi_loc, psi_reg = self.compute_horizon_attention(
            e_ant, dist_km, dt=dt, node_mask=node_mask
        )

        n_mask = torch.ones((B, N), device=device, dtype=dtype) if node_mask is None else node_mask.to(dtype)
        spill_len = F.softplus(self.raw_spill_len) * 50.0 + 10.0
        eye = torch.eye(N, device=device, dtype=dtype)[None, None, :, :]
        w_spill = (
            torch.exp(-dist_km[:, None, :, :] / spill_len[None, :, None, None])
            * (1.0 - eye)
            * (n_mask[:, None, :, None] * n_mask[:, None, None, :])
        )
        w_spill = w_spill / (w_spill.sum(dim=-1, keepdim=True) + 1e-8)

        e_crit = F.softplus(self.raw_e_crit) + 0.05
        kappa = F.softplus(self.raw_kappa) + 0.2
        brk_rate = F.softplus(self.raw_brk_rate) + 0.1
        r0 = F.softplus(self.raw_rec_rate) + 0.05
        eta = F.softplus(self.raw_slowdown)
        zeta = F.softplus(self.raw_lock_slow)
        mu_spill = F.softplus(self.raw_spill)
        alpha_def = F.softplus(self.raw_alpha_def)
        beta_rel = F.softplus(self.raw_beta_rel) + 0.05
        alpha_pull = F.softplus(self.raw_alpha_pull)

        base_sig = torch.sigmoid(-kappa * e_crit)
        denom_sig = (1.0 - base_sig).clamp(min=1e-5)

        phi_prev = torch.zeros((B, N, K), device=device, dtype=dtype)
        m_prev = torch.zeros((B, N, K), device=device, dtype=dtype)
        phi_list, m_list = [], []
        nm_k = n_mask[:, :, None]

        for t in range(T):
            spill = torch.einsum("bkij,bjk->bik", w_spill, phi_prev)
            load = e_eff[:, :, t, :] + mu_spill[None, None, :] * spill
            if self.disable_threshold:
                trig = torch.tanh(load / (e_crit[None, None, :] + 0.5))
                k_off = r0[None, None, :].expand_as(phi_prev)
            else:
                trig = torch.clamp(
                    (torch.sigmoid(kappa[None, None, :] * (load - e_crit[None, None, :])) - base_sig[None, None, :])
                    / denom_sig[None, None, :],
                    0.0,
                    1.0,
                )
                lock_arg = torch.clamp(
                    eta[None, None, :] * phi_prev + zeta[None, None, :] * e_lock[:, :, t, :],
                    max=8.0,
                )
                k_off = r0[None, None, :] * torch.exp(-lock_arg)

            k_on = brk_rate[None, None, :] * trig
            lam_phi = k_on + k_off + 1e-8
            phi_inf = k_on / lam_phi
            phi_cur = (phi_inf + (phi_prev - phi_inf) * torch.exp(-lam_phi * dt)) * nm_k

            lam_m = beta_rel[None, None, :] * (1.0 - phi_cur) + 0.02
            u_m = (
                alpha_def[None, None, :] * phi_cur
                - alpha_pull[None, None, :] * psi_loc[:, :, t, :] * (1.0 - phi_cur)
            )
            m_inf = u_m / lam_m
            m_cur = (m_inf + (m_prev - m_inf) * torch.exp(-lam_m * dt)) * nm_k

            phi_list.append(phi_cur)
            m_list.append(m_cur)
            phi_prev, m_prev = phi_cur, m_cur

        phi = torch.stack(phi_list, dim=2)
        rebound = 2.0 * torch.tanh(0.5 * torch.stack(m_list, dim=2))
        return {
            "psi_imm": psi_imm,
            "psi_ramp": psi_ramp,
            "psi_loc": psi_loc,
            "psi_reg": psi_reg,
            "phi": phi,
            "rebound": rebound,
        }
