"""MoveCast mass-conserving risk-shifted routing layer (7 trainable parameters).

Reduces identically to an equilibrium distance-and-mass gravity law in calm weather
(Psi = 0, Phi = 0) and tilts transition shares down spatial risk gradients while
penalizing damaged destinations under exact population mass conservation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RiskRoutingAttention(nn.Module):
    """E(2)-equivariant, mass-conserving spatial evacuation routing operator."""

    def __init__(self):
        super().__init__()
        self.raw_mass_exp = nn.Parameter(torch.tensor(0.5))
        self.raw_dist_pow = nn.Parameter(torch.tensor(0.8))
        self.raw_dist_exp = nn.Parameter(torch.tensor(-2.0))
        self.self_bias = nn.Parameter(torch.tensor(2.5))

        self.raw_gamma_esc = nn.Parameter(torch.tensor(1.0))
        self.raw_lam_blk = nn.Parameter(torch.tensor(1.0))
        self.raw_mob_gain = nn.Parameter(torch.tensor(-0.5))

    def forward(
        self,
        psi_reg: torch.Tensor,
        phi: torch.Tensor,
        dist_km: torch.Tensor,
        pop_mass: torch.Tensor,
        node_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        B, N, T = psi_reg.shape
        device, dtype = psi_reg.device, psi_reg.dtype

        n_mask = torch.ones((B, N), device=device, dtype=dtype) if node_mask is None else node_mask.to(dtype)

        m_raw = torch.clamp(pop_mass, min=1.0) * n_mask
        m_share = m_raw / (m_raw.sum(dim=-1, keepdim=True) + 1e-8)
        log_m = torch.log(torch.clamp(m_raw, min=1.0))

        a_m = F.softplus(self.raw_mass_exp)
        b_d = F.softplus(self.raw_dist_pow)
        c_d = F.softplus(self.raw_dist_exp) / 100.0
        gamma_esc = F.softplus(self.raw_gamma_esc)
        lam_blk = F.softplus(self.raw_lam_blk)
        mob_gain = F.softplus(self.raw_mob_gain)

        eye = torch.eye(N, device=device, dtype=dtype)[None, :, :]
        base_logits = (
            a_m * log_m[:, None, :]
            - b_d * torch.log(dist_km / 25.0 + 1.0)
            - c_d * dist_km
            + self.self_bias * eye
        )
        inv_dest_mask = (1.0 - n_mask[:, None, :]) * (-1e9)
        base_logits = base_logits + inv_dest_mask
        alpha_base = F.softmax(base_logits, dim=-1)

        psi_t = psi_reg.permute(0, 2, 1)
        phi_t = phi.permute(0, 2, 1)

        risk_grad = psi_t[:, :, :, None] - psi_t[:, :, None, :]
        blk_pen = torch.log(torch.clamp(1.0 - phi_t, min=1e-3))[:, :, None, :] * (1.0 - eye[:, None, :, :])

        dyn_logits = base_logits[:, None, :, :] + gamma_esc * risk_grad + lam_blk * blk_pen
        alpha = F.softmax(dyn_logits, dim=-1)

        mob = 1.0 + mob_gain * psi_t * (1.0 - 0.5 * phi_t)
        flux_dyn = m_share[:, None, :, None] * mob[:, :, :, None] * alpha
        flux_base = m_share[:, None, :, None] * mob[:, :, :, None] * alpha_base[:, None, :, :]

        inflow_diff = (flux_dyn - flux_base).sum(dim=2)
        outflow_diff = (flux_dyn - flux_base).sum(dim=3)
        net_mass_shift = (inflow_diff - outflow_diff) * n_mask[:, None, :]

        rel_inflow = (net_mass_shift / (m_share[:, None, :] + 1e-3)).permute(0, 2, 1)
        rel_inflow = torch.tanh(rel_inflow) * n_mask[:, :, None]

        return {
            "alpha": alpha,
            "alpha_base": alpha_base,
            "rel_inflow": rel_inflow,
            "net_mass_shift": net_mass_shift.permute(0, 2, 1),
        }
