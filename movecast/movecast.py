"""MoveCast: 633-parameter symmetry-constrained dynamical operator for crisis urban mobility.

Parameter budget (633 trainable scalar parameters total):
  - Universal stress encoder (WeatherStressEncoder): 362 parameters
  - Continuous-time Phase-ODE and horizon memory (HorizonMemoryCell): 102 parameters
  - Mass-conserving risk routing (RiskRoutingAttention): 7 parameters
  - Multi-head aggregators, 12-sector functional atlas, and uncertainty head: 162 parameters
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from movecast.horizon_memory import HorizonMemoryCell
from movecast.risk_routing import RiskRoutingAttention
from movecast.stress_encoder import N_CHANNELS, WeatherStressEncoder

SECTOR_NAMES = (
    "all",
    "accommodation",
    "building_materials",
    "education",
    "entertainment_rec",
    "food_grocery",
    "fuel",
    "general_merchandise",
    "other",
    "other_retail",
    "pharmacy",
    "restaurants",
)


class MoveCast(nn.Module):
    """Symmetry-constrained 633-parameter dynamical urban mobility operator."""

    def __init__(
        self,
        n_channels: int = N_CHANNELS,
        n_heads: int = 6,
        n_sectors: int = len(SECTOR_NAMES),
        modality_drop_p: float = 0.22,
        max_horizon_days: float = 5.0,
        disable_lookahead: bool = False,
        disable_rarity: bool = False,
        disable_threshold: bool = False,
        disable_routing: bool = False,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.n_heads = n_heads
        self.n_sectors = n_sectors
        self.disable_lookahead = disable_lookahead
        self.disable_rarity = disable_rarity
        self.disable_threshold = disable_threshold
        self.disable_routing = disable_routing

        self.stress_encoder = WeatherStressEncoder(
            n_channels=n_channels, n_heads=n_heads, modality_drop_p=modality_drop_p
        )
        self.horizon_memory = HorizonMemoryCell(
            n_heads=n_heads, max_horizon_days=max_horizon_days, disable_threshold=disable_threshold
        )
        self.risk_routing = RiskRoutingAttention()

        self.route_psi_logits = nn.Parameter(torch.zeros(n_heads))
        self.route_phi_logits = nn.Parameter(torch.zeros(n_heads))

        self.head_w_prep = nn.Parameter(torch.zeros(n_heads))
        self.head_w_imm = nn.Parameter(torch.zeros(n_heads))
        self.head_w_ramp = nn.Parameter(torch.zeros(n_heads))
        self.raw_head_w_brk = nn.Parameter(torch.full((n_heads,), -1.0))
        self.raw_imp_gamma = nn.Parameter(torch.full((n_heads,), 0.0))
        self.raw_head_w_imp = nn.Parameter(torch.full((n_heads,), -1.4))
        self.head_w_reb = nn.Parameter(torch.zeros(n_heads))

        init_p4 = torch.zeros((n_sectors, 4))
        init_p4[:, 0] = 0.08
        init_p4[:, 1] = -0.10
        init_p4[:, 2] = 0.14
        init_p4[:, 3] = 0.10
        self.sector_profiles_4 = nn.Parameter(init_p4)
        self.raw_sector_brk = nn.Parameter(torch.full((n_sectors,), 0.0))
        self.raw_sector_imp = nn.Parameter(torch.full((n_sectors,), -0.8))

        self.log_sigma_base = nn.Parameter(torch.full((n_sectors,), -2.5))
        self.raw_sigma_phi = nn.Parameter(torch.full((n_sectors,), -1.5))
        self.raw_sigma_psi = nn.Parameter(torch.full((n_sectors,), -2.0))

    @property
    def sector_profiles(self) -> torch.Tensor:
        """Interpretable 5D sector profile [stockpile, imminent, breakdown, rebound, refuge]."""
        p4 = self.sector_profiles_4
        c_brk = -F.softplus(self.raw_sector_brk)
        return torch.stack([p4[:, 0], p4[:, 1], c_brk, p4[:, 2], p4[:, 3]], dim=-1)

    def forward(
        self,
        weather: torch.Tensor,
        dist_km: torch.Tensor,
        pop_mass: torch.Tensor,
        avail_mask: torch.Tensor | None = None,
        node_mask: torch.Tensor | None = None,
        dt: float = 1.0,
        sensor_gain: torch.Tensor | float = 1.0,
        sensor_bias: torch.Tensor | float = 0.0,
    ) -> dict[str, torch.Tensor]:
        e_eff, e_ant, e_lock, per_ch_eff = self.stress_encoder(
            weather,
            dist_km=dist_km,
            avail_mask=avail_mask,
            node_mask=node_mask,
            disable_rarity=self.disable_rarity,
        )
        if self.disable_lookahead:
            e_ant = torch.zeros_like(e_ant)

        dyn = self.horizon_memory(e_eff, e_ant, dist_km, e_lock=e_lock, dt=dt, node_mask=node_mask)

        if self.disable_lookahead:
            psi_imm_k = torch.zeros_like(dyn["psi_imm"])
            psi_ramp_k = torch.zeros_like(dyn["psi_ramp"])
            psi_loc_k = torch.zeros_like(dyn["psi_loc"])
            psi_reg_k = torch.zeros_like(dyn["psi_reg"])
        else:
            psi_imm_k = dyn["psi_imm"]
            psi_ramp_k = dyn["psi_ramp"]
            psi_loc_k = dyn["psi_loc"]
            psi_reg_k = dyn["psi_reg"]

        phi_k = dyn["phi"]
        reb_k = dyn["rebound"]

        w_r_psi = F.softmax(self.route_psi_logits, dim=0)
        w_r_phi = F.softmax(self.route_phi_logits, dim=0)
        psi_route = torch.einsum("bntk,k->bnt", psi_reg_k, w_r_psi)
        phi_route = torch.einsum("bntk,k->bnt", phi_k, w_r_phi)

        rt = self.risk_routing(psi_route, phi_route, dist_km, pop_mass, node_mask=node_mask)
        inflow = torch.zeros_like(rt["rel_inflow"]) if self.disable_routing else rt["rel_inflow"]

        open_k = 1.0 - phi_k
        open_bar = 1.0 - phi_route

        s_prep = torch.einsum("bntk,k->bnt", psi_loc_k * open_k, F.softmax(self.head_w_prep, dim=0))
        s_imm = (
            torch.einsum("bntk,k->bnt", psi_imm_k * open_k, F.softmax(self.head_w_imm, dim=0))
            + torch.einsum("bntk,k->bnt", psi_ramp_k * open_k, F.softmax(self.head_w_ramp, dim=0))
        )
        s_brk = torch.einsum("bntk,k->bnt", phi_k, F.softplus(self.raw_head_w_brk))
        imp_gamma = F.softplus(self.raw_imp_gamma) + 0.05
        log_imp_k = torch.log1p(imp_gamma[None, None, None, :] * e_eff)
        s_imp = torch.einsum("bntk,k->bnt", log_imp_k, F.softplus(self.raw_head_w_imp))
        s_reb = torch.einsum("bntk,k->bnt", reb_k * open_k, F.softmax(self.head_w_reb, dim=0))
        s_ref = inflow * open_bar

        p4 = self.sector_profiles_4
        c_brk = F.softplus(self.raw_sector_brk)
        c_imp = F.softplus(self.raw_sector_imp)
        raw_delta = (
            s_prep[..., None] * p4[None, None, None, :, 0]
            + s_imm[..., None] * p4[None, None, None, :, 1]
            - s_brk[..., None] * c_brk[None, None, None, :]
            - s_imp[..., None] * c_imp[None, None, None, :]
            + s_reb[..., None] * p4[None, None, None, :, 2]
            + s_ref[..., None] * p4[None, None, None, :, 3]
        )

        delta_log_p = sensor_gain * raw_delta + sensor_bias
        p_hat = torch.exp(torch.clamp(delta_log_p, min=-4.0, max=2.0))

        sigma = (
            torch.exp(self.log_sigma_base)[None, None, None, :]
            + F.softplus(self.raw_sigma_phi)[None, None, None, :] * torch.tanh(s_brk + s_imp)[..., None]
            + F.softplus(self.raw_sigma_psi)[None, None, None, :] * psi_route[..., None]
        )

        return {
            "delta_log_p": delta_log_p,
            "raw_delta": raw_delta,
            "p_hat": p_hat,
            "sigma": sigma,
            "alpha": rt["alpha"],
            "alpha_base": rt["alpha_base"],
            "net_mass_shift": rt["net_mass_shift"],
            "rel_inflow": inflow,
            "psi_imm": s_imm,
            "psi_loc": s_prep,
            "psi_reg": psi_route,
            "phi": phi_route,
            "phi_superposed": s_brk,
            "phi_heads": phi_k,
            "imp_log": s_imp,
            "rebound": s_reb,
            "e_eff": e_eff.mean(dim=-1),
            "per_ch_eff": per_ch_eff,
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def parameter_breakdown(self) -> dict[str, int]:
        n_stress = sum(p.numel() for p in self.stress_encoder.parameters() if p.requires_grad)
        n_mem = sum(p.numel() for p in self.horizon_memory.parameters() if p.requires_grad)
        n_route = sum(p.numel() for p in self.risk_routing.parameters() if p.requires_grad)
        n_total = self.count_parameters()
        return {
            "stress_encoder": n_stress,
            "horizon_memory": n_mem,
            "risk_routing": n_route,
            "readout_and_uncertainty": n_total - n_stress - n_mem - n_route,
            "total": n_total,
        }
