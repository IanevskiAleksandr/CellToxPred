from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def boxcox_035(x: torch.Tensor) -> torch.Tensor:
    x_pos = torch.clamp(x, min=0.0)
    return (torch.pow(x_pos + 0.5, 0.35) - 1.0) / 0.35


def smooth_clip_50(y: torch.Tensor, beta: float = 3.0) -> torch.Tensor:
    return 50.0 - F.softplus(50.0 - y, beta=beta)


def smooth_dss(z: torch.Tensor, beta_lo: float = 2.5, beta_hi: float = 3.0) -> torch.Tensor:
    return smooth_clip_50(F.softplus(z, beta=beta_lo), beta=beta_hi)


def smooth_bound_pot(p: torch.Tensor, lo: float = -3.0, hi: float = 40.0) -> torch.Tensor:
    span = hi - lo
    return lo + span - F.softplus(span - F.softplus(p - lo, beta=2.0), beta=2.0)


def apply_bounded_sparing(z: torch.Tensor, g: torch.Tensor, beta: float = 3.0) -> torch.Tensor:
    sp_pos = F.softplus(z, beta=beta)
    z_pos_cap = smooth_clip_50(sp_pos, beta=beta)
    z_neg = z - sp_pos
    return g * z_pos_cap + z_neg


class ZeroMeanAct(nn.Module):
    def __init__(self, act: str = "gelu") -> None:
        super().__init__()
        if act == "silu":
            self.af: nn.Module = nn.SiLU()
        elif act == "mish":
            self.af = nn.Mish()
        else:
            self.af = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.af(x)
        return y - y.mean(dim=-1, keepdim=True)


def _mlp_block(d_in: int, d_hid: int, d_out: int, dropout: float = 0.10, act: str = "gelu") -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, d_hid),
        nn.LayerNorm(d_hid),
        ZeroMeanAct(act),
        nn.Dropout(dropout),
        nn.Linear(d_hid, d_out),
    )


def _deep_head(d_in: int, d_h1: int, d_h2: int, d_out: int, dropout: float = 0.10, act: str = "gelu") -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, d_h1),
        nn.LayerNorm(d_h1),
        ZeroMeanAct(act),
        nn.Dropout(dropout),
        nn.Linear(d_h1, d_h2),
        ZeroMeanAct(act),
        nn.Linear(d_h2, d_out),
    )


def _stem_block(d_in: int, d_hid: int, d_out: int, dropout: float = 0.10, act: str = "gelu") -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, d_hid),
        nn.LayerNorm(d_hid),
        ZeroMeanAct(act),
        nn.Dropout(dropout),
        nn.Linear(d_hid, d_out),
        ZeroMeanAct(act),
    )


class SwiGLUResBlock(nn.Module):
    def __init__(self, dim: int, expand: float = 1.5, dropout: float = 0.10) -> None:
        super().__init__()
        hid = int(dim * expand)
        self.norm = nn.LayerNorm(dim)
        self.fc_val = nn.Linear(dim, hid)
        self.fc_gate = nn.Linear(dim, hid)
        self.drop = nn.Dropout(dropout)
        self.fc_out = nn.Linear(hid, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.fc_val(h) * F.silu(self.fc_gate(h))
        return x + self.fc_out(self.drop(h))


class ZeroIDContinuousTissueTower(nn.Module):
    def __init__(self, d_in: int = 490, d_hid: int = 144, dropout: float = 0.05, act: str = "gelu") -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(d_in, d_hid),
            nn.LayerNorm(d_hid),
            ZeroMeanAct(act),
            nn.Dropout(dropout),
            nn.Linear(d_hid, 96),
            nn.LayerNorm(96),
            ZeroMeanAct(act),
        )
        self.proj_chem = nn.Sequential(nn.Linear(96, 96), ZeroMeanAct(act), nn.Dropout(dropout), nn.Linear(96, 64))
        self.proj_bio = nn.Sequential(nn.Linear(96, 96), ZeroMeanAct(act), nn.Dropout(dropout), nn.Linear(96, 64))
        self.proj_main = nn.Sequential(nn.Linear(96, 64), ZeroMeanAct(act), nn.Linear(64, 48))

    def forward(self, tx_healthy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.stem(tx_healthy)
        return self.proj_chem(h), self.proj_bio(h), self.proj_main(h)


class PeriodicPLREncoder(nn.Module):
    def __init__(
        self,
        n_features: int = 251,
        n_freqs: int = 4,
        d_feat: int = 2,
        d_out: int = 128,
        freq_sigma: float = 0.22,
        dropout: float = 0.12,
        input_noise: float = 0.04,
        act: str = "gelu",
    ) -> None:
        super().__init__()
        self.input_noise = float(input_noise)
        self.freq = nn.Parameter(torch.randn(n_features, n_freqs) * freq_sigma)
        self.w_plr = nn.Parameter(torch.empty(n_features, 2 * n_freqs, d_feat))
        self.b_plr = nn.Parameter(torch.zeros(n_features, d_feat))
        nn.init.kaiming_uniform_(self.w_plr, a=math.sqrt(5))
        in_flat = n_features * d_feat + n_features
        self.proj = nn.Sequential(
            nn.LayerNorm(in_flat),
            nn.Linear(in_flat, d_out),
            nn.LayerNorm(d_out),
            ZeroMeanAct(act),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = torch.clamp(x, -10.0, 10.0)
        if self.training and self.input_noise > 0.0:
            xc = xc + torch.randn_like(xc) * self.input_noise
        angles = (2.0 * math.pi) * xc.unsqueeze(-1) * self.freq.unsqueeze(0)
        per = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        emb = F.silu(torch.bmm(per.transpose(0, 1), self.w_plr).transpose(0, 1) + self.b_plr.unsqueeze(0))
        flat = torch.cat([emb.reshape(x.shape[0], -1), xc], dim=-1)
        return self.proj(flat)


class RawMultiFPEncoder(nn.Module):
    def __init__(self, d_out: int = 160, bit_dropout: float = 0.18, dropout: float = 0.12, act: str = "gelu") -> None:
        super().__init__()
        self.bit_dropout = float(bit_dropout)
        self.register_buffer("bit_shifts", torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.int32), persistent=False)
        self.p_ecfp = nn.Sequential(nn.Linear(2048, 64), nn.LayerNorm(64), ZeroMeanAct(act))
        self.p_fcfp = nn.Sequential(nn.Linear(2048, 64), nn.LayerNorm(64), ZeroMeanAct(act))
        self.p_ap = nn.Sequential(nn.Linear(2048, 64), nn.LayerNorm(64), ZeroMeanAct(act))
        self.p_maccs = nn.Sequential(nn.Linear(167, 24), nn.LayerNorm(24), ZeroMeanAct(act))
        self.fuse = nn.Sequential(
            nn.Linear(216 + 4, d_out),
            nn.LayerNorm(d_out),
            ZeroMeanAct(act),
            nn.Dropout(dropout),
        )

    def _unpack_norm(self, packed: torch.Tensor, nbits: int) -> tuple[torch.Tensor, torch.Tensor]:
        B = packed.shape[0]
        dt = self.p_ecfp[0].weight.dtype
        bits = ((packed.to(torch.int32).unsqueeze(-1) >> self.bit_shifts) & 1).reshape(B, -1)[:, :nbits].to(dt)
        cnt = torch.log1p(bits.sum(dim=-1, keepdim=True)) * 0.25
        if self.training and self.bit_dropout > 0.0:
            bits = bits * (torch.rand_like(bits) >= self.bit_dropout).to(dt)
        return F.normalize(bits, p=2.0, dim=-1, eps=1e-6) * 8.0, cnt

    def forward(
        self,
        fp_ecfp4: torch.Tensor,
        fp_fcfp4: torch.Tensor,
        fp_ap: torch.Tensor,
        fp_maccs: torch.Tensor,
    ) -> torch.Tensor:
        x0, c0 = self._unpack_norm(fp_ecfp4, 2048)
        x1, c1 = self._unpack_norm(fp_fcfp4, 2048)
        x2, c2 = self._unpack_norm(fp_ap, 2048)
        x3, c3 = self._unpack_norm(fp_maccs, 167)
        h = torch.cat([self.p_ecfp(x0), self.p_fcfp(x1), self.p_ap(x2), self.p_maccs(x3), c0, c1, c2, c3], dim=-1)
        return self.fuse(h)


class ZeroLNTissueAttention(nn.Module):
    def __init__(self, d_model: int = 112, n_heads: int = 4, dropout: float = 0.08, act: str = "gelu") -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        hid = (d_model * 3) // 2
        self.ffn_val = nn.Linear(d_model, hid)
        self.ffn_gate = nn.Linear(d_model, hid)
        self.ffn_drop = nn.Dropout(dropout)
        self.ffn_out = nn.Linear(hid, d_model)
        self.out_drop = nn.Dropout(dropout)
        self.g_attn = nn.Parameter(torch.tensor(0.30))
        self.g_ffn = nn.Parameter(torch.tensor(0.30))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x - x.mean(dim=-1, keepdim=True)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.g_attn * a
        hf = x - x.mean(dim=-1, keepdim=True)
        ff = self.ffn_out(self.ffn_drop(self.ffn_val(hf) * F.silu(self.ffn_gate(hf))))
        return x + self.g_ffn * self.out_drop(ff)


class SupervisedContextSparingGate(nn.Module):
    def __init__(self, b_min: float = 6.0, b_span: float = 1.6) -> None:
        super().__init__()
        self.b_min = float(b_min)
        self.b_span = float(b_span)
        self.ess_ch_logit = nn.Parameter(torch.tensor([0.0, 0.2, 0.8, 0.8, -0.2, -0.2]))
        self.allow_head = nn.Sequential(
            nn.LayerNorm(10),
            nn.Linear(10, 24),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(24, 2),
        )
        nn.init.normal_(self.allow_head[-1].weight, std=0.05)
        nn.init.zeros_(self.allow_head[-1].bias)
        self.a_10 = nn.Parameter(torch.tensor(0.8))
        self.b_10 = nn.Parameter(torch.tensor(-0.2))
        self.tau_10 = nn.Parameter(torch.tensor(0.0))
        self.k_10 = nn.Parameter(torch.tensor(0.8))
        self.fl_10 = nn.Parameter(torch.tensor(-0.8))
        self.a_100 = nn.Parameter(torch.tensor(1.0))
        self.b_100 = nn.Parameter(torch.tensor(-0.2))
        self.tau_100 = nn.Parameter(torch.tensor(0.1))
        self.k_100 = nn.Parameter(torch.tensor(1.0))
        self.fl_100 = nn.Parameter(torch.tensor(-1.2))

    def compute_ess_profile(
        self,
        ess6_std: torch.Tensor,
        m_tm: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        epos = F.relu(ess6_std) * m_tm.unsqueeze(-1)
        w = F.softmax(0.60 * torch.tanh(self.ess_ch_logit), dim=0)
        e_t = (epos * w.view(1, 1, 6)).sum(dim=-1)
        if e_t.shape[1] >= 2:
            top2 = e_t.topk(2, dim=1).values
            e_max = top2[:, 0:1]
            e_2nd = top2[:, 1:2]
            e_peak = 0.50 * e_max + 0.50 * e_2nd
        else:
            e_max = e_t[:, 0:1]
            e_peak = e_max
        e_med = e_t.median(dim=1, keepdim=True).values
        has_ess = m_tm * torch.sigmoid(8.0 * (e_max - 1.20))
        low_med_ratio = e_med / (e_max + 0.20)
        low_med = torch.sigmoid(8.0 * (0.28 - low_med_ratio))
        spec_abs = F.relu(e_peak - e_med)
        spec_ratio = spec_abs / (e_med + 0.35)
        rel_t = torch.clamp(e_t / (0.85 * e_max + 0.15), min=0.0, max=1.0)
        return {
            "has_ess": has_ess,
            "low_med": low_med,
            "low_med_ratio": low_med_ratio,
            "e_med": e_med,
            "spec_ratio": spec_ratio,
            "rel_t": rel_t,
        }

    def forward(
        self,
        ess_prof: dict[str, torch.Tensor],
        phys_allow_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        allow_logits = self.allow_head(phys_allow_in.detach())
        allow_logit_10 = allow_logits[:, 0:1]
        allow_logit_100 = allow_logits[:, 1:2]
        allow_10 = torch.sigmoid(allow_logit_10).detach()
        allow_100 = torch.sigmoid(allow_logit_100).detach()

        has_ess = ess_prof["has_ess"]
        low_med = ess_prof["low_med"]
        spec_ratio = ess_prof["spec_ratio"]
        rel_t = ess_prof["rel_t"]

        a10 = 1.8 + F.softplus(self.a_10)
        b10 = self.b_min + self.b_span * torch.sigmoid(self.b_10)
        tau10 = 0.52 + 0.10 * torch.sigmoid(self.tau_10)
        k10 = 7.0 + F.softplus(self.k_10)
        fl10 = 0.08 + 0.12 * torch.sigmoid(self.fl_10)
        spared_10 = torch.sigmoid(k10 * (tau10 - rel_t))
        sig10 = has_ess * low_med * allow_10 * torch.sigmoid(a10 * (spec_ratio - b10))
        g_10 = 1.0 - (1.0 - fl10) * sig10 * spared_10

        a100 = 2.0 + F.softplus(self.a_100)
        b100 = self.b_min + self.b_span * torch.sigmoid(self.b_100)
        tau100 = 0.55 + 0.10 * torch.sigmoid(self.tau_100)
        k100 = 7.0 + F.softplus(self.k_100)
        fl100 = 0.06 + 0.10 * torch.sigmoid(self.fl_100)
        spared_100 = torch.sigmoid(k100 * (tau100 - rel_t))
        sig100 = has_ess * low_med * allow_100 * torch.sigmoid(a100 * (spec_ratio - b100))
        g_100 = 1.0 - (1.0 - fl100) * sig100 * spared_100

        return g_10, g_100, allow_logit_10.squeeze(-1), allow_logit_100.squeeze(-1), spec_ratio.squeeze(-1)


class EquivariantFrozenPrior(nn.Module):
    def __init__(
        self,
        chem_in: int = 891 + 256,
        bio_in: int = 96 + 96 + 64,
        tissue_in: int = 490,
        hid: int = 40,
        d_lat: int = 8,
        scale: float = 0.12,
    ) -> None:
        super().__init__()
        self.scale = float(scale)
        self.d_lat = int(d_lat)
        self.chem_net = nn.Sequential(
            nn.Linear(chem_in, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, 2 + 2 * d_lat)
        )
        self.bio_net = nn.Sequential(
            nn.Linear(bio_in, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, 2 + 2 * d_lat)
        )
        self.tissue_net = nn.Sequential(nn.Linear(tissue_in, hid), nn.SiLU(), nn.Linear(hid, 2 * d_lat))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(
        self,
        chem891: torch.Tensor,
        bx: torch.Tensor,
        om: torch.Tensor,
        lb: torch.Tensor,
        tm: torch.Tensor,
        av: torch.Tensor,
        tx_h: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = chem891.shape[0]
        T = tx_h.shape[0]
        if self.scale <= 0.0:
            z = chem891.new_zeros(B, T)
            return z, z
        xc = torch.cat([torch.clamp(chem891, -10.0, 10.0) * 0.10, torch.clamp(bx, -10.0, 10.0) * 0.20], dim=-1)
        oc = self.chem_net(xc)
        has_any = (av.sum(dim=1, keepdim=True) > 0.5).to(chem891.dtype)
        xb = torch.cat(
            [
                F.normalize(om, p=2.0, dim=-1, eps=1e-6) * av[:, 0:1],
                F.normalize(lb, p=2.0, dim=-1, eps=1e-6) * av[:, 1:2],
                F.normalize(tm, p=2.0, dim=-1, eps=1e-6) * av[:, 2:3],
            ],
            dim=-1,
        )
        ob = self.bio_net(xb) * has_any
        out = 0.70 * oc + 0.50 * ob
        tv = self.tissue_net(torch.clamp(tx_h, -5.0, 5.0) * 0.25)
        inv_s = 1.0 / math.sqrt(self.d_lat)
        d10_lat = out[:, 2 : 2 + self.d_lat]
        d100_lat = out[:, 2 + self.d_lat : 2 + 2 * self.d_lat]
        t10_lat = tv[:, : self.d_lat]
        t100_lat = tv[:, self.d_lat :]
        p10 = (out[:, 0:1] + 0.30 * (d10_lat @ t10_lat.T) * inv_s) * self.scale
        p100 = (out[:, 1:2] + 0.30 * (d100_lat @ t100_lat.T) * inv_s) * self.scale
        return p10, p100


class _SingleWindowPathwayBranch(nn.Module):
    def __init__(
        self,
        pw_act_mask: torch.Tensor,
        pw_norm: torch.Tensor,
        pw_ch_inv_sd: torch.Tensor,
        dp_dim: int = 8,
        beta_w: float = 1.25,
        cap_w: float = 1.6,
        tx_cap: float = 1.45,
        hit_cap: float = 1.45,
        c2_thr: float = 1.20,
    ) -> None:
        super().__init__()
        self.dp_dim = int(dp_dim)
        self.beta_w = float(beta_w)
        self.cap_w = float(cap_w)
        self.tx_cap = float(tx_cap)
        self.hit_cap = float(hit_cap)
        self.c2_thr = float(c2_thr)

        self.register_buffer("pw_act_mask", pw_act_mask.detach().float().clone())
        self.register_buffer("pw_norm", pw_norm.detach().float().clone())
        self.register_buffer("pw_ch_inv_sd", pw_ch_inv_sd.detach().float().clone())

        self.w_dm_sh = nn.Parameter(torch.zeros(5, dp_dim))
        self.w_dm_res = nn.Parameter(torch.zeros(70, 5, dp_dim))
        self.u_dm_sh = nn.Parameter(torch.zeros(dp_dim))
        self.u_dm_res = nn.Parameter(torch.zeros(70, dp_dim))

        self.w_di_sh = nn.Parameter(torch.zeros(5, dp_dim))
        self.w_di_res = nn.Parameter(torch.zeros(70, 5, dp_dim))
        self.w_ti_sh = nn.Parameter(torch.zeros(14, dp_dim))
        self.w_ti_res = nn.Parameter(torch.zeros(70, 14, dp_dim))
        self.int_scale = nn.Parameter(torch.tensor(1.0))

        self.w_hit_sh = nn.Parameter(torch.tensor([0.55, 0.55]))
        self.w_ess_sh = nn.Parameter(torch.zeros(14))
        self.hit_scale = nn.Parameter(torch.tensor(0.50))

        self.d_ctx = nn.Sequential(nn.Linear(350, 80), nn.GELU(), nn.Linear(80, 70))
        self.t_ctx = nn.Sequential(nn.Linear(490, 64), nn.GELU(), nn.Linear(64, 70))
        nn.init.normal_(self.d_ctx[-1].weight, std=0.02)
        nn.init.zeros_(self.d_ctx[-1].bias)
        nn.init.normal_(self.t_ctx[-1].weight, std=0.02)
        nn.init.zeros_(self.t_ctx[-1].bias)

    def _encode_d(self, dx_488: torch.Tensor) -> torch.Tensor:
        pw = dx_488[:, 3:423].reshape(-1, 70, 6)
        c0, c1, c2, _c3, c4, c5 = pw.unbind(-1)
        s = self.pw_ch_inv_sd
        c0 = c0 * s[:, 0]
        c1 = c1 * s[:, 1]
        c2 = c2 * s[:, 2]
        c4 = c4 * s[:, 3]
        c5 = c5 * s[:, 4]

        up_p = F.silu(2.5 * c0) * 0.4
        dn_p = F.silu(2.5 * c1) * 0.4
        c2_e = c2 * torch.sigmoid(6.0 * (c2 - self.c2_thr))
        hit_p = F.silu(2.5 * c4) * 0.4
        cnt_p = F.silu(2.5 * c5) * 0.4

        raw5 = torch.stack(
            [
                self.tx_cap * torch.tanh(0.65 * up_p / self.tx_cap),
                self.tx_cap * torch.tanh(0.65 * dn_p / self.tx_cap),
                self.tx_cap * torch.tanh(0.65 * c2_e / self.tx_cap),
                self.hit_cap * torch.tanh(0.65 * hit_p / self.hit_cap),
                self.hit_cap * torch.tanh(0.65 * cnt_p / self.hit_cap),
            ],
            dim=-1,
        )
        return raw5 * self.pw_act_mask.unsqueeze(0) * self.pw_norm.view(1, 70, 1)

    def _encode_t(self, tx_c_490: torch.Tensor) -> torch.Tensor:
        xt = torch.tanh(0.50 * tx_c_490.reshape(-1, 70, 7))
        tp = F.silu(2.5 * xt) * 0.4
        tn = F.silu(-2.5 * xt) * 0.4
        return torch.cat([tp, tn], dim=-1)

    def _weights(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sp_dm = F.softplus(self.w_dm_sh.unsqueeze(0) + self.w_dm_res, beta=self.beta_w)
        Wdm = self.cap_w * sp_dm / (1.0 + sp_dm)
        sp_u = F.softplus(self.u_dm_sh.unsqueeze(0) + self.u_dm_res, beta=self.beta_w)
        um = sp_u / (1.0 + sp_u)
        sp_di = F.softplus(self.w_di_sh.unsqueeze(0) + self.w_di_res, beta=self.beta_w)
        Wdi = self.cap_w * sp_di / (1.0 + sp_di)
        sp_ti = F.softplus(self.w_ti_sh.unsqueeze(0) + self.w_ti_res, beta=self.beta_w)
        Wti = sp_ti / (1.0 + sp_ti)
        wh = F.softplus(self.w_hit_sh)
        we = F.softplus(self.w_ess_sh, beta=1.5)
        return Wdm, um, Wdi, Wti, wh, we

    def forward_batch(
        self, dx_Bx488: torch.Tensor, tx_Tx490: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xd = self._encode_d(dx_Bx488)
        xt = self._encode_t(tx_Tx490)
        Wdm, um, Wdi, Wti, wh, we = self._weights()
        inv_s = 1.0 / math.sqrt(self.dp_dim)

        h_drug = (torch.einsum("bpc,pcd->bpd", xd, Wdm) * um.unsqueeze(0)).sum(-1) * inv_s
        h_drug = h_drug.unsqueeze(1)

        dp_i = torch.einsum("bpc,pcd->bpd", xd, Wdi)
        tp_i = torch.einsum("tpc,pcd->tpd", xt, Wti)
        h_int_tx = F.softplus(self.int_scale) * torch.einsum("bpd,tpd->btp", dp_i, tp_i) * inv_s

        hit_sig = (xd[:, :, 3:5] * wh.view(1, 1, 2)).sum(-1)
        ess_sig = (xt * we.view(1, 1, 14)).sum(-1) / 2.5
        h_hit = F.softplus(self.hit_scale) * hit_sig.unsqueeze(1) * ess_sig.unsqueeze(0)
        h_int = h_int_tx + h_hit

        raw = h_drug + h_int
        dc = self.d_ctx(xd.reshape(xd.shape[0], -1))
        tc = self.t_ctx(torch.tanh(0.50 * tx_Tx490))
        g_ctx = 1.0 + 0.16 * torch.tanh(dc.unsqueeze(1) * tc.unsqueeze(0) * 0.25)
        return g_ctx * raw, h_drug, h_int

    def forward_paired(self, dx_Tx488: torch.Tensor, tx_Tx490: torch.Tensor) -> torch.Tensor:
        xd = self._encode_d(dx_Tx488)
        xt = self._encode_t(tx_Tx490)
        Wdm, um, Wdi, Wti, wh, we = self._weights()
        inv_s = 1.0 / math.sqrt(self.dp_dim)

        h_drug = (torch.einsum("tpc,pcd->tpd", xd, Wdm) * um.unsqueeze(0)).sum(-1) * inv_s

        dp_i = torch.einsum("tpc,pcd->tpd", xd, Wdi)
        tp_i = torch.einsum("tpc,pcd->tpd", xt, Wti)
        h_int_tx = F.softplus(self.int_scale) * (dp_i * tp_i).sum(-1) * inv_s

        hit_sig = (xd[:, :, 3:5] * wh.view(1, 1, 2)).sum(-1)
        ess_sig = (xt * we.view(1, 1, 14)).sum(-1) / 2.5
        h_hit = F.softplus(self.hit_scale) * hit_sig * ess_sig

        raw = h_drug + h_int_tx + h_hit
        dc = self.d_ctx(xd.reshape(xd.shape[0], -1))
        tc = self.t_ctx(torch.tanh(0.50 * tx_Tx490))
        g_ctx = 1.0 + 0.16 * torch.tanh(dc * tc * 0.25)
        return g_ctx * raw


class MechanisticPathwayTower(nn.Module):
    def __init__(
        self,
        pw_act_mask: torch.Tensor,
        pw_norm: torch.Tensor,
        pw_ch_inv_sd: torch.Tensor,
        dp_dim: int = 8,
        beta_w: float = 1.25,
        cap_w: float = 1.6,
        tx_cap: float = 1.45,
        hit_cap: float = 1.45,
        c2_thr: float = 1.20,
    ) -> None:
        super().__init__()
        self.branch_10 = _SingleWindowPathwayBranch(
            pw_act_mask=pw_act_mask,
            pw_norm=pw_norm,
            pw_ch_inv_sd=pw_ch_inv_sd,
            dp_dim=dp_dim,
            beta_w=beta_w,
            cap_w=cap_w,
            tx_cap=tx_cap,
            hit_cap=hit_cap,
            c2_thr=c2_thr,
        )
        self.branch_100 = _SingleWindowPathwayBranch(
            pw_act_mask=pw_act_mask,
            pw_norm=pw_norm,
            pw_ch_inv_sd=pw_ch_inv_sd,
            dp_dim=dp_dim,
            beta_w=beta_w,
            cap_w=cap_w,
            tx_cap=tx_cap,
            hit_cap=hit_cap,
            c2_thr=c2_thr,
        )

    def forward_batch(
        self, dx_Bx488: torch.Tensor, tx_Tx490: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h10, hd10, hi10 = self.branch_10.forward_batch(dx_Bx488, tx_Tx490)
        h100, hd100, hi100 = self.branch_100.forward_batch(dx_Bx488, tx_Tx490)
        return h10, h100, hd10, hd100, hi10, hi100

    def forward_paired(self, dx_Tx488: torch.Tensor, tx_Tx490: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.branch_10.forward_paired(dx_Tx488, tx_Tx490), self.branch_100.forward_paired(dx_Tx488, tx_Tx490)


class CellToxPredTwoTowerNN(nn.Module):
    def __init__(
        self,
        tx_cancer: torch.Tensor,
        tx_healthy: torch.Tensor,
        lin_inv_sd: torch.Tensor | None = None,
        pw_act_mask: torch.Tensor | None = None,
        pw_norm: torch.Tensor | None = None,
        pw_ch_inv_sd: torch.Tensor | None = None,
        d_chem: int = 208,
        d_bio: int = 192,
        d_pair: int = 112,
        dp_dim: int = 8,
        dropout_chem: float = 0.12,
        dropout_bio: float = 0.11,
        bit_dropout: float = 0.18,
        p_drop_each_bio: float = 0.05,
        p_drop_all_fuse: float = 0.13,
        p_drop_ctx: float = 0.05,
        prior_scale: float = 0.08,
        mono_beta: float = 8.0,
        sparing_b_min: float = 5.6,
        sparing_b_span: float = 1.4,
        g100_max: float = 0.72,
        pw_weight_min_10: float = 0.17,
        pw_weight_min_100: float = 0.21,
        pw_weight_span: float = 0.08,
        pw_beta_w: float = 1.25,
        pw_tx_cap: float = 1.45,
        pw_hit_cap: float = 1.45,
        pw_c2_thr: float = 0.88,
        pw_grad_ctx_scale: float = 0.50,
        pw_center_10: float = 0.0,
        pw_center_100: float = 0.0,
        act: str = "gelu",
    ) -> None:
        super().__init__()
        self.d_chem = int(d_chem)
        self.d_bio = int(d_bio)
        self.d_pair = int(d_pair)
        self.dp_dim = int(dp_dim)
        self.p_drop_each_bio = float(p_drop_each_bio)
        self.p_drop_all_fuse = float(p_drop_all_fuse)
        self.p_drop_ctx = float(p_drop_ctx)
        self.mono_beta = float(mono_beta)
        self.g100_max = float(g100_max)
        self.pw_weight_min_10 = float(pw_weight_min_10)
        self.pw_weight_min_100 = float(pw_weight_min_100)
        self.pw_weight_span = float(pw_weight_span)
        self.pw_grad_ctx_scale = float(pw_grad_ctx_scale)

        self.register_buffer("tx_cancer_buf", tx_cancer.detach().float().clone())
        self.register_buffer("tx_healthy_buf", tx_healthy.detach().float().clone())
        if lin_inv_sd is None:
            lin_inv_sd = torch.ones(50, dtype=torch.float32)
        self.register_buffer("lin_inv_sd", lin_inv_sd.detach().float().clone())
        nonpw_idx = list(range(0, 3)) + list(range(423, 488))
        self.register_buffer("dx_nonpw_idx", torch.tensor(nonpw_idx, dtype=torch.long), persistent=False)

        if pw_act_mask is None:
            pw_act_mask = torch.ones(70, 5, dtype=torch.float32)
        if pw_norm is None:
            pw_norm = torch.ones(70, dtype=torch.float32)
        if pw_ch_inv_sd is None:
            pw_ch_inv_sd = torch.ones(70, 5, dtype=torch.float32)

        self.tissue_tower = ZeroIDContinuousTissueTower(d_in=490, d_hid=144, dropout=0.05, act=act)

        self.fp_enc = RawMultiFPEncoder(d_out=160, bit_dropout=bit_dropout, dropout=dropout_chem, act=act)
        self.plr_enc = PeriodicPLREncoder(
            n_features=251, n_freqs=4, d_feat=2, d_out=128, dropout=dropout_chem, input_noise=0.04, act=act
        )
        self.svd_enc = nn.Sequential(
            nn.Linear(640, 128), nn.LayerNorm(128), ZeroMeanAct(act), nn.Dropout(dropout_chem)
        )
        self.med_enc = _stem_block(34, 48, 32, dropout=dropout_chem * 0.5, act=act)
        self.dxbx_enc = _stem_block(68 + 256, 112, 64, dropout=dropout_chem + 0.04, act=act)

        self.chem_proj = nn.Sequential(
            nn.Linear(160 + 128 + 128 + 64, d_chem), nn.LayerNorm(d_chem), ZeroMeanAct(act)
        )
        self.chem_blocks = nn.ModuleList([SwiGLUResBlock(d_chem, expand=1.5, dropout=dropout_chem) for _ in range(2)])
        self.chem_out = nn.Sequential(nn.LayerNorm(d_chem), nn.Linear(d_chem, d_chem), ZeroMeanAct(act))
        d_chem_full = d_chem + 32

        self.chem_pot_10 = _deep_head(d_chem_full, 128, 48, 1, dropout=dropout_chem * 0.7, act=act)
        self.chem_pot_100 = _deep_head(d_chem_full, 128, 48, 1, dropout=dropout_chem * 0.7, act=act)
        self.drug_chem_64 = _mlp_block(d_chem_full, 112, 64, dropout=dropout_chem * 0.7, act=act)
        self.chem_ctx_32 = _stem_block(d_chem_full, 64, 32, dropout=dropout_chem * 0.6, act=act)
        self.chem_pair_proj = nn.Sequential(nn.Linear(64 + 48 + 32, 96), ZeroMeanAct(act))
        self.chem_sel_10 = _mlp_block(96, 64, 1, dropout=dropout_chem * 0.6, act=act)
        self.chem_sel_100 = _mlp_block(96, 64, 1, dropout=dropout_chem * 0.6, act=act)

        self.om_enc = _stem_block(96 + 1, 112, 80, dropout=dropout_bio, act=act)
        self.lb_enc = _stem_block(96 * 2 + 1, 144, 112, dropout=dropout_bio, act=act)
        self.tm_sel_enc = _stem_block(64 + 1, 80, 64, dropout=dropout_bio, act=act)
        self.lin_base_enc = _stem_block(16 + 14 + 6 + 6, 96, 64, dropout=dropout_bio, act=act)

        d_bio_base_in = 80 + 112 + 64 + 2 + 2
        self.bio_proj = nn.Sequential(nn.Linear(d_bio_base_in, d_bio), nn.LayerNorm(d_bio), ZeroMeanAct(act))
        self.bio_blocks = nn.ModuleList([SwiGLUResBlock(d_bio, expand=1.5, dropout=dropout_bio) for _ in range(2)])
        self.bio_out = nn.Sequential(nn.LayerNorm(d_bio), nn.Linear(d_bio, d_bio), ZeroMeanAct(act))

        d_bio_lin = 96 + 96 + 96 + 2 + 16 + 14 + 6
        self.bio_lin_10 = nn.Linear(d_bio_lin, 1)
        self.bio_lin_100 = nn.Linear(d_bio_lin, 1)

        self.bio_pot_10 = _deep_head(d_bio + 2, 128, 48, 1, dropout=dropout_bio * 0.7, act=act)
        self.bio_pot_100 = _deep_head(d_bio + 2, 128, 48, 1, dropout=dropout_bio * 0.7, act=act)

        d_bio_sel = d_bio + 64
        self.drug_bio_64 = _mlp_block(d_bio_sel, 128, 64, dropout=dropout_bio * 0.7, act=act)
        self.bio_ctx_48 = _stem_block(d_bio_sel, 96, 48, dropout=dropout_bio * 0.6, act=act)
        self.lin_pair_enc = _stem_block(50 + 62, 128, 48, dropout=dropout_bio * 0.6, act=act)

        d_bilin = 16
        self.lin_bilin_proj = nn.Linear(62, d_bilin, bias=False)
        self.drug_bilin_10 = _mlp_block(d_bio_sel, 64, d_bilin, dropout=dropout_bio * 0.75, act=act)
        self.drug_bilin_100 = _mlp_block(d_bio_sel, 64, d_bilin, dropout=dropout_bio * 0.75, act=act)

        in_bio_pair = 64 + 48 + 48 + 48 + 48
        self.bio_pair_proj = nn.Sequential(nn.Linear(in_bio_pair, d_pair), ZeroMeanAct(act))
        self.bio_tissue_attn = nn.ModuleList(
            [ZeroLNTissueAttention(d_pair, n_heads=4, dropout=dropout_bio * 0.70, act=act)]
        )

        self.bio_sel_10 = _deep_head(d_pair + 1 + 12, 96, 48, 1, dropout=dropout_bio * 0.6, act=act)
        self.bio_sel_100 = _deep_head(d_pair + 1 + 12, 96, 48, 1, dropout=dropout_bio * 0.6, act=act)
        self.bio_res_10 = _mlp_block(d_pair + 1 + 12, 64, 1, dropout=dropout_bio * 0.6, act=act)
        self.bio_res_100 = _mlp_block(d_pair + 1 + 12, 64, 1, dropout=dropout_bio * 0.6, act=act)
        self.lin_skip_10 = nn.Linear(62, 1, bias=False)
        self.lin_skip_100 = nn.Linear(62, 1, bias=False)

        self.sparing_gate = SupervisedContextSparingGate(b_min=sparing_b_min, b_span=sparing_b_span)

        self.gate_10 = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 1))
        self.gate_100 = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 1))

        self.sig_10_head = nn.Sequential(
            nn.Linear(8, 24),
            nn.LayerNorm(24),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(24, 1),
        )
        self.sig_100_head = nn.Sequential(
            nn.Linear(8, 24),
            nn.LayerNorm(24),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(24, 1),
        )
        self.sig_10_phys = nn.Linear(4, 1)
        self.sig_100_phys = nn.Linear(4, 1)
        self.sig_10_mag_w = nn.Parameter(torch.tensor(1.05))
        self.sig_100_mag_w = nn.Parameter(torch.tensor(0.75))

        self.pathway_tower = MechanisticPathwayTower(
            pw_act_mask=pw_act_mask,
            pw_norm=pw_norm,
            pw_ch_inv_sd=pw_ch_inv_sd,
            dp_dim=dp_dim,
            beta_w=pw_beta_w,
            cap_w=1.6,
            tx_cap=pw_tx_cap,
            hit_cap=pw_hit_cap,
            c2_thr=pw_c2_thr,
        )
        self.pw_b0_10 = nn.Parameter(torch.tensor(0.5))
        self.pw_b0_100 = nn.Parameter(torch.tensor(0.8))
        self.logit_w_pw_10 = nn.Parameter(torch.tensor(-0.3))
        self.logit_w_pw_100 = nn.Parameter(torch.tensor(-0.3))
        self.register_buffer("pw_center_10", torch.tensor(float(pw_center_10), dtype=torch.float32))
        self.register_buffer("pw_center_100", torch.tensor(float(pw_center_100), dtype=torch.float32))

        self.rand_prior = EquivariantFrozenPrior(
            chem_in=891 + 256, bio_in=96 + 96 + 64, tissue_in=490, hid=40, d_lat=8, scale=prior_scale
        )

        self._init_residuals()

    def _init_residuals(self) -> None:
        with torch.no_grad():
            for head in (
                self.chem_sel_10, self.chem_sel_100,
                self.bio_sel_10, self.bio_sel_100,
                self.bio_res_10, self.bio_res_100,
            ):
                nn.init.normal_(head[-1].weight, mean=0.0, std=0.02)
                nn.init.zeros_(head[-1].bias)
            nn.init.normal_(self.lin_skip_10.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.lin_skip_100.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.drug_bilin_10[-1].weight, mean=0.0, std=0.025)
            nn.init.zeros_(self.drug_bilin_10[-1].bias)
            nn.init.normal_(self.drug_bilin_100[-1].weight, mean=0.0, std=0.025)
            nn.init.zeros_(self.drug_bilin_100[-1].bias)
            nn.init.normal_(self.bio_lin_10.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.bio_lin_10.bias)
            nn.init.normal_(self.bio_lin_100.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.bio_lin_100.bias)
            nn.init.constant_(self.chem_pot_100[-1].bias, 2.8)
            nn.init.constant_(self.bio_pot_100[-1].bias, 2.8)
            nn.init.constant_(self.gate_10[-1].bias, 1.05)
            nn.init.constant_(self.gate_100[-1].bias, 0.25)
            nn.init.normal_(self.sig_10_head[-1].weight, mean=0.0, std=0.02)
            nn.init.constant_(self.sig_10_head[-1].bias, 0.0)
            nn.init.normal_(self.sig_100_head[-1].weight, mean=0.0, std=0.02)
            nn.init.constant_(self.sig_100_head[-1].bias, 0.0)
            self.sig_10_phys.weight.copy_(torch.tensor([[0.75, 0.25, 0.15, -0.25]]))
            self.sig_10_phys.bias.fill_(0.0)
            self.sig_100_phys.weight.copy_(torch.tensor([[0.60, 0.20, 0.12, -0.25]]))
            self.sig_100_phys.bias.fill_(0.0)

    def get_pw_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        w10 = self.pw_weight_min_10 + self.pw_weight_span * torch.sigmoid(self.logit_w_pw_10)
        w100 = self.pw_weight_min_100 + self.pw_weight_span * torch.sigmoid(self.logit_w_pw_100)
        return w10, w100

    def encode_static_context(
        self,
        batch: dict[str, torch.Tensor],
        force_drop_bio: bool = False,
        tx_healthy_override: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        chem891 = batch["chem891"]
        dx_nonpw = batch["dx"][:, self.dx_nonpw_idx]
        bx = batch["bx"]
        om96 = batch["om"]
        lb96 = batch["lb"]
        tm64 = batch["tm"]
        lin50 = batch["lin50"]
        av = batch["av"]
        B = chem891.shape[0]
        dev = chem891.device
        dt = chem891.dtype

        tx_h = self.tx_healthy_buf if tx_healthy_override is None else tx_healthy_override
        T = tx_h.shape[0]
        t_chem, t_bio, t_main = self.tissue_tower(tx_h)
        t_main_T = t_main.unsqueeze(0).expand(B, T, -1)

        h_fp = self.fp_enc(batch["fp_ecfp4"], batch["fp_fcfp4"], batch["fp_ap"], batch["fp_maccs"])
        x_pc = chem891[:, :251]
        x_svd = chem891[:, 251:891]
        x_med = chem891[:, 217:251]
        dxn_in = torch.clamp(dx_nonpw, -6.0, 6.0) * 0.75
        bx_in = torch.clamp(bx, -5.0, 5.0)
        if self.training:
            x_svd = x_svd + 0.05 * torch.randn_like(x_svd)
            x_med = x_med + 0.03 * torch.randn_like(x_med)
            dxn_in = dxn_in + 0.06 * torch.randn_like(dxn_in)
            bx_in = bx_in + 0.06 * torch.randn_like(bx_in)

        h_plr = self.plr_enc(x_pc)
        h_svd = self.svd_enc(x_svd)
        h_med = self.med_enc(x_med)
        h_dxbx = self.dxbx_enc(torch.cat([dxn_in, bx_in], dim=-1))

        hc = self.chem_proj(torch.cat([h_fp, h_plr, h_svd, h_dxbx], dim=-1))
        for blk in self.chem_blocks:
            hc = blk(hc)
        hc = self.chem_out(hc)
        h_chem = torch.cat([hc, h_med], dim=-1)

        pot_10_c = smooth_bound_pot(self.chem_pot_10(h_chem), lo=-3.0, hi=42.0)
        pot_100_c = smooth_bound_pot(self.chem_pot_100(h_chem), lo=-3.0, hi=44.0)

        d_c64 = self.drug_chem_64(h_chem)
        d_c32 = self.chem_ctx_32(h_chem)
        S64 = (d_c64[:, None, :] * t_chem[None, :, :]) / 8.0
        h_cpair = self.chem_pair_proj(torch.cat([S64, t_main_T, d_c32[:, None, :].expand(B, T, -1)], dim=-1))

        sel_10_c = self.chem_sel_10(h_cpair).squeeze(-1)
        sel_10_c = sel_10_c - sel_10_c.median(dim=1, keepdim=True).values
        sel_100_c = self.chem_sel_100(h_cpair).squeeze(-1)
        sel_100_c = sel_100_c - sel_100_c.median(dim=1, keepdim=True).values

        z_10_chem = pot_10_c + sel_10_c
        z_100_chem = pot_100_c + sel_100_c

        has_om = av[:, 0:1].to(dt)
        has_lb = av[:, 1:2].to(dt)
        has_tm = av[:, 2:3].to(dt)

        if force_drop_bio:
            m_om = torch.zeros_like(has_om)
            m_lb = torch.zeros_like(has_lb)
            m_tm = torch.zeros_like(has_tm)
        elif self.training:
            m_om = has_om * (torch.rand((B, 1), device=dev, dtype=dt) >= self.p_drop_each_bio).to(dt)
            m_lb = has_lb * (torch.rand((B, 1), device=dev, dtype=dt) >= self.p_drop_each_bio).to(dt)
            m_tm = has_tm * (torch.rand((B, 1), device=dev, dtype=dt) >= self.p_drop_each_bio).to(dt)
        else:
            m_om, m_lb, m_tm = has_om, has_lb, has_tm

        om_norm = (torch.log1p(torch.linalg.vector_norm(om96, dim=-1, keepdim=True)) / 3.0) * m_om
        lb_norm = (torch.log1p(torch.linalg.vector_norm(lb96, dim=-1, keepdim=True)) / 3.0) * m_lb
        tm_norm = (torch.log1p(torch.linalg.vector_norm(tm64, dim=-1, keepdim=True)) / 3.0) * m_tm

        om_in = (torch.asinh(om96 / 5.0) * 1.4) * m_om
        lb_asinh = (torch.asinh(lb96 / 4.0) * 1.5) * m_lb
        lb_lin = torch.clamp(lb96 / 10.0, -6.0, 6.0) * m_lb
        tm_in = (torch.asinh(tm64 / 4.0) * 1.4) * m_tm

        if self.training:
            om_in = om_in + 0.040 * torch.randn_like(om_in) * m_om
            lb_asinh = lb_asinh + 0.030 * torch.randn_like(lb_asinh) * m_lb
            lb_lin = lb_lin + 0.020 * torch.randn_like(lb_lin) * m_lb
            tm_in = tm_in + 0.040 * torch.randn_like(tm_in) * m_tm

        e_om = self.om_enc(torch.cat([om_in, om_norm], dim=-1)) * m_om
        e_lb = self.lb_enc(torch.cat([lb_asinh, lb_lin, lb_norm], dim=-1)) * m_lb
        e_tm = self.tm_sel_enc(torch.cat([tm_in, tm_norm], dim=-1)) * m_tm

        lin44_std = torch.asinh(torch.clamp(lin50[:, :, :44], -15.0, 25.0)) * self.lin_inv_sd[:44].view(1, 1, 44)
        ess6_std = torch.clamp(lin50[:, :, 44:50], -6.0, 10.0) * self.lin_inv_sd[44:50].view(1, 1, 6)
        lin50_obs = torch.cat(
            [
                lin44_std[:, :, :16] * m_om.unsqueeze(-1),
                lin44_std[:, :, 16:30] * m_lb.unsqueeze(-1),
                lin44_std[:, :, 30:44] * m_tm.unsqueeze(-1),
                ess6_std * m_tm.unsqueeze(-1),
            ],
            dim=-1,
        )
        if self.training:
            lin_m = torch.cat(
                [
                    m_om.unsqueeze(-1).expand(B, T, 16),
                    m_lb.unsqueeze(-1).expand(B, T, 14),
                    m_tm.unsqueeze(-1).expand(B, T, 20),
                ],
                dim=-1,
            )
            lin50_obs = lin50_obs + 0.035 * torch.randn_like(lin50_obs) * lin_m

        lin_med_om = lin50_obs[:, :, :16].median(dim=1).values
        lin_med_lb = lin50_obs[:, :, 16:30].median(dim=1).values
        lin_med_ess = lin50_obs[:, :, 44:50].median(dim=1).values
        ess_peak_contrast = lin50_obs[:, :, 44:50].amax(dim=1) - lin_med_ess
        e_lin_base = self.lin_base_enc(torch.cat([lin_med_om, lin_med_lb, lin_med_ess, ess_peak_contrast], dim=-1))

        av_eff = torch.cat([m_om, m_lb, m_tm], dim=-1)
        av_base = torch.cat([m_om, m_lb], dim=-1)
        norms_3 = torch.cat([om_norm, lb_norm, tm_norm], dim=-1)
        norms_base = torch.cat([om_norm, lb_norm], dim=-1)

        hb = self.bio_proj(torch.cat([e_om, e_lb, e_lin_base, norms_base, av_base], dim=-1))
        for blk in self.bio_blocks:
            hb = blk(hb)
        h_bio = self.bio_out(hb)

        bio_lin_feat = torch.cat([om_in, lb_asinh, lb_lin, norms_base, lin_med_om, lin_med_lb, lin_med_ess], dim=-1)
        pot_10_b = smooth_bound_pot(
            self.bio_pot_10(torch.cat([h_bio, av_base], dim=-1)) + self.bio_lin_10(bio_lin_feat), lo=-3.0, hi=38.0
        )
        pot_100_b = smooth_bound_pot(
            self.bio_pot_100(torch.cat([h_bio, av_base], dim=-1)) + self.bio_lin_100(bio_lin_feat), lo=-3.0, hi=40.0
        )

        ess_pos = F.relu(lin50_obs[:, :, 44:50])
        ess_max_t = ess_pos.amax(dim=1, keepdim=True)
        ess_med_t = ess_pos.median(dim=1, keepdim=True).values
        ess_rel = ess_pos / (ess_max_t + 0.20)
        ess_contrast = (ess_max_t - ess_med_t).squeeze(1)
        ess_spared = (1.0 - ess_rel) * torch.tanh(ess_contrast.unsqueeze(1) / 1.5)
        ess_rel12 = torch.cat([ess_rel, ess_spared], dim=-1)

        h_bio_sel = torch.cat([h_bio, e_tm], dim=-1)
        d_b64 = self.drug_bio_64(h_bio_sel)
        d_b48 = self.bio_ctx_48(h_bio_sel)
        B64 = (d_b64[:, None, :] * t_bio[None, :, :]) / 8.0

        lin50_c = lin50_obs - lin50_obs.median(dim=1, keepdim=True).values
        lin_sel_62 = torch.cat([lin50_c, ess_rel12], dim=-1)

        L48 = self.lin_pair_enc(torch.cat([lin50_obs, lin_sel_62], dim=-1))
        L48_c = L48 - L48.median(dim=1, keepdim=True).values

        h_bpair = self.bio_pair_proj(
            torch.cat([B64, L48, L48_c, t_main_T, d_b48[:, None, :].expand(B, T, -1)], dim=-1)
        )
        for blk in self.bio_tissue_attn:
            h_bpair = blk(h_bpair)

        lin_b16 = self.lin_bilin_proj(lin_sel_62)
        bilin_10 = (lin_b16 * self.drug_bilin_10(h_bio_sel).unsqueeze(1)).sum(dim=-1) / 4.0
        bilin_100 = (lin_b16 * self.drug_bilin_100(h_bio_sel).unsqueeze(1)).sum(dim=-1) / 4.0

        p10_bT = (pot_10_b.detach() / 10.0).unsqueeze(-1).expand(B, T, 1)
        p100_bT = (pot_100_b.detach() / 10.0).unsqueeze(-1).expand(B, T, 1)
        hp10_b = torch.cat([h_bpair, p10_bT, ess_rel12], dim=-1)
        hp100_b = torch.cat([h_bpair, p100_bT, ess_rel12], dim=-1)

        sel_10_raw = (
            self.bio_sel_10(hp10_b).squeeze(-1)
            + self.lin_skip_10(lin_sel_62).squeeze(-1)
            + bilin_10
            + 0.5 * self.bio_res_10(hp10_b).squeeze(-1)
        )
        sel_10_b = 18.0 * torch.tanh(sel_10_raw / 18.0)
        sel_10_b = sel_10_b - sel_10_b.mean(dim=1, keepdim=True)

        sel_100_raw = (
            self.bio_sel_100(hp100_b).squeeze(-1)
            + self.lin_skip_100(lin_sel_62).squeeze(-1)
            + bilin_100
            + 0.5 * self.bio_res_100(hp100_b).squeeze(-1)
        )
        sel_100_b = 18.0 * torch.tanh(sel_100_raw / 18.0)
        sel_100_b = sel_100_b - sel_100_b.mean(dim=1, keepdim=True)

        ess_prof = self.sparing_gate.compute_ess_profile(ess6_std, m_tm)
        z10_c_med = z_10_chem.detach().median(dim=1, keepdim=True).values
        if z_10_chem.shape[1] >= 2:
            z10_c_pk = z_10_chem.detach().topk(2, dim=1).values.mean(dim=1, keepdim=True)
        else:
            z10_c_pk = z_10_chem.detach()[:, 0:1]
        z10_b_unsp = (pot_10_b + sel_10_b).detach()
        if z10_b_unsp.shape[1] >= 2:
            z10_b_pk = z10_b_unsp.topk(2, dim=1).values.mean(dim=1, keepdim=True)
        else:
            z10_b_pk = z10_b_unsp[:, 0:1]
        z10_pk = torch.maximum(z10_c_pk, z10_b_pk)
        z10_spread = z10_pk - torch.minimum(pot_10_b.detach(), z10_c_med)
        lb_abs_med = (
            torch.asinh(torch.clamp(lin50[:, :, 16:30], -15.0, 25.0))
            .abs()
            .median(dim=1)
            .values.mean(dim=-1, keepdim=True)
            * m_lb
        )
        phys_allow_in = torch.cat(
            [
                pot_10_b.detach() / 10.0,
                z10_c_med / 10.0,
                z10_pk / 10.0,
                z10_spread / 10.0,
                lb_norm.detach(),
                om_norm.detach(),
                lb_abs_med.detach(),
                torch.clamp(ess_prof["spec_ratio"].detach(), 0.0, 15.0) / 10.0,
                torch.clamp(ess_prof["e_med"].detach(), 0.0, 5.0),
                ess_prof["low_med_ratio"].detach(),
            ],
            dim=-1,
        )
        g_spare_10, g_spare_100, allow_logit_10, allow_logit_100, spec_ratio = self.sparing_gate(
            ess_prof, phys_allow_in
        )

        z_10_bio = apply_bounded_sparing(pot_10_b + sel_10_b, g_spare_10, beta=3.0)
        z_100_bio = apply_bounded_sparing(pot_100_b + sel_100_b, g_spare_100, beta=3.0)

        has_any_bio = (av_eff.sum(dim=-1, keepdim=True) > 0.5).to(dt)
        has_base_bio = (av_base.sum(dim=-1, keepdim=True) > 0.5).to(dt)
        if self.training and self.p_drop_all_fuse > 0.0:
            keep_bio_fuse = (torch.rand((B, 1), device=dev, dtype=dt) >= self.p_drop_all_fuse).to(dt)
        else:
            keep_bio_fuse = has_any_bio.new_ones((B, 1))
        eff_any = has_any_bio * keep_bio_fuse
        eff_base = has_base_bio * keep_bio_fuse

        g10_in = torch.cat([av_eff, norms_3, ess_contrast], dim=-1)
        g100_in = torch.cat([av_eff, norms_3, ess_contrast], dim=-1)
        g_10 = eff_base * torch.sigmoid(self.gate_10(g10_in))
        g_100 = eff_base * self.g100_max * torch.sigmoid(self.gate_100(g100_in))

        z10_c_for_fuse = 0.25 * z_10_chem + 0.75 * z_10_chem.detach() if self.training else z_10_chem
        z100_c_for_fuse = 0.25 * z_100_chem + 0.75 * z_100_chem.detach() if self.training else z_100_chem

        g_sp10_eff = keep_bio_fuse * g_spare_10 + (1.0 - keep_bio_fuse)
        g_sp100_eff = keep_bio_fuse * g_spare_100 + (1.0 - keep_bio_fuse)

        z10_c_spared = apply_bounded_sparing(z10_c_for_fuse, g_sp10_eff, beta=3.0)
        z100_c_spared = apply_bounded_sparing(z100_c_for_fuse, g_sp100_eff, beta=3.0)

        prior_10, prior_100 = self.rand_prior(
            chem891, bx, om96 * m_om, lb96 * m_lb, tm64 * m_tm, av_eff * keep_bio_fuse, tx_h
        )

        z_10_ctx = (1.0 - g_10) * z10_c_spared + g_10 * z_10_bio + g_sp10_eff * prior_10
        z_100_ctx = (1.0 - g_100) * z100_c_spared + g_100 * z_100_bio + g_sp100_eff * prior_100

        return {
            "z_10_ctx": z_10_ctx,
            "z_100_ctx": z_100_ctx,
            "g_sp10_eff": g_sp10_eff,
            "g_sp100_eff": g_sp100_eff,
            "allow_logit_10": allow_logit_10,
            "allow_logit_100": allow_logit_100,
            "spec_ratio": spec_ratio,
            "g_10_fuse": g_10,
            "g_100_fuse": g_100,
            "z_10_chem": z_10_chem,
            "z_100_chem": z_100_chem,
            "z_10_bio": z_10_bio,
            "z_100_bio": z_100_bio,
            "pot_10_c": pot_10_c,
            "pot_100_c": pot_100_c,
            "pot_10_b": pot_10_b,
            "pot_100_b": pot_100_b,
            "sel_10_b": sel_10_b,
            "sel_100_b": sel_100_b,
            "has_any_bio": has_any_bio.squeeze(-1),
            "has_base_bio": has_base_bio.squeeze(-1),
            "eff_any": eff_any,
            "eff_base": eff_base,
            "av_eff_kept": av_eff * keep_bio_fuse,
            "h_cpair": h_cpair,
            "h_bpair": h_bpair,
        }

    def _compute_sigmas(
        self,
        ctx: dict[str, torch.Tensor],
        y_10: torch.Tensor,
        y_100: torch.Tensor,
        pred_chem_10: torch.Tensor,
        pred_chem_100: torch.Tensor,
        pred_bio_10: torch.Tensor,
        pred_bio_100: torch.Tensor,
        y_pw_10: torch.Tensor,
        y_pw_100: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = y_10.shape
        eff_base = ctx["eff_base"]
        av_T = ctx["av_eff_kept"][:, None, :].expand(B, T, 3)

        y10_d = y_10.detach()
        y100_d = y_100.detach()
        y10_s = (y10_d / 10.0).unsqueeze(-1)
        y100_s = (y100_d / 10.0).unsqueeze(-1)
        y10_sq = (torch.sqrt(y10_d + 0.5) / 3.0).unsqueeze(-1)
        y100_sq = (torch.sqrt(y100_d + 0.5) / 3.0).unsqueeze(-1)
        y10_lg = (torch.log1p(y10_d) / 3.0).unsqueeze(-1)
        y100_lg = (torch.log1p(y100_d) / 3.0).unsqueeze(-1)

        y10_med = y10_d.median(dim=1, keepdim=True).values
        y100_med = y100_d.median(dim=1, keepdim=True).values
        sel10_m = ((y10_d - y10_med).abs() / 5.0).unsqueeze(-1)
        sel100_m = ((y100_d - y100_med).abs() / 5.0).unsqueeze(-1)
        sp10_d = ((y10_d.amax(dim=1, keepdim=True) - y10_med) / 10.0).unsqueeze(-1).expand(B, T, 1)
        sp100_d = ((y100_d.amax(dim=1, keepdim=True) - y100_med) / 10.0).unsqueeze(-1).expand(B, T, 1)

        has_bT = eff_base.unsqueeze(-1).expand(B, T, 1)
        phys10 = torch.cat([y10_sq, y10_s, sel10_m, has_bT], dim=-1)
        phys100 = torch.cat([y100_sq, y100_s, sel100_m, has_bT], dim=-1)
        s10_in = torch.cat([y10_s, y10_sq, y10_lg, sel10_m, sp10_d, av_T], dim=-1)
        s100_in = torch.cat([y100_s, y100_sq, y100_lg, sel100_m, sp100_d, av_T], dim=-1)

        raw_10 = (
            self.sig_10_head(s10_in).squeeze(-1)
            + self.sig_10_phys(phys10).squeeze(-1)
            + F.softplus(self.sig_10_mag_w) * y10_sq.squeeze(-1)
        )
        raw_100 = (
            self.sig_100_head(s100_in).squeeze(-1)
            + self.sig_100_phys(phys100).squeeze(-1)
            + F.softplus(self.sig_100_mag_w) * y100_sq.squeeze(-1)
        )
        sig_10 = 0.24 + F.softplus(raw_10, beta=2.0)
        sig_100 = 0.24 + F.softplus(raw_100, beta=2.0)
        return sig_10, sig_100

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        tx_cancer_override: torch.Tensor | None = None,
        tx_healthy_override: torch.Tensor | None = None,
        force_drop_bio: bool = False,
    ) -> dict[str, torch.Tensor]:
        ctx = self.encode_static_context(
            batch, force_drop_bio=force_drop_bio, tx_healthy_override=tx_healthy_override
        )
        tx_c = self.tx_cancer_buf if tx_cancer_override is None else tx_cancer_override
        h_pw_10, h_pw_100, h_drug_10, h_drug_100, h_int_10, h_int_100 = self.pathway_tower.forward_batch(
            batch["dx"], tx_c
        )
        y_pw_10 = h_pw_10.sum(dim=-1)
        y_pw_100 = h_pw_100.sum(dim=-1)

        w_pw_10, w_pw_100 = self.get_pw_weights()
        B = y_pw_10.shape[0]
        if self.training and self.p_drop_ctx > 0.0:
            keep_ctx = (torch.rand((B, 1), device=y_pw_10.device, dtype=y_pw_10.dtype) >= self.p_drop_ctx).to(
                y_pw_10.dtype
            )
        else:
            keep_ctx = y_pw_10.new_ones((B, 1))

        w10_eff = keep_ctx * (w_pw_10 * ctx["g_sp10_eff"]) + (1.0 - keep_ctx)
        w100_eff = keep_ctx * (w_pw_100 * ctx["g_sp100_eff"]) + (1.0 - keep_ctx)

        if self.training and self.pw_grad_ctx_scale < 1.0:
            a = self.pw_grad_ctx_scale
            y10_in = a * y_pw_10 + (1.0 - a) * y_pw_10.detach()
            y100_in = a * y_pw_100 + (1.0 - a) * y_pw_100.detach()
        else:
            y10_in = y_pw_10
            y100_in = y_pw_100

        z_10 = (
            keep_ctx * ctx["z_10_ctx"]
            + (1.0 - keep_ctx) * self.pw_b0_10
            + w10_eff * (y10_in - keep_ctx * self.pw_center_10)
        )
        z_100_raw = (
            keep_ctx * ctx["z_100_ctx"]
            + (1.0 - keep_ctx) * self.pw_b0_100
            + w100_eff * (y100_in - keep_ctx * self.pw_center_100)
        )

        z_100 = z_10 + F.softplus(z_100_raw - z_10, beta=self.mono_beta)

        y_10 = smooth_dss(z_10, beta_lo=2.5, beta_hi=3.0)
        y_100 = smooth_dss(z_100, beta_lo=2.5, beta_hi=3.0)

        zc_10 = ctx["z_10_chem"] + w_pw_10.detach() * (y_pw_10.detach() - self.pw_center_10)
        zc_100_raw = ctx["z_100_chem"] + w_pw_100.detach() * (y_pw_100.detach() - self.pw_center_100)
        zc_100 = zc_10 + F.softplus(zc_100_raw - zc_10, beta=self.mono_beta)
        pred_chem_10 = smooth_dss(zc_10, beta_lo=2.5, beta_hi=3.0)
        pred_chem_100 = smooth_dss(zc_100, beta_lo=2.5, beta_hi=3.0)

        zb_10 = ctx["z_10_bio"] + (w_pw_10 * ctx["g_sp10_eff"]).detach() * (y_pw_10.detach() - self.pw_center_10)
        zb_100_raw = ctx["z_100_bio"] + (w_pw_100 * ctx["g_sp100_eff"]).detach() * (
            y_pw_100.detach() - self.pw_center_100
        )
        zb_100 = zb_10 + F.softplus(zb_100_raw - zb_10, beta=self.mono_beta)
        pred_bio_10 = smooth_dss(zb_10, beta_lo=2.5, beta_hi=3.0)
        pred_bio_100 = smooth_dss(zb_100, beta_lo=2.5, beta_hi=3.0)

        sig_10, sig_100 = self._compute_sigmas(
            ctx, y_10, y_100, pred_chem_10, pred_chem_100, pred_bio_10, pred_bio_100, y_pw_10, y_pw_100
        )

        pred_pw_10 = smooth_dss(self.pw_b0_10 + y_pw_10, beta_lo=2.5, beta_hi=3.0)
        pred_pw_100 = smooth_dss(self.pw_b0_100 + y_pw_100, beta_lo=2.5, beta_hi=3.0)

        return {
            "y_10": y_10,
            "y_100": y_100,
            "z_10": z_10,
            "z_100_raw": z_100_raw,
            "sig_10": sig_10,
            "sig_100": sig_100,
            "pred_chem_10": pred_chem_10,
            "pred_chem_100": pred_chem_100,
            "pred_bio_10": pred_bio_10,
            "pred_bio_100": pred_bio_100,
            "pot_10_b": ctx["pot_10_b"],
            "pot_100_b": ctx["pot_100_b"],
            "sel_10_b": ctx["sel_10_b"],
            "sel_100_b": ctx["sel_100_b"],
            "g_sp10_eff": ctx["g_sp10_eff"],
            "g_sp100_eff": ctx["g_sp100_eff"],
            "allow_logit_10": ctx["allow_logit_10"],
            "allow_logit_100": ctx["allow_logit_100"],
            "spec_ratio": ctx["spec_ratio"],
            "g_10_fuse": ctx["g_10_fuse"],
            "g_100_fuse": ctx["g_100_fuse"],
            "has_any_bio": ctx["has_any_bio"],
            "has_base_bio": ctx["has_base_bio"],
            "pred_pw_10": pred_pw_10,
            "pred_pw_100": pred_pw_100,
            "h_pw_10": h_pw_10,
            "h_pw_100": h_pw_100,
            "h_drug_10": h_drug_10,
            "h_drug_100": h_drug_100,
            "h_int_10": h_int_10,
            "h_int_100": h_int_100,
        }

    def forward_ig_with_static_ctx(
        self,
        dx_24x488: torch.Tensor,
        tx_24x490: torch.Tensor,
        static_ctx_1: dict[str, torch.Tensor],
        window: str = "100",
    ) -> torch.Tensor:
        h_10, h_100 = self.pathway_tower.forward_paired(dx_24x488, tx_24x490)
        y_pw_10 = h_10.sum(dim=-1)
        y_pw_100 = h_100.sum(dim=-1)
        w_pw_10, w_pw_100 = self.get_pw_weights()

        z_10 = static_ctx_1["z_10_ctx"].squeeze(0) + (w_pw_10 * static_ctx_1["g_sp10_eff"].squeeze(0)) * (
            y_pw_10 - self.pw_center_10
        )
        if window == "10":
            return smooth_dss(z_10, beta_lo=2.5, beta_hi=3.0)

        z_100_raw = static_ctx_1["z_100_ctx"].squeeze(0) + (w_pw_100 * static_ctx_1["g_sp100_eff"].squeeze(0)) * (
            y_pw_100 - self.pw_center_100
        )
        z_100 = z_10 + F.softplus(z_100_raw - z_10, beta=self.mono_beta)
        return smooth_dss(z_100, beta_lo=2.5, beta_hi=3.0)


def build_model(
    tx_cancer: torch.Tensor,
    tx_healthy: torch.Tensor,
    lin_inv_sd: torch.Tensor | None = None,
    pw_stats: dict[str, torch.Tensor] | None = None,
    cfg: dict[str, Any] | None = None,
) -> CellToxPredTwoTowerNN:
    c = cfg or {}
    ps = pw_stats or {}
    return CellToxPredTwoTowerNN(
        tx_cancer=tx_cancer,
        tx_healthy=tx_healthy,
        lin_inv_sd=lin_inv_sd,
        pw_act_mask=ps.get("pw_act_mask", None),
        pw_norm=ps.get("pw_norm", None),
        pw_ch_inv_sd=ps.get("pw_ch_inv_sd", None),
        d_chem=int(c.get("d_chem", 208)),
        d_bio=int(c.get("d_bio", 192)),
        d_pair=int(c.get("d_pair", 112)),
        dp_dim=int(c.get("dp_dim", 8)),
        dropout_chem=float(c.get("dropout_chem", 0.12)),
        dropout_bio=float(c.get("dropout_bio", 0.11)),
        bit_dropout=float(c.get("bit_dropout", 0.18)),
        p_drop_each_bio=float(c.get("p_drop_each_bio", 0.05)),
        p_drop_all_fuse=float(c.get("p_drop_all_fuse", 0.13)),
        p_drop_ctx=float(c.get("p_drop_ctx", 0.05)),
        prior_scale=float(c.get("prior_scale", 0.08)),
        mono_beta=float(c.get("mono_beta", 8.0)),
        sparing_b_min=float(c.get("sparing_b_min", 5.6)),
        sparing_b_span=float(c.get("sparing_b_span", 1.4)),
        g100_max=float(c.get("g100_max", 0.72)),
        pw_weight_min_10=float(c.get("pw_weight_min_10", 0.17)),
        pw_weight_min_100=float(c.get("pw_weight_min_100", 0.21)),
        pw_weight_span=float(c.get("pw_weight_span", 0.08)),
        pw_beta_w=float(c.get("pw_beta_w", 1.25)),
        pw_tx_cap=float(c.get("pw_tx_cap", 1.45)),
        pw_hit_cap=float(c.get("pw_hit_cap", 1.45)),
        pw_c2_thr=float(c.get("pw_c2_thr", 0.88)),
        pw_grad_ctx_scale=float(c.get("pw_grad_ctx_scale", 0.50)),
        pw_center_10=float(ps.get("pw_center_10", c.get("pw_center_10", 0.0))),
        pw_center_100=float(ps.get("pw_center_100", c.get("pw_center_100", 0.0))),
        act=str(c.get("act", "gelu")),
    )
